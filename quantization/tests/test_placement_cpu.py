#!/usr/bin/env python3
"""CPU wiring regression: execute actual v2 Python methods with kernel doubles.

This does not execute Triton, vLLM dispatch, distributed collectives or CUDA
graphs. It proves the placement/branch contracts without using the live PPU.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import ast
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch

torch.set_num_threads(1)
PROFILE = Path(__file__).resolve().parents[1]
RUNTIME = PROFILE / 'runtime'
SPEC = json.loads((PROFILE / 'model/config.json').read_text())['chi_routed_ffn_quant']


def fq_reference(x):
    assert x.device.type == 'cpu' and x.dtype == torch.bfloat16
    a = x.float().numpy().reshape(-1, x.shape[-1] // 128, 128)
    peak = np.abs(a).max(axis=-1, keepdims=True)
    scale = np.where(peak == 0, np.float32(1),
                     np.maximum(peak / np.float32(127), np.finfo(np.float32).tiny))
    q = np.clip(np.rint(a / scale), -127, 127)
    return torch.from_numpy((q * scale).reshape(x.shape)).to(torch.bfloat16)


def sum_reference(x, topk):
    rows = x.reshape(-1, topk, x.shape[-1]).float()
    acc = torch.zeros_like(rows[:, 0])
    for expert in range(topk):
        acc += rows[:, expert]
    return acc.to(torch.bfloat16)


class Base:
    def __init__(self, moe):
        self.moe = moe


def make_moe():
    return NS(moe_parallel_config=NS(use_ep=False), dp_size=1, pcp_size=1,
              is_sequence_parallel=False, has_bias=False, is_act_and_mul=True)


def load_method(backend):
    # Compile the unmodified class AST; substitute only external dependencies.
    path = RUNTIME / 'chi_routed_w4a8.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'RoutedW4A8MoEMethod')
    env = dict(torch=torch, FusedMoEMethodBase=Base, logger=NS(info=lambda *a: None),
               moe_align_block_size=backend.align, quantize_act=backend.quant,
               grouped_gemm=backend.gemm, apply_moe_activation=backend.activation,
               sum_experts=backend.sum, fake_quant_output=backend.fake,
               set_weight_attrs=lambda *a: None)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), 'exec'), env)
    return env['RoutedW4A8MoEMethod']


class Backend:
    def __init__(self, raw, weights):
        self.raw, self.weights = raw, weights
        self.offset = 0
        self.events = []
        self.fake_inputs = []
        self.chunk_sizes = []

    def align(self, ids, bm, experts, pad_sorted_ids):
        self.m, self.topk = ids.shape
        self.start = self.offset
        self.offset += self.m
        self.chunk_sizes.append(self.m)
        return None, None, None

    def quant(self, x):
        # GEMM is a boundary double; its arithmetic is covered separately by
        # the existing kernel tests. Preserve its input shape/dtype contract.
        assert x.device.type == 'cpu' and x.dtype == torch.bfloat16
        return torch.zeros_like(x, dtype=torch.int8), torch.ones(x.shape[0], x.shape[1] // 128)

    def gemm(self, a, sa, w, sw, sorted_ids, experts, padded, weights,
             rows, input_div, gn, gk, bm, mul_router=False):
        assert a.dtype == torch.int8
        assert torch.equal(weights, self.weights[self.start:self.offset])
        if w == 'w13':
            assert not mul_router and (gn, gk, input_div) == (64, 128, self.topk)
            return torch.zeros(rows, 256, dtype=torch.bfloat16)
        assert w == 'w2' and mul_router and (gn, gk, input_div) == (128, 64, 1)
        self.events.append('weighted_w2')
        weighted = self.raw[self.start:self.offset] * weights[..., None]
        self.last_down = weighted.flatten(0, 1).to(torch.bfloat16)
        return self.last_down

    def activation(self, kind, output, gu, clamp_limit):
        output.zero_()

    def fake(self, x):
        assert x is self.last_down, 'Fake quant must receive weighted W2 BF16 expert rows'
        assert self.events[-1] == 'weighted_w2'
        self.events.append('fake_per_expert')
        self.fake_inputs.append(x.clone())
        self.last_fake = fq_reference(x)
        return self.last_fake

    def sum(self, x, topk):
        assert x is self.last_fake, 'Sum must consume fake-quantized expert rows'
        assert self.events[-1] == 'fake_per_expert'
        self.events.append('sum')
        return sum_reference(x, topk)


def run_apply(raw, weights):
    backend = Backend(raw, weights)
    method = load_method(backend)(make_moe(), SPEC)
    method.local_intermediate = 128
    layer = NS(apply_router_weight_on_input=False, expert_map=None,
               global_num_experts=3, w13_weight='w13', w13_weight_scale=None,
               w2_weight='w2', w2_weight_scale=None, activation='silu', swiglu_limit=10.0)
    tokens, topk, hidden = raw.shape
    x = torch.zeros(tokens, hidden, dtype=torch.bfloat16)
    ids = torch.arange(topk).expand(tokens, -1).contiguous()
    out = method.apply(layer, x, weights, ids)
    weighted = (raw * weights[..., None]).flatten(0, 1).to(torch.bfloat16)
    expected = sum_reference(fq_reference(weighted), topk)
    assert torch.equal(out, expected)
    assert backend.events == ['weighted_w2', 'fake_per_expert', 'sum'] * len(backend.chunk_sizes)
    return out, weighted, backend


def runner_forward():
    # Execute the complete real forward method, mocking dispatch and allreduce.
    path = RUNTIME / 'moe_runner.py'
    tree = ast.parse(path.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == 'forward'
                  and 'chi_routed_expert_output_fake_quant' in ast.unparse(n))
    calls = []

    def allreduce(pair):
        calls.append(pair.clone())
        assert pair.dtype == torch.bfloat16 and pair.device.type == 'cpu'
        return (pair.float() + peer.float()).to(torch.bfloat16)

    env = dict(torch=torch, _unpack=lambda value: value,
               tensor_model_parallel_all_reduce=allreduce)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), env)
    forward = env['forward']
    gen = torch.Generator().manual_seed(61)
    partials = torch.randn(2, 3, 2, 256, generator=gen)
    weights = torch.tensor([[.2341, .7659], [.4037, .5963], [.0917, .9083]])
    routed = [run_apply(partials[r], weights)[0] for r in range(2)]
    shared = [torch.randn(3, 256, generator=gen).to(torch.bfloat16) for _ in range(2)]
    checks = []
    for tp in (1, 2):
        for include_shared in (False, True):
            calls.clear()
            share0 = shared[0] if include_shared else None
            peer = torch.stack((routed[1], shared[1])) if include_shared else routed[1]
            events = []

            def scale(s, r):
                events.append('scale')
                return s, (r.float() * 1.25).to(torch.bfloat16)

            def transform(r):
                events.append('transform')
                return (r.float() + .017).to(torch.bfloat16)

            runner = NS(
                _quant_method=NS(chi_routed_expert_output_fake_quant=True),
                moe_config=NS(tp_size=tp, is_sequence_parallel=False),
                apply_routed_input_transform=lambda x: (x, x),
                _maybe_pad_hidden_states=lambda s, x: (x, x.shape[-1]),
                _forward_entry=lambda *args: (share0, routed[0]),
                _encode_layer_name=lambda: 'test',
                _trtllm_mxfp4_unpadded_dim=lambda: None,
                _maybe_apply_routed_scale_to_output=scale,
                apply_routed_output_transform=transform,
                _maybe_add_zero_expert_output=lambda x: x,
            )
            result = forward(runner, torch.zeros_like(routed[0]), torch.zeros(3, 3))
            r = routed[0] if tp == 1 else (routed[0].float() + routed[1].float()).to(torch.bfloat16)
            s = share0
            if tp == 2 and include_shared:
                s = (shared[0].float() + shared[1].float()).to(torch.bfloat16)
            r = ((r.float() * 1.25).to(torch.bfloat16).float() + .017).to(torch.bfloat16)
            expected = r if s is None else s + r
            assert torch.equal(result, expected), 'Runner changed shared or quantized again after TP'
            assert events == ['scale', 'transform']
            assert len(calls) == int(tp > 1)
            if calls:
                assert torch.equal(calls[0][0] if include_shared else calls[0], routed[0])
                if include_shared:
                    assert torch.equal(calls[0][1], shared[0])
            checks.append(f'tp{tp}_shared{include_shared}')
    return checks


def main():
    gen = torch.Generator().manual_seed(731)
    raw = torch.randn(4, 2, 256, generator=gen)
    raw[:, 0, :128] *= .023
    raw[:, 0, 128:] *= 6.2
    raw[:, 1, :128] *= 4.3
    raw[0, 1, 128:] = 0  # one zero group, not the entire tensor
    weights = torch.tensor([[.0137, .9863], [.3719, .6281], [.2011, .7989], [.7013, .2987]])
    out, weighted, backend = run_apply(raw, weights)
    legacy = fq_reference(sum_reference(weighted, 2))
    different = int((out != legacy).sum())
    assert different > 0, 'Regression fixture must distinguish per-expert vs post-sum quantization'
    before_router = (fq_reference(raw.flatten(0, 1).to(torch.bfloat16)).float()
                     * weights.reshape(-1, 1)).to(torch.bfloat16)
    assert not torch.equal(before_router, fq_reference(weighted))
    fake = fq_reference(weighted)
    assert torch.equal(fake.reshape(4, 2, 256)[0, 1, 128:], torch.zeros(128, dtype=torch.bfloat16))
    for row in range(weighted.shape[0]):
        for group in range(2):
            part = weighted[row:row+1, group*128:(group+1)*128]
            assert torch.equal(fq_reference(part), fake[row:row+1, group*128:(group+1)*128])

    # Distinguish TP-local quantization from quantization of a complete expert.
    raw_peer = torch.randn(raw.shape, generator=gen) * 1.71
    out_peer, weighted_peer, _ = run_apply(raw_peer, weights)
    local_tp = (out.float() + out_peer.float()).to(torch.bfloat16)
    whole_expert = (weighted.float() + weighted_peer.float()).to(torch.bfloat16)
    global_fq = sum_reference(fq_reference(whole_expert), 2)
    tp_difference = int((local_tp != global_fq).sum())
    assert tp_difference > 0

    # Straddle the 1024-token boundary and ensure each expert row is processed once.
    chunk_raw = torch.randn(1025, 2, 256, generator=gen)
    chunk_weights = torch.rand(1025, 2, generator=gen)
    _, _, chunks = run_apply(chunk_raw, chunk_weights)
    assert chunks.chunk_sizes == [1024, 1]

    cls = load_method(backend)
    rejected = []
    for field, value in [('placement', 'after_routed_expert_sum_and_tp_before_shared_add'),
                         ('scope', 'complete_expert'), ('group_size', 64), ('enabled', False)]:
        bad = copy.deepcopy(SPEC)
        bad['output_fake_quant'][field] = value
        try:
            cls(make_moe(), bad)
        except ValueError:
            rejected.append(field)
        else:
            raise AssertionError(f'Accepted incompatible setting: {field}')

    checks = runner_forward()
    base = json.loads((PROFILE / 'base-fingerprint.json').read_text())
    for name, expected in base['sha256'].items():
        assert hashlib.sha256((Path(base['source_root']) / name).read_bytes()).hexdigest() == expected
    assert (RUNTIME / 'routed_w4a8_kernels.py').read_bytes() == (Path(base['source_root']) / 'runtime/routed_w4a8_kernels.py').read_bytes()
    record = {
        'passed': True, 'device': 'cpu', 'time_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'actual Python apply and forward; CPU doubles for kernels/dispatch/allreduce',
        'weighted_expert_before_sum': True, 'independent_groups_and_zero_group': True,
        'chunk_sizes': chunks.chunk_sizes, 'incompatible_settings_rejected': rejected,
        'runner_cases': checks, 'source_protocol_files_unchanged': True,
        'legacy_post_sum_different_elements': different,
        'tp_local_vs_complete_expert_different_elements': tp_difference,
        'runtime_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(RUNTIME.glob('*.py'))},
        'gpu_kernels_v2_integration_cuda_graph': 'not_run',
    }
    (PROFILE / 'validation/placement-cpu.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
