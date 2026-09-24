#!/usr/bin/env python3
"""One-card MoE layer probe: baseline Marlin path vs CHI_MOE_REFERENCE_ORDER path.

Runs inside the serving image with patches/ppu_moe_act_fq_810e.py mounted as
vllm/model_executor/layers/fused_moe/experts/marlin_moe.py and
CHI_MOE_ACT_FAKE_QUANT=e4m3_128_ue8m0. Per-TP-rank shapes of DeepSeek-V4-Pro
(TP=8): E=384 experts, hidden 7168, intermediate 384, top-6, swiglu_limit 10.

Weights are random MXFP4 in Marlin layout (speed does not depend on values);
one expert is generated and copied E times. Prints JSON with per-call times and
a correctness check of the reference path against a torch emulation that uses
the dequantized weights. The cross-rank FP32 all-reduce is not measured here.
"""
import json
import os
import sys
import time
from types import SimpleNamespace as NS

import torch

import vllm._custom_ops as ops

if os.environ.get('CHI_PROBE_MARLIN_PATH'):
    # Load the patch by path next to the installed module (e.g. inside a running
    # service container, whose own marlin_moe.py must not be replaced).
    import importlib.util
    spec = importlib.util.spec_from_file_location('chi_marlin_moe_probe',
                                                  os.environ['CHI_PROBE_MARLIN_PATH'])
    mm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mm)
else:
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    rand_marlin_weight_mxfp4_like,
)
from vllm.scalar_type import scalar_types

E, H, I, TOPK, LIMIT = 384, 7168, 384, 6, 10.0
dev = torch.device('cuda')
torch.manual_seed(0)


def marlin_expert(n, k):
    w = torch.randn(n, k, dtype=torch.bfloat16, device=dev) * 0.02
    ref, qw, s = rand_marlin_weight_mxfp4_like(w, 32)
    return ref, qw, s


ref13, q13, s13 = marlin_expert(2 * I, H)
ref2, q2, s2 = marlin_expert(H, I)
w1 = q13.unsqueeze(0).repeat(E, *[1] * q13.dim()).contiguous()
w2 = q2.unsqueeze(0).repeat(E, *[1] * q2.dim()).contiguous()
w1_scale = s13.unsqueeze(0).repeat(E, *[1] * s13.dim()).contiguous()
w2_scale = s2.unsqueeze(0).repeat(E, *[1] * s2.dim()).contiguous()
qtype = scalar_types.float4_e2m1f.id
experts = NS(w1_scale=w1_scale, w2_scale=w2_scale, g1_alphas=None, g2_alphas=None,
             w1_zp=None, w2_zp=None, quant_type_id=qtype, is_k_full=True,
             input_dtype=None, w1_bias=None, w2_bias=None, w13_g_idx=None,
             gemm1_clamp_limit=LIMIT)


def routing(m):
    ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32)
    weights = torch.rand(m, TOPK, device=dev) * 0.5
    return weights, ids


def baseline(x, weights, ids):
    # Same call as MarlinExperts.apply: ops.moe_sum writes into `output`.
    out = torch.empty_like(x)
    mm.fused_marlin_moe(x, w1, w2, None, None, w1_scale, w2_scale, weights, ids,
                        qtype, global_num_experts=E, clamp_limit=LIMIT,
                        moe_sum=ops.moe_sum, output=out)
    return out


def reference(x, weights, ids):
    return mm.fused_marlin_moe_reference(experts, x, w1, w2, weights, ids, E, None, False)


def emulate(x, weights, ids):
    """Torch emulation of the reference order with dequantized weights (one expert)."""
    # rand_marlin_weight_mxfp4_like returns the dequantized weight as [K, N].
    w13 = ref13.float() if ref13.shape[0] == H else ref13.float().t()
    w2t = ref2.float() if ref2.shape[0] == I else ref2.float().t()
    xq = mm.chi_fake_quant_e4m3(x)
    gu = (xq.float() @ w13).bfloat16().float()  # same expert everywhere
    gate, up = gu[:, :I].clamp(max=LIMIT), gu[:, I:].clamp(-LIMIT, LIMIT)
    h = torch.nn.functional.silu(gate) * up
    out = torch.zeros(x.shape[0], H, device=dev)
    for slot in range(TOPK):
        hw = (weights[:, slot:slot + 1] * h).bfloat16()
        hq = mm.chi_fake_quant_e4m3(hw)
        out += (hq.float() @ w2t).bfloat16().float()
    return out


def timed(fn, *args, iters=20):
    for _ in range(3):
        fn(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    samples.sort()
    return round(samples[len(samples) // 2], 3)


result = {'device': torch.cuda.get_device_name(), 'shapes': dict(E=E, H=H, I=I, topk=TOPK),
          'env': {k: os.environ.get(k) for k in ('CHI_MOE_ACT_FAKE_QUANT',)}, 'cases': []}
for m in [int(v) for v in (sys.argv[1:] or ['8', '64', '512', '2048'])]:
    x = (torch.randn(m, H, device=dev) * 2).bfloat16()
    weights, ids = routing(m)
    base = baseline(x, weights, ids)
    new = reference(x, weights, ids)
    want = emulate(x, weights, ids)
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
    case = {'tokens': m, 'baseline_ms': timed(baseline, x, weights, ids),
            'reference_ms': timed(reference, x, weights, ids),
            'reference_dtype': str(new.dtype),
            'rel_l2_reference_vs_emulation': rel(new, want),
            'rel_l2_baseline_vs_reference': rel(base, new)}
    case['ratio'] = round(case['reference_ms'] / case['baseline_ms'], 3)
    result['cases'].append(case)
    print(json.dumps(case), flush=True)
print(json.dumps(result, indent=2))
