"""CPU-only: the real runtime apply() under the Triton interpreter vs a NumPy oracle.

Run from repository root:
  CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 OMP_NUM_THREADS=1 \
    python -m pytest -q quantization/tests/test_hw_pipeline_cpu.py
Only vLLM's glue (logger, base class, moe_align_block_size) is stubbed; the
method, both GEMMs, the activation quantizer and the two glue kernels are real.
No service, device or checkpoint is touched, except test_real_matrix, which reads
one routed matrix from the original MXFP4 checkpoint when it is present.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TRITON_INTERPRET'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'quantization/runtime'), str(REPO/'quantization/convert')]
torch.set_num_threads(1)


def moe_align_block_size(ids, bm, num_experts, pad_sorted_ids=False):
    """Same contract as vLLM's: per-expert rows padded to bm, pad value = numel."""
    flat = ids.flatten()
    total = flat.numel()
    sorted_ids, experts = [], []
    for expert in range(num_experts):
        rows = torch.nonzero(flat == expert).flatten().tolist()
        if not rows:
            continue
        rows += [total]*((-len(rows)) % bm)
        sorted_ids += rows
        experts += [expert]*(len(rows)//bm)
    padded = len(sorted_ids)
    capacity = total + num_experts*(bm - 1)
    sorted_ids += [total]*(capacity - padded)
    experts += [-1]*(capacity//bm - len(experts))
    as_int = lambda v: torch.tensor(v, dtype=torch.int32)
    return as_int(sorted_ids), as_int(experts), as_int([padded])


def _install_vllm_stubs():
    class FusedMoEMethodBase:
        def __init__(self, moe):
            self.moe = moe
    modules = {
        'vllm': {}, 'vllm.logger': {'init_logger': lambda name: NS(info=lambda *a: None)},
        'vllm.model_executor': {}, 'vllm.model_executor.layers': {},
        'vllm.model_executor.layers.fused_moe': {},
        'vllm.model_executor.layers.fused_moe.fused_moe_method_base':
            {'FusedMoEMethodBase': FusedMoEMethodBase},
        'vllm.model_executor.layers.fused_moe.moe_align_block_size':
            {'moe_align_block_size': moe_align_block_size},
        'vllm.model_executor.utils': {'set_weight_attrs': lambda p, attrs: None},
    }
    for name, attrs in modules.items():
        module = sys.modules.setdefault(name, types.ModuleType(name))
        for key, value in attrs.items():
            setattr(module, key, value)


_install_vllm_stubs()
from chi_routed_w4a8 import W13_GROUP, W2_GROUP, RoutedW4A8MoEMethod  # noqa: E402
from convert_checkpoint import SPEC, SPEC_HW, quantize_fp4_hw  # noqa: E402
from quantization.hardware_grouped import reference as ref  # noqa: E402

LIMIT = 10.0


def bf16(x):
    return torch.as_tensor(np.asarray(x, np.float32)).bfloat16().float().numpy()


def ue8m0(exponent):
    """Kernel exponent -> checkpoint UE8M0 byte (u = E + 127; 0 = all-zero block)."""
    e = np.asarray(exponent, np.int16)
    return np.where(e == ref.ZERO_GROUP, 0, e + 127).astype(np.uint8)


def moe():
    return NS(moe_parallel_config=NS(use_ep=False), dp_size=1, pcp_size=1,
              is_sequence_parallel=False, has_bias=False, is_act_and_mul=True)


def oracle(x, ids, weights, w13, e13, w2, e2, topk):
    """Independent path: integer oracle GEMMs, FP32 SwiGLU, BF16 router input."""
    aq, ea = ref.quantize_act_bf16(x)
    gu = ref.grouped_gemm_reference(aq, ea, w13, e13, ids.flatten(), input_div=topk,
                                    group=W13_GROUP).output
    i = gu.shape[1]//2
    gate = np.minimum(gu[:, :i], np.float32(LIMIT))
    up = np.clip(gu[:, i:], np.float32(-LIMIT), np.float32(LIMIT))
    hidden = bf16(gate/(np.float32(1) + np.exp(-gate))*up)
    hq, eh = ref.quantize_act_bf16(hidden)
    down = ref.grouped_gemm_reference(hq, eh, w2, e2, ids.flatten(), group=W2_GROUP).output
    weighted = bf16(down*weights.reshape(-1, 1))
    return bf16(weighted.reshape(-1, topk, down.shape[1]).sum(axis=1, dtype=np.float32)), hidden


def build(seed, m=5, e=4, h=256, i=256, topk=2):
    rng = np.random.default_rng(seed)
    x = bf16(rng.standard_normal((m, h))*2)
    w13 = bf16(rng.standard_normal((e, 2*i, h))*.05)
    w2 = bf16(rng.standard_normal((e, h, i))*.05)
    w13[1, 64:128, 128:256] = 0  # one all-zero 64 x 128 block -> ZERO_GROUP exponent
    p13, e13 = ref.quantize_weights_bf16(w13, W13_GROUP)
    p2, e2 = ref.quantize_weights_bf16(w2, W2_GROUP)
    ids = np.stack([rng.choice(e, topk, replace=False) for _ in range(m)]).astype(np.int64)
    weights = rng.random((m, topk)).astype(np.float32)
    # Scales arrive as the checkpoint's UE8M0 bytes, as the V4 loader delivers them.
    layer = NS(w13_weight=torch.from_numpy(p13), w13_weight_scale=torch.from_numpy(ue8m0(e13)),
               w2_weight=torch.from_numpy(p2), w2_weight_scale=torch.from_numpy(ue8m0(e2)),
               swiglu_limit=LIMIT, apply_router_weight_on_input=False, expert_map=None,
               global_num_experts=e)
    RoutedW4A8MoEMethod(moe(), SPEC_HW).process_weights_after_loading(layer)
    return x, ids, weights, layer, (p13, e13, p2, e2)


def run(method, layer, x, ids, weights):
    return method.apply(layer, torch.from_numpy(x).bfloat16(), torch.from_numpy(weights),
                        torch.from_numpy(ids)).float().numpy()


@pytest.mark.parametrize('seed', [0, 1])
def test_apply_matches_oracle_bitwise(seed):
    x, ids, weights, layer, (p13, e13, p2, e2) = build(seed)
    method = RoutedW4A8MoEMethod(moe(), SPEC_HW)
    got = run(method, layer, x, ids, weights)
    want, _ = oracle(x, ids, weights, p13, e13, p2, e2, ids.shape[1])
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


def test_swiglu_is_fp32_with_one_bf16_rounding():
    from routed_w4a8_kernels import swiglu_fp32
    rng = np.random.default_rng(3)
    x = bf16(rng.standard_normal((7, 512))*6)
    got = swiglu_fp32(torch.from_numpy(x).bfloat16(), LIMIT).float().numpy()
    gate = np.minimum(x[:, :256].astype(np.float64), LIMIT)
    up = np.clip(x[:, 256:].astype(np.float64), -LIMIT, LIMIT)
    exact = gate/(1 + np.exp(-gate))*up
    # FP32 internals: at most one BF16 ulp from the exactly rounded value, and
    # almost always equal. A BF16 silu intermediate would miss far more often.
    diff = np.abs(got.view(np.int32) - bf16(exact).view(np.int32))
    assert diff.max() <= 1 and (diff != 0).mean() < 0.01
    np.testing.assert_array_equal(np.minimum(x[:, :256], LIMIT) == LIMIT, gate == LIMIT)


def test_router_weight_multiplies_bf16_gemm_output():
    from routed_w4a8_kernels import weighted_sum_experts
    rng = np.random.default_rng(4)
    down = bf16(rng.standard_normal((6, 256)))
    rw = rng.random((3, 2)).astype(np.float32)
    got = weighted_sum_experts(torch.from_numpy(down).bfloat16(), torch.from_numpy(rw), 2)
    want = bf16(bf16(down*rw.reshape(-1, 1)).reshape(3, 2, 256).sum(axis=1, dtype=np.float32))
    np.testing.assert_array_equal(got.float().numpy(), want)


def test_bad_activation_poisons_only_its_token():
    x, ids, weights, layer, _ = build(5)
    x[2, 17] = np.inf
    got = run(RoutedW4A8MoEMethod(moe(), SPEC_HW), layer, x, ids, weights)
    assert np.isnan(got[2]).all()
    assert np.isfinite(np.delete(got, 2, axis=0)).all()


def test_ue8m0_scales_become_kernel_exponents():
    x, ids, weights, layer, (p13, e13, p2, e2) = build(0)
    assert layer.w13_weight_scale.dtype == torch.int8
    np.testing.assert_array_equal(layer.w13_weight_scale.numpy(), e13)
    np.testing.assert_array_equal(layer.w2_weight_scale.numpy(), e2)
    assert (e13 == ref.ZERO_GROUP).any()  # the zero block survived as u = 0 -> -128
    bad = NS(w13_weight=layer.w13_weight, w2_weight=layer.w2_weight,
             w13_weight_scale=torch.full((1,), 255, dtype=torch.uint8),
             w2_weight_scale=torch.full((1,), 127, dtype=torch.uint8))
    with pytest.raises(ValueError, match='NaN'):
        RoutedW4A8MoEMethod(moe(), SPEC_HW).process_weights_after_loading(bad)


def test_rejects_old_checkpoint_spec():
    with pytest.raises(ValueError, match='incompatible'):
        RoutedW4A8MoEMethod(moe(), SPEC)


def _mxfp4(rng, n, k):
    packed = rng.integers(0, 256, (n, k//2), dtype=np.uint8)
    scales = rng.integers(110, 128, (n, k//32), dtype=np.uint8)
    packed[:128, :32] = 0  # all-zero N128 x K64 block
    return packed, scales


@pytest.mark.parametrize('group', [W13_GROUP, W2_GROUP])
def test_converter_matches_reference_quantizer(group):
    from convert_checkpoint import decode_mxfp4
    rng = np.random.default_rng(6)
    packed, scales = _mxfp4(rng, 256, 384)
    packed[:group[0], :group[1]//2] = 0  # an all-zero block of this group shape
    q, codes = quantize_fp4_hw(packed, scales, *group)
    decoded = decode_mxfp4(packed, scales)
    np.testing.assert_array_equal(decoded, bf16(decoded))  # MXFP4 is exact in BF16
    rq, re = ref.quantize_weights_bf16(decoded[None], group)
    np.testing.assert_array_equal(q, rq[0])
    assert codes.dtype == np.uint8
    np.testing.assert_array_equal(codes, ue8m0(re[0]))
    assert codes[0, 0] == 0 and (codes[codes != 0] < 255).all()


def test_real_matrix():
    from convert_checkpoint import SOURCE, decode_mxfp4, header, view
    source = SOURCE/'model-00002-of-00064.safetensors'
    if not source.exists():
        pytest.skip('original checkpoint not present')
    h, base = header(source)
    mm = np.memmap(source, mode='r', dtype=np.uint8)
    for matrix, group in (('w1', W13_GROUP), ('w2', W2_GROUP)):
        stem = 'layers.0.ffn.experts.0.' + matrix
        packed, scales = view(mm, base, h[stem+'.weight']), view(mm, base, h[stem+'.scale'])
        q, codes = quantize_fp4_hw(packed, scales, *group)
        rq, re = ref.quantize_weights_bf16(decode_mxfp4(packed, scales)[None], group)
        np.testing.assert_array_equal(q, rq[0])
        np.testing.assert_array_equal(codes, ue8m0(re[0]))
        assert codes.shape == ((3072 // 64, 7168 // 128) if matrix == 'w1' else (7168 // 128, 3072 // 64))
