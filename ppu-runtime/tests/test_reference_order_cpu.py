"""CPU-only: reference-order Triton kernels vs DeepSeek-V4 reference semantics.

Run from repository root:
  python -m pytest -q ppu-runtime/tests/test_reference_order_cpu.py
The kernels are taken verbatim from patches/ppu_moe_act_fq_810e.py (the vLLM
imports around them are not needed) and run under TRITON_INTERPRET.
"""
import importlib.util
import os
import tempfile
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TRITON_INTERPRET'] = '1'
from pathlib import Path

import numpy as np
import pytest
import torch
import triton
import triton.language as tl

PATCH = Path(__file__).resolve().parents[1]/'patches/ppu_moe_act_fq_810e.py'


def _load_kernels(tmp=Path(tempfile.mkdtemp())):
    # The interpreter reads kernel source via inspect, so the extracted section
    # must live in a real file; it is copied verbatim apart from the imports.
    src = PATCH.read_text()
    start = src.index('# --- chi reference-order routed experts')
    end = src.index('def fused_marlin_moe_reference')
    code = src[start:end].replace('from vllm.triton_utils import tl, triton  # noqa: E402\n', '')
    path = tmp/'chi_reference_kernels.py'
    path.write_text('import os\nimport torch\nimport triton\nimport triton.language as tl\n'
                    '_CHI_MOE_ACT_FAKE_QUANT = "e4m3_128_ue8m0"\n_CHI_FQ_BLOCK = 128\n' + code)
    spec = importlib.util.spec_from_file_location('chi_reference_kernels', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return vars(module)


K = _load_kernels()


def ref_act_quant_dequant(x_bf16):
    """DeepSeek-V4 act_quant(block 128, round_scale) then dequantize, per row."""
    x = x_bf16.float().reshape(*x_bf16.shape[:-1], -1, 128)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = amax / 448.0
    bits = s.view(torch.int32)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).int()  # fast_log2_ceil
    s = torch.ldexp(torch.ones_like(s), e)
    q = (x / s).to(torch.float8_e4m3fn)
    return (q.float() * s).reshape(x_bf16.shape).bfloat16()


def ref_swiglu_route_fq(gate_up, weights, limit):
    n = gate_up.shape[1] // 2
    gate, up = gate_up[:, :n].float(), gate_up[:, n:].float()
    if limit is not None:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    h = torch.nn.functional.silu(gate) * up
    h = weights[:, None] * h  # Expert.forward: weights * x, FP32
    return ref_act_quant_dequant(h.bfloat16())


@pytest.mark.parametrize('seed,limit', [(0, 10.0), (1, 10.0), (2, None)])
def test_swiglu_route_fq_matches_reference(seed, limit):
    g = torch.Generator().manual_seed(seed)
    rows, n = 12, 384
    gate_up = (torch.randn(rows, 2*n, generator=g) * 4).bfloat16()
    gate_up[3, :128] = 0                         # all-zero block: amax floor 1e-4
    gate_up[4, n:n+128] *= 1e-6                  # tiny values -> E4M3 subnormals
    weights = torch.rand(rows, generator=g) * 2.5
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    K['chi_swiglu_route_fq'](gate_up, weights, out, limit)
    want = ref_swiglu_route_fq(gate_up, weights, limit)
    got_bits, want_bits = out.view(torch.int16), want.view(torch.int16)
    mismatch = (got_bits != want_bits)
    # Only a last-ulp difference in exp may flip a rounding; it must be rare.
    assert mismatch.float().mean() < 1e-3, mismatch.float().mean()


def test_fake_quant_part_is_exact():
    # Feed exact BF16 values through with weight 1 and no SwiGLU influence is not
    # possible, so check E4M3 emulation directly on the dequant path instead:
    # up = x / silu(gate) is not exact, so use gate large (silu(g) == g exactly).
    g = torch.Generator().manual_seed(7)
    rows, n = 16, 256
    up = (torch.randn(rows, n, generator=g) * torch.logspace(-6, 3, rows)[:, None]).bfloat16()
    gate = torch.full((rows, n), 64.0).bfloat16()  # silu(64) == 64 in FP32
    gate_up = torch.cat([gate, up], 1)
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    K['chi_swiglu_route_fq'](gate_up, torch.ones(rows), out, None)
    want = ref_act_quant_dequant((up.float() * 64).bfloat16())
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))


def test_negative_zero_and_saturation():
    rows, n = 2, 128
    up = torch.zeros(rows, n)
    up[0, 0] = -1e-30  # rounds to -0 in E4M3
    up[0, 1] = 448.0 / 64
    up[1, :] = torch.linspace(-3, 3, n)
    gate_up = torch.cat([torch.full((rows, n), 64.0), up], 1).bfloat16()
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    K['chi_swiglu_route_fq'](gate_up, torch.ones(rows), out, None)
    want = ref_act_quant_dequant((gate_up[:, n:].float() * 64).bfloat16())
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))


def test_expert_sum_fp32_ascending_expert_order():
    g = torch.Generator().manual_seed(3)
    m, topk, k = 5, 6, 1500
    ids = torch.stack([torch.randperm(384, generator=g)[:topk] for _ in range(m)])
    x = (torch.randn(m*topk, k, generator=g) * torch.logspace(-3, 3, k)).bfloat16()
    got = K['chi_sum_experts_fp32'](x, ids)
    want = torch.zeros(m, k)
    for t in range(m):
        for slot in torch.argsort(ids[t]):  # MoE.forward loops experts ascending
            want[t] += x[t*topk + slot].float()
    assert got.dtype == torch.float32 and torch.equal(got, want)


def _boundary_rows():
    rows = []
    for k in range(-12, 4):
        for m in (1.0, 1 + 2**-7, 1 - 2**-8):  # amax/448 exactly / just above / below 2**k
            row = torch.randn(128) * 0.3 * 448 * 2.0**k
            row[5] = 448 * 2.0**k * m
            rows.append(row)
    return torch.stack(rows).bfloat16()


def test_input_fake_quant_is_exact_including_scale_boundaries():
    g = torch.Generator().manual_seed(11)
    x = torch.cat([_boundary_rows(),
                   (torch.randn(32, 7168, generator=g) * 3).bfloat16()[:, :128]])
    x = torch.cat([x, torch.zeros(1, 128).bfloat16()])
    got = K['chi_fake_quant_e4m3'](x)
    assert torch.equal(got.view(torch.int16), ref_act_quant_dequant(x).view(torch.int16))


def test_old_torch_fake_quant_agrees_on_scale_boundaries():
    # The baseline's torch path computes the scale with log2/ceil on amax * (1/448);
    # it agrees with the bit-exact kernel even where amax/448 sits on a power of two.
    x = _boundary_rows()
    blocks = x.reshape(-1, 1, 128)
    amax = blocks.abs().amax(-1, keepdim=True).float().clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax * (1.0 / 448)))).to(x.dtype)
    old = ((blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype) * scale).reshape(x.shape)
    new = K['chi_fake_quant_e4m3'](x)
    differs = (old.view(torch.int16) != new.view(torch.int16)).any(1)
    assert not differs.any()
