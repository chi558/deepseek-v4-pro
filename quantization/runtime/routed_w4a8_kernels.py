"""Hardware-arithmetic W4A8 routed FFN: GEMMs from hardware_grouped, glue kernels here.

The two GEMMs and the activation quantizer are quantization/hardware_grouped/kernels.py
unchanged (power-of-two exponents, K64 INT18 -> aligned INT41 -> INT48 -> one BF16
rounding). The repository root must be on PYTHONPATH so that module is importable.
This file adds only the nonlinear step and the router-weighted expert sum.
"""
import torch
import triton
import triton.language as tl

from quantization.hardware_grouped.kernels import grouped_gemm_hw, quantize_act_hw

__all__ = ['quantize_act_hw', 'grouped_gemm_hw', 'swiglu_fp32', 'weighted_sum_experts']


@triton.jit
def _bf16_rne_bits(x):
    """FP32 -> BF16 bits, round-to-nearest-even, written out explicitly.

    A plain .to(tl.bfloat16) is RNE on the device but truncates under
    TRITON_INTERPRET, so the CPU oracle could not check it. NaN stays NaN.
    """
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return tl.where(x != x, 0x7FC0, rounded).to(tl.uint16)


@triton.jit
def _bf16_bits_to_fp32(bits):
    return (bits.to(tl.uint32) << 16).to(tl.float32, bitcast=True)


@triton.jit
def _swiglu_fp32(X, Y, D: tl.constexpr, LIMIT: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)*B + tl.arange(0, B)
    mask = cols < D
    gate = tl.load(X + row*2*D + cols, mask=mask, other=0).to(tl.float32)
    up = tl.load(X + row*2*D + D + cols, mask=mask, other=0).to(tl.float32)
    # Gate is clipped from above only, up on both sides (DeepSeek swiglu_limit).
    gate = tl.minimum(gate, LIMIT)
    up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    # Everything stays FP32 until the single RNE rounding of the product to BF16.
    out = gate/(1.0 + tl.exp(-gate))*up
    tl.store(Y + row*D + cols, _bf16_rne_bits(out), mask=mask)


def swiglu_fp32(x, limit):
    """BF16 [rows, 2D] (gate | up) -> BF16 [rows, D]; clamp, SiLU and product in FP32."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.shape[1] % 2 == 0 and x.is_contiguous()
    assert limit is not None and limit > 0
    rows, d = x.shape[0], x.shape[1]//2
    out = torch.empty((rows, d), dtype=torch.bfloat16, device=x.device)
    _swiglu_fp32[(rows, triton.cdiv(d, 256))](x, out.view(torch.uint16), d, float(limit), 256, num_warps=4)
    return out


@triton.jit
def _weighted_sum_experts(X, RW, Y, H: tl.constexpr, TOPK: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)*B + tl.arange(0, B)
    mask = cols < H
    result = tl.full((B,), 0, tl.float32)
    for expert in range(TOPK):
        down = tl.load(X + (row*TOPK + expert)*H + cols, mask=mask, other=0).to(tl.float32)
        routing = tl.load(RW + row*TOPK + expert).to(tl.float32)
        # BF16 GEMM output x FP32 router weight, rounded to BF16 per expert (the
        # same boundary as a separate router multiply), then summed in FP32.
        result += _bf16_bits_to_fp32(_bf16_rne_bits(down*routing))
    tl.store(Y + row*H + cols, _bf16_rne_bits(result), mask=mask)


def weighted_sum_experts(x, router_weights, topk):
    """BF16 [tokens*topk, H] and router weights [tokens, topk] -> BF16 [tokens, H]."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    m, h = x.shape[0]//topk, x.shape[1]
    assert router_weights.shape == (m, topk) and router_weights.is_contiguous()
    out = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
    _weighted_sum_experts[(m, triton.cdiv(h, 256))](x, router_weights, out.view(torch.uint16),
                                                   h, topk, 256, num_warps=4)
    return out
