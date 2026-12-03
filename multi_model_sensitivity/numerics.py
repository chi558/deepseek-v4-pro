"""The existing W4A8 HW kernels, without a serving-framework dependency."""
from __future__ import annotations
import sys
from pathlib import Path
import math
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantization.hardware_grouped.kernels import grouped_gemm_hw, quantize_act_hw
from quantization.runtime.routed_w4a8_kernels import swiglu_fp32, weighted_sum_experts


@torch.no_grad()
def quantize_weights(w, group):
    """BF16 operands -> signed INT4 packed codes and exponents; UE8M0 roundtrip."""
    assert w.dtype == torch.bfloat16 and w.ndim == 3
    e, n, k = w.shape
    gn, gk = group
    assert n % gn == 0 and k % gk == 0
    packed = torch.empty((e, n, k // 2), device=w.device, dtype=torch.uint8)
    exps = torch.empty((e, n // gn, k // gk), device=w.device, dtype=torch.int8)
    for first in range(0, e, 4):
        end = min(first + 4, e)
        blocks = w[first:end].float().reshape(end-first, n//gn, gn, k//gk, gk)
        peaks = blocks.abs().amax((2, 4))
        fraction, power = torch.frexp(peaks)
        exponent = power - 3 + (fraction > 7/8).int()
        zero = peaks == 0
        assert not ((~zero) & ((exponent < -126) | (exponent > 127))).any()
        ue8m0 = torch.where(zero, 0, exponent + 127).to(torch.uint8)
        exps[first:end] = torch.where(ue8m0 == 0, -128, ue8m0.to(torch.int16)-127).to(torch.int8)
        scaled = torch.ldexp(blocks, -torch.where(zero, 0, exponent)[:, :, None, :, None])
        q = scaled.round_().clamp_(-7, 7).to(torch.int8).reshape(end-first, n, k)
        u = q.view(torch.uint8) & 15
        packed[first:end] = u[..., 0::2] | (u[..., 1::2] << 4)
    return packed, exps


def route_metadata(ids, bm=16):
    flat = ids.flatten()
    sorted_rows, block_experts = [], []
    # Routing maps are small; explicit construction makes every token/slot auditable.
    host = flat.cpu()
    for expert in sorted(set(host.tolist())):
        rows = (host == expert).nonzero().flatten().tolist()
        for start in range(0, len(rows), bm):
            batch = rows[start:start+bm]
            sorted_rows.extend(batch + [flat.numel()]*(bm-len(batch)))
            block_experts.append(expert)
    return tuple(torch.tensor(x, device=ids.device, dtype=torch.int32) for x in
                 (sorted_rows, block_experts, [len(sorted_rows)]))


@torch.no_grad()
def prepare_weights(w13, w2):
    return quantize_weights(w13, (64,128)), quantize_weights(w2, (128,64))


@torch.no_grad()
def hardware_ffn(x, ids, weights, prepared):
    """Only routed experts; original router and shared branch remain outside."""
    x = x.reshape(-1, x.shape[-1]).contiguous()
    ids, weights = ids.contiguous(), weights.float().contiguous()
    topk = ids.shape[1]
    meta = route_metadata(ids)
    a, ea, _ = quantize_act_hw(x)
    (p13,e13),(p2,e2) = prepared
    gu = grouped_gemm_hw(a, ea, p13, e13, *meta, ids.numel(), topk,
                         group=(64, 128), split_k='auto').output
    del a, ea
    # These five models use ordinary SiLU, with no DeepSeek-specific clamp.
    hidden = swiglu_fp32(gu, float('inf'))
    a, ea, _ = quantize_act_hw(hidden)
    down = grouped_gemm_hw(a, ea, p2, e2, *meta, ids.numel(), 1,
                           group=(128, 64), split_k='auto').output
    return weighted_sum_experts(down, weights, topk)


def metrics(reference, candidate, mask=None):
    r = reference.reshape(-1, reference.shape[-1]).double()
    c = candidate.reshape_as(r).double()
    if mask is not None:
        r, c = r[mask], c[mask]
    assert r.numel() and torch.isfinite(r).all() and torch.isfinite(c).all()
    delta = c-r
    e2, r2, c2 = delta.square().sum().item(), r.square().sum().item(), c.square().sum().item()
    dot = (r*c).sum().item()
    rel = torch.linalg.vector_norm(delta, dim=1)/torch.linalg.vector_norm(r, dim=1).clamp_min(1e-30)
    return dict(tokens=r.shape[0], elements=r.numel(), squared_error=e2,
                reference_energy=r2, candidate_energy=c2, dot_product=dot,
                relative_l2=math.sqrt(e2/r2) if r2 else None,
                cosine=dot/math.sqrt(r2*c2) if r2*c2 else None,
                mse=e2/r.numel(), mae=delta.abs().mean().item(),
                max_abs_error=delta.abs().max().item(),
                sqnr_db=10*math.log10(r2/e2) if r2 and e2 else None,
                norm_ratio=math.sqrt(c2/r2) if r2 else None,
                token_rel_l2_median=rel.median().item(),
                token_rel_l2_p95=torch.quantile(rel, .95).item())


def validate_numerics():
    """Independent CPU integer oracle, including zero groups and wide exponents."""
    import numpy as np
    from quantization.hardware_grouped import reference as oracle
    torch.manual_seed(20261019)
    records = []
    for group,k in [((64,128),256),((128,64),256),((64,128),4096),((128,64),4096)]:
        w = torch.randn(2, 128, k, device='cuda').bfloat16()
        w[0, :group[0], :group[1]] = 0
        w[:, :, 128:] *= 2**-25
        x = torch.randn(3, k, device='cuda').bfloat16()
        x[0, :128] = 0
        p,e = quantize_weights(w, group)
        op,oe = oracle.quantize_weights_bf16(w.float().cpu().numpy(), group)
        np.testing.assert_array_equal(p.cpu().numpy(), op)
        np.testing.assert_array_equal(e.cpu().numpy(), oe)
        a,ea,_ = quantize_act_hw(x)
        oa,oea = oracle.quantize_act_bf16(x.float().cpu().numpy())
        np.testing.assert_array_equal(a.cpu().numpy(), oa)
        np.testing.assert_array_equal(ea.cpu().numpy(), oea)
        ids = torch.tensor([[0,1],[1,0],[0,1]], device='cuda')
        got = grouped_gemm_hw(a,ea,p,e,*route_metadata(ids),ids.numel(),2,
                              group=group,validate=True,debug=True)
        expected=oracle.grouped_gemm_reference(oa,oea,op,oe,ids.cpu().numpy().flatten(),
                                              input_div=2,group=group)
        np.testing.assert_array_equal(got.output.view(torch.uint16).cpu().numpy(), expected.bits)
        np.testing.assert_array_equal(got.accumulator.cpu().numpy(), expected.accumulator)
        auto=grouped_gemm_hw(a,ea,p,e,*route_metadata(ids),ids.numel(),2,
                             group=group,split_k='auto')
        np.testing.assert_array_equal(auto.output.view(torch.uint16).cpu().numpy(),expected.bits)
        records.append({'group':list(group),'k':k,'weight_codes_match':True,
                        'activation_codes_match':True,'gemm_bf16_bits_match':True,
                        'int48_accumulator_match':True,'auto_split_k_bits_match':True})
    return records
