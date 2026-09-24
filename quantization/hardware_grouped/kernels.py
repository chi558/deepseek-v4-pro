"""Exponent W4A8: K64 INT18 -> aligned INT41 -> INT48 -> BF16.

INT18 dot results use an INT32 container; INT41/48 use INT64 containers.
No hardware-specific MRAM/ADC noise or Upper/Lower scheduling is simulated.
These entry points are independent of quantization/runtime and the live service.

Exponent encoding: E in [-127,127] scales a group by 2**E; E=-128 is reserved to
mean "this group is identically zero". A zero group contributes no partial sum and
is excluded from E_max, so it cannot inflate E_common. Without that exclusion an
all-zero K128 activation group or 128x64 weight block would report E=0 and drag
E_common up to 0, right-shifting every real partial sum out of INT41 whenever the
live data sits below 2**-23 of it. INT8 cannot encode "negligible" instead: E_sum
must itself fit INT8, so a very negative filler exponent would trip that bound.
"""
from dataclasses import dataclass
import os

import torch
import triton
import triton.language as tl

ZERO_GROUP = -128  # Reserved exponent: the group is all zeros and never contributes.
_ZERO_GROUP = tl.constexpr(ZERO_GROUP)  # Same value; Triton globals must be constexpr.


@triton.jit
def _highest_bit(value):
    position = tl.full(value.shape, 0, tl.int32)
    remainder = value
    for step in tl.static_range(5, -1, -1):
        shift = 1 << step
        upper = remainder >> shift
        take = upper > 0
        position += tl.where(take, shift, 0)
        remainder = tl.where(take, upper, remainder)
    return position


@triton.jit
def _rne_magnitude(magnitude, cut):
    """Nonnegative INT64 / 2**cut, nearest-even; negative cut shifts left."""
    safe_right = tl.minimum(tl.maximum(cut, 1), 62)
    one = tl.full(magnitude.shape, 1, tl.int64)
    quotient = magnitude >> safe_right
    remainder = magnitude - (quotient << safe_right)
    half = one << (safe_right - 1)
    rounded = quotient + ((remainder > half) | ((remainder == half) & ((quotient & 1) != 0)))
    rounded = tl.where(cut > 62, 0, rounded)
    left = magnitude << tl.minimum(tl.maximum(-cut, 0), 55)
    return tl.where(cut > 0, rounded, left)


@triton.jit
def _choose_exponent(peak_bits, BITS: tl.constexpr):
    """ceil(log2(absmax/qmax)) using BF16 bits, including subnormals."""
    eb = (peak_bits >> 7) & 255
    fraction = peak_bits & 127
    top = _highest_bit(fraction.to(tl.int64))
    power = tl.where(eb == 0, top - 133, eb - 127)
    significand = tl.where(eb == 0, fraction << (7 - top), fraction + 128)
    threshold: tl.constexpr = ((1 << BITS) - 1) * (1 << (8 - BITS))
    return power - BITS + 1 + (significand > threshold).to(tl.int32)


@triton.jit
def _codes_from_bf16(bits, exponent):
    eb = (bits >> 7) & 255
    significand = ((bits & 127) + tl.where(eb == 0, 0, 128)).to(tl.int64)
    power = tl.where(eb == 0, -133, eb - 134)
    rounded = _rne_magnitude(significand, exponent - power)
    return tl.where((bits & 32768) != 0, -rounded, rounded)


@triton.jit
def _quant_act_hw(X_BITS, Q, EA, STATUS, K: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1)
    cols = g*128 + tl.arange(0, 128)
    bits = tl.load(X_BITS + row*K + cols, mask=cols < K, other=0).to(tl.int32)
    peak = tl.max(bits & 32767, axis=0)
    empty = peak == 0
    exponent = _choose_exponent(peak, 7)
    invalid = (((peak >> 7) & 255) == 255) | (~empty & ((exponent < -127) | (exponent > 127)))
    # Zero and rejected groups both store zero codes, so both take the sentinel.
    exponent = tl.where(empty | invalid, _ZERO_GROUP, exponent)
    codes = tl.minimum(tl.maximum(_codes_from_bf16(bits, exponent), -127), 127)
    tl.store(Q + row*K + cols, tl.where(invalid | empty, 0, codes).to(tl.int8), mask=cols < K)
    tl.store(EA + row*tl.cdiv(K, 128) + g, exponent.to(tl.int8))
    tl.store(STATUS + row*tl.cdiv(K, 128) + g, invalid.to(tl.int32))


@triton.jit
def _fixed_to_bf16_bits(accumulator, exponent):
    magnitude = tl.abs(accumulator)
    top = _highest_bit(magnitude)
    floating_exponent = top + exponent
    cut = tl.maximum(top - 7, -133 - exponent)
    rounded = _rne_magnitude(magnitude, cut)
    normal_bits = ((floating_exponent + 127).to(tl.int64) << 7) + rounded - 128
    bits = tl.where(floating_exponent >= -126, normal_bits, rounded)
    bits = tl.where(magnitude == 0, 0, bits)
    overflow = (bits >= 32640) & (magnitude != 0)
    bits = bits | tl.where(accumulator < 0, 32768, 0)
    return bits.to(tl.uint16), overflow


LIMB = tl.constexpr(23)  # Fast path: aligned term = hi*2**LIMB + lo, lo in [0, 2**LIMB).
LIMB_MASK = tl.constexpr((1 << 23) - 1)


@triton.jit
def _grouped_gemm_hw(A, EA, W, EW, C_BITS, SORTED, EXPERTS, PADDED,
                     STATUS, ACC_DEBUG, EC_DEBUG, PART, EC_SPLIT,
                     ROUTED_ROWS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     E: tl.constexpr, SORTED_SIZE: tl.constexpr,
                     INPUT_DIV: tl.constexpr, BM: tl.constexpr,
                     GROUP_OUTPUT_BLOCKS: tl.constexpr,
                     RIGHT_RNE: tl.constexpr, VALIDATE: tl.constexpr,
                     DEBUG: tl.constexpr, SPLIT_K: tl.constexpr,
                     GN: tl.constexpr, GK: tl.constexpr):
    # One program = one GN-wide output block j of BM routed rows; K runs in GK
    # steps, and weight block (j, g) has exactly one exponent E_W[j, g].
    # (GN, GK) = (128, 64): E_A index g // 2; (64, 128): E_A index g.
    pm, j, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if pm*BM >= tl.load(PADDED):
        return
    expert = tl.load(EXPERTS + pm)
    if expert < 0:
        return
    if expert >= E:
        tl.store(STATUS + pm*tl.cdiv(N, GN) + j, 32)
        return
    row_offsets = pm*BM + tl.arange(0, BM)
    rows = tl.load(SORTED + row_offsets, mask=row_offsets < SORTED_SIZE, other=ROUTED_ROWS)
    valid = (rows >= 0) & (rows < ROUTED_ROWS)
    input_rows = rows // INPUT_DIV
    ns = j*GN + tl.arange(0, GN)
    KG: tl.constexpr = (K + GK - 1) // GK
    NG: tl.constexpr = (N + GN - 1) // GN
    AG: tl.constexpr = (K + 127) // 128
    # Prepass: E_common spans live K slices AND all output blocks in the Group.
    # A slice is live only where neither side is an all-zero (sentinel) group.
    gs = tl.arange(0, triton.next_power_of_2(KG))
    js = (j // GROUP_OUTPUT_BLOCKS)*GROUP_OUTPUT_BLOCKS + tl.arange(0, triton.next_power_of_2(GROUP_OUTPUT_BLOCKS))
    active_j = (js < NG) & (js < (j // GROUP_OUTPUT_BLOCKS + 1)*GROUP_OUTPUT_BLOCKS)
    ew = tl.load(EW + expert*NG*KG + js[:, None]*KG + gs[None, :],
                 mask=active_j[:, None] & (gs[None, :] < KG), other=_ZERO_GROUP).to(tl.int32)
    live_w = active_j[:, None] & (gs[None, :] < KG) & (ew != _ZERO_GROUP)
    high_w = tl.max(tl.where(live_w, ew, -10000), axis=0)
    low_w = tl.min(tl.where(live_w, ew, 10000), axis=0)
    any_w = tl.max(live_w.to(tl.int32), axis=0) != 0
    ea = tl.load(EA + input_rows[:, None]*AG + (gs[None, :]*GK)//128,
                 mask=valid[:, None] & (gs[None, :] < KG), other=_ZERO_GROUP).to(tl.int32)
    live = (gs[None, :] < KG) & any_w[None, :] & valid[:, None] & (ea != _ZERO_GROUP)
    largest = tl.max(tl.where(live, ea + high_w[None, :], -10000), axis=1)
    smallest = tl.min(tl.where(live, ea + low_w[None, :], 10000), axis=1)
    any_live = tl.max(live.to(tl.int32), axis=1) != 0
    # No live slice means the row is exactly zero; E_common is then reported as 0.
    ec = tl.where(any_live, largest - 23, 0)
    bad_e = valid & any_live & ((largest > 127) | (smallest < -128) | (ec < -128) | (ec > 127))
    error = tl.max(bad_e.to(tl.int32), axis=0)
    total = tl.full((BM, GN), 0, tl.int64)
    high = tl.full((BM, GN), 0, tl.int32)
    low = tl.full((BM, GN), 0, tl.int32)
    mask_c = valid[:, None] & (ns[None, :] < N)
    # Split-K: integer sums are associative, so disjoint K ranges summed later
    # give the identical INT48 total; E_common above already spans all of K.
    PER_SPLIT: tl.constexpr = (KG + SPLIT_K - 1) // SPLIT_K
    g0 = split*PER_SPLIT
    # Tile-aligned shapes (every V4 per-rank shape) need no bounds masks. Rows
    # outside the routing read row 0 instead: rows are independent in the dot,
    # never stored, and their P is zeroed before accumulation.
    EVEN: tl.constexpr = (N % GN == 0) and (K % GK == 0)
    safe_rows = tl.where(valid, input_rows, 0)
    # Loop-invariant addresses: each iteration only advances by a scalar.
    a_ptrs = A + safe_rows[:, None]*K + g0*GK + tl.arange(0, GK)[None, :]
    w_ptrs = W + expert*N*tl.cdiv(K, 2) + ns[:, None]*tl.cdiv(K, 2) + g0*(GK//2) + tl.arange(0, GK//2)[None, :]
    for g in range(g0, tl.minimum(g0 + PER_SPLIT, KG)):
        if EVEN:
            aa = tl.load(a_ptrs)
            packed = tl.load(w_ptrs)
        else:
            ks = g*GK + tl.arange(0, GK)
            kb = g*(GK//2) + tl.arange(0, GK//2)
            aa = tl.load(a_ptrs, mask=valid[:, None] & (ks[None, :] < K), other=0)
            packed = tl.load(w_ptrs, mask=(ns[:, None] < N) & (kb[None, :] < tl.cdiv(K, 2)), other=0)
        a_ptrs += GK
        w_ptrs += GK//2
        # Read each packed byte once. Sign-extend both nibbles with INT8
        # arithmetic shifts: low = (b << 4) >> 4, high = b >> 4.
        packed = packed.to(tl.int8, bitcast=True)
        ww = tl.join((packed << 4) >> 4, packed >> 4).reshape(GN, GK)
        # INT8 container holds exact INT4 values. INT32 container holds INT18 P
        # (|P| <= GK*127*8 <= 130048 < 2**17 for GK <= 128).
        partial = tl.dot(aa, tl.trans(ww), out_dtype=tl.int32)
        if VALIDATE:
            bad_p = mask_c & ((partial < -131072) | (partial > 131071))
            error |= tl.max(tl.max(bad_p.to(tl.int32), axis=0), axis=0)*2
        ae = tl.load(EA + input_rows*AG + (g*GK)//128, mask=valid, other=_ZERO_GROUP).to(tl.int32)
        we = tl.load(EW + expert*NG*KG + j*KG + g).to(tl.int32)
        delta = ae + we - ec
        if RIGHT_RNE or VALIDATE:
            # Reference path: one INT64 aligned term per K slice.
            # A sentinel on either side means this slice is zero by construction; its
            # delta is meaningless (and unbounded), so drop the term outright.
            contributes = valid & (ae != _ZERO_GROUP) & (we != _ZERO_GROUP)
            p64 = partial.to(tl.int64)
            if RIGHT_RNE:
                rounded = _rne_magnitude(tl.abs(p64), -delta[:, None])
                aligned = tl.where(p64 < 0, -rounded, rounded)
            else:
                left = p64 << tl.minimum(tl.maximum(delta[:, None], 0), 23)
                right = p64 >> tl.minimum(tl.maximum(-delta[:, None], 0), 63)
                aligned = tl.where(delta[:, None] >= 0, left, right)
            aligned = tl.where(contributes[:, None], aligned, 0)
            if VALIDATE:
                bad_q = mask_c & ((aligned < -1099511627776) | (aligned > 1099511627775))
                error |= tl.max(tl.max(bad_q.to(tl.int32), axis=0), axis=0)*4
            total += aligned  # Sign extension precedes accumulation; no FP32 K sum.
            if VALIDATE:
                bad_s = mask_c & ((total < -140737488355328) | (total > 140737488355327))
                error |= tl.max(tl.max(bad_s.to(tl.int32), axis=0), axis=0)*8
        else:
            # Same arithmetic-shift term t = floor(P*2**delta), split as
            # t = hi*2**23 + lo with only INT32 ops. |P| < 2**17 and delta <= 23:
            # for delta >= 0, hi = P >> (23-delta) and lo is the low 23 bits of
            # P << delta (a 32-bit wrap keeps them); for delta < 0, t fits INT32.
            # K <= 8192 gives <= 8192/GK terms: |sum hi| <= (8192/GK)*2**(GK/64+15)
            # <= 2**23 and sum lo < 128*2**23 = 2**30 either way.
            # Dead slices are dropped as in the reference path (one INT32 select);
            # shift amounts are clamped only to keep them defined.
            slice_live = valid & (ae != _ZERO_GROUP) & (we != _ZERO_GROUP)
            partial = tl.where(slice_live[:, None], partial, 0)
            d = delta[:, None]
            up = d >= 0
            shifted = tl.where(up, partial << tl.minimum(tl.maximum(d, 0), LIMB),
                               partial >> tl.minimum(tl.maximum(-d, 0), 31))
            low += shifted & LIMB_MASK
            # Tensor on the left keeps the shift amount a tensor (0..23), not a
            # constexpr-wrapped tensor that trips Triton's constexpr width check.
            high += tl.where(up, partial >> (-tl.minimum(tl.maximum(d, 0), LIMB) + LIMB),
                             shifted >> LIMB)
    if not (RIGHT_RNE or VALIDATE):
        total = (high.to(tl.int64) << LIMB) + low.to(tl.int64)
    if SPLIT_K > 1:
        # Finalize sums the partials and rounds once; stash E_common and the
        # tile's exponent error per row (every split computes the same values).
        tl.store(PART + split*ROUTED_ROWS*N + rows[:, None]*N + ns[None, :], total, mask=mask_c)
        if split == 0:
            tl.store(EC_SPLIT + rows*NG + j, tl.where(error != 0, _SPLIT_BAD, ec), mask=valid)
        return
    bits, bad_bf16 = _fixed_to_bf16_bits(total, ec[:, None])
    error |= tl.max(tl.max((mask_c & bad_bf16).to(tl.int32), axis=0), axis=0)*16
    # Invalid tiles are poisoned, never silently wrapped into a plausible output.
    tl.store(C_BITS + rows[:, None]*N + ns[None, :], tl.where(error != 0, 32704, bits).to(tl.uint16), mask=mask_c)
    tl.store(STATUS + pm*NG + j, error)
    if DEBUG:
        tl.store(ACC_DEBUG + rows[:, None]*N + ns[None, :], total, mask=mask_c)
        tl.store(EC_DEBUG + rows*NG + j, tl.where(bad_e, 0, ec).to(tl.int8), mask=valid)


_SPLIT_UNWRITTEN = tl.constexpr(-1000)  # Row never covered by routing: stays NaN.
_SPLIT_BAD = tl.constexpr(-1001)  # Exponent error in the row's tile: poison.


@triton.jit
def _finalize_split(PART, EC_SPLIT, C_BITS, STATUS,
                    ROUTED_ROWS: tl.constexpr, N: tl.constexpr, SPLIT_K: tl.constexpr,
                    GN: tl.constexpr):
    row, j = tl.program_id(0), tl.program_id(1)
    NG: tl.constexpr = (N + GN - 1) // GN
    ns = j*GN + tl.arange(0, GN)
    mask = ns < N
    ec = tl.load(EC_SPLIT + row*NG + j)
    if ec == _SPLIT_UNWRITTEN:
        return
    total = tl.full((GN,), 0, tl.int64)
    for s in tl.static_range(SPLIT_K):
        total += tl.load(PART + s*ROUTED_ROWS*N + row*N + ns, mask=mask, other=0)
    bad_e = ec == _SPLIT_BAD
    bits, bad_bf16 = _fixed_to_bf16_bits(total, tl.where(bad_e, 0, ec))
    error = bad_e.to(tl.int32) | tl.max((mask & bad_bf16).to(tl.int32), axis=0)*16
    tl.store(C_BITS + row*N + ns, tl.where(error != 0, 32704, bits).to(tl.uint16), mask=mask)
    tl.store(STATUS + row*NG + j, error)


def auto_split_k(routed_rows, num_experts, n, k, group=(128, 64)):
    """Split K only when the grid is too small to fill the device (decode).

    Programs <= min(rows, experts) * N/GN. Below ~1024 of them, each runs a long
    serial K loop on an otherwise idle device; every split keeps >= 8 K steps.
    The 1024 target and the cap of 8 are unmeasured; tune them on an idle PPU.
    """
    gn, gk = group
    programs = min(routed_rows, num_experts)*triton.cdiv(n, gn)
    split = 1
    while split < 8 and programs*split*2 <= 1024 and triton.cdiv(k, gk) >= split*2*8:
        split *= 2
    return split


def _device_ok(tensor):
    if tensor.device.type == 'cpu' and os.environ.get('TRITON_INTERPRET') == '1':
        return
    if tensor.device.type != 'cuda':
        raise ValueError('Use a CUDA-compatible device, or TRITON_INTERPRET=1 for CPU validation')


def _raise_status(status, label):
    codes = sorted(set(status.detach().cpu().flatten().tolist()) - {0})
    if codes:
        raise ArithmeticError(f'{label}: status={codes}; 1=exponent/input, 2=INT18, '
                              '4=INT41, 8=INT48, 16=BF16 overflow, 32=expert index; '
                              '2/4/8 are only raised when validate=True')


def quantize_act_hw(x, *, check=True):
    """BF16 [tokens,K] -> INT8 codes and signed INT8 E_A [tokens,ceil(K/128)].

    Quantization is nearest-even, range [-127,127], E=ceil(log2(absmax/127)).
    An all-zero group emits E=ZERO_GROUP (-128) so the GEMM drops it from E_max;
    E=-128 is therefore not a usable data exponent and a group needing it (absmax
    below ~3.7e-37) is rejected like any other out-of-range group. Incomplete
    groups ignore padding. check synchronizes.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or min(x.shape) < 1:
        raise ValueError('Expected nonempty contiguous BF16 [tokens,K]')
    _device_ok(x)
    q = torch.empty_like(x, dtype=torch.int8)
    ea = torch.empty((x.shape[0], triton.cdiv(x.shape[1], 128)), dtype=torch.int8, device=x.device)
    status = torch.zeros_like(ea, dtype=torch.int32)
    _quant_act_hw[ea.shape](x.view(torch.uint16), q, ea, status, x.shape[1], num_warps=4)
    if check:
        _raise_status(status, 'Activation quantization')
    return q, ea, status


@dataclass
class HardwareGemmResult:
    output: torch.Tensor
    status: torch.Tensor
    accumulator: torch.Tensor | None = None
    common_exponent: torch.Tensor | None = None

    def check(self):
        _raise_status(self.status, 'Hardware W4A8 GEMM')
        # Catch uncovered routing rows without accepting an uninitialized answer.
        if not bool(torch.isfinite(self.output).all()):
            raise ArithmeticError('Routing metadata left output rows unwritten')
        return self


def grouped_gemm_hw(a, ea, w, ew, sorted_ids, expert_ids, padded,
                    routed_rows, input_div, bm=16, *, group_output_blocks=1,
                    right_shift='arithmetic', check=True, validate=False, debug=False,
                    split_k=1, num_warps=4, num_stages=2, group=(128, 64)):
    """Standalone GEMM returning pre-router BF16 expert rows, not a vLLM hook.

    group = (GN, GK) is the weight quantization block (N x K) and also the tile:
    one output block of GN columns, K in GK steps. (128, 64): W2 and the original
    W13 layout; (64, 128): W1/W3 with one weight block per activation group.
    w: UINT8 [E,N,ceil(K/2)], ew: INT8 [E,ceil(N/GN),ceil(K/GK)].
    E_common covers group_output_blocks adjacent output blocks and all live K, where
    a slice is live unless either exponent is ZERO_GROUP (-128, an all-zero group).
    Exponent arithmetic widens to INT32 and must fit INT8 before use/storage.
    The INT18/INT41/INT48 containers cannot overflow once the wrapper has accepted
    the operands: |P| <= GK*127*8 < 2**17, delta <= 23 by construction of E_common,
    and K<=8192 caps the sum at (8192/GK)*2**40 <= 2**46. validate=True re-checks all
    three per K step anyway (status bits 2/4/8), at roughly 1.6-1.9x the runtime.
    check=True synchronizes for status checks; check=False requires result.check()
    after any graph replay. Routing tables must cover each output row exactly once.
    Router multiplication/output fake quantization are outside this GEMM.
    split_k>1 (or 'auto', see auto_split_k) sums disjoint K ranges in INT64 in a
    second kernel: bit-identical output, status per output row instead of per
    tile, and a BF16 overflow poisons only its own row. Not with validate/debug.
    """
    if a.ndim != 2 or w.ndim != 3 or min(a.shape) < 1 or min(w.shape) < 1:
        raise ValueError('Expected nonempty A[tokens,K], W[E,N,ceil(K/2)]')
    k = a.shape[1]
    e, n, packed_k = w.shape
    if not 0 < k <= 8192 or packed_k != triton.cdiv(k, 2):
        raise ValueError('Require 0<K<=8192 and packed K=ceil(K/2)')
    if input_div < 1 or routed_rows != a.shape[0]*input_div:
        raise ValueError('routed_rows must equal tokens*input_div')
    if tuple(group) not in ((128, 64), (64, 128)):
        raise ValueError('Weight group must be (128, 64) or (64, 128)')
    gn, gk = group
    if bm not in (16, 32) or not 1 <= group_output_blocks <= triton.cdiv(n, gn):
        raise ValueError('BM must be 16/32; invalid hardware Group size')
    if right_shift not in ('arithmetic', 'nearest_even'):
        raise ValueError('Unknown right-shift rounding')
    if ea.shape != (a.shape[0], triton.cdiv(k, 128)) or ew.shape != (e, triton.cdiv(n, gn), triton.cdiv(k, gk)):
        raise ValueError('Wrong exponent shape; old FP32 scales cannot be reused')
    for tensor, dtype in ((a, torch.int8), (ea, torch.int8), (w, torch.uint8), (ew, torch.int8)):
        if tensor.dtype != dtype or not tensor.is_contiguous() or tensor.device != a.device:
            raise ValueError('Operands must use the new contiguous integer format on one device')
    for tensor in (sorted_ids, expert_ids, padded):
        if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64) or not tensor.is_contiguous() or tensor.device != a.device:
            raise ValueError('Routing metadata must be contiguous integer vectors on the same device')
    if padded.numel() != 1 or expert_ids.numel() < 1 or sorted_ids.numel() < 1:
        raise ValueError('Empty or invalid routing metadata')
    if split_k == 'auto':
        split_k = auto_split_k(routed_rows, e, n, k, group)
    if not isinstance(split_k, int) or split_k < 1 or (split_k > 1 and (validate or debug)):
        raise ValueError('split_k must be a positive int or auto, and 1 with validate/debug')
    _device_ok(a)
    bits = torch.full((routed_rows, n), 0x7fc0, dtype=torch.uint16, device=a.device)
    status = torch.zeros((expert_ids.numel(), triton.cdiv(n, gn)), dtype=torch.int32, device=a.device)
    acc = torch.zeros((routed_rows, n), dtype=torch.int64, device=a.device) if debug else bits
    ec = torch.zeros((routed_rows, triton.cdiv(n, gn)), dtype=torch.int8, device=a.device) if debug else bits
    part = ec_split = bits
    if split_k > 1:
        part = torch.empty((split_k, routed_rows, n), dtype=torch.int64, device=a.device)
        ec_split = torch.full((routed_rows, triton.cdiv(n, gn)), -1000, dtype=torch.int32, device=a.device)
    _grouped_gemm_hw[(expert_ids.numel(), triton.cdiv(n, gn), split_k)](
        a, ea, w, ew, bits, sorted_ids, expert_ids, padded, status, acc, ec, part, ec_split,
        routed_rows, n, k, e, sorted_ids.numel(), input_div, bm,
        group_output_blocks, right_shift == 'nearest_even', validate, debug, split_k, gn, gk,
        num_warps=num_warps, num_stages=num_stages)
    if split_k > 1:
        row_status = torch.zeros((routed_rows, triton.cdiv(n, gn)), dtype=torch.int32, device=a.device)
        _finalize_split[(routed_rows, triton.cdiv(n, gn))](
            part, ec_split, bits, row_status, routed_rows, n, split_k, gn, num_warps=4)
        status = torch.cat((status.flatten(), row_status.flatten()))
    result = HardwareGemmResult(bits.view(torch.bfloat16), status, acc if debug else None, ec if debug else None)
    if check:
        result.check()
    return result
