"""CPU numerical oracle for the separate exponent/aligned-integer W4A8 path.

Inputs to the quantizers are float32 arrays containing exact BF16 values.
This module neither loads model weights nor imports the serving runtime.
"""
from dataclasses import dataclass
import math

import numpy as np


ACT_GROUP = 128
WEIGHT_N = 128
WEIGHT_K = 64
MAX_K = 8192  # <=128 INT18 partials shifted by at most 23 fit signed INT48.
ZERO_GROUP = -128  # Reserved exponent: the group is all zeros and never contributes.


def _signed(value, bits, label):
    value = int(value)
    if not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise OverflowError(f'{label}={value} does not fit signed INT{bits}')
    return value


def _bf16_input(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Quantization requires finite BF16 inputs')
    if np.any(x.view(np.uint32) & 0xffff):
        raise ValueError('Input must already be rounded to BF16')
    return x


def _quant_group(x, qmax):
    """Zero groups take ZERO_GROUP so they cannot inflate E_max in the GEMM."""
    peak = float(np.abs(x).max(initial=0))
    if peak == 0:
        return np.zeros(x.shape, np.int8), ZERO_GROUP
    fraction, exponent = math.frexp(peak)
    bits = qmax.bit_length()
    exponent = exponent - bits + int(fraction > qmax / (1 << bits))
    if not -127 <= exponent <= 127:
        raise OverflowError(f'quantization exponent={exponent} outside [-127,127]')
    q = np.rint(np.ldexp(x.astype(np.float64), -exponent))
    return np.clip(q, -qmax, qmax).astype(np.int8), exponent


def quantize_act_bf16(x):
    x = _bf16_input(x)
    if x.ndim != 2 or min(x.shape) < 1:
        raise ValueError('Activation must have shape [tokens,K], both nonzero')
    rows, k = x.shape
    q = np.empty_like(x, dtype=np.int8)
    exponents = np.empty((rows, (k + 127) // 128), np.int8)
    for row in range(rows):
        for g, start in enumerate(range(0, k, 128)):
            q[row, start:start+128], exponents[row, g] = _quant_group(
                x[row, start:start+128], 127)
    return q, exponents


def pack_int4(weights):
    weights = np.asarray(weights)
    if weights.dtype != np.int8 or weights.ndim != 3:
        raise ValueError('INT4 codes must be int8 [experts,N,K]')
    if np.any((weights < -8) | (weights > 7)):
        raise ValueError('INT4 code outside [-8,7]')
    e, n, k = weights.shape
    codes = np.zeros((e, n, k + k % 2), np.uint8)
    codes[..., :k] = weights.view(np.uint8) & 15
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def unpack_int4(packed, k):
    packed = np.asarray(packed)
    if packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[-1] != (k+1)//2:
        raise ValueError('Packed weights must be uint8 [experts,N,ceil(K/2)]')
    nib = np.empty((*packed.shape[:-1], packed.shape[-1]*2), np.int8)
    nib[..., 0::2] = packed & 15
    nib[..., 1::2] = packed >> 4
    return np.where(nib >= 8, nib.astype(np.int16)-16, nib).astype(np.int8)[..., :k]


def quantize_weights_bf16(weights, group=(WEIGHT_N, WEIGHT_K)):
    """Offline conversion of BF16 W to packed INT4 and INT8 exponent tensors.

    group = (GN, GK) weight block: (128, 64) for W2, (64, 128) for W1/W3.
    Do not pass old packed W4A8/scales here.
    """
    gn, gk = group
    weights = _bf16_input(weights)
    if weights.ndim != 3 or min(weights.shape) < 1:
        raise ValueError('Weights must have shape [experts,N,K], all nonzero')
    e, n, k = weights.shape
    q = np.empty_like(weights, dtype=np.int8)
    exponents = np.empty((e, (n+gn-1)//gn, (k+gk-1)//gk), np.int8)
    for expert in range(e):
        for j, ni in enumerate(range(0, n, gn)):
            for g, ki in enumerate(range(0, k, gk)):
                block, exponent = _quant_group(weights[expert, ni:ni+gn, ki:ki+gk], 7)
                q[expert, ni:ni+gn, ki:ki+gk] = block
                exponents[expert, j, g] = exponent
    return pack_int4(q), exponents


def align41(partial, delta, right_shift='arithmetic'):
    partial = _signed(partial, 18, 'partial')
    delta = int(delta)
    if right_shift not in ('arithmetic', 'nearest_even'):
        raise ValueError('Unknown right-shift rounding')
    if delta >= 0:
        value = partial << delta
    elif right_shift == 'arithmetic':
        value = partial >> -delta
    else:
        magnitude, remainder = divmod(abs(partial), 1 << -delta)
        half = 1 << (-delta - 1)
        magnitude += remainder > half or (remainder == half and magnitude % 2 == 1)
        value = -magnitude if partial < 0 else magnitude
    return _signed(value, 41, 'aligned partial')


def fixed_to_bf16_bits(accumulator, exponent):
    """Exactly one RNE rounding of INT48 * 2**INT8 to BF16 (no FP32 bridge)."""
    value = _signed(accumulator, 48, 'accumulator')
    exponent = _signed(exponent, 8, 'common exponent')
    if value == 0:
        return 0
    magnitude = abs(value)
    top = magnitude.bit_length() - 1
    floating_exponent = top + exponent
    cut = max(top - 7, -133 - exponent)
    if cut > 0:
        rounded, remainder = divmod(magnitude, 1 << cut)
        half = 1 << (cut - 1)
        rounded += remainder > half or (remainder == half and rounded % 2 == 1)
    else:
        rounded = magnitude << -cut
    bits = ((floating_exponent + 127) << 7) + rounded - 128 if floating_exponent >= -126 else rounded
    if bits >= 0x7f80:
        raise OverflowError('Final result overflows finite BF16')
    return bits | (0x8000 if value < 0 else 0)


def bf16_bits_to_float32(bits):
    return (np.asarray(bits, np.uint16).astype(np.uint32) << 16).view(np.float32)


@dataclass
class ReferenceResult:
    bits: np.ndarray
    accumulator: np.ndarray
    common_exponent: np.ndarray

    @property
    def output(self):
        return bf16_bits_to_float32(self.bits)


def grouped_gemm_reference(a, ea, packed, ew, route_experts, input_div=1,
                           group_output_blocks=1, right_shift='arithmetic',
                           group=(WEIGHT_N, WEIGHT_K)):
    """One exponent per token/expert hardware Group; K is always reduced whole.

    group = (GN, GK): output block width and K step, equal to the weight block.
    group_output_blocks is the number of adjacent output blocks sharing E_common.
    route_experts is the expert for each output row, before expert reduction.
    A K slice is live only where neither E_A nor E_W is ZERO_GROUP; dead slices
    contribute nothing and are excluded from E_max, so an all-zero activation
    group or weight block cannot drag E_common up and shift live terms away.
    """
    a, ea, packed, ew = map(np.asarray, (a, ea, packed, ew))
    routes = np.asarray(route_experts)
    if a.dtype != np.int8 or ea.dtype != np.int8 or ew.dtype != np.int8:
        raise ValueError('A, E_A and E_W must be INT8; FP32 scales are incompatible')
    if a.ndim != 2 or not 0 < a.shape[1] <= MAX_K:
        raise ValueError(f'Expected activation [tokens,K], 0<K<={MAX_K}')
    if routes.ndim != 1 or routes.dtype.kind not in 'iu' or routes.size == 0:
        raise ValueError('route_experts must be a nonempty integer vector')
    if input_div < 1 or routes.size != a.shape[0]*input_div or group_output_blocks < 1:
        raise ValueError('Invalid input_div or hardware Group size')
    gn, gk = group
    k = a.shape[1]
    weights = unpack_int4(packed, k)
    e, n, _ = weights.shape
    ng, kg = (n+gn-1)//gn, (k+gk-1)//gk
    a_group = np.arange(kg)*gk//ACT_GROUP  # activation group of each K step
    if ea.shape != (a.shape[0], (k+127)//128) or ew.shape != (e, ng, kg):
        raise ValueError('Wrong exponent tensor shape')
    if np.any((routes < 0) | (routes >= e)) or n == 0:
        raise ValueError('Invalid expert or output size')
    bits = np.empty((routes.size, n), np.uint16)
    acc = np.empty((routes.size, n), np.int64)
    common = np.empty((routes.size, ng), np.int8)
    for row, expert in enumerate(routes):
        ar = row // input_div
        for j in range(ng):
            first = j // group_output_blocks * group_output_blocks
            last = min(first + group_output_blocks, ng)
            block_w = ew[expert, first:last].astype(np.int16)
            row_a = ea[ar, a_group].astype(np.int16)
            live = (block_w != ZERO_GROUP) & (row_a[None, :] != ZERO_GROUP)
            if live.any():
                sums = (block_w + row_a[None, :])[live]
                if sums.min() < -128 or sums.max() > 127:
                    raise OverflowError('E_A + E_W overflows signed INT8')
                ec = _signed(int(sums.max()) - 23, 8, 'common exponent')
            else:
                ec = 0  # Every slice is zero, so the row is zero whatever E_common is.
            common[row, j] = ec
            ns = slice(j*gn, min((j+1)*gn, n))
            total = np.zeros(min(gn, n-j*gn), np.int64)
            for g, ki in enumerate(range(0, k, gk)):
                if ea[ar, a_group[g]] == ZERO_GROUP or ew[expert, j, g] == ZERO_GROUP:
                    continue  # Zero by construction; delta would be meaningless.
                # INT64 reference dot is independent of the accelerator's INT32 dot.
                part = weights[expert, ns, ki:ki+gk].astype(np.int64) @ a[ar, ki:ki+gk].astype(np.int64)
                delta = int(ea[ar, a_group[g]]) + int(ew[expert, j, g]) - ec
                aligned = np.array([align41(p, delta, right_shift) for p in part], np.int64)
                total += aligned  # <=128 bounded INT41 terms cannot overflow INT64.
                if np.any((total < -(1 << 47)) | (total >= (1 << 47))):
                    raise OverflowError('INT48 accumulation overflow')
            acc[row, ns] = total
            bits[row, ns] = [fixed_to_bf16_bits(s, ec) for s in total]
    return ReferenceResult(bits, acc, common)
