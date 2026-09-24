"""CPU-only execution of the actual Triton kernels against an integer oracle.

Run from repository root:
  CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 OMP_NUM_THREADS=1 \
    python -m pytest -q quantization/hardware_grouped/tests
No model service, checkpoint or device is accessed.

TRITON_INTERPRET executes the kernels under NumPy semantics, so it accepts things
the real JIT rejects (non-constexpr globals, unsupported layouts). To compile and
run the same kernels on an accelerator instead:
  CHI_HW_GPU_TEST=1 python -m pytest -q quantization/hardware_grouped/tests \
    -k real_backend
That one test is the only one that touches a device; the rest stay interpreted.
"""
import os
GPU_TEST = os.environ.get('CHI_HW_GPU_TEST') == '1'
if not GPU_TEST:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TRITON_INTERPRET'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from fractions import Fraction
import numpy as np
import pytest
import torch
import triton
import triton.language as tl

from quantization.hardware_grouped import reference as ref
from quantization.hardware_grouped.kernels import (
    _fixed_to_bf16_bits, grouped_gemm_hw, quantize_act_hw,
)

torch.set_num_threads(1)


def bf16(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32)).bfloat16().float().numpy()


def routing(experts, bm=16):
    experts = np.asarray(experts)
    rows, block_experts = [], []
    for expert in np.unique(experts):
        selected = np.flatnonzero(experts == expert).tolist()
        for start in range(0, len(selected), bm):
            block = selected[start:start+bm]
            rows.extend(block + [experts.size+7]*(bm-len(block)))
            block_experts.append(int(expert))
    count = len(rows)
    # Exercise the padded-grid early return and invalid expert sentinel.
    rows.extend([experts.size+7]*bm)
    block_experts.append(-1)
    return (torch.tensor(rows, dtype=torch.int32),
            torch.tensor(block_experts, dtype=torch.int32),
            torch.tensor([count], dtype=torch.int32))


def compare(a, ea, w, ew, experts, div=1, group=1, rounding='arithmetic', bm=16):
    expected = ref.grouped_gemm_reference(a, ea, w, ew, np.array(experts), div, group, rounding)
    actual = grouped_gemm_hw(
        *(torch.from_numpy(np.ascontiguousarray(t)) for t in (a, ea, w, ew)),
        *routing(experts, bm), len(experts), div, bm,
        group_output_blocks=group, right_shift=rounding, debug=True)
    np.testing.assert_array_equal(actual.output.view(torch.uint16).numpy(), expected.bits)
    np.testing.assert_array_equal(actual.accumulator.numpy(), expected.accumulator)
    np.testing.assert_array_equal(actual.common_exponent.numpy(), expected.common_exponent)
    assert torch.count_nonzero(actual.status) == 0
    return actual, expected


def test_pack_all_codes_and_odd_tail():
    q = np.arange(-8, 8, dtype=np.int8).reshape(1, 1, 16)
    np.testing.assert_array_equal(ref.unpack_int4(ref.pack_int4(q), 16), q)
    np.testing.assert_array_equal(ref.unpack_int4(ref.pack_int4(q[..., :15]), 15), q[..., :15])


@pytest.mark.parametrize('shape', [(1, 1), (3, 257), (1, 7168), (2, 384)])
def test_activation_quantizer(shape):
    rng = np.random.default_rng(21)
    x = bf16(rng.normal(size=shape)*np.resize(np.array([0.01, 1, 32]), shape))
    if shape[1] > 128:
        x[0, :128] = 0
    expected_q, expected_e = ref.quantize_act_bf16(x)
    q, e, status = quantize_act_hw(torch.from_numpy(x).bfloat16())
    np.testing.assert_array_equal(q.numpy(), expected_q)
    np.testing.assert_array_equal(e.numpy(), expected_e)
    assert e.dtype == torch.int8 and status.count_nonzero() == 0


def test_quantizer_power_boundaries_and_ties():
    # E=0: halfway values must round to even, with symmetric signs.
    x = np.zeros((5, 128), np.float32)
    x[0, :9] = [127, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5]
    x[1, 0], x[2, 0] = 127.5, 128
    x[3, 0], x[4, 0] = np.ldexp(127., -127), np.ldexp(127., 120)
    q, e, _ = quantize_act_hw(torch.from_numpy(x).bfloat16())
    rq, re = ref.quantize_act_bf16(x)
    np.testing.assert_array_equal(q.numpy(), rq)
    np.testing.assert_array_equal(e.numpy(), re)
    np.testing.assert_array_equal(q.numpy()[0, :9], [127, 0, 2, 2, 4, 0, -2, -2, -4])


@pytest.mark.parametrize('bad', [np.inf, np.nan, np.ldexp(1., -133),
                                  np.ldexp(127., -128)])
def test_quantizer_rejects_nonfinite_and_exponent_underflow(bad):
    x = torch.zeros(1, 128, dtype=torch.bfloat16)
    x[0, 0] = bad
    with pytest.raises(ArithmeticError):
        quantize_act_hw(x)


def test_weight_quantizer_uses_n128_k64_and_power_of_two():
    x = np.zeros((1, 129, 129), np.float32)
    x[0, 0, 0], x[0, 127, 63] = 7., 0.5
    x[0, 0, 64], x[0, 128, 128] = 7.5, -14.
    packed, ew = ref.quantize_weights_bf16(x)
    q = ref.unpack_int4(packed, 129)
    assert ew.shape == (1, 2, 3) and ew.dtype == np.int8
    # The all-zero 128x64 blocks now report the reserved sentinel, not E=0.
    Z = ref.ZERO_GROUP
    np.testing.assert_array_equal(ew, [[[0, 1, Z], [Z, Z, 1]]])
    assert q[0, 127, 63] == 0 and q[0, 0, 64] == 4 and q[0, 128, 128] == -7


@pytest.mark.parametrize('n,k,group,bm,div', [
    (1, 1, 1, 16, 1), (130, 65, 1, 16, 1),
    (257, 129, 2, 32, 2), (385, 193, 3, 16, 1),
])
@pytest.mark.parametrize('rounding', ['arithmetic', 'nearest_even'])
def test_routing_padding_tails_and_shared_exponents(n, k, group, bm, div, rounding):
    rng = np.random.default_rng(318)
    a, ea = ref.quantize_act_bf16(bf16(rng.normal(size=(3, k))))
    w, ew = ref.quantize_weights_bf16(bf16(rng.normal(size=(3, n, k))))
    experts = [2, 0, 2] if div == 1 else [2, 0, 1, 2, 0, 0]
    compare(a, ea, w, ew, experts, div=div, group=group, rounding=rounding, bm=bm)


@pytest.mark.parametrize('n,k', [(768, 7168), (7168, 384), (128, 8192)])
def test_actual_tp8_shapes_and_int48_length_bound(n, k):
    rng = np.random.default_rng(411)
    a = rng.integers(-128, 128, size=(1, k), dtype=np.int8)
    q = rng.integers(-8, 8, size=(1, n, k), dtype=np.int8)
    ea = rng.integers(-15, -4, size=(1, (k+127)//128), dtype=np.int8)
    ew = rng.integers(-20, -3, size=(1, (n+127)//128, (k+63)//64), dtype=np.int8)
    compare(a, ea, ref.pack_int4(q), ew, [0])


def test_wide_exponent_spread_negative_arithmetic_shift():
    a = np.zeros((1, 128), np.int8)
    a[0, [0, 64]] = 1
    w = np.zeros((1, 128, 128), np.int8)
    w[0, :, 0], w[0, :, 64] = -1, 1
    ea = np.zeros((1, 1), np.int8)
    ew = np.array([[[-100, 10]]], np.int8)
    floor, _ = compare(a, ea, ref.pack_int4(w), ew, [0])
    rne, _ = compare(a, ea, ref.pack_int4(w), ew, [0], rounding='nearest_even')
    assert floor.accumulator[0, 0] == (1 << 23)-1
    assert rne.accumulator[0, 0] == 1 << 23


def test_common_exponent_includes_other_n_blocks_in_group():
    a = np.ones((1, 128), np.int8)
    w = ref.pack_int4(np.ones((1, 256, 128), np.int8))
    ea = np.zeros((1, 1), np.int8)
    ew = np.array([[[-20, -20], [20, 20]]], np.int8)
    single, _ = compare(a, ea, w, ew, [0])
    shared, _ = compare(a, ea, w, ew, [0], group=2)
    np.testing.assert_array_equal(single.common_exponent.numpy(), [[-43, -3]])
    np.testing.assert_array_equal(shared.common_exponent.numpy(), [[-3, -3]])
    assert single.output[0, 0] != 0 and shared.output[0, 0] == 0


@pytest.mark.parametrize('ae,we', [(127, 1), (-127, -2), (-106, 0)])
def test_exponent_overflow_is_rejected_not_wrapped(ae, we):
    a = np.ones((1, 64), np.int8)
    w = ref.pack_int4(np.ones((1, 128, 64), np.int8))
    ea, ew = np.array([[ae]], np.int8), np.array([[[we]]], np.int8)
    with pytest.raises(OverflowError):
        ref.grouped_gemm_reference(a, ea, w, ew, np.array([0]))
    with pytest.raises(ArithmeticError, match='status='):
        grouped_gemm_hw(*(torch.from_numpy(t) for t in (a, ea, w, ew)), *routing([0]), 1, 1)


def test_no_fp32_scale_compatibility_or_unbounded_k():
    a = torch.ones((1, 128), dtype=torch.int8)
    w = torch.zeros((1, 128, 64), dtype=torch.uint8)
    ea = torch.zeros((1, 1), dtype=torch.int8)
    ew = torch.zeros((1, 1, 2), dtype=torch.int8)
    with pytest.raises(ValueError, match='integer format'):
        grouped_gemm_hw(a, ea.float(), w, ew, *routing([0]), 1, 1)
    with pytest.raises(ValueError, match='K<=8192'):
        grouped_gemm_hw(torch.ones((1, 8193), dtype=torch.int8), ea, w, ew, *routing([0]), 1, 1)


@triton.jit
def _probe_round(S, E, B, BAD, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    s = tl.load(S+i, mask=i < SIZE, other=0)
    e = tl.load(E+i, mask=i < SIZE, other=0).to(tl.int32)
    bits, bad = _fixed_to_bf16_bits(s, e)
    tl.store(B+i, bits, mask=i < SIZE)
    tl.store(BAD+i, bad.to(tl.int32), mask=i < SIZE)


def exact_bf16_nearest(value):
    # Independent oracle: find the two bracketing BF16 values, compare Fractions.
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    low, high = 0, 0x7f7f
    def decode(bits):
        e, f = bits >> 7, bits & 127
        return Fraction(f if e == 0 else 128+f) * Fraction(2)**(-133 if e == 0 else e-134)
    while low < high:
        mid = (low+high+1)//2
        if decode(mid) <= value:
            low = mid
        else:
            high = mid-1
    if low == 0x7f7f:
        return low | sign
    d0, d1 = value-decode(low), decode(low+1)-value
    return (low if d0 < d1 or (d0 == d1 and low % 2 == 0) else low+1) | sign


def test_final_bf16_rounding_exact_and_double_rounding_regression():
    pairs = [(0, 0), (1, -128), (-1, -128), (127, -128),
             ((1 << 47)-1, -100), (-(1 << 47), -80)]
    # Three cases straddling a BF16 halfway value; FP32 would erase +/-1 here.
    tie = (128 << 32) + (1 << 31)
    for s in (tie-1, tie, tie+1, -tie-1, -tie, -tie+1):
        pairs.append((s, -40))
    rng = np.random.default_rng(19)
    pairs.extend((int(s), int(e)) for s, e in zip(
        rng.integers(-(1 << 47), 1 << 47, size=150), rng.integers(-128, 70, size=150)))
    values = torch.tensor([s for s, _ in pairs], dtype=torch.int64)
    exponents = torch.tensor([e for _, e in pairs], dtype=torch.int8)
    bits = torch.empty(len(pairs), dtype=torch.uint16)
    bad = torch.empty(len(pairs), dtype=torch.int32)
    _probe_round[(1,)](values, exponents, bits, bad, len(pairs), triton.next_power_of_2(len(pairs)))
    expected = [exact_bf16_nearest(Fraction(s)*Fraction(2)**e) for s, e in pairs]
    assert [ref.fixed_to_bf16_bits(s, e) for s, e in pairs] == expected
    np.testing.assert_array_equal(bits.numpy(), expected)
    assert bad.count_nonzero() == 0
    fp32_bridge = torch.tensor([np.ldexp(float(tie+1), -40)], dtype=torch.float32).bfloat16().view(torch.uint16).item()
    assert fp32_bridge != ref.fixed_to_bf16_bits(tie+1, -40)


def test_partial_bounds_and_signed_shifts():
    assert ref.align41(-3, -1) == -2
    assert ref.align41(-3, -1, 'nearest_even') == -2
    assert ref.align41(-5, -1, 'nearest_even') == -2
    assert ref.align41(-131072, 23) == -(1 << 40)
    with pytest.raises(OverflowError):
        ref.align41(131072, 0)
    with pytest.raises(OverflowError):
        ref.align41(131071, 24)
    with pytest.raises(OverflowError):
        ref.fixed_to_bf16_bits(1 << 47, 0)


def test_zero_group_is_excluded_from_common_exponent():
    # An all-zero K128 activation group must not pull E_common up to 0 and shift
    # the live K slices out of INT41. The live data sits 39 octaves below it.
    live = np.ldexp(np.arange(1., 129.), -40)
    x = np.concatenate([np.zeros((1, 128), np.float32), bf16(live).reshape(1, 128)], axis=1)
    q, ea = ref.quantize_act_bf16(x)
    assert ea[0, 0] == ref.ZERO_GROUP and ea[0, 1] == -39
    w = ref.pack_int4(np.ones((1, 128, 256), np.int8))
    ew = np.zeros((1, 1, 4), np.int8)
    actual, _ = compare(q, ea, w, ew, [0])
    # E_common follows the live slice alone: (-39 + 0) - 23.
    np.testing.assert_array_equal(actual.common_exponent.numpy(), [[-62]])
    total = int(q[0, 128:].astype(np.int64).sum())
    np.testing.assert_array_equal(actual.accumulator.numpy()[0, 0], total << 23)
    assert actual.output[0, 0].item() == float(np.ldexp(float(total), -39)) != 0.0
    # Regression guard: E_A=0 for the zero group is what used to erase the answer.
    naive = ea.copy()
    naive[0, 0] = 0
    assert ref.grouped_gemm_reference(q, naive, w, ew, np.array([0])).output[0, 0] == 0.0


def test_zero_weight_block_and_all_zero_row():
    a = np.full((1, 128), 100, np.int8)
    w = ref.pack_int4(np.ones((1, 128, 128), np.int8))
    # K64 block 0 is a zero weight block; only block 1 may set E_common.
    ew = np.array([[[ref.ZERO_GROUP, -30]]], np.int8)
    ea = np.array([[-30]], np.int8)
    actual, _ = compare(a, ea, w, ew, [0])
    np.testing.assert_array_equal(actual.common_exponent.numpy(), [[-83]])
    np.testing.assert_array_equal(actual.accumulator.numpy()[0, 0], 64*100 << 23)
    # Nothing live at all: E_common is reported as 0 and the row is exactly zero.
    dead = np.array([[[ref.ZERO_GROUP, ref.ZERO_GROUP]]], np.int8)
    actual, _ = compare(np.zeros((1, 128), np.int8), np.array([[ref.ZERO_GROUP]], np.int8),
                        w, dead, [0])
    np.testing.assert_array_equal(actual.common_exponent.numpy(), [[0]])
    assert np.count_nonzero(actual.output.view(torch.uint16).numpy()) == 0


def test_validate_flag_does_not_change_results():
    rng = np.random.default_rng(55)
    a = rng.integers(-128, 128, size=(5, 256), dtype=np.int8)
    q = rng.integers(-8, 8, size=(2, 256, 256), dtype=np.int8)
    ea = rng.integers(-12, 0, size=(5, 2), dtype=np.int8)
    ew = rng.integers(-12, 0, size=(2, 2, 4), dtype=np.int8)
    experts = [0, 1, 1, 0, 1]
    args = [torch.from_numpy(np.ascontiguousarray(t)) for t in (a, ea, ref.pack_int4(q), ew)]
    lean = grouped_gemm_hw(*args, *routing(experts), len(experts), 1)
    full = grouped_gemm_hw(*args, *routing(experts), len(experts), 1, validate=True)
    np.testing.assert_array_equal(lean.output.view(torch.uint16).numpy(),
                                  full.output.view(torch.uint16).numpy())
    assert torch.count_nonzero(full.status) == 0


def test_bf16_overflow_is_reported_and_zero_is_exact():
    a = np.ones((1, 64), np.int8)
    w = ref.pack_int4(np.ones((1, 128, 64), np.int8))
    ea, ew = np.array([[100]], np.int8), np.array([[[27]]], np.int8)
    with pytest.raises(OverflowError, match='BF16'):
        ref.grouped_gemm_reference(a, ea, w, ew, np.array([0]))
    result = grouped_gemm_hw(*(torch.from_numpy(t) for t in (a, ea, w, ew)),
                             *routing([0]), 1, 1, check=False)
    assert result.status[0, 0] == 16
    assert torch.isnan(result.output).all()
    with pytest.raises(ArithmeticError, match='16'):
        result.check()
    ea.fill(0)
    ew.fill(0)
    a.fill(0)
    actual, _ = compare(a, ea, w, ew, [0])
    assert np.count_nonzero(actual.output.view(torch.uint16).numpy()) == 0


def test_multiple_routed_blocks_per_expert():
    rng = np.random.default_rng(902)
    a = rng.integers(-128, 128, size=(37, 192), dtype=np.int8)
    q = rng.integers(-8, 8, size=(3, 128, 192), dtype=np.int8)
    ea = rng.integers(-10, 0, size=(37, 2), dtype=np.int8)
    ew = rng.integers(-10, 0, size=(3, 1, 3), dtype=np.int8)
    routes = rng.integers(0, 3, size=74).tolist()
    compare(a, ea, ref.pack_int4(q), ew, routes, div=2)


@pytest.mark.skipif(not GPU_TEST, reason='set CHI_HW_GPU_TEST=1 to run on a device')
def test_real_backend_matches_interpreter():
    """TRITON_INTERPRET cannot reject what only the JIT rejects (e.g. non-constexpr
    globals), so compile and run the same tiles on the device when one exists."""
    dev = torch.device('cuda:0')
    rng = np.random.default_rng(777)
    x = bf16(rng.normal(size=(3, 257)))
    q, ea = ref.quantize_act_bf16(x)
    dq, de, ds = quantize_act_hw(torch.from_numpy(x).bfloat16().to(dev))
    np.testing.assert_array_equal(dq.cpu().numpy(), q)
    np.testing.assert_array_equal(de.cpu().numpy(), ea)
    assert ds.count_nonzero() == 0
    w, ew = ref.quantize_weights_bf16(bf16(rng.normal(size=(3, 257, 257))))
    experts = [2, 0, 1, 2, 0, 0]
    expected = ref.grouped_gemm_reference(q, ea, w, ew, np.array(experts), 2, 2)
    args = [torch.from_numpy(np.ascontiguousarray(t)).to(dev) for t in (q, ea, w, ew)]
    actual = grouped_gemm_hw(*args, *(t.to(dev) for t in routing(experts, 32)),
                             len(experts), 2, 32, group_output_blocks=2,
                             validate=True, debug=True)
    np.testing.assert_array_equal(actual.output.view(torch.uint16).cpu().numpy(), expected.bits)
    np.testing.assert_array_equal(actual.accumulator.cpu().numpy(), expected.accumulator)
    np.testing.assert_array_equal(actual.common_exponent.cpu().numpy(), expected.common_exponent)
