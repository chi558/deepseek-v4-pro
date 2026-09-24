"""The INT32-limb accumulation and split-K must be bit-identical to the INT64 path.

CPU only (Triton interpreter). Run from repository root:
  python -m pytest -q quantization/hardware_grouped/tests/test_fast_paths.py
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TRITON_INTERPRET'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
import pytest
import torch

from quantization.hardware_grouped import reference as ref
from quantization.hardware_grouped.kernels import auto_split_k, grouped_gemm_hw, quantize_act_hw

torch.set_num_threads(1)


def bf16(x):
    return torch.as_tensor(np.asarray(x, np.float32)).bfloat16().float().numpy()


def routing(experts_per_row, e, bm):
    flat = torch.as_tensor(experts_per_row)
    total = flat.numel()
    ids, blocks = [], []
    for expert in range(e):
        rows = torch.nonzero(flat == expert).flatten().tolist()
        if rows:
            rows += [total]*((-len(rows)) % bm)
            ids += rows
            blocks += [expert]*(len(rows)//bm)
    padded = len(ids)
    ids += [total]*bm
    blocks += [-1]
    t = lambda v: torch.tensor(v, dtype=torch.int32)
    return t(ids), t(blocks), t([padded])


W13 = (64, 128)  # W1/W3 weight block (N x K); W2 keeps the default (128, 64)


def wide_problem(seed, tokens=6, topk=2, e=3, n=256, k=1024, group=(128, 64)):
    """Group magnitudes spread over 2**±20 so deltas hit both shift extremes."""
    gn, gk = group
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((tokens, k)) * np.repeat(2.0**rng.integers(-20, 6, (tokens, -(-k//128))), 128, axis=1)[:, :k]
    x[0, :128] = 0  # a zero activation group (ZERO_GROUP sentinel)
    w = rng.standard_normal((e, n, k)) * np.repeat(np.repeat(
        2.0**rng.integers(-20, 2, (e, -(-n//gn), -(-k//gk))), gn, axis=1), gk, axis=2)[:, :n, :k]
    w[1, :gn, gk:2*gk] = 0  # a zero weight block
    a, ea = ref.quantize_act_bf16(bf16(x))
    packed, ew = ref.quantize_weights_bf16(bf16(w), group)
    routes = np.stack([rng.choice(e, topk, replace=False) for _ in range(tokens)]).flatten()
    return a, ea, packed, ew, routes, topk, group


def run(problem, **kw):
    a, ea, packed, ew, routes, topk, group = problem
    ids, blocks, padded = routing(routes, packed.shape[0], 16)
    t = torch.from_numpy
    return grouped_gemm_hw(t(a), t(ea), t(packed), t(ew), ids, blocks, padded,
                           routes.size, topk, group=group, **kw)


def oracle_bits(problem):
    a, ea, packed, ew, routes, topk, group = problem
    return ref.grouped_gemm_reference(a, ea, packed, ew, routes, input_div=topk, group=group).bits


@pytest.mark.parametrize('group', [(128, 64), W13])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_limbs_match_int64_path_and_oracle(seed, group):
    problem = wide_problem(seed, group=group)
    fast = run(problem).output.view(torch.int16).numpy()
    slow = run(problem, validate=True).output.view(torch.int16).numpy()
    np.testing.assert_array_equal(fast, slow)
    np.testing.assert_array_equal(fast.view(np.uint16), oracle_bits(problem))


@pytest.mark.parametrize('group', [(128, 64), W13])
@pytest.mark.parametrize('split', [2, 4, 8])
def test_split_k_is_bit_identical(split, group):
    problem = wide_problem(7, group=group)
    base = run(problem).output.view(torch.int16).numpy()
    got = run(problem, split_k=split).output.view(torch.int16).numpy()
    np.testing.assert_array_equal(got, base)


@pytest.mark.parametrize('group,n,k', [((128, 64), 384, 640), (W13, 320, 1152), (W13, 200, 700)])
def test_uneven_shapes_split_and_oracle(group, n, k):
    problem = wide_problem(8, n=n, k=k, group=group)
    base = run(problem).output.view(torch.int16).numpy()
    np.testing.assert_array_equal(base.view(np.uint16), oracle_bits(problem))
    np.testing.assert_array_equal(run(problem, split_k=4).output.view(torch.int16).numpy(), base)


def test_w13_block_uses_one_activation_exponent_per_k_step():
    # Worst case |P| for a K128 step: all activations 127 and weights -8/7 -> 130048.
    a = np.full((2, 256), 127, np.int8)
    ea = np.array([[-20, 3], [5, -7]], np.int8)
    w = np.full((1, 64, 256), -8, np.int8)
    w[0, :, 128:] = 7
    ew = np.array([[[-2, 9]]], np.int8)
    packed = ref.pack_int4(w)
    problem = (a, ea, packed, ew, np.zeros(2, np.int64), 1, W13)
    got = run(problem, validate=True)
    np.testing.assert_array_equal(got.output.view(torch.int16).numpy().view(np.uint16), oracle_bits(problem))
    np.testing.assert_array_equal(run(problem).output.view(torch.int16).numpy().view(np.uint16),
                                  oracle_bits(problem))


def _poisoned(problem):
    base, split = run(problem, check=False), run(problem, check=False, split_k=4)
    b, s = base.output.float().numpy(), split.output.float().numpy()
    with pytest.raises(ArithmeticError):
        split.check()
    return base, split, b, s


def test_split_k_exponent_error_poisons_the_same_tile():
    a, ea, packed, ew, routes, topk, group = wide_problem(9)
    ea, ew = ea.copy(), ew.copy()
    ea[0, :] = np.where(ea[0, :] == ref.ZERO_GROUP, ref.ZERO_GROUP, 10)
    ew[routes[0], 0, :] = 127  # E_A + E_W = 137 does not fit INT8
    base, split, b, s = _poisoned((a, ea, packed, ew, routes, topk, group))
    assert 1 in set(split.status.flatten().tolist())
    np.testing.assert_array_equal(np.isnan(b), np.isnan(s))
    np.testing.assert_array_equal(b[~np.isnan(b)], s[~np.isnan(s)])


def test_split_k_bf16_overflow_poisons_only_its_row():
    # Unsplit poisons the whole BM x 128 tile; split poisons the overflowing row.
    a, ea, packed, ew, routes, topk, group = wide_problem(9)
    ew = ew.copy()
    ew[routes[0], 0, :] = 127
    base, split, b, s = _poisoned((a, ea, packed, ew, routes, topk, group))
    assert 16 in set(split.status.flatten().tolist())
    assert np.isnan(s).any() and not (np.isnan(s) & ~np.isnan(b)).any()
    finite = ~np.isnan(b)
    np.testing.assert_array_equal(b[finite], s[finite])


def test_auto_split_only_for_small_grids():
    assert auto_split_k(48, 384, 768, 7168) > 1        # decode W13, (128, 64) blocks
    assert auto_split_k(16, 384, 768, 7168, W13) > 1   # decode W13, (64, 128) blocks
    assert auto_split_k(48, 384, 7168, 384) == 1       # W2: K too short
    assert auto_split_k(6144, 384, 768, 7168) == 1     # prefill chunk
