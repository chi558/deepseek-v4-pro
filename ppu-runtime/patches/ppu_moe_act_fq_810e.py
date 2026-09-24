# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for GPTQ."""

from collections.abc import Callable

import os

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    batched_moe_align_block_size,
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_input_dtype,
    marlin_make_workspace_new,
    marlin_moe_intermediate_size,
    marlin_quant_input,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
    kInt8Static,
    kMxfp4Static,
    kMxfp8Static,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types



# --- chi compatibility patch: routed-expert activation quantisation ----------
# DeepSeek-V4's reference implementation quantises every routed-expert input to
# FP8 E4M3 before the GEMM: `inference/model.py` `linear()` calls `act_quant`
# (block_size 128, ue8m0 scales) for FP4 weights, then `fp4_gemm` casts the FP4
# weight up to FP8 and runs an FP8xFP8 GEMM. This backend has no FP8 arithmetic
# on SM80 and runs the experts as W4A16, so without this the released model's
# activation quantisation error is absent from 98.4% of the parameters.
#
# Quantise and dequantise in place of that FP8 GEMM: the values entering the
# Marlin GEMM then match the reference's operands, while the multiply stays
# BF16. Mirrors `act_quant_kernel(..., round_scale=True, inplace=True)`:
# amax floored at 1e-4, scale = 2**ceil(log2(amax / 448)), clamp to +/-448,
# round to E4M3, rescale.
#
# Arithmetic note: the scale is a power of two, so dividing and re-multiplying
# in BF16 only shifts the exponent and is exact. Doing it in BF16 rather than
# FP32 gives bit-identical results to the reference kernel while avoiding an
# FP32 temporary the size of the activation during prefill.
_CHI_MOE_ACT_FAKE_QUANT = os.environ.get("CHI_MOE_ACT_FAKE_QUANT", "off")
_CHI_FQ_BLOCK = 128
_CHI_FQ_MAX = 448.0


def _chi_fake_quant_act(x: torch.Tensor) -> torch.Tensor:
    if _CHI_MOE_ACT_FAKE_QUANT != "e4m3_128_ue8m0":
        return x
    k = x.shape[-1]
    if k % _CHI_FQ_BLOCK:
        raise ValueError(
            f"routed-expert activation width {k} is not a multiple of "
            f"{_CHI_FQ_BLOCK}; refusing to silently skip fake quantisation"
        )
    blocks = x.reshape(*x.shape[:-1], k // _CHI_FQ_BLOCK, _CHI_FQ_BLOCK)
    amax = blocks.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax * (1.0 / _CHI_FQ_MAX)))).to(x.dtype)
    quantised = (blocks / scale).clamp(-_CHI_FQ_MAX, _CHI_FQ_MAX).to(torch.float8_e4m3fn)
    return (quantised.to(x.dtype) * scale).reshape(x.shape)


def _fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    num_topk: int,
    quant_type: ScalarType,
    apply_router_weight_on_input: bool,
    expert_map: torch.Tensor | None,
    block_size_m: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] = apply_moe_activation,
    input_global_scale1: torch.Tensor | None = None,
    input_global_scale2: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    g_idx1: torch.Tensor | None = None,
    g_idx2: torch.Tensor | None = None,
    sort_indices1: torch.Tensor | None = None,
    sort_indices2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    input_dtype: torch.dtype | None = None,
    is_k_full: bool = True,
    clamp_limit: float | None = None,
    gemm1_alpha: float = 1.0,
    gemm1_beta: float = 0.0,
) -> torch.Tensor:
    assert hidden_states.ndim == 2
    M, K = hidden_states.size()
    N = marlin_moe_intermediate_size(w1, w2)
    w13_num_shards = 2 if activation.is_gated else 1
    if workspace is None:
        workspace = marlin_make_workspace_new(hidden_states.device, 4)

    if intermediate_cache13 is None:
        intermediate_cache13 = torch.empty(
            (M * num_topk * max(w13_num_shards * N, K),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    if intermediate_cache2 is None:
        intermediate_cache2 = torch.empty(
            (M * num_topk, N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    intermediate_cache1 = _resize_cache(
        intermediate_cache13, (M * num_topk, w13_num_shards * N)
    )

    intermediate_cache3 = _resize_cache(intermediate_cache13, (M * num_topk, K))

    intermediate_cache2 = _resize_cache(intermediate_cache2, (M * num_topk, N))

    a_scales1 = None
    gate_up_input = hidden_states
    if input_dtype == torch.int8:
        gate_up_input, a_scales1 = marlin_quant_input(hidden_states, input_dtype)
        if input_global_scale1 is not None:
            a_scales1 = a_scales1 * input_global_scale1
    elif input_dtype == torch.float8_e4m3fn:
        gate_up_input, a_scales1 = marlin_quant_input(hidden_states, input_dtype)
    else:
        # W4A16: the reference would have quantised this input to FP8.
        gate_up_input = _chi_fake_quant_act(gate_up_input)

    intermediate_cache1 = ops.moe_wna16_marlin_gemm(
        gate_up_input,
        intermediate_cache1,
        w1,
        bias1,
        w1_scale,
        a_scales1,
        global_scale1,
        w1_zeros,
        g_idx1,
        sort_indices1,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=num_topk,
        mul_topk_weights=apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M,
        size_n=w13_num_shards * N,
        size_k=K,
        is_k_full=is_k_full,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    # apply_moe_activation fuses the clamp/gate params: SILU + clamp_limit and
    # SWIGLUOAI_UNINTERLEAVE both map to the silu_and_mul_with_clamp kernel.
    activation_func(
        activation,
        intermediate_cache2,
        intermediate_cache1.view(-1, w13_num_shards * N),
        clamp_limit=clamp_limit,
        alpha=gemm1_alpha,
        beta=gemm1_beta,
    )

    if output is None:
        output = intermediate_cache3

    if expert_map is not None:
        output.zero_()

    a_scales2 = None
    if input_dtype == torch.int8:
        intermediate_cache2, a_scales2 = marlin_quant_input(
            intermediate_cache2, input_dtype
        )
        if input_global_scale2 is not None:
            a_scales2 = a_scales2 * input_global_scale2
    elif input_dtype == torch.float8_e4m3fn:
        intermediate_cache2, a_scales2 = marlin_quant_input(
            intermediate_cache2, input_dtype
        )
    else:
        # The reference quantises the post-SwiGLU input to w2 as well.
        intermediate_cache2 = _chi_fake_quant_act(intermediate_cache2)

    output = ops.moe_wna16_marlin_gemm(
        intermediate_cache2,
        output,
        w2,
        bias2,
        w2_scale,
        a_scales2,
        global_scale2,
        w2_zeros,
        g_idx2,
        sort_indices2,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=not apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M * num_topk,
        size_n=K,
        size_k=N,
        is_k_full=is_k_full,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )

    return output


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] = apply_moe_activation,
    moe_sum: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    expert_map: torch.Tensor | None = None,
    input_global_scale1: torch.Tensor | None = None,
    input_global_scale2: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    g_idx1: torch.Tensor | None = None,
    g_idx2: torch.Tensor | None = None,
    sort_indices1: torch.Tensor | None = None,
    sort_indices2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    is_k_full: bool = True,
    output: torch.Tensor | None = None,
    input_dtype: torch.dtype | None = None,
    clamp_limit: float | None = None,
    gemm1_alpha: float = 1.0,
    gemm1_beta: float = 0.0,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states (torch.Tensor): The input tensor to the MoE layer.
    - w1 (torch.Tensor): The first set of expert weights.
    - w2 (torch.Tensor): The second set of expert weights.
    - w1_scale (torch.Tensor): Scale to be used for w1.
    - w2_scale (torch.Tensor): Scale to be used for w2.
    - g_idx1 (torch.Tensor|None): The first set of act_order indices.
    - g_idx2 (torch.Tensor|None): The second set of act_order indices.
    - sort_indices1 (torch.Tensor|None): The first act_order input
        permutation.
    - sort_indices2 (torch.Tensor|None): The second act_order input
        permutation.
    - topk_weights (torch.Tensor): Top-k weights.
    - topk_ids (torch.Tensor): Indices of topk-k elements.
    - w1_zeros (torch.Tensor|None): Optional zero points to be used for w1.
    - w2_zeros (torch.Tensor|None): Optional zero points to be used for w2.
    - num_bits (bool): The number of bits in expert weights quantization.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """

    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    M, K = hidden_states.size()
    E = w1.size(0)
    topk = topk_ids.size(1)

    # Check constraints.
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert num_bits in [4, 8]
    assert topk_weights.dtype == torch.float32

    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break

    if input_dtype is not None and input_dtype.itemsize == 1:
        block_size_m = max(block_size_m, 16)

    if global_num_experts == -1:
        global_num_experts = E
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        block_size_m,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )

    assert activation is not None
    moe_output = _fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        activation=activation,
        activation_func=activation_func,
        input_global_scale1=input_global_scale1,
        input_global_scale2=input_global_scale2,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        g_idx1=g_idx1,
        g_idx2=g_idx2,
        sort_indices1=sort_indices1,
        sort_indices2=sort_indices2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=None,
        input_dtype=input_dtype,
        is_k_full=is_k_full,
        clamp_limit=clamp_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
    ).view(-1, topk, K)

    if output is None:
        output = torch.empty_like(hidden_states)

    if moe_sum is None:
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        return moe_sum(moe_output, output)


def batched_fused_marlin_moe(
    hidden_states: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    expert_map: torch.Tensor | None = None,
    input_global_scale1: torch.Tensor | None = None,
    input_global_scale2: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    g_idx1: torch.Tensor | None = None,
    g_idx2: torch.Tensor | None = None,
    sort_indices1: torch.Tensor | None = None,
    sort_indices2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    is_k_full: bool = True,
    output: torch.Tensor | None = None,
    input_dtype: torch.dtype | None = None,
    clamp_limit: float | None = None,
    gemm1_alpha: float = 1.0,
    gemm1_beta: float = 0.0,
) -> torch.Tensor:
    """
    This function massages the inputs so the batched hidden_states can be
    presented as a 2D contiguous tensor that could be used with
    _fused_marlin_moe.

    Note that both batched_fused_marlin_moe and fused_marlin_moe ultimately
    use `ops.moe_wna16_marlin_gemm` for the gemm operation and
    `ops.moe_mna16_marlin_gemm` supports only 2D contiguous hidden_states.
    Note that the moe_align_block_size function indicates,
        - What rows of the A matrix (hidden_states) to access during the
        matmul, via sorted_ids output.
        - What expert_id to use for each block matmul, via expert_ids output.

    In the batched version, the tokens are already grouped/batched by experts
    they subscribe to. Due to this, we can represent the batched hidden_states
    tensor of shape [B, MAX_TOKENS_PER_BATCH, K] as a 2D tensor of shape,
    [B * MAX_TOKENS_PER_BATCH, K]. We may treat this a 2D contiguous tensor
    with topk=1 as each token (row in the tensor) subscribes to exactly one
    expert_id (which is the batch_id). With the expert_num_tokens tensor, that
    indicates how many tokens are actually valid in each batch, the
    batched_moe_align_block_size function constructs the sorted_ids and
    expert_ids tensors, so only relevant/valid rows of A (hidden_states)
    are accessed and are processed with the correct expert_ids.
    """

    assert hidden_states.ndim == 3, (
        f"hidden states must be batched. e.g. [B, MAX_TOKENS, K]."
        f"But got {hidden_states.size()}"
    )

    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    B, BATCH_TOKENS_MAX, K = hidden_states.size()
    M = hidden_states.view(-1, K).size(0)
    E = w1.size(0)

    # Check constraints.
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert expert_num_tokens.size(0) == E
    assert B == E, (
        "Batch must be as big as number of experts as the tokens"
        "are sorted into the batch/expert they belong to"
    )
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert num_bits in [4, 8]

    # Technically, the tokens are already separated by their expert ids.
    # Hidden-States can just be squeezed to have just 2 dimensions,
    # [B * MAX_TOKENS, K] and top_k can be interpreted as just 1.
    topk = 1

    # TODO(varun) : Choose a decent block size like in fused_marlin_moe
    # Tune block_size_m based on expert capacity to reduce padding overhead.
    block_size_m = 64
    for b_m in [8, 16, 32, 48, 64]:
        if BATCH_TOKENS_MAX / b_m < 0.9:
            block_size_m = b_m
            break

    if input_dtype is not None and input_dtype.itemsize == 1:
        block_size_m = max(block_size_m, 16)

    sorted_token_ids, expert_ids, num_tokens_post_padded = batched_moe_align_block_size(
        max_tokens_per_batch=BATCH_TOKENS_MAX,
        block_size=block_size_m,
        expert_num_tokens=expert_num_tokens,
    )

    # TODO (varun): This can be avoided by plumbing the marlin kernel to
    # ignore topk_weights when topk_weights_ptr is a nullptr.
    topk_weights = torch.ones(
        (M, topk), device=hidden_states.device, dtype=torch.float32
    )

    assert activation is not None
    output = _fused_marlin_moe(
        hidden_states=hidden_states.view(-1, K),
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        activation=activation,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        input_global_scale1=input_global_scale1,
        input_global_scale2=input_global_scale2,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        g_idx1=g_idx1,
        g_idx2=g_idx2,
        sort_indices1=sort_indices1,
        sort_indices2=sort_indices2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=output.view(-1, K) if output is not None else output,
        input_dtype=input_dtype,
        is_k_full=is_k_full,
        clamp_limit=clamp_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
    )

    output = output.view(B, BATCH_TOKENS_MAX, K)

    return output


class MarlinExpertsBase(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
        w13_g_idx: torch.Tensor | None = None,
        w2_g_idx: torch.Tensor | None = None,
        w13_g_idx_sort_indices: torch.Tensor | None = None,
        w2_g_idx_sort_indices: torch.Tensor | None = None,
        is_k_full: bool = True,
    ):
        # TODO (varun) : Enable activation quantization
        assert (
            quant_config.use_mxfp4_w4a16
            or quant_config.use_nvfp4_w4a16
            or quant_config.use_int4_w4a16
            or quant_config.use_int8_w8a16
            or quant_config.use_fp8_w8a16
        ), "Supports only {mxfp,nvfp,int}4_w4a16, int8_w8a16 or fp8_w8a16"
        self.w13_g_idx = w13_g_idx
        self.w2_g_idx = w2_g_idx
        self.w13_g_idx_sort_indices = w13_g_idx_sort_indices
        self.w2_g_idx_sort_indices = w2_g_idx_sort_indices
        self.is_k_full = is_k_full
        self.input_dtype = get_marlin_input_dtype()
        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit
        # Gated-activation params (used by SWIGLUOAI_UNINTERLEAVE on packed w13).
        # silu == swigluoai with alpha=1, beta=0; configs that don't set these
        # (plain silu) fall back to the silu identity.
        self.gemm1_alpha = (
            quant_config.gemm1_alpha if quant_config.gemm1_alpha is not None else 1.0
        )
        self.gemm1_beta = (
            quant_config.gemm1_beta if quant_config.gemm1_beta is not None else 0.0
        )

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return p.is_cuda() and p.has_device_capability((7, 5))

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # TODO(rob): add int4, int8 as integrations
        # are migrated to use the oracle one-by-one.
        SUPPORTED_W = [
            kFp8Static128BlockSym,
            kFp8StaticChannelSym,
            kFp8StaticTensorSym,
            kMxfp4Static,
            kMxfp8Static,
            kNvfp4Static,
            kInt4Static,
            kInt8Static,
            kInt4Static32,
            kInt4StaticAsym,
            kInt4Static32Asym,
        ]
        return weight_key in SUPPORTED_W

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Marlin uses apply_moe_activation() callback for activation,
        # so any activation supported there can be used here.
        return activation in [
            MoEActivation.SILU,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SILU_NO_MUL,
            MoEActivation.GELU_NO_MUL,
            MoEActivation.GELU_TANH_NO_MUL,
            MoEActivation.RELU2_NO_MUL,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @property
    def quant_type_id(self) -> int:
        if self.quant_config.use_int4_w4a16:
            if self.w1_zp is not None or self.w2_zp is not None:
                return scalar_types.uint4.id
            return scalar_types.uint4b8.id
        elif self.quant_config.use_int8_w8a16:
            return scalar_types.uint8b128.id
        elif self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_nvfp4_w4a16:
            return scalar_types.float4_e2m1f.id
        elif (
            self.quant_config.use_fp8_w8a16
            and current_platform.fp8_dtype() == torch.float8_e4m3fn
        ):
            return scalar_types.float8_e4m3fn.id
        else:
            raise NotImplementedError("Unsupported quantization type.")

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        assert w1.dim() == 3 and w2.dim() == 3

        E = w1.size(0)
        K = a1.size(-1)
        N = marlin_moe_intermediate_size(w1, w2)

        if a1.dim() == 2:
            # Make sure we are using the correct a1 (pre-permute).
            assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
            M = a1.size(0)
        else:
            assert a1.dim() == 3
            assert a1.size(0) == E, f"{a1.size(0)} == {E}"
            M = a1.size(1)  # This is max_num_tokens

        assert topk_ids.dim() == 2
        topk = topk_ids.size(1)

        return E, M, N, K, topk


class MarlinExperts(LoRAExpertsMixin, MarlinExpertsBase):
    """Marlin-based fused MoE expert implementation."""

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # Modular Kernel provisions output buffer from workspace1. However in
        # the fused_marlin_moe() function, the final torch.sum(), is defined
        # essentially as,
        # `torch.sum(workspace1, dim=1, out=output)`
        # Having overlapping input and output tensors for torch.sum seems
        # error prone and depends on how the torch.sum is implemented.
        # For this reason we swap let the output buffer provision from
        # workspace2.

        # Workspace/IntermediateCache allocation matching fused_marlin_moe()
        # workspace1 = (M * topk * max(2 * N, K),)
        # workspace2 = (M * topk, N)

        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning
        workspace1 = (M * topk, max(N, K))
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)

        return (workspace1, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        ctx = self._lora_context
        if ctx is None:
            fused_marlin_moe(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                bias1=self.w1_bias,
                bias2=self.w2_bias,
                w1_scale=self.w1_scale,
                w2_scale=self.w2_scale,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_scale1=self.g1_alphas,
                global_scale2=self.g2_alphas,
                input_global_scale1=self.a1_gscale,
                input_global_scale2=self.a2_gscale,
                w1_zeros=self.w1_zp,
                w2_zeros=self.w2_zp,
                quant_type_id=self.quant_type_id,
                apply_router_weight_on_input=apply_router_weight_on_input,
                global_num_experts=global_num_experts,
                activation=activation,
                activation_func=self.activation,
                moe_sum=self.moe_sum,
                expert_map=expert_map,
                output=output,
                # Workspaces are swapped in workspace_shapes() to account for proper
                # output buffer allocation. Please refer to workspace_shapes().
                intermediate_cache13=workspace2,
                intermediate_cache2=workspace13,
                g_idx1=self.w13_g_idx,
                g_idx2=self.w2_g_idx,
                sort_indices1=self.w13_g_idx_sort_indices,
                sort_indices2=self.w2_g_idx_sort_indices,
                is_k_full=self.is_k_full,
                input_dtype=self.input_dtype,
                clamp_limit=self.gemm1_clamp_limit,
                gemm1_alpha=self.gemm1_alpha,
                gemm1_beta=self.gemm1_beta,
            )
            return

        # LoRA path: wrap activation_func and moe_sum to inject LoRA at the
        # two natural injection points.
        #
        # Marlin uses moe_align_block_size (same as TritonExperts) so
        # intermediate_cache1 is indexed by flat (token, expert) pair index,
        # which is compatible with add_lora_fused_moe's scatter mechanism.

        M = hidden_states.size(0)
        top_k_num = topk_ids.size(1)
        lora_state: dict = {}

        def activation_with_lora(
            act_enum: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            clamp_limit: float | None = None,
            alpha: float = 1.0,
            beta: float = 0.0,
        ) -> None:
            # act_input  = intermediate_cache1 (M*topk, 2N for gated)
            # act_output = intermediate_cache2 (M*topk, N)

            (
                sorted_token_ids_lora,
                expert_ids_lora,
                num_tokens_post_padded_lora,
                token_lora_mapping,
            ) = self.apply_w13_lora(
                ctx,
                y=act_input,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_map=expert_map,
                w1=w1,
                w2=w2,
                num_tokens=M,
                top_k_num=top_k_num,
            )
            lora_state.update(
                {
                    "sorted": sorted_token_ids_lora,
                    "eids": expert_ids_lora,
                    "npad": num_tokens_post_padded_lora,
                    "tlm": token_lora_mapping,
                }
            )
            self.activation(
                act_enum,
                act_output,
                act_input,
                clamp_limit=clamp_limit,
                alpha=alpha,
                beta=beta,
            )
            lora_state["cache2"] = act_output

        def moe_sum_with_lora(moe_out: torch.Tensor, out: torch.Tensor) -> None:
            # moe_out shape: (M, topk, K)
            self.apply_w2_lora(
                ctx,
                y=moe_out,
                x=lora_state["cache2"],
                topk_weights=topk_weights,
                sorted_token_ids_lora=lora_state["sorted"],
                expert_ids_lora=lora_state["eids"],
                num_tokens_post_padded_lora=lora_state["npad"],
                token_lora_mapping=lora_state["tlm"],
                num_tokens=M,
                w1=w1,
                w2=w2,
                top_k_num=top_k_num,
            )
            self.moe_sum(moe_out, out)

        return fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            input_global_scale1=self.a1_gscale,
            input_global_scale2=self.a2_gscale,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=activation_with_lora,
            moe_sum=moe_sum_with_lora,
            expert_map=expert_map,
            output=output,
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            g_idx1=self.w13_g_idx,
            g_idx2=self.w2_g_idx,
            sort_indices1=self.w13_g_idx_sort_indices,
            sort_indices2=self.w2_g_idx_sort_indices,
            is_k_full=self.is_k_full,
            input_dtype=self.input_dtype,
            clamp_limit=self.gemm1_clamp_limit,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
        )

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        ops.moe_sum(input, output)


class BatchedMarlinExperts(MarlinExpertsBase):
    """Batched Marlin-based fused MoE expert implementation."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
        w13_g_idx: torch.Tensor | None = None,
        w2_g_idx: torch.Tensor | None = None,
        w13_g_idx_sort_indices: torch.Tensor | None = None,
        w2_g_idx_sort_indices: torch.Tensor | None = None,
        is_k_full: bool = True,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
            w13_g_idx=w13_g_idx,
            w2_g_idx=w2_g_idx,
            w13_g_idx_sort_indices=w13_g_idx_sort_indices,
            w2_g_idx_sort_indices=w2_g_idx_sort_indices,
            is_k_full=is_k_full,
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.num_dispatchers is not None
        assert self.max_num_tokens is not None
        num_dispatchers = self.num_dispatchers
        num_experts = local_num_experts
        max_num_tokens = self.max_num_tokens
        workspace13 = (num_experts * max_num_tokens * num_dispatchers, max(K, N * 2))
        workspace2 = (num_experts * max_num_tokens * num_dispatchers, N)
        output = (num_experts, max_num_tokens * num_dispatchers, K)
        return (workspace13, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert expert_tokens_meta is not None, "Num valid tokens per batch is required"
        return batched_fused_marlin_moe(
            hidden_states=hidden_states,
            expert_num_tokens=expert_tokens_meta.expert_num_tokens,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            expert_map=expert_map,
            input_global_scale1=self.a1_gscale,
            input_global_scale2=self.a2_gscale,
            output=output,
            intermediate_cache13=workspace13,
            intermediate_cache2=workspace2,
            g_idx1=self.w13_g_idx,
            g_idx2=self.w2_g_idx,
            sort_indices1=self.w13_g_idx_sort_indices,
            sort_indices2=self.w2_g_idx_sort_indices,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            input_dtype=self.input_dtype,
            is_k_full=self.is_k_full,
            clamp_limit=self.gemm1_clamp_limit,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
        )


# --- chi reference-order routed experts (CHI_MOE_REFERENCE_ORDER=on) ---------
# Follows DeepSeek-V4 `inference/model.py` `Expert.forward` / `MoE.forward` as
# closely as a BF16-only backend allows (FP8 GEMMs stay BF16 + FP8 fake quant):
#   X -> FP8 E4M3 fake quant (exact act_quant, one Triton kernel);
#   W13 (Marlin, FP32 accumulate) -> BF16 -> FP32; clamp; silu(gate) * up;
#   * routing weight (FP32, before W2); -> BF16; FP8 E4M3 fake quant (128,
#   ue8m0); W2 (Marlin, no routing weight) -> BF16 per expert; FP32 sum over
#   experts in ascending expert id, like `y[idx] += expert(...)`. The FP32 sum
#   is returned; the runner reduces it across TP in FP32, adds shared in FP32
#   and rounds to BF16 once. Remaining unavoidable difference: under TP each
#   rank's W2 partial is rounded to BF16 before the cross-rank FP32 sum, where
#   the reference rounds a whole expert's output once.
_CHI_MOE_REFERENCE_ORDER = os.environ.get("CHI_MOE_REFERENCE_ORDER", "off") == "on"

from vllm.triton_utils import tl, triton  # noqa: E402


@triton.jit
def _chi_bf16_rne_bits(x):
    # FP32 -> BF16 bits, round-to-nearest-even, explicit (also under interpreter).
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return tl.where(x != x, 0x7FC0, rounded).to(tl.uint16)


@triton.jit
def _chi_pow2(e):
    # 2**e as FP32 for -126 <= e <= 127, built from bits (exact).
    return ((e + 127).to(tl.uint32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _chi_fq_e4m3_block(x):
    """act_quant(block 128, round_scale) then dequantize; x: 128 exact BF16 values in FP32.

    s = 2**ceil(log2(max(amax, 1e-4) / 448)) from the bits (fast_log2_ceil),
    E4M3 round-to-nearest-even with 3 mantissa bits (step 2**-9 below 2**-6).
    Every step is exact, so the result is bit-identical to the reference.
    """
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    s_bits = tl.div_rn(amax, 448.0).to(tl.uint32, bitcast=True)
    e_s = ((s_bits >> 23) & 255).to(tl.int32) - 127 + ((s_bits & 0x7FFFFF) != 0).to(tl.int32)
    v = x*_chi_pow2(-e_s)  # exact: power-of-two scale; |v| <= 448
    e_v = ((v.to(tl.uint32, bitcast=True) >> 23) & 255).to(tl.int32) - 127
    q_exp = tl.maximum(e_v, -6) - 3
    t = v*_chi_pow2(-q_exp)  # |t| <= 16, exact
    r = (t + 12582912.0) - 12582912.0  # 1.5 * 2**23: RNE to an integer
    q = tl.where(r == 0, v*0.0, r*_chi_pow2(q_exp))  # keep the sign of zero
    return q*_chi_pow2(e_s)  # dequantize; exact in BF16


@triton.jit
def _chi_fq_e4m3(X, Y, K: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)*128 + tl.arange(0, 128)
    x = tl.load(X + row*K + cols).to(tl.float32)
    tl.store(Y + row*K + cols, _chi_bf16_rne_bits(_chi_fq_e4m3_block(x)))


@triton.jit
def _chi_swiglu_route_fq(X, RW, Y, N: tl.constexpr, LIMIT: tl.constexpr,
                         HAS_LIMIT: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)*128 + tl.arange(0, 128)
    gate = tl.load(X + row*2*N + cols).to(tl.float32)
    up = tl.load(X + row*2*N + N + cols).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, LIMIT)
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    # (silu(gate) * up) * weight, all FP32, then one RNE to BF16.
    h = tl.div_rn(gate, 1.0 + tl.exp(-gate))*up*tl.load(RW + row)
    # -> BF16, then the W2 input act_quant fake quantization.
    x = (_chi_bf16_rne_bits(h).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    tl.store(Y + row*N + cols, _chi_bf16_rne_bits(_chi_fq_e4m3_block(x)))


@triton.jit
def _chi_sum_experts_fp32(X, ORDER, Y, K: tl.constexpr, TOPK: tl.constexpr,
                          B: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1)*B + tl.arange(0, B)
    mask = cols < K
    acc = tl.full((B,), 0, tl.float32)
    for i in tl.static_range(TOPK):
        slot = tl.load(ORDER + row*TOPK + i)
        acc += tl.load(X + (row*TOPK + slot)*K + cols, mask=mask, other=0).to(tl.float32)
    tl.store(Y + row*K + cols, acc, mask=mask)


def chi_fake_quant_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Exact act_quant fake quantization of BF16 [rows, K] (one Triton kernel)."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.shape[1] % _CHI_FQ_BLOCK == 0
    x = x.contiguous()
    out = torch.empty_like(x)
    _chi_fq_e4m3[(x.shape[0], x.shape[1] // _CHI_FQ_BLOCK)](
        x, out.view(torch.uint16), x.shape[1], num_warps=4)
    return out


def chi_swiglu_route_fq(gate_up: torch.Tensor, topk_weights: torch.Tensor,
                        out: torch.Tensor, clamp_limit: float | None) -> torch.Tensor:
    """BF16 [rows, 2N] + FP32 weights [rows] -> BF16 [rows, N] (FP8 fake-quantized)."""
    rows, n = out.shape
    assert gate_up.dtype == torch.bfloat16 and gate_up.shape == (rows, 2*n)
    assert topk_weights.dtype == torch.float32 and topk_weights.numel() == rows
    assert n % _CHI_FQ_BLOCK == 0, "W2 input width must be a multiple of 128"
    _chi_swiglu_route_fq[(rows, n // _CHI_FQ_BLOCK)](
        gate_up, topk_weights.contiguous(), out.view(torch.uint16), n,
        float(clamp_limit) if clamp_limit is not None else 0.0,
        clamp_limit is not None, num_warps=4)
    return out


def chi_sum_experts_fp32(expert_out: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
    """BF16 [M*topk, K] -> FP32 [M, K], summed in ascending expert id per token."""
    m, topk = topk_ids.shape
    k = expert_out.shape[-1]
    order = torch.argsort(topk_ids, dim=1, stable=True).to(torch.int32).contiguous()
    out = torch.empty((m, k), dtype=torch.float32, device=expert_out.device)
    _chi_sum_experts_fp32[(m, triton.cdiv(k, 1024))](
        expert_out, order, out, k, topk, 1024, num_warps=4)
    return out


def fused_marlin_moe_reference(experts: "MarlinExperts", hidden_states: torch.Tensor,
                               w1: torch.Tensor, w2: torch.Tensor,
                               topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                               global_num_experts: int,
                               expert_map: torch.Tensor | None,
                               apply_router_weight_on_input: bool) -> torch.Tensor:
    """Routed experts in reference order; returns the FP32 top-k sum [M, K]."""
    if _CHI_MOE_ACT_FAKE_QUANT != "e4m3_128_ue8m0":
        raise ValueError("CHI_MOE_REFERENCE_ORDER=on requires "
                         "CHI_MOE_ACT_FAKE_QUANT=e4m3_128_ue8m0")
    if apply_router_weight_on_input or expert_map is not None:
        raise NotImplementedError("reference order supports plain TP only")
    if experts.input_dtype is not None or experts.w1_bias is not None \
            or experts.w2_bias is not None or experts.w13_g_idx is not None:
        raise NotImplementedError("reference order supports bias-free W4A16 Marlin only")
    assert hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16
    M, K = hidden_states.shape
    topk = topk_ids.shape[1]
    E = w1.shape[0]
    N = marlin_moe_intermediate_size(w1, w2)
    quant_type = ScalarType.from_id(experts.quant_type_id)
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_size_m, global_num_experts, expert_map,
        ignore_invalid_experts=True)
    workspace = marlin_make_workspace_new(hidden_states.device, 4)
    gate_up = torch.empty((M * topk, 2 * N), device=hidden_states.device,
                          dtype=torch.bfloat16)
    common = dict(workspace=workspace, sorted_token_ids=sorted_token_ids,
                  expert_ids=expert_ids, num_tokens_past_padded=num_tokens_post_padded,
                  topk_weights=topk_weights, moe_block_size=block_size_m,
                  mul_topk_weights=False, b_q_type=quant_type,
                  is_k_full=experts.is_k_full, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    gate_up = ops.moe_wna16_marlin_gemm(
        chi_fake_quant_e4m3(hidden_states), gate_up, w1, None, experts.w1_scale,
        None, experts.g1_alphas, experts.w1_zp, None, None,
        top_k=topk, size_m=M, size_n=2 * N, size_k=K, **common)
    w2_input = torch.empty((M * topk, N), device=hidden_states.device,
                           dtype=torch.bfloat16)
    chi_swiglu_route_fq(gate_up, topk_weights.reshape(-1), w2_input,
                        experts.gemm1_clamp_limit)
    expert_out = torch.empty((M * topk, K), device=hidden_states.device,
                             dtype=torch.bfloat16)
    expert_out = ops.moe_wna16_marlin_gemm(
        w2_input, expert_out, w2, None, experts.w2_scale,
        None, experts.g2_alphas, experts.w2_zp, None, None,
        top_k=1, size_m=M * topk, size_n=K, size_k=N, **common)
    return chi_sum_experts_fp32(expert_out, topk_ids)
