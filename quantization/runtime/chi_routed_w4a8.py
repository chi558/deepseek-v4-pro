"""W4A8 hw: hardware-arithmetic GEMMs, FP32 SwiGLU, BF16 router input, no output quant."""
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.utils import set_weight_attrs
from routed_w4a8_kernels import quantize_act_hw,grouped_gemm_hw,swiglu_fp32,weighted_sum_experts

logger=init_logger(__name__)

FORMAT='chi_routed_w4a8_hw_v1'
# Weight blocks (N x K), also the GEMM tiles: W1/W3 one block per activation group.
W13_GROUP=(64,128)
W2_GROUP=(128,64)

class RoutedW4A8MoEMethod(FusedMoEMethodBase):
    # Runner must reduce the routed sum and the shared branch separately
    # (one stacked all-reduce) and add shared only after the routed transform.
    chi_routed_separate_tp_reduce=True

    def __init__(self,moe,spec):
        super().__init__(moe)
        if spec.get('format')!=FORMAT:
            raise ValueError('Unrecognized W4A8 checkpoint format; old FP32-scale checkpoints are incompatible')
        if spec.get('weight_groups')!={'w1':list(W13_GROUP),'w3':list(W13_GROUP),'w2':list(W2_GROUP)}:
            raise ValueError('Wrong weight groups')
        if (spec.get('activation_group')!=128 or spec.get('weight_range')!=[-7,7]
                or spec.get('scale_dtype')!='ue8m0' or spec.get('zero_group_scale_code')!=0):
            raise ValueError('Wrong quantization convention')
        gemm=spec.get('gemm',{})
        if gemm!={'arithmetic':'int18_aligned_int41_int48','right_shift':'arithmetic',
                  'group_output_blocks':1,'output':'bfloat16'}:
            raise ValueError('Unexpected hardware GEMM settings')
        if spec.get('swiglu_compute')!='float32' or spec.get('router_weight_input')!='bfloat16':
            raise ValueError('Expected FP32 SwiGLU and BF16 router-weight input')
        if spec.get('output_fake_quant',{}).get('enabled',False):
            raise ValueError('This profile has no expert-output fake quantization')
        pc=moe.moe_parallel_config
        if pc.use_ep or moe.dp_size!=1 or moe.pcp_size!=1 or moe.is_sequence_parallel:
            raise NotImplementedError('This implementation supports ordinary TP/PP only')
        if moe.has_bias or not moe.is_act_and_mul:
            raise NotImplementedError('This implementation supports bias-free SwiGLU experts')

    @property
    def skip_forward_padding(self): return True

    def maybe_roundup_sizes(self,hidden_size,intermediate_size_per_partition,act_dtype,moe_parallel_config):
        # Weight blocks must not straddle the gate/up boundary or a TP shard.
        if hidden_size%128 or intermediate_size_per_partition%128:
            raise ValueError('TP shard cuts an activation or weight quantization group')
        return hidden_size,intermediate_size_per_partition

    def create_weights(self,layer,num_experts,hidden_size,intermediate_size_per_partition,
                       params_dtype,**extra_weight_attrs):
        h=hidden_size; i=intermediate_size_per_partition; e=num_experts
        # *_weight_scale load the checkpoint's UE8M0 bytes (u -> 2**(u-127)), one per
        # weight block; the V4 loader views F8_E8M0 expert scales as uint8.
        specs={
            'w13_weight':((e,2*i,h//2),torch.uint8),
            'w2_weight':((e,h,i//2),torch.uint8),
            'w13_weight_scale':((e,2*i//W13_GROUP[0],h//W13_GROUP[1]),torch.uint8),
            'w2_weight_scale':((e,h//W2_GROUP[0],i//W2_GROUP[1]),torch.uint8),
        }
        for name,(shape,dtype) in specs.items():
            p=torch.nn.Parameter(torch.empty(shape,dtype=dtype),requires_grad=False)
            layer.register_parameter(name,p)
            set_weight_attrs(p,extra_weight_attrs)
            if 'scale' in name:p.quant_method='block'
        self.local_intermediate=i
        logger.info('CHI W4A8 hw layer=%s E=%d H=%d I_local=%d; aligned-integer GEMM; FP32 SwiGLU; no output quant',
                    layer.layer_name,e,h,i)

    def process_weights_after_loading(self,layer):
        assert layer.w13_weight.dtype==torch.uint8 and layer.w2_weight.dtype==torch.uint8
        # UE8M0 byte u -> the kernel's signed exponent E = u - 127; u = 0 marks an
        # all-zero block (kernel ZERO_GROUP = -128). Done once at load time.
        for name in ('w13_weight_scale','w2_weight_scale'):
            codes=getattr(layer,name)
            if codes.dtype!=torch.uint8:
                raise ValueError('Routed W4A8 weight scales must load as UE8M0 bytes')
            if bool((codes==255).any()):
                raise ValueError('UE8M0 NaN code in routed W4A8 weight scales')
            wide=codes.to(torch.int16)
            exponent=torch.where(wide==0,-128,wide-127).to(torch.int8)
            setattr(layer,name,torch.nn.Parameter(exponent,requires_grad=False))

    def get_fused_moe_quant_config(self,layer):
        # The generic descriptor cannot express INT8 exponents; this method owns them.
        return None

    def maybe_make_prepare_finalize(self,routing_tables=None):
        return None

    def apply(self,layer,x,topk_weights,topk_ids,shared_experts=None,shared_experts_input=None):
        if layer.apply_router_weight_on_input:
            raise ValueError('Requires router multiplication after W2')
        if layer.expert_map is not None:
            raise ValueError('EP expert maps are not supported by this TP profile')
        topk=topk_ids.shape[1]
        chunks=[]
        # Static shape-dependent chunking bounds temporary storage for prefill.
        for start in range(0,x.shape[0],1024):
            xc=x[start:start+1024].contiguous()
            ids=topk_ids[start:start+1024].contiguous()
            weights=topk_weights[start:start+1024].contiguous()
            m=xc.shape[0]; rows=m*topk; bm=16
            sorted_ids,experts,padded=moe_align_block_size(ids,bm,layer.global_num_experts,
                                                         pad_sorted_ids=True)
            # check=False: no host sync, so CUDA graphs stay capturable. A failing
            # GEMM tile is written as NaN; a rejected activation group is zeroed
            # with a status flag, which the NaN mask below turns into NaN too.
            aq,ea,status_x=quantize_act_hw(xc,check=False)
            # split_k='auto' only splits K for decode-sized grids; bit-identical.
            gu=grouped_gemm_hw(aq,ea,layer.w13_weight,layer.w13_weight_scale,
                               sorted_ids,experts,padded,rows,topk,bm,check=False,
                               split_k='auto',group=W13_GROUP).output
            hidden=swiglu_fp32(gu,layer.swiglu_limit)
            hq,eh,status_h=quantize_act_hw(hidden,check=False)
            down=grouped_gemm_hw(hq,eh,layer.w2_weight,layer.w2_weight_scale,
                                 sorted_ids,experts,padded,rows,1,bm,check=False,
                                 split_k='auto',group=W2_GROUP).output
            # down is BF16 [token*topk, hidden_size] with no router weight yet.
            out=weighted_sum_experts(down,weights,topk)
            bad=(status_x!=0).any(dim=1)|(status_h!=0).view(m,-1).any(dim=1)
            chunks.append(out.masked_fill(bad[:,None],float('nan')))
        return chunks[0] if len(chunks)==1 else torch.cat(chunks,dim=0)
