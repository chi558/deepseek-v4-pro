"""Fixed-format packing, transforms, and the audited integer FFN evaluation path."""
import ast
import math
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from numerics import quantize_weights, route_metadata, metrics
from quantization.hardware_grouped.kernels import grouped_gemm_hw, quantize_act_hw
from quantization.runtime.routed_w4a8_kernels import swiglu_fp32, weighted_sum_experts

def ste_round(x):return x+(x.round()-x).detach()

def scale_and_exponent(w,group):
    n,k=w.shape[-2:];gn,gk=group
    blocks=w.float().reshape(*w.shape[:-2],n//gn,gn,k//gk,gk)
    peak=blocks.abs().amax((-3,-1))
    fraction,power=torch.frexp(peak)
    ex=power-3+(fraction>7/8).int()
    ex=torch.where(peak==0,-128,ex)
    scale=torch.ldexp(torch.ones_like(peak),torch.where(peak==0,0,ex))
    return scale,ex.to(torch.int8)

def expand_scale(scale,group):
    return scale.repeat_interleave(group[0],-2).repeat_interleave(group[1],-1)

def fake_w(w,group,grad=False):
    # Model the BF16 transformed operand at the HW packing boundary.
    value=w.bfloat16().float()
    scale,_=scale_and_exponent(value,group)
    full=expand_scale(scale,group)
    codes=(ste_round if grad else torch.round)(value/full).clamp(-7,7)
    return codes*full

def fake_a(x,grad=False):
    value=x.bfloat16().float();b=value.reshape(*value.shape[:-1],-1,128)
    peak=b.abs().amax(-1,keepdim=True)
    fraction,power=torch.frexp(peak)
    exponent=power-7+(fraction>127/128).int()
    scale=torch.ldexp(torch.ones_like(peak),torch.where(peak==0,0,exponent))
    return (((ste_round if grad else torch.round)(b/scale).clamp(-127,127))*scale).reshape_as(value)

def pack_codes(codes,exponents):
    assert codes.dtype==torch.int8 and exponents.dtype==torch.int8
    assert int(codes.min())>=-7 and int(codes.max())<=7
    u=codes.view(torch.uint8)&15
    return (u[...,0::2]|(u[...,1::2]<<4)).contiguous(),exponents.contiguous()

@torch.no_grad()
def quantize_mse_pot(weight,group):
    w=weight.bfloat16().float();n,k=w.shape[-2:];gn,gk=group
    blocks=w.reshape(*w.shape[:-2],n//gn,gn,k//gk,gk)
    scale,ex=scale_and_exponent(w,group)
    best=torch.full_like(scale,float('inf'));selected=scale.clone();selected_ex=ex.clone()
    for shift in [0,-1,-2]:
        s=scale*(2.**shift)
        q=(blocks/s[...,None,:,None]).round().clamp(-7,7)*s[...,None,:,None]
        loss=(q-blocks).square().sum((-3,-1))
        improve=loss<best;best=torch.minimum(best,loss)
        selected=torch.where(improve,s,selected)
        selected_ex=torch.where(improve & (ex!=-128),ex+shift,selected_ex)
    codes=(w/expand_scale(selected,group)).round().clamp(-7,7).to(torch.int8)
    return pack_codes(codes,selected_ex)

def hadamard_matrix(n,device='cuda'):
    h=torch.ones(1,1,device=device)
    while h.shape[0]<n:h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
    return h/math.sqrt(n)

class Transform:
    def __init__(self,kind='identity',value=None):self.kind,self.value=kind,value
    def weight(self,w,expert=None):
        if self.kind=='identity':return w.float()
        if self.kind=='scale':
            s=self.value[expert] if self.value.ndim==2 and expert is not None else self.value
            return w.float()*s
        if self.kind=='block':
            b=self.value.shape[-1]
            return torch.einsum('...gb,gbc->...gc',w.float().reshape(*w.shape[:-1],w.shape[-1]//b,b),self.value).reshape_as(w)
        if self.kind=='flat':return self.value(w.float(),inv_t=True)
        raise ValueError(self.kind)
    def activation(self,x,expert=None,ids=None):
        if self.kind=='scale':
            if self.value.ndim==1:s=self.value
            elif expert is not None:s=self.value[expert]
            else:s=self.value[ids.reshape(-1)]
            return x.float()/s
        if self.kind=='flat':return self.value(x.float())
        return self.weight(x)
    def state(self):
        if isinstance(self.value,nn.Module):return {'kind':self.kind,'state':{k:v.cpu() for k,v in self.value.state_dict().items()}}
        return {'kind':self.kind,'value':self.value.detach().cpu() if self.value is not None else None}

def block_rotation(width,block,seed,random_sign=True):
    gen=torch.Generator().manual_seed(seed)
    signs=((torch.randint(0,2,(width,),generator=gen)*2-1).float().cuda()
           if random_sign else torch.ones(width,device='cuda'))
    matrix=signs.reshape(-1,block,1)*hadamard_matrix(block)[None]
    return Transform('block',matrix)

@torch.no_grad()
def transformed_prepare(w13,w2,t13,t2):
    parts=[]
    for w,t,g in [(w13,t13,(64,128)),(w2,t2,(128,64))]:
        packed=[];exps=[]
        for e in range(len(w)):
            q,ex=quantize_weights(t.weight(w[e],e).bfloat16()[None],g)
            packed.append(q);exps.append(ex)
        parts.append((torch.cat(packed),torch.cat(exps)))
    return tuple(parts)

@torch.no_grad()
def integer_ffn(x,ids,weights,prepared,t13=None,t2=None):
    t13=t13 or Transform();t2=t2 or Transform()
    x=x.contiguous();ids=ids.contiguous();weights=weights.float().contiguous()
    topk=ids.shape[-1];meta=route_metadata(ids)
    if t13.kind=='scale' and t13.value.ndim==2:
        entry=t13.activation(x.repeat_interleave(topk,0),ids=ids).bfloat16().contiguous()
        divisor=1
    else:entry=t13.activation(x).bfloat16().contiguous();divisor=topk
    a,ea,_=quantize_act_hw(entry)
    (p13,e13),(p2,e2)=prepared
    gu=grouped_gemm_hw(a,ea,p13,e13,*meta,ids.numel(),divisor,group=(64,128),split_k='auto').output
    hidden=swiglu_fp32(gu,float('inf'))
    hidden=t2.activation(hidden,ids=ids).bfloat16().contiguous()
    a,ea,_=quantize_act_hw(hidden)
    down=grouped_gemm_hw(a,ea,p2,e2,*meta,ids.numel(),1,group=(128,64),split_k='auto').output
    return weighted_sum_experts(down,weights,topk)

def expert_hidden(x,w13):
    gu=F.linear(x.bfloat16(),w13.bfloat16()).float();g,u=gu.chunk(2,-1)
    return (F.silu(g)*u).bfloat16().float()

def fake_expert(x,w13,w2,t13,t2,expert,grad=False):
    a=fake_a(t13.activation(x,expert),grad)
    q13=fake_w(t13.weight(w13,expert),(64,128),grad)
    gu=F.linear(a,q13).bfloat16().float();g,u=gu.chunk(2,-1)
    h=(F.silu(g)*u).bfloat16().float()
    h=fake_a(t2.activation(h,expert),grad)
    q2=fake_w(t2.weight(w2,expert),(128,64),grad)
    return F.linear(h,q2).bfloat16().float()

def calibration_samples(records,count,max_tokens=256,split='train'):
    """Only train split; deterministic bounded routed tokens per expert."""
    x=torch.cat([r['x'] for r in records if r['split']==split])
    ids=torch.cat([r['ids'] for r in records if r['split']==split])
    weights=torch.cat([r['weights'] for r in records if r['split']==split])
    out=[];counts=[]
    for e in range(count):
        rows,slots=torch.where(ids==e);counts.append(len(rows))
        if len(rows)>max_tokens:
            ix=torch.linspace(0,len(rows)-1,max_tokens).long();rows,slots=rows[ix],slots[ix]
        out.append((x[rows].cuda().float(),weights[rows,slots].cuda().float()))
    return out,counts

def evaluation_metrics(reference,candidate):
    obj=metrics(reference,candidate)
    r=reference.float();q=candidate.float()
    rel=(q-r).norm(dim=-1)/r.norm(dim=-1).clamp_min(1e-30)
    obj['token_rel_l2_mean']=rel.mean().item()
    return obj
