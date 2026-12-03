"""Stackable, architecture-preserving fits for the fixed chi_routed_w4a8_hw_v1 format.

Every configuration returns ordinary packed INT4 codes and INT8 exponents for the
unchanged W13 (64x128) / W2 (128x64) block layout. No online transform, no extra
operator, no change to the activation quantizer. Components that can be stacked:

  scale   : 'absmax' | 'mse' | 'l3' | 'l4' | 'hess'   power-of-two exponent offset in {0,-1,-2}
  round   : 'rtn' | 'gptq'              GPTQ = full-Hessian error feedback
  damp    : GPTQ diagonal damping fraction
  act_hess: build the Hessian from A8-quantized inputs (what the kernel sees)
  asym    : ridge fraction or None; least-squares pre-correction so the quantized
            path on quantized inputs matches the original path on original inputs
  affinity: MoEQuant AGQ sqrt(router weight) Hessian weighting
  refine  : None | steps; joint learned rounding of W13+W2 on the full expert output
"""
import math
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
from numerics import route_metadata
from core import (scale_and_exponent,expand_scale,pack_codes,fake_a,ste_round,expert_hidden,
                  grouped_gemm_hw,quantize_act_hw,swiglu_fp32)
from gptq_hw import _block
from learned import load_module

G13,G2=(64,128),(128,64)
OFFSETS=(0,-1,-2)

def unpack_codes(packed):
    lo=(packed&15).to(torch.int8);hi=(packed>>4).to(torch.int8)
    lo=torch.where(lo>7,lo-16,lo);hi=torch.where(hi>7,hi-16,hi)
    return torch.stack((lo,hi),-1).reshape(*packed.shape[:-1],packed.shape[-1]*2)

def choose_scale(part,group,metric,hbb=None):
    """part B,N,GK (one K block). Returns per-(row block) scale B,N//gn,1 and exponent."""
    b,n,bk=part.shape;gn=group[0]
    scale,ex=scale_and_exponent(part,group)
    if metric=='absmax':return scale,ex
    blocks=part.reshape(b,n//gn,gn,bk)
    best=torch.full_like(scale,float('inf'));sel=scale.clone();sel_ex=ex.clone()
    for shift in OFFSETS:
        ss=scale*(2.**shift)
        delta=(blocks/ss[:,:,:,None]).round().clamp(-7,7)*ss[:,:,:,None]-blocks
        if metric=='mse':loss=delta.square().sum((2,3))
        elif metric=='l4':loss=delta.pow(4).sum((2,3))   # penalises clipping of the largest weights
        elif metric=='l3':loss=delta.abs().pow(3).sum((2,3))
        else:loss=((delta@hbb[:,None])*delta).sum((2,3))   # tr(d H_bb d^T), block-diagonal H
        loss=loss[:,:,None];improve=loss<best;best=torch.minimum(best,loss)
        sel=torch.where(improve,ss,sel);sel_ex=torch.where(improve&(ex!=-128),ex+shift,sel_ex)
    return sel,sel_ex

@torch.no_grad()
def quantize_matrix(weight,x_ref,x_q,group,cfg,affinity=None):
    """weight B,N,K (BF16 operand values); x_ref/x_q B,T,K zero padded. -> packed, exps."""
    w=weight.bfloat16().float().clone();b,n,k=w.shape;gn,bk=group
    data=cfg['round']=='gptq' or cfg['scale']=='hess' or cfg.get('asym') is not None
    h=None
    if data:
        xq=x_q.float()
        if affinity is not None and cfg.get('affinity'):
            root=affinity.clamp_min(0).sqrt()[...,None];xq=xq*root;x_ref=x_ref.float()*root
        h=2*xq.transpose(1,2)@xq
        diag=torch.arange(k,device=w.device)
        if cfg.get('asym') is not None:
            # argmin_V ||X W^T - Xq V^T||^2 + ridge ||V - W||^2  (ridge keeps V near W
            # when an expert has fewer calibration tokens than columns).
            lam=cfg['asym']*h[:,diag,diag].mean(-1)
            a=h.clone();a[:,diag,diag]+=lam[:,None]+1e-6
            rhs=2*xq.transpose(1,2)@((x_ref.float()-xq)@w.transpose(1,2))   # K,N
            w=w+torch.linalg.solve(a,rhs).transpose(1,2)
            del a,rhs
    codes=torch.empty((b,n,k),device=w.device,dtype=torch.int8)
    exps=torch.empty((b,n//gn,k//bk),device=w.device,dtype=torch.int8)
    if cfg['round']=='rtn':
        for start in range(0,k,bk):
            part=w[:,:,start:start+bk]
            hbb=h[:,start:start+bk,start:start+bk] if cfg['scale']=='hess' else None
            s,ex=choose_scale(part,group,cfg['scale'],hbb)
            codes[:,:,start:start+bk]=(part/s.repeat_interleave(gn,1)).round().clamp(-7,7).to(torch.int8)
            exps[:,:,start//bk]=ex[:,:,0]
        return codes,exps
    dead=h[:,diag,diag]==0
    h[:,diag,diag]=torch.where(dead,1.,h[:,diag,diag])
    w.masked_fill_(dead[:,None,:],0)
    adjusted=h.clone();adjusted[:,diag,diag]+=(cfg.get('damp',.01)*h[:,diag,diag].mean(-1))[:,None]
    hinv=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(adjusted)),upper=True).contiguous()
    del adjusted
    err=torch.empty((b,n,bk),device=w.device,dtype=torch.float32)
    for start in range(0,k,bk):
        part=w[:,:,start:start+bk]
        hbb=h[:,start:start+bk,start:start+bk] if cfg['scale']=='hess' else None
        s,ex=choose_scale(part,group,cfg['scale'],hbb)
        exps[:,:,start//bk]=ex[:,:,0]
        _block[(n//gn,b)](w,hinv,codes,err,s.contiguous(),start,n,k,gn,bk,num_warps=8,enable_fp_fusion=False)
        end=start+bk
        if end<k:w[:,:,end:]-=err@hinv[:,start:end,end:]
    return codes,exps

def pad(tensors,width):
    length=max(1,max(len(t) for t in tensors))
    out=torch.zeros(len(tensors),length,width,device='cuda')
    for i,t in enumerate(tensors):out[i,:len(t)]=t
    return out

@torch.no_grad()
def quantized_hidden(x,packed,exps):
    """Hidden activations produced by the real integer W13 kernel for one expert."""
    a,ea,_=quantize_act_hw(x.bfloat16().contiguous())
    # Same metadata route_metadata() builds for a single expert, without the host loop.
    n=len(x);blocks=-(-n//16)
    rows=torch.full((blocks*16,),n,device='cuda',dtype=torch.int32);rows[:n]=torch.arange(n,device='cuda',dtype=torch.int32)
    meta=(rows,torch.zeros(blocks,device='cuda',dtype=torch.int32),torch.tensor([blocks*16],device='cuda',dtype=torch.int32))
    gu=grouped_gemm_hw(a,ea,packed[None],exps[None],*meta,n,1,group=G13,split_k='auto').output
    return swiglu_fp32(gu,float('inf')).float()

def native_target(x,w13,w2):
    gu=F.linear(x.bfloat16(),w13.bfloat16()).chunk(2,-1)
    return F.linear(F.silu(gu[0])*gu[1],w2.bfloat16()).float()

def fake_forward(x,q13,q2,grad=False):
    gu=F.linear(fake_a(x),q13).bfloat16().float();g,u=gu.chunk(2,-1)
    hidden=(F.silu(g)*u).bfloat16().float()
    return F.linear(fake_a(hidden,grad),q2).bfloat16().float()

def refine_expert(w13,w2,c13,e13,c2,e2,x,vx,steps):
    """Joint learned rounding started from existing codes; validation picks the step."""
    SignSGD=load_module('_upstream_sign_sgd',ROOT.parent/'method_comparison_20261021/reference/autoround/auto_round/algorithms/quantization/sign_round/sign_sgd.py').SignSGD
    def setup(w,c,e,group):
        s=expand_scale(torch.ldexp(torch.ones_like(e,dtype=torch.float32),torch.where(e==-128,0,e.int())),group)
        # Position inside the rounding cell: original weight, kept within the cell of the given code.
        base=c.float()+(w.bfloat16().float()/s-c.float()).clamp(-.45,.45)
        return base,s
    b13,s13=setup(w13,c13,e13,G13);b2,s2=setup(w2,c2,e2,G2)
    with torch.no_grad():target=native_target(x,w13,w2);vt=native_target(vx,w13,w2)
    lr0=1/steps
    with torch.enable_grad():
        v13=nn.Parameter(torch.zeros_like(b13));v2=nn.Parameter(torch.zeros_like(b2))
        opt=SignSGD([v13,v2],lr=lr0)
        best=float('inf');best_v=None;best_step=0;first=None
        for step in range(steps+1):
            if step%8==0:
                with torch.no_grad():
                    pred=fake_forward(vx,(b13+v13).round().clamp(-7,7)*s13,(b2+v2).round().clamp(-7,7)*s2)
                    error=float((pred-vt).square().mean()/vt.square().mean().clamp_min(1e-20))
                    if first is None:first=error
                    if error<best:best,best_v,best_step=error,(v13.detach().clone(),v2.detach().clone()),step
            if step==steps:break
            ix=(torch.arange(min(128,len(x)),device='cuda')+step*128)%len(x)
            pred=fake_forward(x[ix],ste_round(b13+v13).clamp(-7,7)*s13,ste_round(b2+v2).clamp(-7,7)*s2,grad=True)
            loss=(pred-target[ix]).square().mean()/target[ix].square().mean().clamp_min(1e-20)
            opt.zero_grad();loss.backward()
            opt.param_groups[0]['lr']=lr0*(.5+.5*math.cos(math.pi*step/steps))
            opt.step()
            with torch.no_grad():v13.clamp_(-.5,.5);v2.clamp_(-.5,.5)
    q13=(b13+best_v[0]).round().clamp(-7,7).to(torch.int8);q2=(b2+best_v[1]).round().clamp(-7,7).to(torch.int8)
    return q13,q2,{'step':best_step,'before':first,'after':best,
                   'flipped':float(((q13!=c13).float().mean()+(q2!=c2).float().mean())/2)}

@torch.no_grad()
def fit(cfg,w13,w2,cal,validation=None,progress=None):
    """cal: list per expert of (x [T,H] float, affinity [T]). Returns prepared, audit."""
    n=len(w13);data=cfg['round']=='gptq' or cfg['scale']=='hess' or cfg.get('asym') is not None
    batch=4 if max(w13.shape[-1],w2.shape[-1])>4096 else 8
    out13=[];out2=[];fallback=[];refined=[]
    for begin in range(0,n,batch):
        end=min(begin+batch,n)
        # Calibration tensors may live on the CPU; only one expert batch is on the GPU at a time.
        xs=[cal[e][0].cuda().float() for e in range(begin,end)];aff=[cal[e][1].cuda().float() for e in range(begin,end)]
        empty=[len(x)==0 for x in xs]
        if data:
            xr=pad([x.bfloat16().float() for x in xs],w13.shape[-1])
            xq=pad([fake_a(x) if cfg.get('act_hess') else x.bfloat16().float() for x in xs],w13.shape[-1])
            af=pad([a[:,None] for a in aff],1)[...,0]
        else:xr=xq=af=None
        c13,e13=quantize_matrix(w13[begin:end],xr,xq,G13,cfg,af)
        for i,flag in enumerate(empty):
            if flag and data:   # no calibration tokens: weight-only fallback
                fb={'round':'rtn','scale':cfg['scale'] if cfg['scale']!='hess' else 'mse'}
                c13[i:i+1],e13[i:i+1]=quantize_matrix(w13[begin+i:begin+i+1],None,None,G13,fb);fallback.append(begin+i)
        p13,_=pack_codes(c13,e13)
        if data:
            href=[expert_hidden(x,w13[begin+i]) if len(x) else x.new_zeros(0,w2.shape[-1]) for i,x in enumerate(xs)]
            hq=[quantized_hidden(x,p13[i],e13[i]) if len(x) else x.new_zeros(0,w2.shape[-1]) for i,x in enumerate(xs)]
            xr=pad(href,w2.shape[-1])
            xq=pad([fake_a(h) if cfg.get('act_hess') and len(h) else h.bfloat16().float() for h in hq],w2.shape[-1])
        c2,e2=quantize_matrix(w2[begin:end],xr,xq,G2,cfg,af)
        for i,flag in enumerate(empty):
            if flag and data:
                fb={'round':'rtn','scale':cfg['scale'] if cfg['scale']!='hess' else 'mse'}
                c2[i:i+1],e2[i:i+1]=quantize_matrix(w2[begin+i:begin+i+1],None,None,G2,fb)
        if cfg.get('refine'):
            for i,x in enumerate(xs):
                e=begin+i
                if len(x)<32:continue
                vx=validation[e][0].cuda().float() if validation is not None and len(validation[e][0])>=8 else x[-max(8,len(x)//5):]
                q13,q2,info=refine_expert(w13[e],w2[e],c13[i],e13[i],c2[i],e2[i],x,vx,cfg['refine'])
                c13[i],c2[i]=q13,q2;refined.append(info)
        out13.append(pack_codes(c13,e13));out2.append(pack_codes(c2,e2))
        if progress:progress(expert=end,experts=n)
        del xr,xq,xs,aff
    prepared=tuple((torch.cat([p for p,e in parts]),torch.cat([e for p,e in parts])) for parts in (out13,out2))
    audit={'config':cfg,'fallback_experts':fallback}
    if refined:
        audit['refine']={'experts':len(refined),'kept_step0':sum(r['step']==0 for r in refined),
            'validation_before':sum(r['before'] for r in refined)/len(refined),
            'validation_after':sum(r['after'] for r in refined)/len(refined),
            'codes_flipped':sum(r['flipped'] for r in refined)/len(refined)}
    return prepared,audit
