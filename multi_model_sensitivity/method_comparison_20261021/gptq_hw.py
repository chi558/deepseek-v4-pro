"""Batched full-Hessian GPTQ with target PoT block quantizers.

Algorithm follows IST-DASLab/gptq fasterquant: Cholesky inverse, ordered-column
error feedback, and cross-block updates. The inner ordered-column loop is fused
in Triton, while experts and output row blocks run independently in parallel.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from core import scale_and_exponent,pack_codes

@triton.jit
def _block(W,H,Q,ERR,S,START,N:tl.constexpr,K:tl.constexpr,
           GN:tl.constexpr,BK:tl.constexpr):
    r=tl.program_id(0)*GN+tl.arange(0,GN)
    c=tl.arange(0,BK)
    b=tl.program_id(1)
    values=tl.load(W+b*N*K+r[:,None]*K+START+c[None,:])
    scale=tl.load(S+b*(N//GN)+tl.program_id(0))
    for j in range(BK):
        w=tl.sum(tl.where(c[None,:]==j,values,0.),1)
        d=tl.load(H+b*K*K+(START+j)*K+START+j)
        code=tl.minimum(tl.maximum(libdevice.nearbyint(tl.div_rn(w,scale)),-7.),7.)
        error=tl.div_rn(w-code*scale,d)
        tl.store(Q+b*N*K+r*K+START+j,code.to(tl.int8))
        tl.store(ERR+b*N*BK+r*BK+j,error)
        h=tl.load(H+b*K*K+(START+j)*K+START+c)
        values=values-tl.where(c[None,:]>=j,error[:,None]*h[None,:],0.)

@torch.no_grad()
def quantize(weight,x,group,affinity=None,mse_scale=False):
    """weight B,N,K; x B,T,K; zero padding permitted; optional sqrt affinity."""
    w=weight.float().clone();b,n,k=w.shape;gn,bk=group
    x=x.float()
    if affinity is not None:x=x*affinity.clamp_min(0).sqrt()[...,None]
    x=x*(2.**.5)
    h=x.transpose(1,2)@x
    diag=torch.arange(k,device=w.device)
    dead=h[:,diag,diag]==0
    h[:,diag,diag]=torch.where(dead,1.,h[:,diag,diag])
    w.masked_fill_(dead[:,None,:],0)
    damping=.01*h[:,diag,diag].mean(-1)
    adjusted=h.clone();adjusted[:,diag,diag]+=damping[:,None]
    chol=torch.linalg.cholesky(adjusted)
    hinv=torch.linalg.cholesky(torch.cholesky_inverse(chol),upper=True).contiguous()
    del h,adjusted,chol
    codes=torch.empty_like(w,dtype=torch.int8)
    exps=torch.empty((b,n//gn,k//bk),device=w.device,dtype=torch.int8)
    err=torch.empty((b,n,bk),device=w.device,dtype=torch.float32)
    for start in range(0,k,bk):
        part=w[:,:,start:start+bk]
        scales,ex=scale_and_exponent(part,group)
        if mse_scale:
            blocks=part.reshape(b,n//gn,gn,1,bk)
            best=torch.full_like(scales,float('inf'))
            selected=scales.clone();selected_ex=ex.clone()
            for shift in [0,-1,-2]:
                ss=scales*(2.**shift)
                qq=(blocks/ss[:,:,None,:,None]).round().clamp(-7,7)*ss[:,:,None,:,None]
                loss=(qq-blocks).square().sum((2,4))
                improve=loss<best;best=torch.minimum(best,loss)
                selected=torch.where(improve,ss,selected)
                selected_ex=torch.where(improve & (ex!=-128),ex+shift,selected_ex)
            scales,ex=selected,selected_ex
        exps[:,:,start//bk]=ex[:,:,0]
        _block[(n//gn,b)](w,hinv,codes,err,scales.contiguous(),start,n,k,gn,bk,
                         num_warps=8,enable_fp_fusion=False)
        end=start+bk
        if end<k:w[:,:,end:]-=err@hinv[:,start:end,end:]
    return pack_codes(codes,exps)
