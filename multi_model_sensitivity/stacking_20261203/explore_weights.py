"""Weight-domain exploration: how much do foldable hidden permutation / up-down scaling help?"""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
link=Path(sys.prefix)/'cuda-driver-link'
if link.exists():os.environ.setdefault('TRITON_LIBCUDA_PATH',str(link))
import torch
torch.cuda.set_per_process_memory_fraction(12/40)
from adapters import Adapter
from core import scale_and_exponent,expand_scale

def qerr(w,group,mse):
    w=w.bfloat16().float();s,_=scale_and_exponent(w,group)
    best=None
    for shift in ([0,-1,-2] if mse else [0]):
        f=expand_scale(s*2.**shift,group)
        e=((w/f).round().clamp(-7,7)*f-w).square()
        n,k=w.shape[-2:];gn,gk=group
        be=e.reshape(*w.shape[:-2],n//gn,gn,k//gk,gk).sum((-3,-1))
        best=be if best is None else torch.minimum(best,be)
    return (best.sum((-2,-1))/w.square().sum((-2,-1)))  # per expert relative MSE

@torch.no_grad()
def main(layer_index):
    a=Adapter('glm');layer=a.load_layer(layer_index);w13,w2=a.expert_weights(a.moe(layer))
    w13=w13.float();w2=w2.float();I=w2.shape[-1]
    g,u=w13[:,:I],w13[:,I:]
    def report(name,g,u,d):
        out=[]
        for mse in (False,True):
            eg=qerr(g,(64,128),mse);eu=qerr(u,(64,128),mse);ed=qerr(d,(128,64),mse)
            out.append(f'gate {eg.mean():.4f} up {eu.mean():.4f} down {ed.mean():.4f}')
        print(f'L{layer_index} {name:28s} absmax: {out[0]} | mse: {out[1]}',flush=True)
    report('identity',g,u,w2)
    gn=g.norm(dim=-1);un=u.norm(dim=-1);dn=w2.norm(dim=-2)
    gm=g.abs().amax(-1);um=u.abs().amax(-1);dm=w2.abs().amax(-2)
    print('row-norm spread (p95/p5) gate %.2f up %.2f down %.2f'%tuple(float((torch.quantile(x,.95,dim=-1)/torch.quantile(x,.05,dim=-1)).mean()) for x in (gn,un,dn)))
    print('corr(log gn,log un) %.3f corr(log gn,log dn) %.3f corr(log un,log dn) %.3f'%tuple(
        float(torch.stack([torch.corrcoef(torch.stack([x[e].log(),y[e].log()]))[0,1] for e in range(len(x))]).mean()) for x,y in ((gn,un),(gn,dn),(un,dn))))
    def apply(perm,s):
        gi=torch.gather(g,1,perm[:,:,None].expand_as(g))
        ui=torch.gather(u*s[:,:,None],1,perm[:,:,None].expand_as(u))
        di=torch.gather(w2/s[:,None,:],2,perm[:,None,:].expand_as(w2))
        return gi,ui,di
    one=torch.ones_like(gn);ident=torch.arange(I,device='cuda')[None].expand(len(g),-1)
    for name,key in [('perm:gate-norm',gn),('perm:up-norm',un),('perm:down-norm',dn),('perm:g*u*d',gn*un*dn),('perm:gate-max',gm)]:
        report(name,*apply(key.argsort(-1),one))
    # equalize up to gate norms, then sort by gate
    s=gn/un;report('eq u=g, perm gate',*apply(gn.argsort(-1),s))
    s=(dn/un).sqrt();report('eq u=d (cle), no perm',*apply(ident,s))
    report('eq u=d (cle), perm u*d',*apply((un*dn).argsort(-1),s))
    report('eq u=d, perm gate',*apply(gn.argsort(-1),s))
    # make all three sortable: up := gate norm; down unsorted -> also try flatten up rows (s=1/un) 
    s=1/un;report('eq u=1 (flat up), perm gate',*apply(gn.argsort(-1),s))
    s=dn;report('eq d=1 (flat down), perm gate',*apply(gn.argsort(-1),s))
    s=dn;report('eq d=1 (flat down), perm up*d',*apply((un*dn).argsort(-1),s))
    # power-of-two-only scaling keeps BF16 weights exact
    s=torch.exp2(torch.log2(dn).round());report('eq d=1 pow2, perm gate',*apply(gn.argsort(-1),s))
for L in (15,1):main(L)
