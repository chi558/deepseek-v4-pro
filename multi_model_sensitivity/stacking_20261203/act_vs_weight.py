"""Where does the routed-expert error come from: INT4 weights or INT8 activations?
Layer-local, on the frozen method_comparison captures (held-out math + custom texts), fake-quant path.
Reference is the same path with nothing quantized."""
import argparse,gc,json,os,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
import torch.nn.functional as F
from adapters import Adapter
from core import fake_a,fake_w
from stack import quantize_matrix,G13,G2
MC=ROOT.parent/'method_comparison_20261021'
def dequant(codes,exps,group):
    return codes.float()*torch.ldexp(torch.ones((),device=codes.device),exps.int()).repeat_interleave(group[0],1).repeat_interleave(group[1],2)
def weights(w,group,scale):
    out=torch.empty_like(w,dtype=torch.float32)
    for i in range(0,len(w),8):
        c,e=quantize_matrix(w[i:i+8],None,None,group,{'round':'rtn','scale':scale});out[i:i+8]=dequant(c,e,group)
    return out
def expert(x,w13,w2,qa):
    a=fake_a(x) if qa else x.float()
    g,u=F.linear(a,w13).bfloat16().float().chunk(2,-1);h=(F.silu(g)*u).bfloat16().float()
    return F.linear(fake_a(h) if qa else h,w2).bfloat16().float()
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    adapter=Adapter(a.model);layers=json.loads((MC/'inputs/manifest.json').read_text())['layers'][a.model];rows=[]
    for index in layers:
        cache=torch.load(MC/'captures'/a.model/f'layer_{index:03d}.pt',map_location='cpu',weights_only=True)
        layer=adapter.load_layer(index);w13,w2=adapter.expert_weights(adapter.moe(layer))
        W={'fp':(w13.float(),w2.float())}
        for scale in ('absmax','l3'):W[scale]=(weights(w13,G13,scale),weights(w2,G2,scale))
        assert torch.equal(W['absmax'][0][0],fake_w(w13[0],G13)),'dequantised RTN must equal the reference fake quantiser'
        variants={'A8 only':('fp',True),'W4 only (RTN)':('absmax',False),'W4A8 (RTN)':('absmax',True),'W4 only (RTN+L3)':('l3',False),'W4A8 (RTN+L3)':('l3',True)}
        acc={v:{'routed':[],'decoder':[]} for v in variants}
        for r in cache['samples']:
            if r['split'] not in ('math','custom'):continue
            x=r['x'].cuda();ids=r['ids'].cuda();wt=r['weights'].cuda();H=x.shape[-1]
            outs={v:torch.zeros(len(x),H,device='cuda') for v in ['ref',*variants]}
            for e in ids.unique().tolist():
                tok,slot=torch.where(ids==e);xe=x[tok];we=wt[tok,slot][:,None]
                outs['ref'].index_add_(0,tok,we*expert(xe,*[m[e] for m in W['fp']],False))
                for v,(wk,qa) in variants.items():outs[v].index_add_(0,tok,we*expert(xe,*[m[e] for m in W[wk]],qa))
            base=r['skip'].cuda().float()+r['shared'].cuda().float()
            for v in variants:
                d=outs[v]-outs['ref']
                acc[v]['routed'].append(float((d.norm(dim=-1)/outs['ref'].norm(dim=-1).clamp_min(1e-30)).median()))
                acc[v]['decoder'].append(float((d.norm(dim=-1)/(base+outs['ref']).norm(dim=-1)).median()))
        info={'model':a.model,'layer':index,**{v:{k:statistics.median(x) for k,x in acc[v].items()} for v in variants}}
        rows.append(info);print(json.dumps(info),flush=True);del layer,w13,w2,W,cache;gc.collect();torch.cuda.empty_cache()
    out=ROOT/'results'/'act_vs_weight';out.mkdir(parents=True,exist_ok=True)
    (out/f'{a.model}.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(a.model,{v:round(statistics.median(r[v]['routed'] for r in rows)*100,2) for v in rows[0] if v not in ('model','layer')})
if __name__=='__main__':main()
