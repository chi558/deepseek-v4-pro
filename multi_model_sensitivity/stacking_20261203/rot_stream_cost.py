"""What a really fused rotation costs outside the quantized experts: the residual stream is stored in BF16
in the rotated basis. Measured on the original model: h -> R^T bf16(R h), then the change of the
normalised stream g*h/rms(h) that every module reads (median token, relative L2), per layer."""
import argparse,gc,json,os,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
from adapters import Adapter
from full_model2 import Rotation,save,norm_gain
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--kinds',nargs='+',default=['hmax','q','qk4','s128']);a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    adapter=Adapter(a.model);H=adapter.config.hidden_size;stats=torch.load(ROOT/'results'/'stream_stats'/f'{a.model}.pt');rots={k:Rotation(k,H,stats=stats) for k in a.kinds}
    evals=json.loads((ROOT/'inputs'/f'{a.model}_eval.json').read_text())
    ref=[adapter.embed(torch.tensor([r['input_ids']])).cpu() for r in evals];rows=[]
    for index in range(adapter.layers):
        layer=adapter.load_layer(index);g=norm_gain(a.model,layer.input_layernorm)
        norm=lambda h:g*h/h.pow(2).mean(-1,keepdim=True).sqrt()
        info={'layer':index,'gain_min_over_median':float(g.abs().min()/g.abs().median())}
        acc={k:[] for k in rots};peak=[]
        for j in range(len(evals)):
            h=ref[j][0].cuda().float();n0=norm(h);peak.append(float((h.abs().amax(-1)/h.pow(2).mean(-1).sqrt()).median()))
            for k,rot in rots.items():
                hr=rot.inverse(rot.forward(h).bfloat16().float())
                acc[k].append(float(((norm(hr)-n0).norm(dim=-1)/n0.norm(dim=-1)).median()))
            x=ref[j].cuda();pos,pe=adapter.position_embeddings(x);ref[j]=adapter.forward(layer,x,pos,pe).cpu()
        info['peak_over_rms']=statistics.median(peak);info.update({k:statistics.median(v) for k,v in acc.items()})
        rows.append(info);print(json.dumps(info),flush=True);del layer;gc.collect();torch.cuda.empty_cache()
    out=ROOT/'results'/'rot_stream_cost';out.mkdir(parents=True,exist_ok=True)
    save(out/f'{a.model}.json',{'model':a.model,'layers':rows,'median':{k:statistics.median(r[k] for r in rows) for k in rots},'max':{k:max(r[k] for r in rows) for k in rots}})
    print(json.dumps({'model':a.model,'median':{k:statistics.median(r[k] for r in rows) for k in rots},'max':{k:max(r[k] for r in rows) for k in rots}}))
if __name__=='__main__':main()
