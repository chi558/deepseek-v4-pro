"""Statistics of the normalised stream x_hat (= MoE input before the norm gain) on calibration texts:
per-layer channel RMS, covariance pooled over layers, and how much one token is dominated by few channels."""
import argparse,gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
from adapters import Adapter
from full_model2 import norm_gain
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--texts',type=int,default=12);a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    adapter=Adapter(a.model);H=adapter.config.hidden_size
    cal=[r for r in json.loads((ROOT/'inputs'/f'{a.model}_cal.json').read_text()) if 'mix64k' in r['sets']]
    by={};[by.setdefault(r['domain'],[]).append(r) for r in cal]
    pick=[r for d in by for r in by[d][:a.texts//len(by)]]
    cur=[adapter.embed(torch.tensor([r['input_ids']])).cpu() for r in pick]
    rms=[];gains=[];cov=torch.zeros(H,H,dtype=torch.float64,device='cuda');count=0;layers=[]
    for index in range(adapter.layers):
        layer=adapter.load_layer(index);moe=adapter.moe(layer)
        def forward(h):
            x=h.cuda();pos,pe=adapter.position_embeddings(x);return adapter.forward(layer,x,pos,pe)
        if moe is not None:
            native=moe.forward;grab={}
            def recorder(x,*args,**kwargs):
                grab['x']=x;return torch.zeros_like(x)
            g=norm_gain(a.model,layer.post_attention_layernorm).double();ss=torch.zeros(H,dtype=torch.float64,device='cuda');n=0
            for j in range(len(pick)):
                moe.forward=recorder;forward(cur[j]);moe.forward=native
                xh=grab['x'].reshape(-1,H).double()/g;ss+=xh.pow(2).sum(0);n+=len(xh);cov+=xh.T@xh;count+=len(xh)
            rms.append((ss/n).sqrt().float().cpu());gains.append(g.float().cpu());layers.append(index)
        for j in range(len(pick)):cur[j]=forward(cur[j]).cpu()
        del layer,moe;gc.collect();torch.cuda.empty_cache()
    rms=torch.stack(rms);gains=torch.stack(gains)
    out=ROOT/'results'/'stream_stats';out.mkdir(parents=True,exist_ok=True)
    torch.save({'layers':layers,'rms':rms,'gain':gains,'cov':(cov/count).cpu(),'tokens_per_layer':count//len(layers),'texts':[r['sample_id'] for r in pick]},out/f'{a.model}.pt')
    top=rms.amax(0).sort(descending=True)
    # energy share of the k strongest channels of x_hat (sum of rms^2 = H)
    share=lambda k:float((rms.pow(2).sort(dim=1,descending=True).values[:,:k].sum(1)/H).median())
    print(json.dumps({'model':a.model,'H':H,'tokens_per_layer':count//len(layers),'max_channel_rms_top8':[round(float(v),1) for v in top.values[:8]],'top8_channels':top.indices[:8].tolist(),
        'channels_rms_gt':{t:int((rms.amax(0)>t).sum()) for t in (2,3,4,8)},'median_layer_energy_share':{k:round(share(k),3) for k in (1,4,16,64)},
        'gain_min':float(gains.abs().min()),'gain_median':float(gains.abs().median())}),flush=True)
if __name__=='__main__':main()
