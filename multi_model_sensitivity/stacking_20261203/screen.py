"""Layer-local screen on the frozen method_comparison captures (same texts and metric)."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
link=Path(sys.prefix)/'cuda-driver-link'
if link.exists():os.environ.setdefault('TRITON_LIBCUDA_PATH',str(link))
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
from adapters import Adapter
from numerics import hardware_ffn,prepare_weights
from core import calibration_samples,integer_ffn,evaluation_metrics
from stack import fit
from configs import CONFIGS
MC=ROOT.parent/'method_comparison_20261021'

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n');tmp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='glm');p.add_argument('--layers',nargs='+',type=int)
    p.add_argument('--configs',nargs='+',default=list(CONFIGS));p.add_argument('--mem-gib',type=float,default=14)
    a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(4);torch.manual_seed(20261203)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    out=ROOT/'results'/'screen'/a.model;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((MC/'inputs/manifest.json').read_text())
    adapter=Adapter(a.model)
    for index in a.layers or manifest['layers'][a.model]:
        todo=[c for c in a.configs if not (out/f'L{index:03d}_{c}.json').exists()]
        if not todo:continue
        cache=torch.load(MC/'captures'/a.model/f'layer_{index:03d}.pt',map_location='cpu',weights_only=True)
        layer=adapter.load_layer(index);w13,w2=adapter.expert_weights(adapter.moe(layer))
        validation,_=calibration_samples(cache['samples'],len(w13),64,split='validation')
        cals={}
        for name in todo:
            cfg=CONFIGS[name];tic=time.monotonic();tokens=cfg.get('cal_tokens',256)
            if tokens not in cals:cals[tokens]=calibration_samples(cache['samples'],len(w13),tokens)
            cal,counts=cals[tokens]
            prepared,audit=fit(cfg,w13,w2,cal,validation)
            fit_seconds=time.monotonic()-tic
            if name=='RTN':
                ref=prepare_weights(w13,w2)
                assert all(torch.equal(x,y) for a_,b_ in zip(prepared,ref) for x,y in zip(a_,b_)),'RTN must reproduce the baseline codes'
            samples=[]
            for r in cache['samples']:
                if r['split'] not in ('math','custom'):continue
                x=r['x'].cuda();ids=r['ids'].cuda();weights=r['weights'].cuda()
                routed=integer_ffn(x,ids,weights,prepared)
                ffn=(routed.float()+r['shared'].cuda().float()).bfloat16()
                decoder=(r['skip'].cuda()+ffn).bfloat16()
                samples.append({'sample_id':r['sample_id'],'split':r['split'],
                    'ffn':evaluation_metrics(r['ffn'].cuda(),ffn),'decoder':evaluation_metrics(r['decoder'].cuda(),decoder)})
            save(out/f'L{index:03d}_{name}.json',{'model':a.model,'layer':index,'config':name,'audit':audit,
                'fit_seconds':fit_seconds,'seconds':time.monotonic()-tic,'samples':samples,
                'calibration_tokens_per_expert':{'min':min(counts),'max':max(counts),'cap':tokens}})
            med=lambda split,kind:float(torch.tensor([s[kind]['token_rel_l2_median'] for s in samples if s['split']==split]).median())
            print(f'{a.model} L{index} {name:32s} decoder math {med("math","decoder")*100:6.3f}% custom {med("custom","decoder")*100:6.3f}%'
                  f' | ffn math {med("math","ffn")*100:6.2f}% custom {med("custom","ffn")*100:6.2f}% | fit {fit_seconds:6.1f}s',flush=True)
            del prepared;gc.collect();torch.cuda.empty_cache()
        del layer,w13,w2,cache,cals;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
