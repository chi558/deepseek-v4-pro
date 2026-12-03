"""Where do the unstable texts diverge? Carry original and RTN / RTN+MSE streams and log per-layer token norms."""
import json,os,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parent
link=Path(sys.prefix)/'cuda-driver-link'
if link.exists():os.environ.setdefault('TRITON_LIBCUDA_PATH',str(link))
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch,torch.nn.functional as F
from adapters import Adapter
from numerics import hardware_ffn
from stack import fit
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
want=sys.argv[1:] or ['openthoughts_00000_08_00053','openthoughts_00000_07_00445','en_02','en_01']
adapter=Adapter('glm')
rows={r['sample_id']:r for r in json.loads((ROOT.parent/'method_comparison_20261021/inputs/glm.json').read_text())}
texts=[rows[w] for w in want]
streams={'ref':None,'RTN':{'round':'rtn','scale':'absmax'},'RTN+MSE':{'round':'rtn','scale':'mse'}}
hid={s:[adapter.embed(torch.tensor([r['input_ids']])).cpu() for r in texts] for s in streams}
log=[]
with torch.no_grad():
    for index in range(adapter.layers):
        layer=adapter.load_layer(index);moe=adapter.moe(layer)
        def forward(h):
            x=h.cuda();pos,pe=adapter.position_embeddings(x);return adapter.forward(layer,x,pos,pe)
        native=moe.forward if moe is not None else None
        if moe is not None:w13,w2=adapter.expert_weights(moe);count=len(w13)
        for s,cfg in streams.items():
            if cfg is not None and moe is not None:
                cal=[(torch.empty(0,w13.shape[-1]),torch.empty(0))]*count
                prepared,_=fit(cfg,w13,w2,cal)
                def hw(self,x,prepared=prepared):
                    ids,weights=adapter.routes(self,x);shared=adapter.shared(self,x)
                    return (hardware_ffn(x,ids,weights,prepared).reshape_as(x).float()+shared.float()).bfloat16()
                moe.forward=types.MethodType(hw,moe)
            elif moe is not None:moe.forward=native
            for j in range(len(texts)):hid[s][j]=forward(hid[s][j]).cpu()
        for j,r in enumerate(texts):
            ref=hid['ref'][j][0].float();n=ref.norm(dim=-1);top=n.topk(3)
            entry={'layer':index,'text':r['sample_id'][-8:],'finite':bool(torch.isfinite(ref).all()),'norm_med':float(n.median()),
                   'top_norms':[round(float(v),1) for v in top.values],'top_pos':top.indices.tolist()}
            for s in ('RTN','RTN+MSE'):
                q=hid[s][j][0].float();rel=(q-ref).norm(dim=-1)/n
                entry[s]={'rel_med':round(float(rel.median()),3),'rel_max':round(float(rel.max()),2),'argmax':int(rel.argmax()),
                          'rel_at_top':[round(float(rel[i]),3) for i in top.indices],'qnorm_at_top':[round(float(hid[s][j][0,i].float().norm()),1) for i in top.indices]}
            log.append(entry)
            if index in (0,1,2,3,5,8,12,20,30,46):print(json.dumps(entry),flush=True)
        del layer,moe
        torch.cuda.empty_cache()
    with torch.device('meta'):norm=adapter.module.Glm4MoeLiteRMSNorm(adapter.config.hidden_size,eps=adapter.config.rms_norm_eps)
    norm.weight=torch.nn.Parameter(adapter.tensor('model.norm.weight').cuda(),requires_grad=False)
    head=adapter.tensor('lm_head.weight').cuda();out={}
    for j,r in enumerate(texts):
        y=torch.tensor(r['input_ids'][1:],device='cuda');out[r['sample_id']]={}
        for s in streams:
            nll=torch.cat([-F.linear(norm(hid[s][j][0,a:a+512].cuda()),head).float().log_softmax(-1)[:len(y)-a].gather(1,y[a:a+512,None])[:,0] for a in range(0,len(y),512)])
            out[r['sample_id']][s]=[round(float(nll[a:a+200].mean()),3) for a in range(0,len(nll),200)]
        print(r['sample_id'],json.dumps(out[r['sample_id']]),flush=True)
(ROOT/'results/diag_glm.json').write_text(json.dumps({'log':log,'nll_by_200_tokens':out}))
