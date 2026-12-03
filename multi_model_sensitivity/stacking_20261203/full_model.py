"""Whole-model test: every routed FFN quantized, errors propagate, router re-routes.

One process = one stack. Layers are streamed one at a time. The stack's own
quantized activations feed the calibration of the next layer (sequential fit),
and the held-out evaluation texts are carried through both the original model
and the quantized model. Final metric: next-token distribution of the quantized
model against the original BF16 model on texts never used for fitting.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import types
ROOT=Path(__file__).resolve().parent
link=Path(sys.prefix)/'cuda-driver-link'
if link.exists():os.environ.setdefault('TRITON_LIBCUDA_PATH',str(link))
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
import torch.nn.functional as F
from adapters import Adapter
from numerics import hardware_ffn
from stack import fit
MC=ROOT.parent/'method_comparison_20261021'

def gptq(damp,scale='mse',**extra):return {'round':'gptq','scale':scale,'damp':damp,**extra}
# name -> (fit config, calibration set)
STACKS={
    'RTN':({'round':'rtn','scale':'absmax'},None),
    'RTN+MSE':({'round':'rtn','scale':'mse'},None),
    'GPTQ+MSE[d5]@math8k':(gptq(.05),'math8k'),
    'GPTQ+MSE[d100]@math8k':(gptq(1.),'math8k'),
    'GPTQ+MSE[d5]@math64k':(gptq(.05),'math64k'),
    'GPTQ+MSE[d100]@math64k':(gptq(1.),'math64k'),
    'GPTQ+MSE[d5]@mix64k':(gptq(.05),'mix64k'),
    'GPTQ+MSE[d20]@mix64k':(gptq(.2),'mix64k'),
    'GPTQ+MSE[d100]@mix64k':(gptq(1.),'mix64k'),
    'GPTQ+MSE+AGQ+Asym[d20]@mix64k':(gptq(.2,affinity=True,act_hess=True,asym=1.),'mix64k'),
    'GPTQ+MSE+AGQ+Asym[d100]@mix64k':(gptq(1.,affinity=True,act_hess=True,asym=1.),'mix64k'),
    'GPTQ+MSE[d20]+Refine@mix64k':(gptq(.2,refine=64),'mix64k'),
    'RTN+MSE+Refine@mix64k':({'round':'rtn','scale':'mse','refine':64},'mix64k'),
    # Scale metrics that clip the largest weights less than plain MSE does.
    'RTN+L3':({'round':'rtn','scale':'l3'},None),
    'RTN+L4':({'round':'rtn','scale':'l4'},None),
    'GPTQ+L4[d100]@mix64k':(gptq(1.,scale='l4'),'mix64k'),
    'GPTQ+L4[d20]@mix64k':(gptq(.2,scale='l4'),'mix64k'),
    'GPTQ+absmax[d100]@mix64k':(gptq(1.,scale='absmax'),'mix64k'),
    # Attribution of the best stack.
    'GPTQ+MSE[d20]@math64k':(gptq(.2),'math64k'),
    'GPTQ+MSE[d50]@mix64k':(gptq(.5),'mix64k'),
    'GPTQ+L3[d20]@mix64k':(gptq(.2,scale='l3'),'mix64k'),
    'GPTQ+MSE+AGQ[d20]@mix64k':(gptq(.2,affinity=True),'mix64k'),
    'GPTQ+MSE+Asym[d20]@mix64k':(gptq(.2,act_hess=True,asym=1.),'mix64k'),
}
CAP=8192   # calibration tokens per expert

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n');tmp.replace(path)

def per_expert(xs,ids,weights,count,cap):
    x=torch.cat(xs);ids=torch.cat(ids);weights=torch.cat(weights);out=[];counts=[]
    for e in range(count):
        rows,slots=torch.where(ids==e);counts.append(len(rows))
        if len(rows)>cap:
            ix=torch.linspace(0,len(rows)-1,cap).long();rows,slots=rows[ix],slots[ix]
        out.append((x[rows],weights[rows,slots]))   # CPU, BF16; fit moves one expert batch at a time
    return out,counts

def token_rel(reference,candidate):
    r=reference.float();c=candidate.float()
    return ((c-r).norm(dim=-1)/r.norm(dim=-1).clamp_min(1e-30))

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='glm');p.add_argument('--stack',required=True)
    p.add_argument('--mem-gib',type=float,default=12);p.add_argument('--max-layers',type=int)
    p.add_argument('--tag',default='full')
    p.add_argument('--save-weights',action='store_true',help='keep packed INT4 codes and exponents per layer')
    a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_gib*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.set_num_threads(4);torch.manual_seed(20261203)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    cfg,calset=STACKS[a.stack];key=a.model
    out=ROOT/'results'/a.tag/key;out.mkdir(parents=True,exist_ok=True)
    target=out/(a.stack+'.json')
    if target.exists():return
    adapter=Adapter(key)
    evals=[r for r in json.loads((MC/'inputs'/f'{key}.json').read_text()) if r['split'] in ('math','custom')]
    cals=[];vals=[]
    if calset:
        rows=json.loads((ROOT/'inputs'/f'{key}_cal.json').read_text())
        cals=[r for r in rows if calset in r['sets']]
        if cfg.get('refine'):
            vals=[r for r in rows if r['role']=='validation' and (r['domain']=='math' or calset.startswith('mix'))]
    texts=evals+cals+vals;ne,nc=len(evals),len(cals)
    embed=lambda r:adapter.embed(torch.tensor([r['input_ids']])).cpu()
    ref=[embed(r) for r in evals];cur=[embed(r) for r in texts]
    curve=[];fit_seconds=0;audits=[];tic0=time.monotonic()
    layers=min(adapter.layers,a.max_layers or adapter.layers)
    for index in range(layers):
        tic=time.monotonic();layer=adapter.load_layer(index);moe=adapter.moe(layer)
        def forward(h):
            x=h.cuda();pos,pe=adapter.position_embeddings(x)
            return adapter.forward(layer,x,pos,pe)
        for j in range(ne):ref[j]=forward(ref[j]).cpu()
        info={'layer':index,'moe':moe is not None}
        if moe is not None:
            w13,w2=adapter.expert_weights(moe);count=len(w13)
            cal=[(torch.empty(0,w13.shape[-1]),torch.empty(0))]*count;validation=None
            if calset:
                # Calibration inputs and routes come from this stack's own quantized prefix.
                grab={}
                hook=moe.register_forward_pre_hook(lambda m,inputs:grab.__setitem__('x',inputs[0]))
                parts=([],[],[]);vparts=([],[],[])
                for j in range(ne,len(texts)):
                    forward(cur[j]);x=grab['x'];ids,weights=adapter.routes(moe,x)
                    dest=parts if j<ne+nc else vparts
                    dest[0].append(x.reshape(-1,x.shape[-1]).cpu());dest[1].append(ids.reshape(-1,ids.shape[-1]).cpu())
                    dest[2].append(weights.reshape(-1,ids.shape[-1]).float().cpu())
                hook.remove()
                cal,counts=per_expert(*parts,count,CAP)
                if vals:validation,_=per_expert(*vparts,count,256)
                info.update(cal_tokens_min=min(counts),cal_tokens_max=max(counts),cal_tokens_mean=sum(counts)/count)
                del parts,vparts,grab
            t=time.monotonic();prepared,audit=fit(cfg,w13,w2,cal,validation);fit_seconds+=time.monotonic()-t
            info['fit_seconds']=time.monotonic()-t
            if audit.get('refine'):info['refine']=audit['refine']
            if audit['fallback_experts']:info['fallback_experts']=len(audit['fallback_experts'])
            del cal,validation,w13,w2
            if a.save_weights:
                folder=out/(a.stack+'.weights');folder.mkdir(exist_ok=True)
                torch.save({'w13':prepared[0][0].cpu(),'e13':prepared[0][1].cpu(),'w2':prepared[1][0].cpu(),'e2':prepared[1][1].cpu()},folder/f'layer_{index:03d}.pt')
            moe.experts=None
            def hw_forward(self,x):
                ids,weights=adapter.routes(self,x);shared=adapter.shared(self,x)
                routed=hardware_ffn(x,ids,weights,prepared).reshape_as(x)
                return (routed.float()+shared.float()).bfloat16()
            moe.forward=types.MethodType(hw_forward,moe)
        for j in range(len(texts)):
            cur[j]=forward(cur[j]).cpu()
            assert torch.isfinite(cur[j]).all()
        for split in ('math','custom'):
            med=[float(token_rel(ref[j][0],cur[j][0]).median()) for j in range(ne) if evals[j]['split']==split]
            info[f'stream_rel_l2_{split}']=float(torch.tensor(med).median())
        info['seconds']=time.monotonic()-tic;curve.append(info)
        print(json.dumps({'stack':a.stack,**info}),flush=True)
        save(out/(a.stack+'.progress.json'),{'stack':a.stack,'layers_done':index+1,'layers':layers,'curve':curve})
        del layer,moe;prepared=None;gc.collect();torch.cuda.empty_cache()
    # Final norm and LM head, exactly as the generation engine builds them.
    with torch.device('meta'):
        norm=getattr(adapter.module,{'glm':'Glm4MoeLiteRMSNorm','qwen':'Qwen3_5MoeRMSNorm','kimi':'KimiRMSNorm'}[key])(
            adapter.config.hidden_size,eps=adapter.config.rms_norm_eps)
    for name,_ in list(norm.state_dict().items()):
        setattr(norm,name,torch.nn.Parameter(adapter.tensor(adapter.prefix+'.norm.'+name).cuda(),requires_grad=False))
    head=adapter.tensor('lm_head.weight').cuda()
    samples=[]
    for j,r in enumerate(evals):
        ids=torch.tensor(r['input_ids'][1:],device='cuda');n=len(ids)
        acc={k:0. for k in ['kl','agree','nll_ref','nll_q','top1_ref','top1_q','flip_to_wrong','flip_to_right']}
        for s in range(0,n,512):
            lr=F.linear(norm(ref[j][0,s:s+512].cuda()),head).float().log_softmax(-1)
            lq=F.linear(norm(cur[j][0,s:s+512].cuda()),head).float().log_softmax(-1)
            lr,lq=lr[:n-s],lq[:n-s];y=ids[s:s+512]
            acc['kl']+=float((lr.exp()*(lr-lq)).sum());ar,aq=lr.argmax(-1),lq.argmax(-1)
            acc['agree']+=float((ar==aq).sum())
            acc['nll_ref']-=float(lr.gather(1,y[:,None]).sum());acc['nll_q']-=float(lq.gather(1,y[:,None]).sum())
            acc['top1_ref']+=float((ar==y).sum());acc['top1_q']+=float((aq==y).sum())
            acc['flip_to_wrong']+=float(((ar==y)&(aq!=y)).sum());acc['flip_to_right']+=float(((ar!=y)&(aq==y)).sum())
            del lr,lq
        rel=token_rel(ref[j][0],cur[j][0])
        # Massive-activation ("sink") tokens: norm above 10x the text median at the last layer.
        nr=ref[j][0].float().norm(dim=-1);nq=cur[j][0].float().norm(dim=-1)
        mr=(nr>10*nr.median()).nonzero().flatten();mq=(nq>10*nq.median()).nonzero().flatten()
        acc.update(massive_ref=mr.tolist(),massive_q=mq.tolist(),
                   massive_norm_ratio=float((nq[mr]/nr[mr]).mean()) if len(mr) else None)
        samples.append({'sample_id':r['sample_id'],'split':r['split'],'tokens':n,**acc,
                        'final_rel_l2_median':float(rel.median()),'final_rel_l2_mean':float(rel.mean())})
    summary={}
    for split in ('math','custom'):
        rows=[s for s in samples if s['split']==split];n=sum(s['tokens'] for s in rows)
        tot=lambda k:sum(s[k] for s in rows)
        summary[split]={'tokens':n,'kl':tot('kl')/n,'top1_agreement':tot('agree')/n,
            'ppl_ref':math.exp(tot('nll_ref')/n),'ppl_q':math.exp(tot('nll_q')/n),
            'top1_acc_ref':tot('top1_ref')/n,'top1_acc_q':tot('top1_q')/n,
            'kl_text_median':float(torch.tensor([s['kl']/s['tokens'] for s in rows]).median()),
            'final_rel_l2':float(torch.tensor([s['final_rel_l2_median'] for s in rows]).median())}
    save(target,{'model':key,'stack':a.stack,'config':cfg,'calibration_set':calset,'cal_cap_per_expert':CAP,
        'summary':summary,'samples':samples,'curve':curve,'fit_seconds':fit_seconds,'seconds':time.monotonic()-tic0,
        'layers':layers})
    print(json.dumps({'stack':a.stack,'summary':summary}),flush=True)

if __name__=='__main__':main()
