"""Whole-model test, second pipeline: one attention pass per text, optional fused residual rotation.

Rotation ("R1"): one orthogonal matrix R for the whole residual stream. With the RMSNorm
gain g moved into the weights that read the norm output, the norm commutes with R, so R is
absorbed by every module's weights and no operator is added. For the routed experts:
    W13' = W13 diag(g) R^T   (input side)        activation seen by A8 = R x_hat
    W2'  = R W2              (output side)       expert output is in the rotated basis
This script computes exactly that for the quantized routed experts and rotates their output
back (y = R^T y'), so every other module keeps running on its original BF16 weights. The
remaining difference from a really fused checkpoint is BF16 rounding of the other modules'
rotated weights and of the rotated stream, which is not modelled here.
"""
import argparse,gc,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
link=Path(sys.prefix)/'cuda-driver-link'
if link.exists():os.environ.setdefault('TRITON_LIBCUDA_PATH',str(link))
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'method_comparison_20261021')]
import torch
import torch.nn.functional as F
from adapters import Adapter
from numerics import hardware_ffn
from stack import fit

def spec(name):
    """'RTN+L3', 'GPTQ+L3[d20]@mix64k', '...+R(h128)...' -> (fit config, calibration set, rotation)."""
    body,_,calset=name.partition('@');rot=None;cfg={}
    for part in body.replace('[','+').replace(']','').split('+'):
        if part=='RTN':cfg['round']='rtn';cfg.setdefault('scale','absmax')
        elif part=='GPTQ':cfg['round']='gptq';cfg.setdefault('scale','absmax')
        elif part in ('MSE','L3','L4'):cfg['scale']=part.lower()
        elif part.startswith('d') and part[1:].isdigit():cfg['damp']=int(part[1:])/100
        elif part.startswith('R(') and part.endswith(')'):rot=part[2:-1]
        elif part=='AGQ':cfg['affinity']=True
        elif part=='Asym':cfg.update(act_hess=True,asym=1.)
        else:raise ValueError(part)
    assert (cfg['round']=='gptq')==bool(calset),name
    return cfg,calset or None,rot

class Rotation:
    """Orthogonal R on the last dimension (x -> x R^T) plus the per-layer diagonal d that goes with it.

    Activation seen by A8 is R(x/d), W13 becomes R(W13 d); x = g*x_hat is the norm output. The pair is
    a fused RMSNorm (gain g' on the rotated stream) only if g/d is constant inside every rotated block:
      g      no rotation, d = g                  (gain folded into W13, the control)
      hB     signed block Hadamard, d = g        (hmax: one block over the largest power of two)
      q      dense random orthogonal, d = g
      sB     channels sorted by stream RMS, then signed block Hadamard; d = g/gamma_block (gain kept per block)
      qkT    channels whose stream RMS exceeds T stay as they are (gain kept), the rest: dense random
             orthogonal with d = g/gamma
    gamma is a power of two (median gain of the block), so it only shifts exponents.
    """
    def __init__(self,kind,width,seed=20261203,stats=None):
        gen=torch.Generator().manual_seed(seed);self.kind=kind;self.block=None;self.dense=None;self.perm=None;self.rest=None;self.width=width
        if kind=='g':return
        if kind=='q' or kind.startswith('qk'):
            n=width
            if kind!='q':
                keep=stats['rms'].amax(0)>float(kind[2:]);self.rest=(~keep).nonzero().flatten().cuda();n=len(self.rest);self.kept=int(keep.sum())
            q,r=torch.linalg.qr(torch.randn(n,n,generator=gen,dtype=torch.float64))
            self.dense=(q*torch.diag(r).sign()[None]).float().cuda();return
        assert kind[0] in 'hs'
        b=int(kind[1:]) if kind[1:]!='max' else (width&-width)   # largest power of two dividing the width
        assert b&(b-1)==0 and width%b==0,(kind,width)
        h=torch.ones(1,1)
        while h.shape[0]<b:h=torch.cat([torch.cat([h,h],1),torch.cat([h,-h],1)],0)
        self.block=(h/math.sqrt(b)).cuda();self.signs=(torch.randint(0,2,(width,),generator=gen)*2-1).float().cuda();self.b=b
        if kind[0]=='s':self.perm=stats['rms'].median(0).values.argsort(descending=True).cuda()
    def diagonal(self,g):
        pow2=lambda v:torch.exp2(torch.log2(v).round())
        if self.rest is not None:
            d=torch.ones_like(g);d[self.rest]=g[self.rest]/pow2(g[self.rest].abs().median());return d
        if self.perm is not None:
            gamma=pow2(g[self.perm].abs().reshape(-1,self.b).median(1).values).repeat_interleave(self.b)
            d=torch.empty_like(g);d[self.perm]=g[self.perm]/gamma;return d
        return g
    def forward(self,x):      # x R^T
        if self.kind=='g':return x
        if self.rest is not None:
            y=x.clone();y[...,self.rest]=x[...,self.rest]@self.dense.T;return y
        if self.dense is not None:return x@self.dense.T
        if self.perm is not None:x=x[...,self.perm]
        y=(x*self.signs).reshape(*x.shape[:-1],-1,self.b)@self.block.T
        return y.reshape(x.shape)
    def inverse(self,y):      # y R
        if self.kind=='g':return y
        if self.rest is not None:
            x=y.clone();x[...,self.rest]=y[...,self.rest]@self.dense;return x
        if self.dense is not None:return y@self.dense
        x=(y.reshape(*y.shape[:-1],-1,self.b)@self.block).reshape(y.shape)*self.signs
        if self.perm is None:return x
        out=torch.empty_like(x);out[...,self.perm]=x;return out

def norm_gain(key,norm):
    """The multiplicative gain of the model's RMSNorm."""
    w=norm.weight.float();return 1+w if key=='qwen' else w

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n');tmp.replace(path)
def token_rel(reference,candidate):
    r=reference.float();c=candidate.float()
    return (c-r).norm(dim=-1)/r.norm(dim=-1).clamp_min(1e-30)
CAP=8192
NORMS={'glm':'Glm4MoeLiteRMSNorm','qwen':'Qwen3_5MoeRMSNorm','kimi':'KimiRMSNorm','hy':'HYV3RMSNorm','deepseek':'DeepseekV2RMSNorm'}

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--stack',required=True)
    p.add_argument('--mem-gib',type=float,default=24);p.add_argument('--max-layers',type=int);p.add_argument('--tag',default='full2')
    a=p.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.,a.mem_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(4);torch.manual_seed(20261203)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    cfg,calset,rot_kind=spec(a.stack);key=a.model
    out=ROOT/'results'/a.tag/key;out.mkdir(parents=True,exist_ok=True);target=out/(a.stack+'.json')
    if target.exists():return
    adapter=Adapter(key);H=adapter.config.hidden_size
    assert not (rot_kind and key=='phi'),'Phi uses LayerNorm with bias: a fused rotation would need expert biases and an RMSNorm'
    stats=torch.load(ROOT/'results'/'stream_stats'/f'{key}.pt') if rot_kind and rot_kind[0] in 's' or rot_kind and rot_kind.startswith('qk') else None
    rot=Rotation(rot_kind,H,stats=stats) if rot_kind else None
    evals=json.loads((ROOT/'inputs'/f'{key}_eval.json').read_text())
    cals=[r for r in json.loads((ROOT/'inputs'/f'{key}_cal.json').read_text()) if calset and calset in r['sets']]
    texts=evals+cals;ne=len(evals)
    embed=lambda r:adapter.embed(torch.tensor([r['input_ids']])).cpu()
    ref=[embed(r) for r in evals];cur=[embed(r) for r in texts]
    curve=[];fit_seconds=0;tic0=time.monotonic();checked=False
    layers=min(adapter.layers,a.max_layers or adapter.layers)
    for index in range(layers):
        tic=time.monotonic();layer=adapter.load_layer(index);moe=adapter.moe(layer)
        def forward(h):
            x=h.cuda();pos,pe=adapter.position_embeddings(x);return adapter.forward(layer,x,pos,pe)
        native_in=ref[0] if not checked else None
        for j in range(ne):ref[j]=forward(ref[j]).cpu()
        info={'layer':index,'moe':moe is not None}
        if moe is None:
            for j in range(len(texts)):cur[j]=forward(cur[j]).cpu()
        else:
            # One attention pass per text: the MoE is replaced by a recorder that returns zeros,
            # so the layer output is exactly the residual entering the FFN.
            native_forward=moe.forward;grab={}
            def recorder(x,*args,**kwargs):
                grab['x']=x;return torch.zeros_like(x)
            moe.forward=recorder
            if not checked:   # layer output must equal residual + FFN bit for bit
                skip=forward(native_in);moe.forward=native_forward
                assert torch.equal((skip+native_forward(grab['x'])).cpu(),ref[0]),'residual + FFN does not reproduce the layer'
                moe.forward=recorder;checked=True;del skip
            skips=[];xs=[];routes=[];shareds=[]
            for j in range(len(texts)):
                skips.append(forward(cur[j]));x=grab['x'];xs.append(x.reshape(-1,H))
                ids,weights=adapter.routes(moe,x);routes.append((ids.reshape(-1,ids.shape[-1]),weights.reshape(-1,ids.shape[-1]).float()))
                shareds.append(adapter.shared(moe,x))
            moe.forward=native_forward
            w13,w2=adapter.expert_weights(moe);count=len(w13)
            if rot:
                g=norm_gain(key,layer.post_attention_layernorm);assert bool((g!=0).all())
                d=rot.diagonal(g)
                # g must really be the norm gain: x/g is the normalised stream, mean square 1 for every token.
                ms=(xs[0].float()/g).pow(2).mean(-1).median();assert abs(float(ms)-1)<.05,('norm gain is not what the fold assumes',float(ms))
                raw=(w13[:1].clone(),w2[:1].clone())
                for i in range(0,count,16):   # in place: expert_weights() returns fresh stacked copies
                    w13[i:i+16]=rot.forward(w13[i:i+16].float()*d).bfloat16()
                    w2[i:i+16]=rot.forward(w2[i:i+16].float().transpose(1,2)).transpose(1,2).bfloat16()
                if 'rotation_check' not in globals():
                    # Same function before quantization: exact up to FP32 for the transform, BF16 rounding for stored operands.
                    x0=xs[0][:64].float();a0=F.linear(x0.double(),raw[0][0].double())
                    exact=F.linear(rot.forward(x0/d).double(),rot.forward(raw[0][0].float()*d).double())
                    stored=F.linear(rot.forward(x0/d).bfloat16().double(),w13[0].double())
                    h0=torch.randn(64,raw[1].shape[-1],device='cuda');c0=F.linear(h0.double(),raw[1][0].double())
                    d0=rot.inverse(F.linear(h0,w2[0].float())).double()
                    globals()['rotation_check']=info['rotation_check']={'w13_rel_fp32_transform':float((a0-exact).norm()/a0.norm()),
                        'w13_rel_bf16_operands':float((a0-stored).norm()/a0.norm()),'w2_rel_bf16_operands':float((c0-d0).norm()/c0.norm()),
                        'kept_channels':getattr(rot,'kept',0),'gain_kept_fraction':float((d!=g).float().mean())}
                    assert info['rotation_check']['w13_rel_fp32_transform']<1e-3,info['rotation_check']
                xs=[rot.forward(x.float()/d).bfloat16() for x in xs]
            cal=[(torch.empty(0,H),torch.empty(0))]*count
            if calset:
                X=torch.cat(xs[ne:]);I=torch.cat([r[0] for r in routes[ne:]]);W=torch.cat([r[1] for r in routes[ne:]]);cal=[];counts=[]
                for e in range(count):
                    rows,slots=torch.where(I==e);counts.append(len(rows))
                    if len(rows)>CAP:
                        ix=torch.linspace(0,len(rows)-1,CAP,device=rows.device).long();rows,slots=rows[ix],slots[ix]
                    cal.append((X[rows].cpu(),W[rows,slots].cpu()))   # host memory; fit() moves 8 experts at a time
                info.update(cal_tokens_min=min(counts),cal_tokens_mean=sum(counts)/count);del X,I,W
            t=time.monotonic();prepared,audit=fit(cfg,w13,w2,cal);fit_seconds+=time.monotonic()-t;info['fit_seconds']=time.monotonic()-t
            if audit['fallback_experts']:info['fallback_experts']=len(audit['fallback_experts'])
            del cal,w13,w2
            for j in range(len(texts)):
                ids,weights=routes[j];routed=hardware_ffn(xs[j],ids,weights,prepared)
                if rot:routed=rot.inverse(routed.float()).bfloat16()
                ffn=(routed.reshape_as(shareds[j]).float()+shareds[j].float()).bfloat16()
                cur[j]=(skips[j]+ffn).cpu();assert torch.isfinite(cur[j]).all()
            del skips,xs,routes,shareds,prepared
        for split in ('math','custom'):
            med=[float(token_rel(ref[j][0],cur[j][0]).median()) for j in range(ne) if evals[j]['split']==split]
            info[f'stream_rel_l2_{split}']=float(torch.tensor(med).median())
        info['seconds']=time.monotonic()-tic;curve.append(info);print(json.dumps({'model':key,'stack':a.stack,**info}),flush=True)
        save(out/(a.stack+'.progress.json'),{'stack':a.stack,'layers_done':index+1,'layers':layers})
        del layer,moe;gc.collect();torch.cuda.empty_cache()
    with torch.device('meta'):
        norm=(torch.nn.LayerNorm(H,eps=adapter.config.rms_norm_eps) if key=='phi' else
              getattr(adapter.module,NORMS[key])(H,eps=adapter.config.rms_norm_eps))
    for name,_ in list(norm.state_dict().items()):
        setattr(norm,name,torch.nn.Parameter(adapter.tensor(adapter.prefix+'.norm.'+name).cuda(),requires_grad=False))
    head=adapter.tensor('lm_head.weight').cuda();bias=adapter.tensor('lm_head.bias').cuda() if 'lm_head.bias' in adapter.index else None
    samples=[]
    for j,r in enumerate(evals):
        ids=torch.tensor(r['input_ids'][1:],device='cuda');n=len(ids)
        acc={k:0. for k in ['kl','agree','nll_ref','nll_q']}
        for s in range(0,n,256):
            lr=F.linear(norm(ref[j][0,s:s+256].cuda()),head,bias).float().log_softmax(-1)[:n-s]
            lq=F.linear(norm(cur[j][0,s:s+256].cuda()),head,bias).float().log_softmax(-1)[:n-s];y=ids[s:s+256]
            acc['kl']+=float((lr.exp()*(lr-lq)).sum());acc['agree']+=float((lr.argmax(-1)==lq.argmax(-1)).sum())
            acc['nll_ref']-=float(lr.gather(1,y[:,None]).sum());acc['nll_q']-=float(lq.gather(1,y[:,None]).sum());del lr,lq
        rel=token_rel(ref[j][0],cur[j][0]);nr=ref[j][0].float().norm(dim=-1);nq=cur[j][0].float().norm(dim=-1)
        mr=(nr>10*nr.median()).nonzero().flatten();mq=(nq>10*nq.median()).nonzero().flatten()
        samples.append({'sample_id':r['sample_id'],'split':r['split'],'tokens':n,**acc,'final_rel_l2_median':float(rel.median()),
            'massive_ref':mr.tolist(),'massive_q':mq.tolist(),'massive_norm_ratio':float((nq[mr]/nr[mr]).mean()) if len(mr) else None})
    save(target,{'model':key,'stack':a.stack,'config':cfg,'calibration_set':calset,'rotation':rot_kind,'samples':samples,'curve':curve,
        'fit_seconds':fit_seconds,'seconds':time.monotonic()-tic0,'layers':layers})
    n=sum(s['tokens'] for s in samples);print(json.dumps({'model':key,'stack':a.stack,'kl_all':sum(s['kl'] for s in samples)/n,'minutes':(time.monotonic()-tic0)/60}),flush=True)

if __name__=='__main__':main()
