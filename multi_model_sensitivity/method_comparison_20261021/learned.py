"""Budgeted local learned-rounding and invertible/orthogonal transform studies.

AutoRound uses the upstream SignSGD optimizer with a fixed PoT quantizer. FlatQuant
uses upstream SVDDecomposeTransMatrix. SpinQuant is explicitly restricted to local
block Cayley rotations, excluding its full-model R1/R2 optimization.
"""
import ast
import copy
import importlib.util
import math
import random
import torch
from torch import nn
import torch.nn.functional as F
from core import (ROOT,Transform,block_rotation,transformed_prepare,expert_hidden,
                  fake_a,fake_expert,scale_and_exponent,expand_scale,pack_codes,ste_round)
from numerics import quantize_weights

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def native_target(x,w13,w2):
    gu=F.linear(x.bfloat16(),w13).chunk(2,-1)
    return F.linear(F.silu(gu[0])*gu[1],w2).float()

def round_forward(x,base13,base2,scale13,scale2,v13,v2,grad=False):
    rounding=ste_round if grad else torch.round
    q13=rounding(base13+v13).clamp(-7,7)*scale13
    q2=rounding(base2+v2).clamp(-7,7)*scale2
    gu=F.linear(fake_a(x),q13).bfloat16().float();g,u=gu.chunk(2,-1)
    hidden=(F.silu(g)*u).bfloat16().float()
    return F.linear(fake_a(hidden,grad),q2).bfloat16().float()

def fit_round(w13,w2,cal,progress,validation):
    SignSGD=load_module('_upstream_sign_sgd',ROOT/'reference/autoround/auto_round/algorithms/quantization/sign_round/sign_sgd.py').SignSGD
    packed=[[],[]];selected=[];before=[];after=[];gradient_norms=[];fallback=[]
    for e,(x,affinity) in enumerate(cal):
        if not len(x):
            for i,(w,g) in enumerate([(w13[e],(64,128)),(w2[e],(128,64))]):packed[i].append(quantize_weights(w[None],g))
            selected.append(None);fallback.append(e);continue
        s13,e13=scale_and_exponent(w13[e],(64,128));s2,e2=scale_and_exponent(w2[e],(128,64))
        s13=expand_scale(s13,(64,128));s2=expand_scale(s2,(128,64))
        base13=w13[e].float()/s13;base2=w2[e].float()/s2
        vx=validation[e][0] if validation is not None and len(validation[e][0]) else x[:64]
        with torch.no_grad():
            target=native_target(x,w13[e],w2[e]);vtarget=native_target(vx,w13[e],w2[e])
        with torch.enable_grad():
            v13=nn.Parameter(torch.zeros_like(base13));v2=nn.Parameter(torch.zeros_like(base2))
            optimizer=SignSGD([v13,v2],lr=1/32)
            best=float('inf');best_values=None;best_step=0;last_grad=0
            for step in range(33):
                if step%8==0:
                    with torch.no_grad():
                        pred=round_forward(vx,base13,base2,s13,s2,v13,v2)
                        error=float((pred-vtarget).square().mean()/vtarget.square().mean().clamp_min(1e-20))
                        if step==0:before.append(error)
                        if error<best:best=error;best_values=(v13.detach().clone(),v2.detach().clone());best_step=step
                if step==32:break
                ix=(torch.arange(min(64,len(x)),device='cuda')+step*64)%len(x)
                pred=round_forward(x[ix],base13,base2,s13,s2,v13,v2,grad=True)
                loss=(pred-target[ix]).square().mean()/target[ix].square().mean().clamp_min(1e-20)
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward()
                last_grad=float(v13.grad.norm()+v2.grad.norm())
                optimizer.param_groups[0]['lr']=(1/32)*(.5+.5*math.cos(math.pi*step/32))
                optimizer.step()
                with torch.no_grad():v13.clamp_(-.5,.5);v2.clamp_(-.5,.5)
        q13=(base13+best_values[0]).round().clamp(-7,7).to(torch.int8)
        q2=(base2+best_values[1]).round().clamp(-7,7).to(torch.int8)
        packed[0].append(pack_codes(q13[None],e13[None]));packed[1].append(pack_codes(q2[None],e2[None]))
        selected.append(best_step);after.append(best);gradient_norms.append(last_grad)
        if progress and e%8==0:progress(expert=e,experts=len(w13),training_steps=32)
    prepared=tuple((torch.cat([p for p,e in parts]),torch.cat([e for p,e in parts])) for parts in packed)
    return prepared,Transform(),Transform(),{'method':'AutoRound-HW','iterations':32,'batch_tokens':64,
        'optimizer':'upstream auto-round SignSGD','scope':'expert-wise jointly learned Gate/Up/Down rounding; fixed PoT scales, no min/max tuning',
        'selected_steps':selected,'validation_error_before':before,'validation_error_after':after,
        'gradient_norms':gradient_norms,'fallback_experts':fallback}

def flat_module(width,seed):
    source=ROOT.parents[1]/'ffn_probe/reference/quant_method_sources/flatquant/flatquant'
    gen=torch.Generator().manual_seed(seed)
    def init(n):
        q,r=torch.linalg.qr(torch.randn(n,n,generator=gen,dtype=torch.float64))
        return q*torch.diag(r).sign()[None]
    env={'torch':torch,'nn':nn,'get_init_weight':init}
    for filename,names in [('flat_utils.py',{'kronecker_matmul'}),('trans_utils.py',{'SVDDecomposeTransMatrix'})]:
        nodes=[n for n in ast.parse((source/filename).read_text()).body
               if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source/filename),'exec'),env)
    left=math.isqrt(width)
    while width%left:left-=1
    return env['SVDDecomposeTransMatrix'](left,width//left,add_diag=True).cuda()

class BlockCayley(nn.Module):
    def __init__(self,width,block,seed):
        super().__init__()
        self.register_buffer('initial',block_rotation(width,block,seed).value)
        self.raw=nn.Parameter(torch.zeros_like(self.initial))
    def matrix(self):
        skew=(self.raw-self.raw.transpose(-1,-2))*.5
        identity=torch.eye(skew.shape[-1],device='cuda')[None]
        return self.initial@torch.linalg.solve(identity-skew,identity+skew)

def fit_transform(method,w13,w2,cal,progress,validation):
    available=[e for e,(x,a) in enumerate(cal) if len(x)]
    chosen=[available[i] for i in torch.linspace(0,len(available)-1,min(16,len(available))).long().tolist()]
    validating=[e for e in chosen if validation is not None and len(validation[e][0])]
    assert validating,'Separate validation texts must cover at least one calibration expert'
    if method=='FlatQuant-local-HW':
        up=flat_module(w13.shape[-1],20261021);down=flat_module(w2.shape[-1],20261022)
    else:
        up=BlockCayley(w13.shape[-1],128,20261021);down=BlockCayley(w2.shape[-1],64,20261022)
    def transforms():
        if method=='FlatQuant-local-HW':return Transform('flat',up),Transform('flat',down)
        return Transform('block',up.matrix()),Transform('block',down.matrix())
    with torch.no_grad():
        targets={e:native_target(cal[e][0],w13[e],w2[e]) for e in chosen}
        vt={e:native_target(validation[e][0][:32],w13[e],w2[e]) for e in validating}
    history=[];best=float('inf');best_state=None;best_step=None;gradient_norms=[]
    with torch.enable_grad():
        parameters=list(up.parameters())+list(down.parameters())
        optimizer=torch.optim.Adam(parameters,lr=.005)
        for step in range(65):
            if step%16==0:
                with torch.no_grad():
                    t13,t2=transforms();errors=[]
                    for e in validating:
                        pred=fake_expert(validation[e][0][:32],w13[e],w2[e],t13,t2,e)
                        errors.append(float((pred-vt[e]).square().mean()/vt[e].square().mean().clamp_min(1e-20)))
                    error=sum(errors)/len(errors);history.append({'step':step,'validation_relative_mse':error})
                    if error<best:best=error;best_state=(copy.deepcopy(up.state_dict()),copy.deepcopy(down.state_dict()));best_step=step
                if progress:progress(training_step=step,training_steps=64,calibration_experts=len(chosen))
            if step==64:break
            e=chosen[step%len(chosen)];x=cal[e][0]
            ix=(torch.arange(min(64,len(x)),device='cuda')+(step//len(chosen))*64)%len(x)
            t13,t2=transforms()
            pred=fake_expert(x[ix],w13[e],w2[e],t13,t2,e,grad=True)
            loss=(pred-targets[e][ix]).square().mean()/targets[e][ix].square().mean().clamp_min(1e-20)
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward()
            gradient_norms.append(float(torch.sqrt(sum(p.grad.square().sum() for p in parameters if p.grad is not None))))
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step()
            if method=='FlatQuant-local-HW':
                with torch.no_grad():
                    for m in [up,down]:
                        for name,p in m.named_parameters():
                            if 'diag' in name:p.clamp_(.25,4.)
    up.load_state_dict(best_state[0]);down.load_state_dict(best_state[1])
    with torch.no_grad():
        if method=='FlatQuant-local-HW':up.to_eval_mode();down.to_eval_mode()
        t13,t2=transforms()
        if t13.kind=='block':t13.value=t13.value.detach();t2.value=t2.value.detach()
        # Verify the optimized transforms are still mathematically equivalent.
        controls=[]
        for e in chosen[:2]:
            x=cal[e][0][:16]
            a=F.linear(x,w13[e].float());b=F.linear(t13.activation(x,e),t13.weight(w13[e],e))
            rel=float((a-b).norm()/a.norm());assert rel<2e-5,rel;controls.append(rel)
        prepared=transformed_prepare(w13,w2,t13,t2)
    audit={'method':method,'iterations':64,'batch_tokens':64,'calibration_experts':chosen,
           'validation_experts':validating,'selected_step':best_step,'validation_history':history,
           'gradient_norm_min':min(gradient_norms),'gradient_norm_max':max(gradient_norms),
           'unquantized_transform_relative_l2':controls,
           'scope':('upstream SVD Kronecker transforms; layer-shared, 16-expert local calibration; no learned clipping'
                    if method=='FlatQuant-local-HW' else
                    'learned local block rotations (128/64), Cayley parameterization + Adam; no global R1/R2 or language-model loss')}
    return prepared,t13,t2,audit

def fit_learned(method,w13,w2,cal,progress=None,validation=None):
    if method=='AutoRound-HW':return fit_round(w13,w2,cal,progress,validation)
    if method in ('FlatQuant-local-HW','SpinQuant-local-HW'):return fit_transform(method,w13,w2,cal,progress,validation)
    raise ValueError(method)
