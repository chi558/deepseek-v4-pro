"""Small accelerator correctness/graph tests, never use the serving model."""
import hashlib,json,time
from pathlib import Path
import torch
import numpy as np
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.fused_moe.activation import MoEActivation,apply_moe_activation
from routed_w4a8_kernels import quantize_act,fake_quant_output,grouped_gemm,sum_experts
ROOT=Path(__file__).resolve().parents[1]

def refq(x):
    # CPU IEEE division avoids the accelerator's scalar-divide reciprocal
    # optimization changing an exact half-way rounding case.
    b=x.float().cpu().numpy().reshape(x.shape[0],-1,128)
    am=np.max(np.abs(b),axis=-1)
    s=np.where(am==0,np.float32(1),np.maximum(am/np.float32(127),np.finfo(np.float32).tiny))
    q=np.clip(np.rint(b/s[...,None]),-127,127).astype(np.int8).reshape(x.shape)
    return torch.from_numpy(q).to(x.device),torch.from_numpy(s).to(x.device)

def weights(e,n,k,gn,gk):
    qi=torch.randint(-7,8,(e,n,k),device='cuda',dtype=torch.int8)
    u=qi.to(torch.int16)&15
    packed=(u[...,0::2]|(u[...,1::2]<<4)).to(torch.uint8).contiguous()
    scales=(torch.rand(e,n//gn,k//gk,device='cuda')+.1)*.004
    return qi,packed,scales

def reference(a,sa,wi,sw,ids,gn,gk,div,weights=None):
    e,n,k=wi.shape
    rows=ids.numel()
    out=torch.zeros(rows,n,device=a.device,dtype=torch.float32)
    bound=torch.zeros_like(out)
    for expert in range(e):
        route=torch.where(ids.flatten()==expert)[0]
        if not route.numel():continue
        ar=route//div
        val=torch.zeros(route.numel(),n,device=a.device,dtype=torch.float32)
        bs=torch.zeros_like(val)
        for start in range(0,k,gk):
            integer=a[ar,start:start+gk].float() @ wi[expert,:,start:start+gk].float().T
            part=integer*sa[ar,start//128,None]*sw[expert,:,start//gk].repeat_interleave(gn)[None,:]
            val+=part; bs+=part.abs()
        if weights is not None:val*=weights.flatten()[route,None];bs*=weights.flatten()[route,None].abs()
        out[route]=val;bound[route]=bs
    return out,bound

def main():
    torch.cuda.set_device(0);torch.manual_seed(42)
    results=[]
    for shape in [(1,7168),(17,384),(129,7168)]:
        x=torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
        x[0,:128]=0
        q,s=quantize_act(x);rq,rs=refq(x)
        assert torch.equal(q,rq),(shape,'quant integers')
        assert torch.allclose(s,rs,rtol=2e-7,atol=0),(shape,'scales')
        fq=fake_quant_output(x)
        rf=(rq.reshape(shape[0],-1,128).float()*rs[...,None]).reshape(shape).bfloat16()
        assert torch.equal(fq,rf),(shape,'fake quant')
        results.append({'test':'quant128','shape':shape,'passed':True})
    e,h,i,topk=3,7168,384,2
    wi13,w13,s13=weights(e,2*i,h,64,128)
    wi2,w2,s2=weights(e,h,i,128,64)
    for m in [1,7,33]:
        x=torch.randn(m,h,device='cuda',dtype=torch.bfloat16)
        ids=torch.randint(0,e,(m,topk),device='cuda',dtype=torch.int32)
        rw=torch.rand(m,topk,device='cuda');rw/=rw.sum(-1,keepdim=True)
        sorted_ids,experts,padded=moe_align_block_size(ids,16,e,pad_sorted_ids=True)
        aq,sa=quantize_act(x)
        out=torch.empty(m*topk,2*i,device='cuda',dtype=torch.float32)
        gu=grouped_gemm(aq,sa,w13,s13,sorted_ids,experts,padded,rw,m*topk,topk,64,128,16,out=out)
        ref,bound=reference(aq,sa,wi13,s13,ids,64,128,topk)
        err=(gu-ref).abs()
        assert bool((err<=1e-5*bound+1e-6).all()),('w13',m,err.max().item())
        hidden=torch.empty(m*topk,i,device='cuda',dtype=torch.bfloat16)
        apply_moe_activation(MoEActivation.SILU,hidden,gu.bfloat16(),clamp_limit=10.0)
        hq,hs=quantize_act(hidden)
        down=grouped_gemm(hq,hs,w2,s2,sorted_ids,experts,padded,rw,m*topk,1,128,64,16,
                          out=torch.empty(m*topk,h,device='cuda',dtype=torch.float32),mul_router=True)
        ref2,bound2=reference(hq,hs,wi2,s2,ids,128,64,1,rw)
        err2=(down-ref2).abs()
        assert bool((err2<=1e-5*bound2+1e-6).all()),('w2',m,err2.max().item())
        summed=sum_experts(down.bfloat16(),topk)
        assert torch.equal(summed,down.bfloat16().reshape(m,topk,h).float().sum(1).bfloat16())
        results.append({'test':'two_gemms','m':m,'passed':True,'max_w13_error':err.max().item(),
                        'max_w2_error':err2.max().item()})
    # Capture/replay includes sorting, quantization and the true INT8 kernel.
    def run():
        si,ei,p=moe_align_block_size(ids,16,e,pad_sorted_ids=True)
        a,s=quantize_act(x)
        y=grouped_gemm(a,s,w13,s13,si,ei,p,rw,m*topk,topk,64,128,16)
        return fake_quant_output(y)
    for _ in range(3):run()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):captured=run()
    g.replay();torch.cuda.synchronize()
    assert torch.equal(captured,run())
    x.mul_(0.7)
    g.replay();torch.cuda.synchronize()
    assert torch.equal(captured,run())
    results.append({'test':'cuda_graph_replay_changed_input','passed':True})
    record={'passed':True,'device':torch.cuda.get_device_name(0),'tests':results,
            'kernel_sha256':hashlib.sha256((ROOT/'runtime/routed_w4a8_kernels.py').read_bytes()).hexdigest()}
    (ROOT/'validation/kernels.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
