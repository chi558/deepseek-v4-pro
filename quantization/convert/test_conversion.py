"""Check the converter against an independently broadcast reference; CPU only."""
import json
import time
import numpy as np
from convert_checkpoint import SOURCE, ROOT, header, view, quantize_fp4, SPEC, atomic_json

def unpack(p):
    q=np.empty((p.shape[0],p.shape[1]*2),np.int16)
    q[:,::2]=p&15; q[:,1::2]=p>>4
    return np.where(q>=8,q-16,q).astype(np.int8)

def main():
    results=[]
    source=SOURCE/'model-00002-of-00064.safetensors'
    h,base=header(source); mm=np.memmap(source,mode='r',dtype=np.uint8)
    table=np.array([0,.5,1,1.5,2,3,4,6],np.float32)
    for matrix in ('w1','w2','w3'):
        stem='layers.0.ffn.experts.0.'+matrix
        raw=view(mm,base,h[stem+'.weight']); sc=view(mm,base,h[stem+'.scale'])
        gn,gk=SPEC['weight_groups'][matrix]
        t=time.monotonic(); qp,sp=quantize_fp4(raw,sc,gn,gk)
        elapsed=time.monotonic()-t
        nib=np.empty((raw.shape[0],raw.shape[1]*2),np.uint8)
        nib[:,::2]=raw&15; nib[:,1::2]=raw>>4
        ref=table[nib&7]*np.where(nib<8,np.float32(1),np.float32(-1))
        ref*=np.repeat(np.exp2(sc.astype(np.float32)-127),32,axis=1)
        n,k=ref.shape
        # Move group axes first rather than reducing the converter's axis order.
        grouped=ref.reshape(n//gn,gn,k//gk,gk).transpose(0,2,1,3).reshape(n//gn,k//gk,gn*gk)
        rs=np.max(np.abs(grouped),axis=-1)/np.float32(7)
        rs=np.where(rs==0,1,np.maximum(rs,np.finfo(np.float32).tiny)).astype(np.float32)
        assert np.array_equal(sp,rs)
        expanded=np.repeat(np.repeat(rs,gn,axis=0),gk,axis=1)
        rq=np.clip(np.rint(ref/expanded),-7,7).astype(np.int8)
        assert np.array_equal(unpack(qp),rq)
        diff=ref-rq.astype(np.float32)*expanded
        nrmse=float(np.sqrt(np.sum(diff.astype(np.float64)**2)/np.sum(ref.astype(np.float64)**2)))
        results.append({'matrix':matrix,'seconds':round(elapsed,3),'nrmse':nrmse,
                        'shape':list(ref.shape),'scale_shape':list(sp.shape),'passed':True})
    z,s=quantize_fp4(np.zeros((128,128),np.uint8),np.zeros((128,8),np.uint8),64,128)
    assert np.all(z==0) and np.all(s==1)
    atomic_json(ROOT/'validation/converter.json',{'passed':True,'real_matrices':results,'zero_group':True})
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
