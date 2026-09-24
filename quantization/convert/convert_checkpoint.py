"""Stream a mixed DeepSeek checkpoint, replacing only routed FFN tensors.

CPU-only. Source safetensors bytes are never modified. Each completed output
shard is committed atomically and accompanied by a resumable validation record.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/workspace/chi/v4-pro-eval/model-cache/DeepSeek-V4-Pro')
OUTPUT = ROOT / 'checkpoint'
REVISION = 'b5968e9190ef611bbf34a7229255be88a0e937c1'
FORMAT = 'chi_routed_w4a8_v1'
PATTERN = re.compile(r'^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$')
FP4 = np.asarray([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
SPEC = {
    'format': FORMAT, 'source_revision': REVISION, 'source_weight_format': 'mxfp4',
    'conversion': 'mxfp4_decode_then_int4_2d',
    'weight_range': [-7,7], 'activation_range': [-127,127],
    'weight_groups': {'w1':[64,128], 'w3':[64,128], 'w2':[128,64]},
    'activation_group': 128, 'scale_dtype': 'float32', 'rounding':'nearest_even',
    'zero_point':0, 'packing':'even_low_nibble_odd_high_nibble_twos_complement',
    'scale_policy':'absmax_div_qmax_fp32_tiny_floor_zero_group_scale_one',
    'router_weight_placement':'post_w2',
    'output_fake_quant': {'enabled':True, 'dtype':'int8', 'range':[-127,127],
                         'group_size':128, 'compute_dtype':'float32',
                         'input_output_dtype':'bfloat16',
                         'placement':'after_routed_expert_sum_and_tp_before_shared_add'},
}
# Hardware-arithmetic format for quantization/hardware_grouped: one power-of-two
# scale per weight block (W1/W3: N64 x K128, W2: N128 x K64), stored as UE8M0 (F8_E8M0 in the
# safetensors header, like the official checkpoint's expert scales): byte
# u = E + 127 means 2**E. u = 0 is reserved for an all-zero block (the runtime
# maps it to the kernel's ZERO_GROUP exponent), so data exponents are
# [-126, 127]; u = 255 (NaN in UE8M0) is never written.
FORMAT_HW = 'chi_routed_w4a8_hw_v1'
ZERO_GROUP = -128  # Kernel exponent for an all-zero block (UE8M0 byte 0).
SPEC_HW = {
    'format': FORMAT_HW, 'source_revision': REVISION, 'source_weight_format': 'mxfp4',
    'conversion': 'mxfp4_decode_then_int4_pow2_blocks',
    'weight_range': [-7,7], 'activation_range': [-127,127],
    'weight_groups': {'w1':[64,128], 'w3':[64,128], 'w2':[128,64]},
    'activation_group': 128, 'scale_dtype': 'ue8m0', 'zero_group_scale_code': 0,
    'exponent_policy': 'ceil_log2_absmax_div_qmax', 'rounding': 'nearest_even',
    'zero_point': 0, 'packing': 'even_low_nibble_odd_high_nibble_twos_complement',
    'gemm': {'arithmetic':'int18_aligned_int41_int48', 'right_shift':'arithmetic',
             'group_output_blocks':1, 'output':'bfloat16'},
    'swiglu_compute': 'float32',
    'router_weight_placement': 'post_w2', 'router_weight_input': 'bfloat16',
    'output_fake_quant': {'enabled': False},
}
SPECS = {FORMAT: SPEC, FORMAT_HW: SPEC_HW}

def now():
    return datetime.now(timezone.utc).isoformat()

def atomic_json(path, obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def header(path):
    with Path(path).open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        if n > 100_000_000:
            raise ValueError('Unexpected safetensors header length')
        return json.loads(f.read(n)), 8+n

def view(mm, base, info):
    begin,end=info['data_offsets']
    return mm[base+begin:base+end].reshape(info['shape'])

def decode_mxfp4(packed, scale_codes):
    """Published MXFP4 bytes + E8M0 scales -> exact FP32 (also exact BF16) values."""
    n,k2=packed.shape
    k=k2*2
    assert scale_codes.shape==(n,k//32)
    if np.any(scale_codes==255):
        raise ValueError('Non-finite E8M0 source scale')
    scales=np.ldexp(np.ones_like(scale_codes,dtype=np.float32),
                    scale_codes.astype(np.int32)-127)
    decoded=np.empty((n,k),np.float32)
    decoded[:,0::2]=FP4[packed&15]
    decoded[:,1::2]=FP4[packed>>4]
    decoded.reshape(n,k//32,32)[:]*=scales[:,:,None]
    if not np.isfinite(decoded).all():
        raise ValueError('Non-finite decoded weight')
    return decoded

def pack_codes(q):
    codes=(q.astype(np.int8).view(np.uint8)&15)
    return np.ascontiguousarray(codes[:,0::2]|(codes[:,1::2]<<4))

def quantize_fp4_hw(packed, scale_codes, gn, gk):
    """MXFP4 -> INT4 codes and UE8M0 scale bytes (2**E, E = ceil(log2(absmax/7))) per gn x gk block."""
    decoded=decode_mxfp4(packed, scale_codes)
    n,k=decoded.shape
    assert n%gn==0 and k%gk==0
    blocks=decoded.reshape(n//gn,gn,k//gk,gk)
    amax=np.max(np.abs(blocks),axis=(1,3))
    fraction,power=np.frexp(amax)
    exponent=power.astype(np.int32)-3+(fraction>np.float32(7/8))
    zero=amax==0
    if np.any(~zero&((exponent<-126)|(exponent>127))):
        raise ValueError('Weight exponent outside the UE8M0 data range [-126,127]')
    # Power-of-two division is exact; zero blocks divide by 1 and stay zero.
    q=np.ldexp(blocks,-np.where(zero,0,exponent)[:,None,:,None])
    np.rint(q,out=q)
    np.clip(q,-7,7,out=q)
    codes=np.where(zero,0,exponent+127).astype(np.uint8)
    return pack_codes(q.reshape(n,k)),np.ascontiguousarray(codes)

def quantize_fp4(packed, scale_codes, gn, gk):
    """Decode the published MXFP4 operands before linear signed INT4 quantization."""
    n,k2=packed.shape
    k=k2*2
    assert n%gn==0 and k%gk==0 and scale_codes.shape==(n,k//32)
    if np.any(scale_codes==255):
        raise ValueError('Non-finite E8M0 source scale')
    scales=np.ldexp(np.ones_like(scale_codes,dtype=np.float32),
                    scale_codes.astype(np.int32)-127)
    decoded=np.empty((n,k),np.float32)
    decoded[:,0::2]=FP4[packed&15]
    decoded[:,1::2]=FP4[packed>>4]
    decoded.reshape(n,k//32,32)[:]*=scales[:,:,None]
    if not np.isfinite(decoded).all():
        raise ValueError('Non-finite decoded weight')
    blocks=decoded.reshape(n//gn,gn,k//gk,gk)
    amax=np.max(np.abs(blocks),axis=(1,3))
    sw=np.where(amax==0,np.float32(1),np.maximum(amax/np.float32(7),
                   np.finfo(np.float32).tiny)).astype(np.float32)
    blocks/=sw[:,None,:,None]
    np.rint(blocks,out=blocks)
    np.clip(blocks,-7,7,out=blocks)
    codes=(decoded.astype(np.int8).view(np.uint8)&15)
    new_packed=np.ascontiguousarray(codes[:,0::2]|(codes[:,1::2]<<4))
    return new_packed,np.ascontiguousarray(sw)

def expected_layout(old, fmt=FORMAT):
    spec=SPECS[fmt]
    out={'__metadata__':{**old.get('__metadata__',{}),'chi_routed_quant':fmt}}
    offset=0
    for key,item in old.items():
        if key=='__metadata__': continue
        info={k:v for k,v in item.items() if k!='data_offsets'}
        matched=PATTERN.fullmatch(key)
        size=item['data_offsets'][1]-item['data_offsets'][0]
        if matched:
            layer,expert,matrix,kind=matched.groups()
            if not (0<=int(layer)<61 and 0<=int(expert)<384):
                raise ValueError('Unexpected routed expert index: '+key)
            if kind=='weight':
                logical=(7168,3072) if matrix=='w2' else (3072,7168)
                assert tuple(info['shape'])==(logical[0],logical[1]//2),key
                assert info['dtype'] in ('I8','U8'),key
                info['dtype']='U8'
            else:
                assert info['dtype']=='F8_E8M0',key
                n,k=(7168,3072) if matrix=='w2' else (3072,7168)
                assert info['shape']==[n,k//32],key
                gn,gk=spec['weight_groups'][matrix]
                info['shape']=[n//gn,k//gk]
                info['dtype']='F8_E8M0' if fmt==FORMAT_HW else 'F32'
                size=int(np.prod(info['shape']))*(1 if fmt==FORMAT_HW else 4)
        info['data_offsets']=[offset,offset+size]
        offset+=size
        out[key]=info
    return out,offset

def convert_shard(filename, fmt=FORMAT, output=OUTPUT):
    started=time.monotonic()
    output=Path(output)
    src=SOURCE/filename; dst=output/filename
    record_path=output.parent/'conversion'/f'{filename}.json'
    script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if record_path.exists() and dst.exists():
        record=json.loads(record_path.read_text())
        if (record.get('format')==fmt and record.get('converter_sha256')==script_sha
                and dst.stat().st_size==record['bytes']):
            return {**record,'resumed':True}
        raise RuntimeError('Existing output has mismatched identity: '+filename)
    old,base=header(src)
    out,total=expected_layout(old,fmt)
    h=json.dumps(out,separators=(',',':')).encode()
    h+=b' '*((-len(h))%8)
    mm=np.memmap(src,mode='r',dtype=np.uint8)
    temp=dst.with_suffix('.safetensors.tmp')
    cache={}
    quant_count=0; copied=0; digest=hashlib.sha256()
    with temp.open('wb') as f:
        pre=struct.pack('<Q',len(h))+h
        f.write(pre); digest.update(pre)
        for key,item in old.items():
            if key=='__metadata__': continue
            matched=PATTERN.fullmatch(key)
            if matched:
                matrix,kind=matched.group(3,4)
                stem=key.rsplit('.',1)[0]
                if stem not in cache:
                    wi=old[stem+'.weight']; si=old[stem+'.scale']
                    if fmt==FORMAT_HW:
                        q,s=quantize_fp4_hw(view(mm,base,wi),view(mm,base,si),
                                           *SPEC_HW['weight_groups'][matrix])
                    else:
                        q,s=quantize_fp4(view(mm,base,wi),view(mm,base,si),
                                        *SPEC['weight_groups'][matrix])
                    cache[stem]={'weight':q,'scale':s}
                    quant_count+=1
                value=cache[stem].pop(kind)
                payload=memoryview(value).cast('B')
                assert len(payload)==out[key]['data_offsets'][1]-out[key]['data_offsets'][0]
                f.write(payload); digest.update(payload)
                if not cache[stem]: del cache[stem]
            else:
                a,b=item['data_offsets']
                for begin in range(base+a,base+b,16*1024*1024):
                    payload=memoryview(mm[begin:min(begin+16*1024*1024,base+b)])
                    f.write(payload); digest.update(payload)
                copied+=1
        assert not cache
        assert f.tell()==8+len(h)+total
        f.flush(); os.fsync(f.fileno())
    # Header/layout validation is independent of the sequential payload writer.
    checked,checked_base=header(temp)
    assert checked==out and checked_base+total==temp.stat().st_size
    temp.replace(dst)
    record={'file':filename,'format':fmt,'converter_sha256':script_sha,
            'source_revision':REVISION,'sha256':digest.hexdigest(),
            'bytes':dst.stat().st_size,'tensor_bytes':total,'routed_matrices':quant_count,
            'unchanged_tensors':copied,'elapsed_seconds':round(time.monotonic()-started,2),
            'finished_at':now()}
    atomic_json(record_path,record)
    return record

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--shard',action='append')
    parser.add_argument('--format',choices=sorted(SPECS),default=FORMAT)
    parser.add_argument('--output',type=Path,default=OUTPUT,
                        help='checkpoint dir; records/status go to its parent')
    args=parser.parse_args()
    fmt,output=args.format,args.output.resolve()
    if fmt==FORMAT_HW and output==OUTPUT.resolve():
        raise SystemExit('Refusing to write the hardware format over the v1 checkpoint')
    work=output.parent
    output.mkdir(parents=True,exist_ok=True)
    (work/'conversion').mkdir(exist_ok=True)
    index=json.loads((SOURCE/'model.safetensors.index.json').read_text())
    files=sorted(set(index['weight_map'].values()))
    if args.shard: files=args.shard
    state={'state':'converting','started_at':now(),'source_revision':REVISION,
           'format':fmt,'output':str(output),'shards_total':len(files),
           'workers':args.workers,'completed':[]}
    atomic_json(work/'conversion-status.json',state)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={pool.submit(convert_shard,f,fmt,output):f for f in files}
        for future in as_completed(tasks):
            record=future.result()
            state['completed'].append(record)
            state['shards_completed']=len(state['completed'])
            state['matrices_completed']=sum(r['routed_matrices'] for r in state['completed'])
            state['updated_at']=now()
            atomic_json(work/'conversion-status.json',state)
            print(json.dumps({'at':now(),'completed':state['shards_completed'],
                              'file':record['file'],'seconds':record['elapsed_seconds'],
                              'matrices':record['routed_matrices']}),flush=True)
    if args.shard:
        state['state']='selected_shards_complete'
    else:
        assert sum(r['routed_matrices'] for r in state['completed'])==61*384*3
        for p in SOURCE.iterdir():
            if p.name.endswith('.safetensors') or p.name=='model.safetensors.index.json': continue
            if p.name.startswith('.'): continue
            if p.is_dir(): shutil.copytree(p,output/p.name,dirs_exist_ok=True)
            elif p.is_file(): shutil.copy2(p,output/p.name)
        config=json.loads((SOURCE/'config.json').read_text())
        config['chi_routed_ffn_quant']=SPECS[fmt]
        atomic_json(output/'config.json',config)
        index.setdefault('metadata',{})['total_size']=sum(r['tensor_bytes'] for r in state['completed'])
        atomic_json(output/'model.safetensors.index.json',index)
        state['state']='complete'
    state['finished_at']=now()
    atomic_json(work/'conversion-status.json',state)
    if state['state']=='complete':
        atomic_json(output/'quantization-manifest.json',state)
    print(state['state'],flush=True)

if __name__=='__main__':
    main()
