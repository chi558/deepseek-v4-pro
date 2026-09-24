"""Validate every completed shard header and all source/non-target metadata."""
import json,hashlib
import numpy as np
from pathlib import Path
from convert_checkpoint import ROOT,SOURCE,OUTPUT,header,expected_layout,atomic_json,SPEC,PATTERN,view,quantize_fp4

def main():
    state=json.loads((ROOT/'conversion-status.json').read_text())
    assert state['state']=='complete'
    index=json.loads((SOURCE/'model.safetensors.index.json').read_text())
    newindex=json.loads((OUTPUT/'model.safetensors.index.json').read_text())
    assert newindex['weight_map']==index['weight_map']
    records={r['file']:r for r in state['completed']}
    converted=0;total=0;non_target_samples=0
    for fn in sorted(set(index['weight_map'].values())):
        old,_=header(SOURCE/fn)
        expected,bytes_=expected_layout(old)
        actual,base=header(OUTPUT/fn)
        assert actual==expected,fn
        assert (OUTPUT/fn).stat().st_size==base+bytes_==records[fn]['bytes'],fn
        assert records[fn]['converter_sha256']==hashlib.sha256((ROOT/'setup/convert_checkpoint.py').read_bytes()).hexdigest()
        converted+=records[fn]['routed_matrices'];total+=bytes_
        # Inspect unchanged payload bytes too, rather than trusting only headers.
        eligible=[key for key in old if key!='__metadata__' and not PATTERN.fullmatch(key)]
        if eligible:
            key=eligible[0]
            with (SOURCE/fn).open('rb') as src,(OUTPUT/fn).open('rb') as dst:
                _,oldbase=header(SOURCE/fn)
                oa,ob=old[key]['data_offsets'];na,nb=actual[key]['data_offsets']
                for offset in sorted({0,max(0,(ob-oa)//2-32768),max(0,ob-oa-65536)}):
                    length=min(65536,ob-oa-offset)
                    src.seek(oldbase+oa+offset);dst.seek(base+na+offset)
                    assert src.read(length)==dst.read(length),(fn,key,offset)
            non_target_samples+=1
    assert converted==70272 and total==newindex['metadata']['total_size']
    config=json.loads((OUTPUT/'config.json').read_text())
    assert config['chi_routed_ffn_quant']==SPEC
    oldconfig=json.loads((SOURCE/'config.json').read_text())
    assert {k:v for k,v in config.items() if k!='chi_routed_ffn_quant'}==oldconfig
    payload_samples=[]
    for layer,expert in [(0,0),(30,191),(60,383)]:
        for matrix in ['w1','w2','w3']:
            stem=f'layers.{layer}.ffn.experts.{expert}.{matrix}'
            fn=index['weight_map'][stem+'.weight']
            assert index['weight_map'][stem+'.scale']==fn
            old,oldbase=header(SOURCE/fn);new,newbase=header(OUTPUT/fn)
            src=np.memmap(SOURCE/fn,mode='r',dtype=np.uint8)
            dst=np.memmap(OUTPUT/fn,mode='r',dtype=np.uint8)
            q,s=quantize_fp4(view(src,oldbase,old[stem+'.weight']),
                            view(src,oldbase,old[stem+'.scale']),*SPEC['weight_groups'][matrix])
            assert np.array_equal(view(dst,newbase,new[stem+'.weight']),q),stem
            info=new[stem+'.scale'];a,b=info['data_offsets']
            saved=dst[newbase+a:newbase+b].view(np.float32).reshape(info['shape'])
            assert np.array_equal(saved,s),stem
            payload_samples.append(stem)
    record={'passed':True,'shards':len(records),'routed_matrices':converted,
            'tensor_bytes':total,'original_non_target_config_preserved':True,
            'routed_payload_samples':payload_samples,'non_target_payload_samples':non_target_samples,
            'manifest_sha256':hashlib.sha256((OUTPUT/'quantization-manifest.json').read_bytes()).hexdigest()}
    atomic_json(ROOT/'validation/checkpoint.json',record)
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
