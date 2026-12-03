"""Freeze calibration sets for the full-model stacking study. Evaluation texts stay untouched.

math8k : the 6 train traces used by method_comparison_20261021 (same token ids)
math64k: those 6 plus further OpenThoughts math traces from the same shuffled order
mix64k : ~half math, plus local Chinese docs, English docs and Python standard-library code
Validation (for learned rounding only): the earlier 2 math traces plus one chunk per added domain.
"""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import random
import sys
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from adapters import MODELS
REPO=ROOT.parents[1];MC=ROOT.parent/'method_comparison_20261021'
AR=MC/'reference/autoround'
STD=Path(heapq.__file__).parent
SOURCES={
 'zh':[REPO/'docs/architecture/routed-ffn-original.md',REPO/'docs/architecture/routed-ffn-w4a8.md',
       REPO/'ffn_probe/DeepSeek_FFN_量化误差归因实验方案.md',REPO/'ffn_probe/原模型共享FFN_流程图方案.md',
       AR/'docs/step_by_step_CN.md',AR/'docs/awq_details_CN.md',AR/'README_CN.md'],
 'en':[AR/'docs/step_by_step.md',AR/'docs/tips_and_tricks.md',AR/'docs/rotation_details.md',AR/'docs/moe.md',
       AR/'docs/opt_rtn.md',REPO/'ffn_probe/README.md',AR/'README.md'],
 'code':[STD/n for n in ['heapq.py','textwrap.py','statistics.py','bisect.py','shlex.py','csv.py','fractions.py','json/encoder.py']],
}
BUDGET={'math64k':64000,'mix_math':32000,'mix_domain':10500}

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='glm');a=p.parse_args();key=a.model
    out=ROOT/'inputs';out.mkdir(exist_ok=True)
    tok=Tokenizer.from_file(str(Path(MODELS[key])/'tokenizer.json'))
    cfg=json.loads((Path(MODELS[key])/'config.json').read_text());cfg=cfg.get('text_config',cfg);bos=cfg.get('bos_token_id')
    encode=lambda text:([bos] if bos is not None else [])+tok.encode(text,add_special_tokens=False).ids
    old=json.loads((MC/'inputs'/f'{key}.json').read_text())
    held_out=[r for r in old if r['split'] in ('math','custom')]
    eval_math={x['text'] for x in json.loads((ROOT.parent/'inputs/traces.json').read_text())}
    eval_custom=[x['text'] for x in json.loads((ROOT.parent/'inputs_custom8/traces.json').read_text())]
    records=[{'sample_id':r['sample_id'],'domain':'math','role':'train' if r['split']=='train' else 'validation',
              'sets':['math8k','math64k','mix64k'] if r['split']=='train' else [],'input_ids':r['input_ids']}
             for r in old if r['split'] in ('train','validation')]
    used={r['sample_id'] for r in records};total=sum(len(r['input_ids']) for r in records if r['role']=='train')
    source=REPO/'ffn_probe/data/OpenThoughts-114k/metadata/train-00000-of-00012.parquet'
    table=pq.read_table(source,columns=['problem','deepseek_reasoning','deepseek_solution']).to_pylist()
    order=list(range(len(table)));random.Random(20261021).shuffle(order)
    for index in order:
        if total>=BUDGET['math64k']:break
        row=table[index];name=f'cal_row_{index}'
        if name in used or not all(isinstance(row[c],str) and row[c].strip() for c in row):continue
        text='\n\n'.join(row[c] for c in ['problem','deepseek_reasoning','deepseek_solution'])
        if text in eval_math or not 2000<=len(text)<=9000:continue
        ids=encode(text)
        if not 512<=len(ids)<=2048:continue
        sets=['math64k']+(['mix64k'] if total<BUDGET['mix_math'] else [])
        records.append({'sample_id':name,'domain':'math','role':'train','sets':sets,'input_ids':ids,
                        'text_sha256':hashlib.sha256(text.encode()).hexdigest()})
        total+=len(ids)
    provenance={}
    for domain,paths in SOURCES.items():
        count=0;chunks=[]
        for path in paths:
            text=path.read_text();provenance[str(path)]=hashlib.sha256(text.encode()).hexdigest()
            lines=text.splitlines(keepends=True);piece='';made=0
            for line in lines:
                if len(encode(piece+line))>1500:
                    chunks.append((path,made,piece));made+=1;piece=''
                    if made==3:break
                piece+=line
            if made<3 and len(piece)>400:chunks.append((path,made,piece))
        # The first chunk of the last file is validation; training fills the budget in order.
        for j,(path,part,piece) in enumerate(chunks):
            assert not any(e[:80] in piece or piece[:80] in e for e in eval_custom),'Calibration overlaps a held-out text'
            ids=encode(piece);validation=path==paths[-1] and part==0
            if not validation and count>=BUDGET['mix_domain']:continue
            records.append({'sample_id':f'{domain}_{path.stem}_{part}','domain':domain,
                'role':'validation' if validation else 'train','sets':[] if validation else ['mix64k'],
                'input_ids':ids,'text_sha256':hashlib.sha256(piece.encode()).hexdigest()})
            if not validation:count+=len(ids)
    held={tuple(r['input_ids']) for r in held_out}
    assert not any(tuple(r['input_ids']) in held for r in records)
    (out/f'{key}_cal.json').write_text(json.dumps(records,ensure_ascii=False))
    summary={'model':key,'sources':provenance,'openthoughts_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'sets':{}}
    for name in ['math8k','math64k','mix64k']:
        rows=[r for r in records if name in r['sets']]
        summary['sets'][name]={'texts':len(rows),'tokens':sum(len(r['input_ids']) for r in rows),
            'by_domain':{d:sum(len(r['input_ids']) for r in rows if r['domain']==d) for d in ['math','zh','en','code']}}
    val=[r for r in records if r['role']=='validation']
    summary['validation']={'texts':len(val),'tokens':sum(len(r['input_ids']) for r in val)}
    (out/f'{key}_cal_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n')
    print(json.dumps(summary['sets'],indent=1),summary['validation'])

if __name__=='__main__':main()
