"""Same calibration texts for every model (chosen once with the GLM tokenizer), tokenised per model."""
import hashlib,heapq,json,random,sys
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from adapters import MODELS
from prepare_cal import SOURCES,BUDGET,REPO,MC
P=ROOT.parent
def encoder(key):
    path=Path(MODELS[key]);cfg=json.loads((path/'config.json').read_text());cfg=cfg.get('text_config',cfg);bos=cfg.get('bos_token_id')
    if key=='kimi':
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True,local_files_only=True);raw=lambda t:tok.encode(t)
    else:
        tok=Tokenizer.from_file(str(path/'tokenizer.json'));raw=lambda t:tok.encode(t,add_special_tokens=False).ids
    return lambda t:([bos] if bos is not None else [])+raw(t)
def texts():
    """Replays prepare_cal.py with the GLM tokenizer, keeping the text."""
    enc=encoder('glm');out=[]
    cal=json.loads((MC/'inputs/calibration_texts.json').read_text())
    for i,r in enumerate(cal):
        out.append({'sample_id':r['sample_id'],'domain':'math','role':'train' if i<6 else 'validation',
                    'sets':['math8k','math64k','mix64k'] if i<6 else [],'text':r['text']})
    used={r['sample_id'] for r in out};total=sum(len(enc(r['text'])) for r in out if r['role']=='train')
    eval_math={x['text'] for x in json.loads((P/'inputs/traces.json').read_text())}
    eval_custom=[x['text'] for x in json.loads((P/'inputs_custom8/traces.json').read_text())]
    table=pq.read_table(REPO/'ffn_probe/data/OpenThoughts-114k/metadata/train-00000-of-00012.parquet',
                        columns=['problem','deepseek_reasoning','deepseek_solution']).to_pylist()
    order=list(range(len(table)));random.Random(20261021).shuffle(order)
    for index in order:
        if total>=BUDGET['math64k']:break
        row=table[index];name=f'cal_row_{index}'
        if name in used or not all(isinstance(row[c],str) and row[c].strip() for c in row):continue
        text='\n\n'.join(row[c] for c in ['problem','deepseek_reasoning','deepseek_solution'])
        if text in eval_math or not 2000<=len(text)<=9000:continue
        n=len(enc(text))
        if not 512<=n<=2048:continue
        out.append({'sample_id':name,'domain':'math','role':'train','sets':['math64k']+(['mix64k'] if total<BUDGET['mix_math'] else []),'text':text});total+=n
    for domain,paths in SOURCES.items():
        count=0;chunks=[]
        for path in paths:
            piece='';made=0
            for line in path.read_text().splitlines(keepends=True):
                if len(enc(piece+line))>1500:
                    chunks.append((path,made,piece));made+=1;piece=''
                    if made==3:break
                piece+=line
            if made<3 and len(piece)>400:chunks.append((path,made,piece))
        for path,part,piece in chunks:
            assert not any(e[:80] in piece or piece[:80] in e for e in eval_custom)
            validation=path==paths[-1] and part==0
            if not validation and count>=BUDGET['mix_domain']:continue
            out.append({'sample_id':f'{domain}_{path.stem}_{part}','domain':domain,'role':'validation' if validation else 'train',
                        'sets':[] if validation else ['mix64k'],'text':piece})
            if not validation:count+=len(enc(piece))
    return out
def main():
    rows=texts();(ROOT/'inputs').mkdir(exist_ok=True)
    old={r['sample_id']:r['input_ids'] for r in json.loads((ROOT/'inputs/glm_cal.json').read_text())}
    enc=encoder('glm')
    assert [r['sample_id'] for r in rows]==list(old) and all(enc(r['text'])==old[r['sample_id']] for r in rows),'GLM set must be reproduced exactly'
    (ROOT/'inputs/cal_texts.json').write_text(json.dumps([{**r,'text_sha256':hashlib.sha256(r['text'].encode()).hexdigest()} for r in rows],ensure_ascii=False))
    for key in sys.argv[1:]:
        enc=encoder(key);cal=[{k:v for k,v in r.items() if k!='text'}|{'input_ids':enc(r['text'])} for r in rows]
        (ROOT/'inputs'/f'{key}_cal.json').write_text(json.dumps(cal,ensure_ascii=False))
        if key=='deepseek':
            ev=[{'sample_id':r['sample_id'],'split':s,'input_ids':r['input_ids']} for folder,s in [('inputs_deepseek','math'),('inputs_custom8_deepseek','custom')]
                for r in json.loads((P/folder/'deepseek.json').read_text())]
        else:ev=[r for r in json.loads((MC/'inputs'/f'{key}.json').read_text()) if r['split'] in ('math','custom')]
        held={tuple(r['input_ids']) for r in ev};assert not any(tuple(r['input_ids']) in held for r in cal)
        (ROOT/'inputs'/f'{key}_eval.json').write_text(json.dumps(ev,ensure_ascii=False))
        tok=lambda name:sum(len(r['input_ids']) for r in cal if name in r['sets'])
        print(key,'mix64k tokens',tok('mix64k'),'math8k',tok('math8k'),'eval',sum(len(r['input_ids']) for r in ev),'max text',max(len(r['input_ids']) for r in cal),flush=True)
if __name__=='__main__':main()
