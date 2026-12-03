import json,statistics as st,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from configs import CONFIGS
model=sys.argv[1] if len(sys.argv)>1 else 'glm'
layers=sorted({int(p.name[1:4]) for p in (ROOT/'results/screen'/model).glob('L*.json')})
rows=[]
for name in CONFIGS:
    vals={}
    for L in layers:
        p=ROOT/'results/screen'/model/f'L{L:03d}_{name}.json'
        if not p.exists():break
        r=json.loads(p.read_text())
        for split in ('math','custom'):
            for kind in ('decoder','ffn'):
                vals.setdefault((split,kind),[]).append(st.median(s[kind]['token_rel_l2_median'] for s in r['samples'] if s['split']==split))
        vals.setdefault('fit',[]).append(r['fit_seconds'])
    else:
        rows.append((name,{k:st.mean(v) for k,v in vals.items()}))
base=dict(rows)['RTN'];mse=dict(rows)['RTN+MSE']
print(f'{model} layers {layers}')
print('| 配置 | 整层误差 数学 | 整层误差 自编 | 相对 RTN+MSE 数学/自编 | FFN 数学 | FFN 自编 | 拟合秒/层 |')
print('|---|---:|---:|---:|---:|---:|---:|')
for name,v in sorted(rows,key=lambda r:r[1][('math','decoder')]+r[1][('custom','decoder')]):
    dm,dc=v[('math','decoder')],v[('custom','decoder')]
    print(f"| {name} | {dm*100:.3f}% | {dc*100:.3f}% | {100*(1-dm/mse[('math','decoder')]):+.1f}% / {100*(1-dc/mse[('custom','decoder')]):+.1f}% | {v[('math','ffn')]*100:.2f}% | {v[('custom','ffn')]*100:.2f}% | {v['fit']:.1f} |")
