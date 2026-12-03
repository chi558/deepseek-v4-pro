"""Cross-model summary of results/<tag>. KL is over 'stable' held-out texts (original model has no mid-text massive token)."""
import json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
tag=sys.argv[1] if len(sys.argv)>1 else 'full2'
NAMES={'glm':'GLM-4.7-Flash','qwen':'Qwen3.6-35B','hy':'Hy-MT2-30B','kimi':'Kimi-Linear-48B','deepseek':'DeepSeek-V2-Lite','phi':'Phi-3.5-MoE'}
ORDER=['RTN','RTN+MSE','RTN+L3','RTN+R(hmax)','RTN+L3+R(g)','RTN+L3+R(h32)','RTN+L3+R(h128)','RTN+L3+R(hmax)','RTN+L3+R(q)','RTN+L3+R(s32)','RTN+L3+R(s128)',
       'RTN+L3+R(qk8)','RTN+L3+R(qk4)','RTN+L3+R(qk2)','GPTQ+MSE[d20]@mix64k','GPTQ+L3[d20]@mix64k','GPTQ+L3+R(h128)[d20]@mix64k','GPTQ+L3+R(q)[d20]@mix64k',
       'GPTQ+L3+R(hmax)[d20]@mix64k','GPTQ+L3+R(qk4)[d20]@mix64k']
data={}
for m in NAMES:
    for p in sorted((ROOT/'results'/tag/m).glob('*.json')) if (ROOT/'results'/tag/m).exists() else []:
        if not p.name.endswith('.progress.json'):data.setdefault(m,{})[p.name[:-5]]=json.loads(p.read_text())
def stable_ids(m):
    r=data[m]['RTN'];return [s['sample_id'] for s in r['samples'] if not any(p>=32 for p in s['massive_ref'])]
def kl(r,ids,split=None):
    rows=[s for s in r['samples'] if s['sample_id'] in ids and (split is None or s['split']==split)]
    return sum(s['kl'] for s in rows)/max(1,sum(s['tokens'] for s in rows))
def agree(r,ids):
    rows=[s for s in r['samples'] if s['sample_id'] in ids];return sum(s['agree'] for s in rows)/sum(s['tokens'] for s in rows)
models=[m for m in NAMES if m in data and 'RTN' in data[m]]
stacks=[s for s in ORDER if any(s in data[m] for m in models)]+sorted({s for m in models for s in data[m]}-set(ORDER))
print('稳定文本数 / 16：'+'，'.join(f'{NAMES[m]} {len(stable_ids(m))}' for m in models)+'\n')
def table(base,title):
    print(f'## {title}\n');print('| 配置 | '+' | '.join(NAMES[m] for m in models)+f' | 几何均值（模型数） |');print('|---|'+'---:|'*(len(models)+1))
    for s in stacks:
        cells=[];ratios=[]
        for m in models:
            if s in data[m] and base in data[m]:
                ids=stable_ids(m);r=kl(data[m][s],ids)/kl(data[m][base],ids);cells.append(f'{r:.2f}')
                if m!='phi':ratios.append(r)
            else:cells.append('—')
        if ratios:print(f'| {s} | '+' | '.join(cells)+f' | {math.exp(sum(map(math.log,ratios))/len(ratios)):.2f}（{len(ratios)}） |')
    print()
print('## KL（稳定文本，数学 / 多领域），越低越好\n')
print('| 配置 | '+' | '.join(NAMES[m] for m in models)+' |');print('|---|'+'---:|'*len(models))
for s in stacks:
    print(f'| {s} | '+' | '.join(f"{kl(data[m][s],stable_ids(m),'math'):.4f} / {kl(data[m][s],stable_ids(m),'custom'):.4f}" if s in data[m] else '—' for m in models)+' |')
print()
table('RTN','KL 相对 RTN（当前方案）的比值')
table('RTN+L3','KL 相对 RTN+L3 的比值（无数据配置看这张）')
table('GPTQ+L3[d20]@mix64k','KL 相对 GPTQ+L3 的比值（带校准配置看这张）')
def pair(a,b):
    wins=total=0;per=[]
    for m in models:
        if a in data[m] and b in data[m]:
            ids=stable_ids(m);ka={s['sample_id']:s['kl']/s['tokens'] for s in data[m][a]['samples']};kb={s['sample_id']:s['kl']/s['tokens'] for s in data[m][b]['samples']}
            w=sum(ka[i]<kb[i] for i in ids);wins+=w;total+=len(ids);per.append(f"{NAMES[m]} {w}/{len(ids)}")
    return f'{a}  对  {b}：{wins}/{total} 条文本更好（'+'，'.join(per)+'）'
print('## 逐文本配对\n')
for a,b in [p.split('::') for p in sys.argv[2:]]:print('- '+pair(a,b))
print('\n## top-1 一致率、崩溃文本、巨幅 token\n');print('| 配置 | '+' | '.join(NAMES[m] for m in models)+' | 崩溃文本数合计 | 巨幅 token 幅度保留 |');print('|---|'+'---:|'*(len(models)+2))
for s in stacks:
    broken=sum(x['final_rel_l2_median']>1 for m in models if s in data[m] for x in data[m][s]['samples'])
    sink=[];[sink.append(f"{m} {sum(v)/len(v)*100:.0f}%") for m in models if s in data[m] for v in [[x['massive_norm_ratio'] for x in data[m][s]['samples'] if x['massive_norm_ratio'] is not None]] if v]
    print(f'| {s} | '+' | '.join(f"{agree(data[m][s],stable_ids(m))*100:.1f}%" if s in data[m] else '—' for m in models)+f" | {broken} | {'，'.join(sink) or '—'} |")
