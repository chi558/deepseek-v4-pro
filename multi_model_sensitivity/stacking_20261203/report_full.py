"""Whole-model table. Texts whose ORIGINAL model already grows a mid-text massive-activation token are listed apart."""
import json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
model=sys.argv[1] if len(sys.argv)>1 else 'glm';tag=sys.argv[2] if len(sys.argv)>2 else 'full'
rows=[json.loads(p.read_text()) for p in sorted((ROOT/'results'/tag/model).glob('*.json')) if not p.name.endswith('.progress.json')]
unstable={s['sample_id'] for s in rows[0]['samples'] if any(pos>=32 for pos in s['massive_ref'])}
for r in rows:assert {s['sample_id'] for s in r['samples'] if any(pos>=32 for pos in s['massive_ref'])}==unstable
def agg(samples):
    n=sum(s['tokens'] for s in samples);t=lambda k:sum(s[k] for s in samples)
    if not n:return {'n':0,'kl':float('nan'),'agree':float('nan'),'ppl_ref':float('nan'),'ppl_q':float('nan')}
    return {'n':n,'kl':t('kl')/n,'agree':t('agree')/n,'ppl_ref':math.exp(t('nll_ref')/n),'ppl_q':math.exp(t('nll_q')/n)}
def groups(r):
    g={}
    for split in ('math','custom'):
        g[split]=agg([s for s in r['samples'] if s['split']==split and s['sample_id'] not in unstable])
    g['unstable']=agg([s for s in r['samples'] if s['sample_id'] in unstable])
    g['broken']=sum(s['final_rel_l2_median']>1 for s in r['samples'])
    ratios=[s['massive_norm_ratio'] for s in r['samples'] if s['massive_norm_ratio'] is not None]
    g['sink']=sum(ratios)/len(ratios) if ratios else float('nan')
    g['extra_sinks']=sum(len(set(s['massive_q'])-set(s['massive_ref'])) for s in r['samples'])
    g['lost_sinks']=sum(len(set(s['massive_ref'])-set(s['massive_q'])) for s in r['samples'])
    return g
data=[(r,groups(r)) for r in rows];data.sort(key=lambda x:x[1]['math']['kl']+x[1]['custom']['kl'])
g0=data[0][1]
print(f"原模型自身在句中出现巨幅激活 token 的文本（单列）：{sorted(unstable)}")
print(f"稳定文本：数学 {g0['math']['n']} token，自编 {g0['custom']['n']} token；不稳定文本 {g0['unstable']['n']} token\n")
print(f"| 配置 | 校准集 | KL 数学 | KL 自编 | top-1 一致 数学 / 自编 | PPL 数学（原 {g0['math']['ppl_ref']:.3f}） | PPL 自编（原 {g0['custom']['ppl_ref']:.2f}） | 巨幅 token 幅度保留 | 不稳定文本 KL / PPL（原 {g0['unstable']['ppl_ref']:.1f}） | 崩溃文本数 | 分钟 |")
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r,g in data:
    print(f"| {r['stack'].split('@')[0]} | {r['calibration_set'] or '无'} | {g['math']['kl']:.4f} | {g['custom']['kl']:.4f} | {g['math']['agree']*100:.1f}% / {g['custom']['agree']*100:.1f}% | "
          f"{g['math']['ppl_q']:.3f} | {g['custom']['ppl_q']:.2f} | {g['sink']*100:.0f}% | {g['unstable']['kl']:.2f} / {g['unstable']['ppl_q']:.1f} | {g['broken']} | {r['seconds']/60:.0f} |")
