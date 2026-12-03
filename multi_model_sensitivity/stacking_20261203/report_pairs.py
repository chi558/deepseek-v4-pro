"""Paired per-text comparison on stable held-out texts: on how many texts does A have lower KL than B?"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
model=sys.argv[1];pairs=[p.split('::') for p in sys.argv[2:]]
load=lambda s:json.loads((ROOT/'results/full'/model/(s+'.json')).read_text())
for a,b in pairs:
    ra,rb=load(a),load(b)
    stable=[s['sample_id'] for s in ra['samples'] if not any(p>=32 for p in s['massive_ref'])]
    ka={s['sample_id']:s['kl']/s['tokens'] for s in ra['samples']};kb={s['sample_id']:s['kl']/s['tokens'] for s in rb['samples']}
    wins=sum(ka[i]<kb[i] for i in stable);ratio=sorted(ka[i]/kb[i] for i in stable)
    print(f'{a}  vs  {b}: lower KL on {wins}/{len(stable)} stable texts; per-text KL ratio median {ratio[len(ratio)//2]:.2f} (min {ratio[0]:.2f}, max {ratio[-1]:.2f})')
