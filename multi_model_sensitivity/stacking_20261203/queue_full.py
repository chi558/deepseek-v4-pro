"""Launch whole-model stacks one by one onto whichever GPU has room, leaving a margin for other jobs."""
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--stacks',nargs='+',required=True);p.add_argument('--model',default='glm')
p.add_argument('--tag',default='full');p.add_argument('--need-gib',type=float,default=6);p.add_argument('--margin-gib',type=float,default=3.5)
p.add_argument('--max-per-gpu',type=int,default=2);p.add_argument('--max-total',type=int,default=6);a=p.parse_args()
pending=[s for s in a.stacks if not (ROOT/'results'/a.tag/a.model/(s+'.json')).exists()];running=[]
def free():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used','--format=csv,noheader,nounits'],text=True)
    return {int(i):(int(t)-int(u))/1024 for i,t,u in (l.split(',') for l in out.splitlines())}
last=0
while pending or running:
    running=[(proc,g,s) for proc,g,s in running if proc.poll() is None or print(f'done {s} gpu{g} exit {proc.returncode}',flush=True)]
    if pending and len(running)<a.max_total and time.time()-last>40:   # let the previous launch reach its footprint
        room=free();choice=[g for g in sorted(room,key=room.get,reverse=True)
                            if room[g]>=a.need_gib+a.margin_gib and sum(1 for _,gg,_ in running if gg==g)<a.max_per_gpu]
        if choice:
            g=choice[0];s=pending.pop(0)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'}
            log=(ROOT/'logs'/f'{a.tag}_{a.model}_{s.replace("/","_")}.log').open('a')
            proc=subprocess.Popen([sys.executable,str(ROOT/'full_model.py'),'--model',a.model,'--stack',s,'--tag',a.tag,'--mem-gib',str(a.need_gib)],
                                  stdout=log,stderr=subprocess.STDOUT,env=env)
            running.append((proc,g,s));last=time.time();print(f'start {s} gpu{g} free {room[g]:.1f}GiB',flush=True)
    time.sleep(10)
print('queue complete',flush=True)
