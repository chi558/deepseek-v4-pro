"""Run (model, stack, GiB) jobs on shared GPUs, skipping finished ones.

A job starts on a GPU only if its memory cap fits beside what is in use there now plus the
part of their caps that this queue's running jobs have not allocated yet.
"""
import argparse,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--jobs',required=True);p.add_argument('--tag',default='full2')
p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--margin-gib',type=float,default=3);p.add_argument('--max-per-gpu',type=int,default=4);a=p.parse_args()
pending=[l.split('\t') for l in Path(a.jobs).read_text().splitlines() if l.strip()]
pending=[(m,s,float(n)) for m,s,n in pending if not (ROOT/'results'/a.tag/m/(s+'.json')).exists()];running=[];failed=[];last=0
active=subprocess.check_output(['ps','-eo','args'],text=True)
pending=[j for j in pending if f'--model {j[0]} --stack {j[1]} --tag {a.tag}' not in active]
def smi(q):return [l.split(', ') for l in subprocess.check_output(['nvidia-smi',q,'--format=csv,noheader,nounits'],text=True).splitlines() if l.strip()]
UUID={u:int(i) for i,u in smi('--query-gpu=index,uuid')}
ALLOWED={int(g) for g in a.gpus.split(',')}
def own(pid):
    """Jobs of this study started by an earlier queue: they keep running and are not another session."""
    try:return b'stacking_20261203/' in Path(f'/proc/{int(pid)}/cmdline').read_bytes()
    except OSError:return True   # already gone
def study_jobs():
    """Every running job of this study, whoever started it: pid -> (gpu, memory cap in GiB)."""
    out={}
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            args=(d/'cmdline').read_bytes().split(b'\0')
            if not any(b'stacking_20261203/full_model2.py' in x for x in args) or b'--mem-gib' not in args:continue
            env=dict(e.split(b'=',1) for e in (d/'environ').read_bytes().split(b'\0') if b'=' in e)
            out[int(d.name)]=(int(env[b'CUDA_VISIBLE_DEVICES']),float(args[args.index(b'--mem-gib')+1]))
        except (OSError,KeyError,ValueError):continue
    return out
def room():
    free={int(i):(int(t)-int(u))/1024 for i,t,u in smi('--query-gpu=index,memory.total,memory.used')}
    used={int(pid):int(mem)/1024 for pid,mem in smi('--query-compute-apps=pid,used_memory')}
    jobs=study_jobs()
    for pid,(g,cap) in jobs.items():free[g]-=max(0.,cap-used.get(pid,0.))   # memory a job may still take
    for uuid,pid in smi('--query-compute-apps=gpu_uuid,pid'):   # no sharing with other sessions
        if int(pid) not in jobs and not own(pid):free[UUID[uuid]]=0.
    for g in free:
        if g not in ALLOWED:free[g]=0.
    return free
while pending or running:
    for item in list(running):
        proc,g,m,s,need=item
        if proc.poll() is not None:
            running.remove(item);print(time.strftime('%H:%M:%S'),f'done {m} {s} gpu{g} exit {proc.returncode}',flush=True)
            if proc.returncode:failed.append((m,s))
    if pending and time.time()-last>8:
        free=room();load={g:sum(1 for r in running if r[1]==g) for g in free}
        for k,(m,s,need) in enumerate(pending):
            fits=[g for g in free if free[g]>=need+a.margin_gib and load[g]<a.max_per_gpu]
            if not fits:continue
            g=max(fits,key=free.get);pending.pop(k)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'}
            log=(ROOT/'logs'/f'{a.tag}_{m}_{s}.log').open('w')
            running.append((subprocess.Popen([sys.executable,str(ROOT/'full_model2.py'),'--model',m,'--stack',s,'--tag',a.tag,'--mem-gib',str(need)],
                            stdout=log,stderr=subprocess.STDOUT,env=env),g,m,s,need));last=time.time()
            print(time.strftime('%H:%M:%S'),f'start {m} {s} gpu{g} ({need:g} GiB, {len(pending)} pending)',flush=True);break
    time.sleep(4)
print('queue complete; failed:',failed,flush=True)
