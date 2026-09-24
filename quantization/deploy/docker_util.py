"""Clone the frozen service configuration without exposing environment secrets."""
import copy
import http.client
import json
from pathlib import Path
import socket

ROOT=Path(__file__).resolve().parents[1]
BASE='5e9159b462e81dc79a1f63d46549446c36e926f0280b15b96a2d51930c6097d1'
VLLM='/usr/local/lib/python3.12/site-packages/vllm'

class Connection(http.client.HTTPConnection):
    def connect(self):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout); self.sock.connect('/var/run/docker.sock')

def api(method,path,body=None,timeout=150):
    c=Connection('localhost',timeout=timeout)
    c.request(method,path,body=json.dumps(body).encode() if body is not None else None,
              headers={'Content-Type':'application/json'})
    r=c.getresponse(); raw=r.read(); status=r.status; c.close()
    if not 200<=status<300: raise RuntimeError(f'Docker {method} {path}: {status}: {raw[:300]!r}')
    return json.loads(raw) if raw else None

def body(command,patches=False,helper=False):
    old=api('GET',f'/containers/{BASE}/json')
    host=copy.deepcopy(old['HostConfig']); binds=[]
    for bind in host.get('Binds') or []:
        src,rest=bind.split(':',1)
        if src.startswith('/mainroot/') and Path(src.removeprefix('/mainroot')).exists():
            src=src.removeprefix('/mainroot')
        binds.append(src+':'+rest)
    binds.append(f'{ROOT}:{ROOT}:rw')
    if patches:
        for local,target in [('quant_config.py','models/deepseek_v4/quant_config.py'),
                             ('moe_runner.py','model_executor/layers/fused_moe/runner/moe_runner.py')]:
            binds.append(f'{ROOT}/runtime/{local}:{VLLM}/{target}:ro')
    host['Binds']=binds
    env=dict(x.split('=',1) for x in old['Config']['Env'] if '=' in x)
    env['PYTHONPATH']=str(ROOT/'runtime')+(':'+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['CHI_MOE_ACT_FAKE_QUANT']='off' if patches else env.get('CHI_MOE_ACT_FAKE_QUANT','off')
    if helper:env['CUDA_VISIBLE_DEVICES']='8'
    return {'Image':old['Image'],'Entrypoint':old['Config']['Entrypoint'],'Cmd':command,
            'Env':[k+'='+v for k,v in env.items()],'WorkingDir':str(ROOT),
            'HostConfig':host,'Labels':{'chi.task':'deepseek-v4-pro-w4a8'}}

if __name__=='__main__':
    b=body(['sleep','infinity'],helper=True)
    cid=api('POST','/containers/create?name=chi-v4-w4a8-validation',b)['Id']
    api('POST',f'/containers/{cid}/start')
    (ROOT/'helper.json').write_text(json.dumps({'container_id':cid})+'\n')
    print(cid)
