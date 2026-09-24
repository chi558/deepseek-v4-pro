"""Switch the idle service after validation; restore the original on startup failure."""
import hashlib,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
from convert_checkpoint import ROOT,atomic_json,now
from docker_util import api,body,BASE
MODEL_NAME='chi-deepseek-v4-pro-w4a8'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(state):
    state['updated_at']=now();atomic_json(ROOT/'deployment-status.json',state)
    print(json.dumps({k:v for k,v in state.items() if k not in ['command','smoke']}),flush=True)

def smoke():
    sys.path.insert(0,str(ROOT/'checkpoint/encoding'))
    from encoding_dsv4 import encode_messages,parse_message_from_completion_text
    prompt=encode_messages([{'role':'user','content':'What is 1 + 1? Answer briefly.'}],
                           thinking_mode='thinking',reasoning_effort='high')
    payload={'model':MODEL_NAME,'prompt':prompt,'max_tokens':1024,'temperature':0,'seed':42,
             'stream':True,'stream_options':{'include_usage':True},
             'add_special_tokens':False,'skip_special_tokens':False}
    req=urllib.request.Request('http://127.0.0.1:18084/v1/completions',data=json.dumps(payload).encode(),
                               headers={'Content-Type':'application/json'})
    parts=[];usage={};finish=None;done=False;t=time.monotonic()
    with urllib.request.urlopen(req,timeout=1800) as response:
        for line in response:
            line=line.decode().strip()
            if not line.startswith('data: '):continue
            data=line[6:]
            if data=='[DONE]':done=True;break
            event=json.loads(data)
            if event.get('error'):raise RuntimeError(str(event['error']))
            if event.get('usage'):usage=event['usage']
            for choice in event.get('choices',[]):
                parts.append(choice.get('text',''))
                if choice.get('finish_reason'):finish=choice['finish_reason']
    raw=''.join(parts)
    record={'raw':raw,'usage':usage,'finish_reason':finish,'sse_done':done,
            'elapsed_seconds':time.monotonic()-t,'expected_answer':'2'}
    parsing_text=raw
    if finish=='stop' and not parsing_text.endswith('<｜end▁of▁sentence｜>'):
        parsing_text+='<｜end▁of▁sentence｜>'
    try:record['parsed']=parse_message_from_completion_text(parsing_text,thinking_mode='thinking')
    except Exception as e:record['parse_error']=str(e)
    atomic_json(ROOT/'validation/service-smoke.json',record)
    if not done or finish!='stop' or record.get('parse_error'):
        raise RuntimeError('Quantized service did not complete a parseable smoke response')
    return record

def main():
    subprocess.run([sys.executable,str(ROOT/'setup/verify_checkpoint.py')],check=True)
    for filename in ['converter.json','kernels.json','moe-integration.json','moe-tp2.json','checkpoint.json']:
        record=json.loads((ROOT/'validation'/filename).read_text())
        assert record['passed'],filename
    test=json.loads((ROOT/'validation/moe-tp2.json').read_text())
    assert test['runtime_sha256']=={p.name:sha(p) for p in (ROOT/'runtime').glob('*.py')},'Runtime changed after integration validation'
    metrics=urllib.request.urlopen('http://127.0.0.1:18084/metrics',timeout=10).read().decode()
    active=[float(x.rsplit(' ',1)[1]) for x in metrics.splitlines()
            if x.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
    assert active and not any(active),'Existing model has active requests; leaving it running'
    old=api('GET',f'/containers/{BASE}/json')
    command=list(old['Config']['Cmd'])
    command[command.index('--model')+1]=str(ROOT/'checkpoint')
    command[command.index('--served-model-name')+1]=MODEL_NAME
    name='chi-deepseek-v4-pro-w4a8-'+str(int(time.time()))
    cid=api('POST','/containers/create?name='+name,body(command,patches=True))['Id']
    state={'state':'created','previous_container':BASE,'container_id':cid,'name':name,
           'command':command,'started_at':now(),'quant_checkpoint':str(ROOT/'checkpoint')}
    write(state)
    try:
        helper=json.loads((ROOT/'helper.json').read_text())['container_id']
        api('POST',f'/containers/{helper}/stop?t=10')
        api('POST',f'/containers/{BASE}/stop?t=120')
        api('POST',f'/containers/{cid}/start')
        state['state']='loading_quantized_model';write(state)
        deadline=time.monotonic()+7200
        while time.monotonic()<deadline:
            new=api('GET',f'/containers/{cid}/json')
            if not new['State']['Running']:
                raise RuntimeError('Quantized service exited: '+str(new['State']))
            try:
                info=json.load(urllib.request.urlopen('http://127.0.0.1:18084/v1/models',timeout=3))
                models=[m for m in info.get('data',[]) if m['id']==MODEL_NAME]
                if models:
                    assert models[0]['max_model_len']==524288
                    break
            except (OSError,ValueError):pass
            time.sleep(5)
        else:raise TimeoutError('Quantized service startup exceeded two hours')
        state['state']='smoke_checking';write(state)
        state['smoke']=smoke()
        state['state']='ready';write(state)
    except Exception as e:
        state.update(state='restoring_original',error=repr(e));write(state)
        try:api('POST',f'/containers/{cid}/stop?t=30')
        except RuntimeError:pass
        api('POST',f'/containers/{BASE}/start')
        state['state']='original_restarted';write(state)
        raise
    subprocess.run([sys.executable,str(ROOT/'setup/prepare_simpleqa.py')],check=True)
    log=(ROOT/'logs/simpleqa-pipeline.log').open('ab',buffering=0)
    proc=subprocess.Popen([sys.executable,str(ROOT/'setup/run_simpleqa.py')],
                          stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(state='simpleqa_started',pipeline_pid=proc.pid);write(state)

if __name__=='__main__':main()
