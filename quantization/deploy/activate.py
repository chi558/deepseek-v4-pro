"""Validate v2 on an isolated helper, then load it; restore idle v1 on failure."""
import copy
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1]
BASE_ROOT = PROFILE.parents[1]
sys.path.insert(0, str(BASE_ROOT / 'setup'))
from docker_util import api

PREVIOUS = 'e5df4435f95fc5fe8630429cfae5f662166bcef3e30bf10fcf7f551164ca5155'
MODEL_NAME = 'chi-deepseek-v4-pro-w4a8-v2'
DOCKER = '/etc/dsw/runtime/export_bin/docker'
VLLM = '/usr/local/lib/python3.12/site-packages/vllm'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def report(record, **updates):
    record.update(updates, updated_at=now())
    save(PROFILE / 'deployment-status.json', record)
    print(json.dumps({k: v for k, v in record.items() if k not in ('command', 'smoke')},
                     ensure_ascii=False), flush=True)


def idle():
    data = urllib.request.urlopen('http://127.0.0.1:18084/metrics', timeout=10).read().decode()
    for metric in ('num_requests_running', 'num_requests_waiting'):
        values = [float(s.rsplit(' ', 1)[1]) for s in data.splitlines()
                  if s.startswith('vllm:' + metric + '{')]
        if not values or any(values):
            raise RuntimeError(f'Existing backend not idle: {metric}={values}')


def body(old, command, helper=False):
    host = copy.deepcopy(old['HostConfig'])
    replacements = {
        f'{VLLM}/models/deepseek_v4/quant_config.py': PROFILE / 'runtime/quant_config.py',
        f'{VLLM}/model_executor/layers/fused_moe/runner/moe_runner.py': PROFILE / 'runtime/moe_runner.py',
    }
    binds, seen = [], set()
    for bind in host.get('Binds') or []:
        src, dest, *mode = bind.split(':')
        if dest in replacements:
            src = str(replacements[dest])
            mode = ['ro']
            seen.add(dest)
        elif src.startswith('/mainroot/') and Path(src.removeprefix('/mainroot')).exists():
            src = src.removeprefix('/mainroot')
        binds.append(':'.join([src, dest] + mode))
    assert seen == set(replacements), 'Missing original runtime mount'
    host['Binds'] = binds
    env = dict(x.split('=', 1) for x in old['Config']['Env'] if '=' in x)
    env['PYTHONPATH'] = str(PROFILE / 'runtime') + ':' + env.get('PYTHONPATH', '')
    env['CHI_MOE_ACT_FAKE_QUANT'] = 'off'
    if helper:
        env['CUDA_VISIBLE_DEVICES'] = '0,1'
    return {'Image': old['Image'], 'Entrypoint': old['Config']['Entrypoint'],
            'Cmd': command, 'Env': [k + '=' + v for k, v in env.items()],
            'WorkingDir': str(PROFILE), 'HostConfig': host,
            'Labels': {'chi.task': 'deepseek-v4-pro-w4a8', 'chi.profile': 'expert-output-int8-v2'}}


def smoke():
    sys.path.insert(0, str(PROFILE / 'model/encoding'))
    from encoding_dsv4 import encode_messages, parse_message_from_completion_text, eos_token
    prompt = encode_messages([{'role': 'user', 'content': 'What is 1 + 1? Answer briefly.'}],
                             thinking_mode='thinking', reasoning_effort='high')
    payload = {'model': MODEL_NAME, 'prompt': prompt, 'max_tokens': 1024,
               'temperature': 0, 'seed': 42, 'stream': True,
               'stream_options': {'include_usage': True},
               'add_special_tokens': False, 'skip_special_tokens': False}
    req = urllib.request.Request('http://127.0.0.1:18084/v1/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    parts, usage, finish, done = [], None, None, False
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                done = True
                break
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError(str(event['error']))
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                parts.append(choice.get('text', ''))
                finish = choice.get('finish_reason') or finish
    text = ''.join(parts)
    parsed = parse_message_from_completion_text(
        text if text.endswith(eos_token) else text + eos_token, thinking_mode='thinking')
    record = {'passed': done and finish == 'stop' and bool(usage)
              and bool(re.search(r'(?<!\d)2(?!\d)', parsed.get('content') or '')),
              'model': MODEL_NAME, 'raw': text, 'parsed': parsed, 'usage': usage,
              'finish_reason': finish, 'sse_done': done,
              'elapsed_seconds': time.monotonic() - start, 'checked_at': now()}
    save(PROFILE / 'validation/service-smoke.json', record)
    if not record['passed']:
        raise RuntimeError('v2 whole-model smoke check failed')
    return record


def main():
    with (BASE_ROOT / 'model-switch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        profile = json.loads((PROFILE / 'profile.json').read_text())
        expected = profile['runtime_sha256']
        assert expected == {p.name: sha(p) for p in (PROFILE / 'runtime').glob('*.py')}
        assert profile['config_sha256'] == sha(PROFILE / 'model/config.json')
        assert json.loads((BASE_ROOT / 'simpleqa-pipeline-status.json').read_text())['state'] == 'complete'
        assert json.loads((PROFILE / 'validation/placement-cpu.json').read_text())['runtime_sha256'] == expected
        old = api('GET', f'/containers/{PREVIOUS}/json')
        assert old['State']['Running']
        idle()
        command = list(old['Config']['Cmd'])
        command[command.index('--model') + 1] = str(PROFILE / 'model')
        command[command.index('--served-model-name') + 1] = MODEL_NAME
        state = {'profile': 'expert-output-int8-v2', 'started_at': now(),
                 'previous_container': PREVIOUS, 'previous_started_at': old['State']['StartedAt'],
                 'model_name': MODEL_NAME, 'command': command,
                 'authorization': 'User selected enabling v2, validating it and reloading before Apex Shortlist.'}
        report(state, state='preparing_validation')
        helper, server = None, None
        stopped_old = False
        try:
            helper_name = 'chi-w4a8-v2-check-' + str(int(time.time()))
            helper = api('POST', '/containers/create?name=' + helper_name,
                         body(old, ['sleep', 'infinity'], helper=True))['Id']
            idle()
            api('POST', f'/containers/{PREVIOUS}/stop?t=60', timeout=90)
            stopped_old = True
            api('POST', f'/containers/{helper}/start')
            report(state, state='validating', helper_id=helper)
            jobs = [
                ('kernels', ['python', '-B', str(PROFILE / 'setup/test_kernels.py')]),
                ('moe-integration', ['python', '-B', str(PROFILE / 'setup/test_moe_integration.py')]),
                ('moe-tp2', ['python', '-B', '-m', 'torch.distributed.run',
                            '--nproc_per_node=2', '--master_port=29694',
                            str(PROFILE / 'setup/test_moe_integration.py')]),
            ]
            for name, cmd in jobs:
                report(state, state='validating', validation_step=name)
                with (PROFILE / 'logs' / (name + '.log')).open('w') as log:
                    subprocess.run([DOCKER, 'exec', helper] + cmd,
                                   stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
                test = json.loads((PROFILE / 'validation' / (name + '.json')).read_text())
                assert test['passed'], name
                if name != 'kernels':
                    assert test['runtime_sha256'] == expected
            api('POST', f'/containers/{helper}/stop?t=10')
            report(state, state='validation_passed', validation_step=None)
            name = 'chi-deepseek-v4-pro-w4a8-v2-' + str(int(time.time()))
            server = api('POST', '/containers/create?name=' + name, body(old, command))['Id']
            api('POST', f'/containers/{server}/start')
            report(state, state='loading', container_id=server, name=name)
            deadline = time.monotonic() + 7200
            while time.monotonic() < deadline:
                live = api('GET', f'/containers/{server}/json')
                if not live['State']['Running']:
                    raise RuntimeError('v2 service exited while loading')
                try:
                    models = json.load(urllib.request.urlopen('http://127.0.0.1:18084/v1/models', timeout=3))['data']
                    model = next((m for m in models if m['id'] == MODEL_NAME), None)
                    if model:
                        assert model['root'] == str(PROFILE / 'model') and model['max_model_len'] == 524288
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(5)
            else:
                raise TimeoutError('v2 service loading exceeded two hours')
            report(state, state='smoke_checking')
            result = smoke()
            idle()
            live = api('GET', f'/containers/{server}/json')
            runtime = {'passed': True, 'container_id': server, 'image_id': live['Image'],
                       'started_at': live['State']['StartedAt'], 'command': command,
                       'model_name': MODEL_NAME, 'model_path': str(PROFILE / 'model'),
                       'runtime_sha256': expected, 'config_sha256': profile['config_sha256'],
                       'gpu_tests': ['kernels', 'moe-integration', 'moe-tp2'], 'checked_at': now()}
            save(PROFILE / 'validation/service-runtime.json', runtime)
            profile.update(status='deployed', gpu_integration_validation='passed',
                           container_id=server, model_name=MODEL_NAME, deployed_at=now())
            save(PROFILE / 'profile.json', profile)
            save(BASE_ROOT / 'active-profile.json', {'profile': 'expert-output-int8-v2',
                'profile_path': str(PROFILE), 'container_id': server, 'model_name': MODEL_NAME,
                'updated_at': now(), 'previous_container': PREVIOUS})
            report(state, state='ready', finished_at=now(), smoke=result)
        except BaseException as exc:
            report(state, state='restoring_v1', error=f'{type(exc).__name__}: {exc}')
            for cid in (server, helper):
                if cid:
                    try:
                        api('POST', f'/containers/{cid}/stop?t=20')
                    except Exception:
                        pass
            if stopped_old:
                api('POST', f'/containers/{PREVIOUS}/start')
            report(state, state='v1_restored_after_error')
            raise


if __name__ == '__main__':
    main()
