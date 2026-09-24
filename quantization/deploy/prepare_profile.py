#!/usr/bin/env python3
"""Build a config-only model overlay. Never deploy or modify the source model."""
import hashlib
import json
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1]
BASE = json.loads((PROFILE / 'base-fingerprint.json').read_text())
SOURCE = Path(BASE['source_root'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # Refuse to build against an unexpectedly changed source protocol.
    for name, expected in BASE['sha256'].items():
        if sha(SOURCE / name) != expected:
            raise RuntimeError(f'Source identity changed: {name}')
    config = json.loads((SOURCE / 'checkpoint/config.json').read_text())
    fq = config['chi_routed_ffn_quant']['output_fake_quant']
    fq['placement'] = 'after_router_weight_before_expert_sum_and_tp'
    fq['scope'] = 'per_tp_rank_token_expert'
    model = PROFILE / 'model'
    model.mkdir(exist_ok=True)
    for source in (SOURCE / 'checkpoint').iterdir():
        if source.name == 'config.json':
            continue
        target = model / source.name
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(f'Unexpected existing symlink: {target}')
        elif target.exists():
            raise RuntimeError(f'Refusing to replace existing file: {target}')
        else:
            target.symlink_to(source, target_is_directory=source.is_dir())
    config_path = model / 'config.json'
    if config_path.is_symlink():
        raise RuntimeError('Overlay config must be an independent file')
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    assert len(shards) == 64
    assert all((model / name).is_symlink() and (model / name).is_file() for name in shards)
    record = {
        'profile': 'expert-output-int8-v2',
        'status': 'staged_not_deployed',
        'source_root': str(SOURCE),
        'model_path': str(model),
        'weight_format': config['chi_routed_ffn_quant']['format'],
        'weight_shards_reused': len(shards),
        'weight_requantization': False,
        'output_fake_quant': fq,
        'source_sha256': BASE['sha256'],
        'runtime_sha256': {p.name: sha(p) for p in sorted((PROFILE / 'runtime').glob('*.py'))},
        'config_sha256': sha(config_path),
        'gpu_integration_validation': 'not_run',
    }
    (PROFILE / 'profile.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'status': record['status'], 'weight_shards_reused': len(shards),
                      'model_path': str(model)}, indent=2))


if __name__ == '__main__':
    main()
