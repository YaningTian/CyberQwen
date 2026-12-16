"""Isolated matched 16-step pilot from existing Stage B, plus held-out evaluation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/disk/yaningtian/CyberQwen')
RUN = ROOT / 'experiments/results/reward_revision_20261124'
ADAPTER = ROOT / 'outputs/grpo_v2_large/stage_b/final'

def call(args, **kwargs):
    subprocess.run([str(x) for x in args], check=True, **kwargs)

def main():
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    os.environ.update(PYTHONPATH=f'{ROOT}/cache/reward_revision_deps:{ROOT}:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DISABLE_VERSION_CHECK='1',
                      HF_HOME=str(ROOT/'cache/huggingface'), TMPDIR=str(ROOT/'cache/tmp'))
    config = json.loads((ROOT/'experiments/configs/grpo_v2_large.json').read_text())
    config['sft_adapter'] = str(ADAPTER)
    config['reward_version'] = 'cyber_reward_v2.3.0'
    config['stage_b'].update(num_generations=4, max_completion_length=192, max_steps=16, save_steps=16)
    config_path = RUN/'config.json'
    config_path.write_text(json.dumps(config, indent=2))
    # Same rows and order in both arms; only reward functions differ.
    checksums = {}
    for name in ('stage_b_train.jsonl', 'stage_b_dev.jsonl'):
        rows = [json.loads(x) for x in (ROOT/'data/grpo_v2'/name).open()]
        for row in rows:
            row['reward_version'] = config['reward_version']
        destination = RUN/name
        destination.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows))
        checksums[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = RUN/'manifest.json'
    manifest.write_text(json.dumps(dict(reward_version=config['reward_version'], checksums=checksums)))
    for label, variant in (('control', 'v3'), ('strict_dense', 'v5')):
        out = ROOT/'outputs/reward_revision_20261124'/label
        if not (out/'final/adapter_config.json').exists():
            gpu = subprocess.check_output([sys.executable, 'experiments/scripts/wait_for_idle_gpus.py', '--count', '2', '--stable-seconds', '0'], text=True).strip()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            call(['torchrun', '--standalone', '--nproc_per_node=2', 'experiments/scripts/run_grpo_v2.py',
                  '--stage', 'b', '--variant', variant, '--config', config_path,
                  '--data-manifest', manifest, '--data', RUN/'stage_b_train.jsonl',
                  '--adapter', ADAPTER, '--sft-adapter', ADAPTER, '--output', out, '--seed', '42'], env=env)
        call([sys.executable, 'experiments/scripts/summarize_grpo_v2_run.py', '--run', out])
    # Common evaluation policy for all three checkpoints, without reward-dependent selection.
    for label, adapter in [('baseline', ADAPTER)] + [(x, ROOT/'outputs/reward_revision_20261124'/x/'final') for x in ('control', 'strict_dense')]:
        result = RUN/('baseline_batch8' if label == 'baseline' else label)
        if (result/'metrics.json').exists():
            continue
        gpu = subprocess.check_output([sys.executable, 'experiments/scripts/wait_for_idle_gpus.py', '--count', '1', '--stable-seconds', '0'], text=True).strip()
        call([sys.executable, 'experiments/scripts/evaluate_grpo_v2_dev.py', '--adapter', adapter,
              '--data', RUN/'stage_b_dev.jsonl', '--output', result, '--variant', 'v4',
              '--max-completion-length', '192', '--batch-size', '8'], env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
    print('PILOT_TRAIN_AND_DEV_COMPLETE', flush=True)

if __name__ == '__main__':
    main()
