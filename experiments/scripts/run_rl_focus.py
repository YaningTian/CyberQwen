#!/usr/bin/env python3
"""Run one focused RL candidate and matched baseline/candidate dev evaluations."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path('/disk/yaningtian/CyberQwen')
DATA = ROOT / 'data/grpo_v2_rl_focus'
OUT = ROOT / 'outputs/grpo_v2_rl_focus_seed42'
RESULT = ROOT / 'experiments/results/grpo_v2_rl_focus_seed42'
BASELINE = ROOT / 'outputs/grpo_v2_large/stage_b/final'
CONFIG = ROOT / 'experiments/configs/grpo_v2_rl_focus.json'


def run(args, env=None):
    subprocess.run([str(x) for x in args], check=True, env=env)


def gpu(count):
    return subprocess.check_output([sys.executable, ROOT/'experiments/scripts/wait_for_idle_gpus.py',
                                    '--count', str(count), '--stable-seconds', '0'], text=True).strip()


def main():
    os.chdir(ROOT)
    deps = ROOT / 'cache/reward_revision_deps'
    env = dict(os.environ, PYTHONPATH=f'{deps}:{ROOT}:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DISABLE_VERSION_CHECK='1',
               HF_HOME=str(ROOT/'cache/huggingface'), TMPDIR=str(ROOT/'cache/tmp'))
    run([sys.executable, 'experiments/scripts/prepare_rl_focus_data.py'], env)
    if not (OUT/'final/adapter_config.json').exists():
        train_env = dict(env, CUDA_VISIBLE_DEVICES=gpu(1))
        run(['torchrun', '--standalone', '--nproc_per_node=1', 'experiments/scripts/run_grpo_v2.py',
             '--stage', 'b', '--variant', 'v5', '--config', CONFIG, '--data-manifest', DATA/'manifest.json',
             '--data', DATA/'train.jsonl', '--adapter', BASELINE, '--sft-adapter', BASELINE,
             '--output', OUT, '--seed', '42'], train_env)
        run([sys.executable, 'experiments/scripts/summarize_grpo_v2_run.py', '--run', OUT], env)
    for label, adapter in [('baseline', BASELINE), ('candidate', OUT/'final')]:
        target = RESULT/label
        if not (target/'metrics.json').exists():
            eval_env = dict(env, CUDA_VISIBLE_DEVICES=gpu(1))
            run([sys.executable, 'experiments/scripts/evaluate_grpo_v2_dev.py', '--adapter', adapter,
                 '--data', DATA/'dev.jsonl', '--output', target, '--variant', 'v5',
                 '--max-completion-length', '192', '--batch-size', '8'], eval_env)


if __name__ == '__main__':
    main()
