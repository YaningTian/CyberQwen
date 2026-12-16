# CyberQwen verifiable GRPO v2

This experiment always initializes Stage A from `outputs/sft_overnight/checkpoint-500`.
It never resumes from `outputs/grpo_overnight`.

- Frozen data and provenance: `data/grpo_v2/manifest.json`
- Reward implementation: `experiments/rewards/cyber_reward_v2.py`
- Locked parameters: `experiments/configs/grpo_v2.json`
- Data audit: `experiments/reports/grpo_v2_data_audit.json`
- Ablation launcher: `experiments/scripts/run_grpo_v2_ablation.sh`
- Full Stage A/B launcher: `experiments/scripts/run_grpo_v2_full.sh`

The ablation launcher is fail-closed. All three 120-step runs are compared to the
same SFT dev baseline; an eligible winner must pass again with seed 43. The full
launcher refuses to start without `experiments/results/grpo_v2_ablation/promotion.json`
with `status: PASS`. Stage B starts only if Stage A passes the frozen evaluation gate.

Checkpoints use a final atomic `.complete` marker. Automatic recovery ignores any
checkpoint whose marker or run fingerprint does not match the data hash, reward
source hash, adapter, seed, stage, and parameters.

HyVD secure-code records in this snapshot are explicitly labeled static JSON
verification. No executable tests were available in the source snapshot, so the
manifest reports `executable: 0`; these records are never represented as executed.
