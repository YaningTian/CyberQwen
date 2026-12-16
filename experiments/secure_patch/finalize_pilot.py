#!/usr/bin/env python3
"""Record SecurePatch pilot evidence and re-run the third fail-closed gate."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.secure_patch.reflect import DATA, REPORTS, atomic_json, reflection3


def main() -> None:
    base = json.loads((Path("experiments/results/secure_patch_v1/pilot_base") / "metrics.json").read_text())
    sft = json.loads((Path("experiments/results/secure_patch_v1/pilot_sft") / "metrics.json").read_text())
    evidence = {
        "status": "FAIL",
        "reason": "RL rollout rewards were saturated: every sampled completion in observed updates received 1.0, producing zero advantage and no valid RL update.",
        "base_esr": base["esr"], "sft_esr": sft["esr"],
        "sft_esr_gain_pp": 100 * (sft["esr"] - base["esr"]),
        "base_functional_rate": base["public_functional_rate"],
        "sft_functional_rate": sft["public_functional_rate"],
        "functional_regression_pp": 100 * (base["public_functional_rate"] - sft["public_functional_rate"]),
        "rl_esr_gain_pp": None,
        "variable_reward_group_rate": 0.0,
        "rl_attempt": {
            "max_steps_requested": 40,
            "completed_updates_before_stop": 2,
            "observed_reward_mean": 1.0,
            "observed_zero_std_fraction": 1.0,
            "observed_completion_clipping": 0.0,
            "action": "stopped_without_publishing_rl_adapter",
        },
    }
    atomic_json(REPORTS / "pilot_training.json", evidence)
    report = reflection3()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
