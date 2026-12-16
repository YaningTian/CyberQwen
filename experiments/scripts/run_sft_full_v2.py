#!/usr/bin/env python3
"""LLaMA-Factory SFT entrypoint that atomically publishes complete checkpoints."""
from __future__ import annotations

import os
from pathlib import Path

from transformers import TrainerCallback
from llamafactory.train.tuner import run_exp


class CompleteCheckpointCallback(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            temporary = checkpoint / ".complete.tmp"
            temporary.write_text(f"step={state.global_step}\n")
            os.replace(temporary, checkpoint / ".complete")
        return control


if __name__ == "__main__":
    run_exp(callbacks=[CompleteCheckpointCallback()])
