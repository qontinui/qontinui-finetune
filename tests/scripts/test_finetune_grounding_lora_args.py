"""The LoRA trainer's arguments must be ones the locked transformers accepts.

transformers removes ``TrainingArguments`` parameters between minor releases, and
the script only builds them after the model has loaded, so a removed one would
otherwise surface as a ``TypeError`` minutes into a training run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts.finetune_grounding_lora import build_training_args


def test_build_training_args(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from transformers import TrainingArguments

    # __post_init__ checks the machine (bf16 needs a GPU), not the argument names.
    monkeypatch.setattr(TrainingArguments, "__post_init__", lambda self: None)
    args = argparse.Namespace(epochs=1, batch_size=1, grad_accum=1, lr=1e-4, seed=0)

    training_args = build_training_args(args, tmp_path)

    # Warm-up is 3% of the run, not 0.03 of a step.
    assert training_args.get_warmup_steps(1000) == 30
