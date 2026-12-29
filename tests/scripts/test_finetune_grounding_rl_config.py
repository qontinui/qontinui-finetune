"""The RL script must build its config and rewards with the locked trl.

The script builds ``GRPOConfig`` only after the model has loaded, so a renamed
parameter would otherwise surface minutes into a training run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.finetune_grounding_rl import (
    _import_grpo,
    build_grpo_config,
    make_reward_fn,
    parse_args,
)


def test_import_grpo() -> None:
    trainer, config = _import_grpo()
    assert trainer.__name__ == "GRPOTrainer"
    assert config.__name__ == "GRPOConfig"


def test_build_grpo_config_from_cli_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, config_cls = _import_grpo()

    # bf16 needs a GPU. Only that flag is turned off; trl's own checks still run.
    real_init = config_cls.__init__

    def init_without_bf16(self: Any, *args: Any, **kwargs: Any) -> None:
        assert kwargs["bf16"] is True
        kwargs["bf16"] = False
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(config_cls, "__init__", init_without_bf16)
    args = parse_args(["--train-data", "train.jsonl"])

    config = build_grpo_config(args, tmp_path)

    assert config.output_dir == str(tmp_path)
    assert config.num_generations == args.num_rollouts
    assert config.beta == args.grpo_beta
    assert config.per_device_train_batch_size == args.batch_size
    assert config.gradient_accumulation_steps == args.grad_accum
    assert config.learning_rate == args.lr
    assert config.num_train_epochs == args.epochs
    assert config.seed == args.seed
    # Pinned to trl 0.18's behaviour.
    assert config.loss_type == "bnpo"
    assert config.max_completion_length == 256
    assert config.use_bias_correction_kl is False


def test_reward_fn_accepts_the_keywords_trl_passes() -> None:
    sample = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "click OK"}]},
            {"role": "assistant", "content": "<point>0.5 0.5</point>"},
        ]
    }
    reward_fn = make_reward_fn(
        sample_index={"click OK": sample},
        prm_inferencer=None,
        tolerance=0.05,
        step_reward_weight=0.0,
    )

    rewards = reward_fn(
        prompts=["click OK", "click OK"],
        completions=["<point>0.5 0.5</point>", "<point>0.9 0.9</point>"],
        completion_ids=[[1], [2]],
        trainer_state=None,
        log_extra=lambda *_: None,
        log_metric=lambda *_: None,
    )

    assert rewards[0] > rewards[1]
