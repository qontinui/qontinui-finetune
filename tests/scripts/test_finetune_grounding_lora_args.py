"""Tests for the LoRA trainer's arguments and its completion marker.

The arguments must be ones the locked transformers accepts.

transformers removes ``TrainingArguments`` parameters between minor releases, and
the script only builds them after the model has loaded, so a removed one would
otherwise surface as a ``TypeError`` minutes into a training run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts import correction_loop_daemon, finetune_grounding_lora
from scripts.finetune_grounding_lora import build_training_args, save_merged


def test_build_training_args(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from transformers import TrainingArguments

    # __post_init__ checks the machine (bf16 needs a GPU), not the argument names.
    monkeypatch.setattr(TrainingArguments, "__post_init__", lambda self: None)
    args = argparse.Namespace(epochs=1, batch_size=1, grad_accum=1, lr=1e-4, seed=0)

    training_args = build_training_args(args, tmp_path)

    # Warm-up is 3% of the run, not 0.03 of a step.
    assert training_args.get_warmup_steps(1000) == 30


class _Saver:
    """Stands in for the model or the processor, recording what it sees."""

    def __init__(self, marker: Path, fails: bool = False) -> None:
        self.marker = marker
        self.fails = fails
        self.marker_seen: bool | None = None

    def save_pretrained(self, target: str) -> None:
        self.marker_seen = self.marker.exists()
        (Path(target) / "config.json").write_text("{}")
        if self.fails:
            raise OSError("killed while saving")


def test_marker_is_written_after_model_and_processor(tmp_path: Path) -> None:
    # The name the daemon looks for.
    marker = tmp_path / correction_loop_daemon._MERGE_COMPLETE_NAME
    model, processor = _Saver(marker), _Saver(marker)

    merged_dir = save_merged(model, processor, tmp_path)

    assert (model.marker_seen, processor.marker_seen) == (False, False)
    assert marker.exists()
    # Nothing extra among the files a model server loads.
    assert [path.name for path in merged_dir.iterdir()] == ["config.json"]


@pytest.mark.parametrize("model_fails", [True, False])
def test_interrupted_save_leaves_no_marker(tmp_path: Path, model_fails: bool) -> None:
    marker = tmp_path / correction_loop_daemon._MERGE_COMPLETE_NAME

    with pytest.raises(OSError, match="killed while saving"):
        save_merged(
            _Saver(marker, fails=model_fails),
            _Saver(marker, fails=not model_fails),
            tmp_path,
        )

    assert not marker.exists()


def test_training_removes_an_earlier_marker_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / correction_loop_daemon._MERGE_COMPLETE_NAME
    marker.touch()

    def fail(_model: str) -> None:
        raise RuntimeError("no model in tests")

    monkeypatch.setattr(finetune_grounding_lora, "load_model_and_processor", fail)
    args = argparse.Namespace(seed=0, output_dir=str(tmp_path), model="m")
    with pytest.raises(RuntimeError, match="no model in tests"):
        finetune_grounding_lora.run_training(args)

    assert not marker.exists()
