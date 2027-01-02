"""The PRM trains on the text the RL reward scores, or refuses to train."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from qontinui_train.export.grounding_to_vlm import record_to_samples
from qontinui_train.vlm_sample import PROMPT_TEMPLATES, build_description

from prm.dataset import PRMDataset, PRMExample
from prm.text import MAX_TEXT_TOKENS, prm_text
from prm.train import (
    _build_hf_dataset,
    _build_trainer,
    load_training_data,
    parse_args,
    run_training,
)
from scripts.finetune_grounding_rl import build_dataset, make_reward_fn

SAVE = {"role": "button", "text": "Save", "bbox": [500, 250, 100, 50]}
DESCRIPTION = build_description(SAVE, None)


@pytest.fixture
def screen(tmp_path: Path) -> Path:
    path = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(path)
    return path


def _record(success: bool = True) -> dict[str, Any]:
    return {
        "image_path": "a.png",
        "viewport_width": 1000,
        "viewport_height": 500,
        "elements": [SAVE],
        "action": {
            "type": "click",
            "success": success,
            "success_source": "wsm",
            "target_bbox": SAVE["bbox"],
            "target_description": DESCRIPTION,
        },
    }


@pytest.mark.parametrize("template", PROMPT_TEMPLATES)
def test_the_reward_scores_the_text_the_prm_trains_on(
    template: str, screen: Path, tmp_path: Path
) -> None:
    """The deciding test of the plan: one record, followed down both paths."""
    record = _record()
    [trained] = PRMDataset.from_records([record], input_dir=tmp_path).examples

    rng: Any = SimpleNamespace(choice=lambda _templates: template)
    samples = record_to_samples(record, tmp_path, rng)
    row = build_dataset(samples)
    scored: list[tuple[str, str]] = []

    class StubPRM:
        def score_batch(
            self, _images: list[Any], descriptions: list[str], points: list[str]
        ) -> list[float]:
            scored.extend(zip(descriptions, points, strict=True))
            return [0.0] * len(points)

    make_reward_fn(StubPRM(), tolerance=0.05, step_reward_weight=0.5)(
        completions=[
            [{"role": "assistant", "content": samples[0]["messages"][1]["content"]}]
        ],
        **{name: list(row[name]) for name in row.column_names if name != "prompt"},
    )

    assert scored == [(trained.description, trained.predicted_grounding)]
    assert trained.description == "button labeled 'Save'"


def test_a_long_description_keeps_its_point_inside_the_cut(screen: Path) -> None:
    """The stub cuts after 64 characters, which no tokenizer undercuts here."""
    torch = pytest.importorskip("torch")
    seen: list[str] = []

    def processor(*, text: list[str], max_length: int, **_: Any) -> dict[str, Any]:
        assert max_length == MAX_TEXT_TOKENS
        seen.append(text[0][:max_length])
        return {"input_ids": torch.zeros(1, 4)}

    description = " ".join(["word"] * 200)
    example = PRMExample(str(screen), description, (0.1, 0.2), 1.0, 1.0, "wsm")
    _ = _build_hf_dataset([example], processor)[0]

    point = "<point>0.10 0.20</point>"
    assert prm_text(description, point).startswith(seen[0])
    assert point in seen[0]


def test_a_vlm_file_alone_gives_both_labels(screen: Path, tmp_path: Path) -> None:
    cancel = {"role": "button", "text": "Cancel", "bbox": [0, 0, 100, 50]}
    record = _record() | {"elements": [SAVE, cancel]}
    vlm = tmp_path / "vlm_train.jsonl"
    samples = record_to_samples(record, tmp_path, random.Random(0))
    vlm.write_text("\n".join(json.dumps(s) for s in samples))
    ds = load_training_data(None, vlm)
    assert [e.label for e in ds.examples] == [1.0, 1.0, -1.0, -1.0]


def test_one_sided_data_raises_before_any_model_is_loaded(
    screen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers, "AutoProcessor", None)
    grounding = tmp_path / "grounding.jsonl"
    grounding.write_text(
        json.dumps(_record()) + "\n" + json.dumps(_record(success=False)) + "\n"
    )
    args = parse_args(
        ["--grounding-jsonl", str(grounding), "--output-dir", str(tmp_path / "out")]
    )
    with pytest.raises(RuntimeError, match=r"all 1 examples.*failed action: 1"):
        run_training(args)
    assert not (tmp_path / "out").exists()


def test_no_example_raises_with_the_skip_counts(tmp_path: Path) -> None:
    grounding = tmp_path / "grounding.jsonl"
    grounding.write_text(json.dumps(_record(success=False)) + "\n")
    with pytest.raises(RuntimeError, match=r"no examples.*failed action: 1"):
        load_training_data(grounding, None)


def test_at_least_one_input_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--output-dir", "out"])
    assert "--vlm-jsonl" in capsys.readouterr().err


def test_the_trainer_moves_the_backbone_with_the_head(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    # "meta" stands in for the GPU: it shows which parameters a move reaches.
    prm = SimpleNamespace(backbone=torch.nn.Linear(4, 4), head=torch.nn.Linear(4, 1))
    args = SimpleNamespace(epochs=1, batch_size=1, lr=1e-4, seed=1)

    _, wrapped = _build_trainer(prm, [], tmp_path, args)
    wrapped.train()
    assert not prm.backbone.training
    assert prm.head.training

    wrapped.to("meta")
    assert prm.backbone.weight.device.type == "meta"
    assert prm.head.weight.device.type == "meta"


def test_the_trainer_scores_its_own_modules_and_saves_no_checkpoint(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    used: list[tuple[Any, Any]] = []

    class StubPRM:
        backbone = torch.nn.Linear(4, 4)
        head = torch.nn.Linear(4, 1)

        def score(self, backbone: Any, head: Any, inputs: dict[str, Any]) -> Any:
            used.append((backbone, head))
            return head(backbone(inputs["x"])).squeeze(-1)

    prm = StubPRM()
    items = [{"x": torch.zeros(4), "labels": 1.0, "confidence": 1.0}]
    args = SimpleNamespace(epochs=1, batch_size=1, lr=1e-4, seed=1)
    trainer, wrapped = _build_trainer(prm, items, tmp_path, args)
    # Stand-ins for the per-GPU copies that DataParallel makes.
    wrapped.backbone, wrapped.head = torch.nn.Linear(4, 4), torch.nn.Linear(4, 1)
    trainer.train()

    assert used == [(wrapped.backbone, wrapped.head)]
    assert not list(tmp_path.rglob("checkpoint-*"))
