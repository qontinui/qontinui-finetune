"""Each RL sample must carry its own screenshot and be scored on its own answer."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image
from qontinui_train.vlm_sample import image_path_from_uri

from qontinui_finetune.vlm_samples import load_samples
from scripts import finetune_grounding_rl as rl
from scripts.finetune_grounding_lora import _extract_image_path
from scripts.finetune_grounding_rl import build_dataset, make_reward_fn

RED = (255, 0, 0)
BLUE = (0, 0, 255)

THOUSAND_PROMPT = (
    "Locate the following element in the screenshot and output its position as "
    "<point>x y</point> where x and y are integers between 0 and 1000 "
    "(normalized coordinates).\n\nElement: OK button"
)


def _sample(image: str, instruction: str, answer: str) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction},
                ],
            },
            {"role": "assistant", "content": answer},
        ]
    }


def _png(path: Path, color: tuple[int, int, int]) -> str:
    Image.new("RGB", (56, 56), color).save(path)
    return path.as_uri()


def _completions(*texts: str) -> list[list[dict[str, str]]]:
    return [[{"role": "assistant", "content": t}] for t in texts]


@pytest.fixture
def same_instruction_samples(tmp_path: Path) -> list[dict[str, Any]]:
    folder = tmp_path / "with space"  # as_uri() encodes it
    folder.mkdir()
    return [
        _sample(_png(folder / "a.png", RED), "click OK", "<point>0.10 0.10</point>"),
        _sample(_png(folder / "b.png", BLUE), "click OK", "<point>0.90 0.90</point>"),
    ]


def test_same_instruction_is_rewarded_per_sample(
    same_instruction_samples: list[dict[str, Any]],
) -> None:
    ds = build_dataset(same_instruction_samples)
    fn = make_reward_fn(prm_inferencer=None, tolerance=0.05, step_reward_weight=0.0)
    columns = {name: list(ds[name]) for name in ds.column_names if name != "prompt"}

    def rewards(first: str, second: str) -> list[float]:
        return fn(
            prompts=list(ds["prompt"]),
            completions=_completions(first, second),
            **columns,
        )

    assert rewards("<point>0.1 0.1</point>", "<point>0.9 0.9</point>") == [1.0, 1.0]
    assert rewards("<point>0.9 0.9</point>", "<point>0.1 0.1</point>") == [0.0, 0.0]


def test_each_row_carries_its_own_image(
    same_instruction_samples: list[dict[str, Any]],
) -> None:
    ds = build_dataset(same_instruction_samples)
    assert [row["image"].getpixel((0, 0)) for row in ds] == [RED, BLUE]
    assert ds[0]["prompt"] == [{"role": "user", "content": "click OK"}]


def test_prm_scores_the_rows_instruction_and_image(
    same_instruction_samples: list[dict[str, Any]],
) -> None:
    calls: list[tuple[list[Any], list[str], list[str]]] = []

    class StubPRM:
        def score_batch(
            self, images: list[Any], instructions: list[str], steps: list[str]
        ) -> list[float]:
            calls.append((images, instructions, steps))
            return [0.2, 0.4, 0.8]

    ds = build_dataset(same_instruction_samples)
    fn = make_reward_fn(StubPRM(), tolerance=0.05, step_reward_weight=0.5)
    rewards = fn(
        prompts=list(ds["prompt"]),
        completions=_completions(
            "<point>0.1 0.1</point> <point>0.2 0.2</point>", "<point>0.5 0.5</point>"
        ),
        gt_point=list(ds["gt_point"]),
        point_scale=list(ds["point_scale"]),
        instruction=list(ds["instruction"]),
        image=list(ds["image"]),
    )

    [(images, instructions, steps)] = calls
    assert [im.getpixel((0, 0)) for im in images] == [RED, RED, BLUE]
    assert instructions == ["click OK"] * 3
    assert steps[2] == "<point>0.5 0.5</point>"
    assert rewards == pytest.approx([1.0 + 0.5 * 0.3, 0.5 * 0.8])


def test_mixed_scales_are_rewarded_and_shown_to_the_prm_per_row(
    tmp_path: Path,
) -> None:
    calls: list[tuple[list[str], list[str]]] = []

    class StubPRM:
        def score_batch(
            self, _images: list[Any], instructions: list[str], steps: list[str]
        ) -> list[float]:
            calls.append((instructions, steps))
            return [0.0] * len(steps)

    uri = _png(tmp_path / "a.png", RED)
    ds = build_dataset(
        [
            _sample(uri, THOUSAND_PROMPT, "<point>540 280</point>"),
            _sample(uri, THOUSAND_PROMPT, "<point>450 280</point>"),
            _sample(uri, "click OK", "<point>0.541 0.28</point>"),
            _sample(uri, "click OK", "<point>0.45 0.28</point>"),
            _sample(uri, THOUSAND_PROMPT, "<point>540 280</point>"),
        ]
    )
    fn = make_reward_fn(StubPRM(), tolerance=0.05, step_reward_weight=0.5)
    columns = {name: list(ds[name]) for name in ds.column_names if name != "prompt"}
    rewards = fn(
        completions=_completions(
            "<point>550 280</point>",
            "<point>550 280</point>",
            "<point>0.551 0.28</point>",
            "<point>0.551 0.28</point>",
            "no point",
        ),
        **columns,
    )

    assert rewards == [1.0, 0.0, 1.0, 0.0, 0.0]
    [(instructions, steps)] = calls
    assert instructions == ["OK button"] * 2 + ["click OK"] * 2 + ["OK button"]
    assert steps == [
        "<point>0.55 0.28</point>",
        "<point>0.55 0.28</point>",
        "<point>0.551 0.28</point>",
        "<point>0.551 0.28</point>",
        "no point",
    ]


def test_run_training_gives_the_trainer_a_scale_aware_reward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """10 units off on the 0-to-1000 scale is a hit; the PRM sees a 0-to-1 point."""
    prm_steps: list[str] = []
    rewards: list[float] = []

    class StubPRM:
        def score_batch(
            self, _images: list[Any], _instructions: list[str], steps: list[str]
        ) -> list[float]:
            prm_steps.extend(steps)
            return [0.0] * len(steps)

    class StubTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.reward = kwargs["reward_funcs"][0]
            self.dataset = kwargs["train_dataset"]

        def train(self) -> None:
            names = [n for n in self.dataset.column_names if n != "prompt"]
            rewards.extend(
                self.reward(
                    prompts=list(self.dataset["prompt"]),
                    completions=_completions("<point>550 280</point>"),
                    **{name: list(self.dataset[name]) for name in names},
                )
            )

    monkeypatch.setattr(rl, "_import_grpo", lambda: (StubTrainer, SimpleNamespace))
    monkeypatch.setattr(rl, "load_policy_model", lambda _args: (MagicMock(), None))
    monkeypatch.setattr(rl, "load_prm", lambda _checkpoint: StubPRM())
    uri = _png(tmp_path / "a.png", RED)
    train = tmp_path / "train.jsonl"
    sample = _sample(uri, THOUSAND_PROMPT, "<point>540 280</point>")
    train.write_text(json.dumps(sample), encoding="utf-8")

    argv = ["--train-data", str(train), "--output-dir", str(tmp_path / "out")]
    rl.run_training(rl.parse_args(argv))

    assert rewards == [1.0]
    assert prm_steps == ["<point>0.55 0.28</point>"]


def test_unusable_samples_are_counted_and_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    uri = _png(tmp_path / "a.png", RED)
    point = "<point>0.5 0.5</point>"
    lines = [
        json.dumps(_sample(uri, "click OK", point)),
        "{not json",
        "[]",
        json.dumps(_sample(uri, "", point)),
        json.dumps(_sample((tmp_path / "gone.png").as_uri(), "click OK", point)),
        json.dumps(_sample(uri, "click OK", "no point here")),
        json.dumps(_sample(uri, "click OK", "<point>500 500</point>")),
        json.dumps(_sample(uri, THOUSAND_PROMPT, "<point>500 1001</point>")),
    ]
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(lines), encoding="utf-8")

    with caplog.at_level(logging.INFO):
        ds = build_dataset(*load_samples(train))

    assert len(ds) == 1
    assert (
        "Built 1 training rows (skipped: malformed JSON: 2, no instruction: 1, "
        "missing image: 1, no ground truth: 1, ground truth off scale: 2)"
        in caplog.text
    )


def test_no_usable_sample_raises(tmp_path: Path) -> None:
    gone = (tmp_path / "gone.png").as_uri()
    with pytest.raises(RuntimeError, match="missing image: 1"):
        build_dataset([_sample(gone, "click OK", "<point>0.5 0.5</point>")])


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("file:///home/a/x.png", "/home/a/x.png"),
        ("file:///home/a%20b/x.png", "/home/a b/x.png"),
        ("file:///home/a#1/x.png", "/home/a#1/x.png"),  # exported unencoded
        ("images/x.png", "images/x.png"),
    ],
)
def test_image_uri_decoding(uri: str, expected: str) -> None:
    assert Path(image_path_from_uri(uri)) == Path(expected)
    # The SFT script reads the same records.
    sft_path = _extract_image_path([{"type": "image", "image": uri}])
    assert sft_path is not None and Path(sft_path) == Path(expected)


@pytest.mark.skipif(os.name != "nt", reason="UNC paths are a Windows form")
def test_image_uri_round_trips_a_network_share() -> None:
    path = Path(r"\\server\share\a b\x.png")
    assert Path(image_path_from_uri(path.as_uri())) == path


def test_image_uri_round_trips_a_real_path(tmp_path: Path) -> None:
    path = tmp_path / "a b#1%20.png"
    assert Path(image_path_from_uri(path.as_uri())) == path


def test_a_refused_prm_stops_before_the_policy_model_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[str] = []

    def refuse(_checkpoint: str | None) -> Any:
        raise ValueError("retrain")

    monkeypatch.setattr(rl, "_import_grpo", lambda: (None, None))
    monkeypatch.setattr(rl, "load_policy_model", lambda _args: loaded.append("model"))
    monkeypatch.setattr(rl, "load_prm", refuse)
    uri = _png(tmp_path / "a.png", RED)
    train = tmp_path / "train.jsonl"
    sample = _sample(uri, "click OK", "<point>0.5 0.5</point>")
    train.write_text(json.dumps(sample), encoding="utf-8")

    argv = ["--train-data", str(train), "--output-dir", str(tmp_path / "out")]
    with pytest.raises(ValueError, match="retrain"):
        rl.run_training(rl.parse_args(argv))

    assert loaded == []
