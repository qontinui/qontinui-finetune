"""Unit tests for ``prm.dataset``: which points are right, wrong or skipped."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from prm.dataset import (
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    FAILED_ACTION,
    LABEL_NEG,
    LABEL_POS,
    NO_ACTION,
    NO_DESCRIPTION,
    NO_IMAGE,
    NO_SUCCESS_LABEL,
    NO_TARGET_BOX,
    OUTSIDE_SCREEN,
    VLM_SOURCE,
    PRMDataset,
    PRMExample,
    record_to_example,
)
from qontinui_finetune.vlm_samples import MALFORMED, MISSING_IMAGE, POINT_TOLERANCE


def _record(
    success_source: str | None = "wsm",
    success: bool | None = True,
    *,
    description: str | None = "Save button",
    bbox: list[int] | None = [500, 250, 100, 50],  # noqa: B006 - never changed
    image_path: str = "images/a.png",
) -> dict[str, Any]:
    action: dict[str, Any] = {"type": "click"}
    for key, value in {
        "success": success,
        "success_source": success_source,
        "target_bbox": bbox,
        "target_description": description,
    }.items():
        if value is not None:
            action[key] = value
    return {
        "image_path": image_path,
        "viewport_width": 1000,
        "viewport_height": 500,
        "action": action,
    }


def _sample(image: Path, prompt: str, answer: str) -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.as_uri()},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": answer},
        ]
    }


@pytest.fixture
def screen(tmp_path: Path) -> Path:
    path = tmp_path / "images" / "a.png"
    path.parent.mkdir()
    Image.new("RGB", (8, 8)).save(path)
    return path


def _summary(ds: PRMDataset) -> list[tuple[str, str, float]]:
    return [(e.description, e.predicted_grounding, e.label) for e in ds.examples]


# ---------------------------------------------------------------------------
# Action records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "success", "confidence"),
    [
        ("wsm", True, CONFIDENCE_HIGH),
        ("wsm", None, CONFIDENCE_HIGH),  # a WSM stamp without a flag is a pass
        ("pixel_diff", True, CONFIDENCE_HIGH),
        ("record_flag", True, CONFIDENCE_LOW),
    ],
)
def test_successful_action_is_a_right_point(
    source: str, success: bool | None, confidence: float
) -> None:
    # Centre: (550, 275) / (1000, 500)
    assert record_to_example(_record(source, success)) == PRMExample(
        image_path="images/a.png",
        description="Save button",
        point=(0.55, 0.55),
        label=LABEL_POS,
        confidence=confidence,
        source=source,
    )


def test_point_is_written_as_the_exporter_writes_it() -> None:
    example = record_to_example(_record(bbox=[500, 250, 100, 50]))
    assert isinstance(example, PRMExample)
    assert example.predicted_grounding == "<point>0.55 0.55</point>"


_STATIC = _record()
del _STATIC["action"]


@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (_STATIC, NO_ACTION),
        (_record(None), NO_SUCCESS_LABEL),
        (_record("some_novel_label"), NO_SUCCESS_LABEL),
        (_record("pixel_diff", None), NO_SUCCESS_LABEL),
        (_record("wsm", False), FAILED_ACTION),
        (_record("pixel_diff", False), FAILED_ACTION),
        (_record("record_flag", False), FAILED_ACTION),
        (_record(image_path=""), NO_IMAGE),
        (_record(description=None), NO_DESCRIPTION),
        (_record(description=""), NO_DESCRIPTION),
        (_record(bbox=None), NO_TARGET_BOX),
        (_record(bbox=[980, 250, 100, 50]), OUTSIDE_SCREEN),
        (_record(bbox=[-1500, 250, 100, 50]), OUTSIDE_SCREEN),
        (_record(bbox=[500, 480, 100, 50]), OUTSIDE_SCREEN),
        (_record() | {"viewport_width": 0}, OUTSIDE_SCREEN),
    ],
)
def test_unusable_record_is_skipped_and_counted(
    record: dict[str, Any], reason: str
) -> None:
    ds = PRMDataset.from_records([record, _record()])
    assert len(ds) == 1
    assert ds.skipped == {reason: 1}


# ---------------------------------------------------------------------------
# VLM samples and wrong points
# ---------------------------------------------------------------------------


def test_two_elements_on_one_image_give_two_right_and_two_wrong_points(
    screen: Path,
) -> None:
    ds = PRMDataset.from_records(
        [],
        vlm_samples=[
            _sample(screen, "Find and point to: Save", "<point>0.10 0.20</point>"),
            _sample(screen, "Where is the Cancel?", "<point>0.80 0.90</point>"),
        ],
    )
    assert _summary(ds) == [
        ("Save", "<point>0.10 0.20</point>", LABEL_POS),
        ("Cancel", "<point>0.80 0.90</point>", LABEL_POS),
        ("Save", "<point>0.80 0.90</point>", LABEL_NEG),
        ("Cancel", "<point>0.10 0.20</point>", LABEL_NEG),
    ]
    assert {e.source for e in ds.examples} == {VLM_SOURCE}


def test_thousand_scale_sample_is_converted(screen: Path) -> None:
    prompt = (
        "Locate the following element in the screenshot and output its position as "
        "<point>x y</point> where x and y are integers between 0 and 1000 "
        "(normalized coordinates).\n\nElement: OK button"
    )
    ds = PRMDataset.from_records(
        [], vlm_samples=[_sample(screen, prompt, "<point>123 456</point>")]
    )
    assert _summary(ds) == [("OK button", "<point>0.12 0.46</point>", LABEL_POS)]


def test_action_record_and_sample_of_one_image_are_partners(
    screen: Path, tmp_path: Path
) -> None:
    """Also covers reading both files, and that a wrong point keeps the weight of
    the example it is made from."""
    grounding = tmp_path / "grounding.jsonl"
    grounding.write_text(json.dumps(_record("record_flag")) + "\nnot json\n")
    vlm = tmp_path / "vlm_train.jsonl"
    gone = _sample(tmp_path / "gone.png", "Where is the X?", "<point>0.1 0.1</point>")
    cancel = _sample(screen, "Where is the Cancel?", "<point>0.10 0.10</point>")
    vlm.write_text(f"{json.dumps(cancel)}\n{json.dumps(gone)}\n")

    ds = PRMDataset(grounding, vlm_jsonl=vlm)

    assert _summary(ds) == [
        ("Save button", "<point>0.55 0.55</point>", LABEL_POS),
        ("Cancel", "<point>0.10 0.10</point>", LABEL_POS),
        ("Save button", "<point>0.10 0.10</point>", LABEL_NEG),
        ("Cancel", "<point>0.55 0.55</point>", LABEL_NEG),
    ]
    assert [e.confidence for e in ds.examples] == [0.5, 1.0, 0.5, 1.0]
    assert ds.skipped == {MALFORMED: 1, MISSING_IMAGE: 1}


def test_no_wrong_point_is_within_tolerance_of_the_same_description() -> None:
    def at(x: int, description: str) -> dict[str, Any]:
        return _record(description=description, bbox=[x, 250, 0, 0])

    ds = PRMDataset.from_records(
        [
            at(100, "row"),
            at(900, "row"),  # right for "row" too
            at(140, "near the first row"),
            at(860, "near the second row"),
            at(500, "Save"),
        ]
    )
    right = [e for e in ds.examples if e.label == LABEL_POS]
    wrong = [e for e in ds.examples if e.label == LABEL_NEG]
    assert len(right) == len(wrong) == 5
    for e in wrong:
        for r in right:
            if r.description == e.description:
                assert math.dist(e.point, r.point) > POINT_TOLERANCE
    assert [e.point[0] for e in wrong if e.description == "row"] == [0.5, 0.5]


def test_a_point_the_reward_accepts_is_not_wrong() -> None:
    """0.60 is 0.054 from the exact centre 0.546, but the reward's ground truth is
    the exporter's 0.55."""
    ds = PRMDataset.from_records(
        [
            _record(bbox=[546, 250, 0, 0]),
            _record(description="Cancel", bbox=[600, 250, 0, 0]),
        ]
    )
    assert [e.label for e in ds.examples] == [LABEL_POS] * 2


def test_no_wrong_point_without_a_partner() -> None:
    ds = PRMDataset.from_records(
        [
            _record(),
            _record(description="Save icon", bbox=[510, 250, 100, 50]),  # too near
            _record(description="Cancel", bbox=[0, 0, 9, 9], image_path="b.png"),
        ]
    )
    assert [e.label for e in ds.examples] == [LABEL_POS] * 3


# ---------------------------------------------------------------------------
# PRMDataset — files and protocol
# ---------------------------------------------------------------------------


def test_reads_rotated_files_and_logs_the_skip_counts(
    screen: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "grounding.jsonl").write_text(json.dumps(_record()) + "\n")
    (tmp_path / "grounding.1.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                _record("wsm", False),
                _record(),
                _record(image_path="images/gone.png"),
            ]
        )
    )
    with caplog.at_level(logging.INFO):
        ds = PRMDataset(tmp_path / "grounding.jsonl")
    assert len(ds) == 2
    assert [e.image_path for e in ds.examples] == [str(screen.resolve())] * 2
    assert "failed action: 1, missing image: 1" in caplog.text


def test_missing_grounding_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="typo.jsonl"):
        PRMDataset(tmp_path / "typo.jsonl")


def test_dataset_supports_indexing() -> None:
    ds = PRMDataset.from_records([_record()])
    assert ds[0].source == "wsm"
    with pytest.raises(IndexError):
        _ = ds[1]
