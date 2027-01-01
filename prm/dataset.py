"""``PRMDataset`` — right and wrong points for described elements.

The PRM learns whether a point is where a described element is. Its text must be
the text the GRPO reward scores (``scripts/finetune_grounding_rl.py``), so every
example carries an element description and never a made-up one.

Right points come from two sources:

- **Action records** (``grounding.jsonl``, see
  ``qontinui_train/export/grounding_record.py``). The description is
  ``action.target_description`` and the point is the centre of
  ``action.target_bbox``.
- **VLM samples** (the exporter's train split, the file the RL script takes as
  ``--train-data``). The description is ``element_description(prompt)`` and the
  point is the sample's answer.

Confidence of an action record
------------------------------
- ``success_source == "wsm"``         → 1.0; a missing ``success`` is a pass
- ``success_source == "pixel_diff"``  → 1.0
- ``success_source == "record_flag"`` → 0.5: a user-side flag is a weaker signal
  than an observation

``train.py`` uses the confidence as a per-example weight. A VLM sample has 1.0.

Skipped records
---------------
A record is skipped, and counted by reason in ``PRMDataset.skipped``, when it has
no success label, no image, no description or no target box, when the box centre
is outside the screen, or when the action failed. A failed action is not a wrong point: its
target was located, and the failure says nothing about where the element is.
Records written before ``target_description`` existed cannot be used.

Wrong points
------------
Each right point gets one wrong point: that of another example on the same image,
further than the RL reward's tolerance from every point on that image with the
same description. That is what the RL reward calls wrong. An example with no such
partner gets none.

Held-out screens
----------------
``grounding.jsonl`` is the exporter's input before it is split, so its action
records can show screens of the exporter's held-out splits. Judge a PRM trained on
it on other screens than those.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from qontinui_train.vlm_sample import element_description

from qontinui_finetune.vlm_samples import (
    MALFORMED,
    MISSING_IMAGE,
    POINT_TOLERANCE,
    format_point,
    load_samples,
    read_sample,
)

logger = logging.getLogger(__name__)


# Label / confidence constants — keep together so downstream callers can
# ``from prm.dataset import LABEL_POS, LABEL_NEG``.
LABEL_POS: float = 1.0
LABEL_NEG: float = -1.0
CONFIDENCE_HIGH: float = 1.0
CONFIDENCE_LOW: float = 0.5

_CONFIDENCE_BY_SOURCE = {
    "wsm": CONFIDENCE_HIGH,
    "pixel_diff": CONFIDENCE_HIGH,
    "record_flag": CONFIDENCE_LOW,
}

VLM_SOURCE = "vlm_sample"

NO_ACTION = "no action"
NO_SUCCESS_LABEL = "no success label"
FAILED_ACTION = "failed action"
NO_IMAGE = "no image"
NO_DESCRIPTION = "no description"
NO_TARGET_BOX = "no target box"
OUTSIDE_SCREEN = "target outside the screen"


@dataclass(frozen=True)
class PRMExample:
    """One labeled example for PRM training.

    ``point`` is the RL reward's ground truth, on the 0-to-1 scale. ``source`` is the action's
    ``success_source``, or ``VLM_SOURCE``.
    """

    image_path: str
    description: str
    point: tuple[float, float]
    label: float
    confidence: float
    source: str

    @property
    def predicted_grounding(self) -> str:
        return format_point(*self.point)


def record_to_example(
    record: dict[str, Any],
    input_dir: Path | None = None,
) -> PRMExample | str:
    """Convert one GroundingRecord dict into a right point, or say why not.

    ``input_dir`` is used only to resolve the image path; when not provided,
    the raw ``image_path`` from the record is kept as-is and not looked up.
    """
    action = record.get("action")
    if not action:
        return NO_ACTION

    source = action.get("success_source")
    confidence = _CONFIDENCE_BY_SOURCE.get(source)
    success = action.get("success")
    if confidence is None or (success is None and source != "wsm"):
        return NO_SUCCESS_LABEL
    if success is False:
        return FAILED_ACTION

    image_rel = record.get("image_path")
    if not image_rel:
        return NO_IMAGE
    image_path = (input_dir / image_rel).resolve() if input_dir else None
    if image_path and not image_path.is_file():
        return MISSING_IMAGE
    description = action.get("target_description")
    if not description:
        return NO_DESCRIPTION
    bbox = action.get("target_bbox")
    if not bbox or len(bbox) < 4:
        return NO_TARGET_BOX

    x, y, w, h = bbox[:4]
    x_c, y_c = x + w / 2, y + h / 2
    width = record.get("viewport_width") or 0
    height = record.get("viewport_height") or 0
    if width <= 0 or height <= 0 or not (0 <= x_c <= width and 0 <= y_c <= height):
        return OUTSIDE_SCREEN

    return PRMExample(
        image_path=str(image_path or image_rel),
        description=description,
        # Rounded like the exporter's answers, which the RL reward compares with.
        point=(round(x_c / width, 2), round(y_c / height, 2)),
        label=LABEL_POS,
        confidence=confidence,
        source=source,
    )


def sample_to_example(sample: dict[str, Any]) -> PRMExample | str:
    """Convert one VLM SFT sample into a right point, or say why not."""
    usable = read_sample(sample)
    if isinstance(usable, str):
        return usable
    description = element_description(usable.instruction)
    if not description:
        return NO_DESCRIPTION
    x, y = usable.point
    return PRMExample(
        image_path=str(Path(usable.image_path).resolve()),
        description=description,
        point=(x / usable.scale, y / usable.scale),
        label=LABEL_POS,
        confidence=CONFIDENCE_HIGH,
        source=VLM_SOURCE,
    )


def wrong_points(right: list[PRMExample]) -> list[PRMExample]:
    """Return one wrong point for each example in ``right`` that has one.

    The candidates are tried in list order, starting after the example itself, so
    the result is the same on every run and examples get different partners.
    """
    by_image: dict[str, list[PRMExample]] = defaultdict(list)
    for example in right:
        by_image[example.image_path].append(example)

    wrong: list[PRMExample] = []
    for group in by_image.values():
        for i, example in enumerate(group):
            answers = [e.point for e in group if e.description == example.description]
            for other in group[i + 1 :] + group[:i]:
                # The PRM sees the rounded point, so that is the one compared.
                point = (round(other.point[0], 2), round(other.point[1], 2))
                if all(math.dist(point, a) > POINT_TOLERANCE for a in answers):
                    wrong.append(replace(example, point=point, label=LABEL_NEG))
                    break
    return wrong


class PRMDataset:
    """Reads action records and VLM samples and yields PRMExamples.

    Implements the ``torch.utils.data.Dataset`` protocol (``__len__`` /
    ``__getitem__``) without inheriting from it — that keeps the module
    importable when torch is not installed.

    Parameters
    ----------
    grounding_jsonl:
        Path to ``grounding.jsonl`` (the primary file; rotated ``.1.jsonl``
        etc. are also read when present in the same directory).
    input_dir:
        Optional override for the directory used to resolve relative image
        paths. Defaults to ``grounding_jsonl.parent``.
    vlm_jsonl:
        Path to the exporter's train split. Do not pass a held-out split.
    """

    def __init__(
        self,
        grounding_jsonl: Path | None = None,
        input_dir: Path | None = None,
        vlm_jsonl: Path | None = None,
    ) -> None:
        records: list[dict[str, Any]] = []
        samples: list[dict[str, Any]] = []
        malformed = 0
        if grounding_jsonl is not None:
            grounding_jsonl = Path(grounding_jsonl)
            input_dir = Path(input_dir) if input_dir else grounding_jsonl.parent
            rotated = sorted(grounding_jsonl.parent.glob("grounding.*.jsonl"))
            paths = [p for p in [grounding_jsonl, *rotated] if p.exists()]
            if not paths:
                raise FileNotFoundError(f"No grounding records at {grounding_jsonl}")
            for path in paths:
                loaded, bad = load_samples(path)
                records += loaded
                malformed += bad
        if vlm_jsonl is not None:
            samples, bad = load_samples(Path(vlm_jsonl))
            malformed += bad
        self._fill(records, input_dir, samples, malformed)

    @classmethod
    def from_records(
        cls,
        records: list[dict[str, Any]],
        input_dir: Path | None = None,
        vlm_samples: list[dict[str, Any]] | None = None,
    ) -> PRMDataset:
        """Build a ``PRMDataset`` from in-memory record and sample dicts."""
        ds = cls.__new__(cls)
        ds._fill(records, input_dir, vlm_samples or [], malformed=0)
        return ds

    def _fill(
        self,
        records: list[dict[str, Any]],
        input_dir: Path | None,
        samples: list[dict[str, Any]],
        malformed: int,
    ) -> None:
        self.skipped: Counter[str] = Counter()
        if malformed:
            self.skipped[MALFORMED] = malformed
        right = self._keep(record_to_example(r, input_dir) for r in records)
        right += self._keep(sample_to_example(s) for s in samples)
        wrong = wrong_points(right)
        self.examples: list[PRMExample] = right + wrong
        logger.info(
            "PRMDataset: %d right points %s, %d wrong points (skipped: %s)",
            len(right),
            dict(Counter(e.source for e in right)),
            len(wrong),
            self.skip_summary(),
        )

    def _keep(self, results: Iterable[PRMExample | str]) -> list[PRMExample]:
        """Return the examples, and count the skip reasons."""
        examples: list[PRMExample] = []
        for result in results:
            if isinstance(result, str):
                self.skipped[result] += 1
            else:
                examples.append(result)
        return examples

    def skip_summary(self) -> str:
        return ", ".join(f"{r}: {n}" for r, n in self.skipped.items()) or "none"

    # Dataset protocol -------------------------------------------------

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> PRMExample:
        return self.examples[idx]
