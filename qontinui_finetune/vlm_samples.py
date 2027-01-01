"""Read the VLM SFT samples that the grounding exporters write.

Shared by the RL script (``scripts/finetune_grounding_rl.py``) and the process
reward model (``prm``), so both read a sample, and skip one, the same way.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qontinui_train.vlm_sample import image_path_from_uri, point_scale

# A predicted point is right when it is at most this far from the ground truth,
# as a fraction of a screen side.
POINT_TOLERANCE = 0.05

POINT_RE = re.compile(r"<point>\s*([\d.]+)\s+([\d.]+)\s*</point>")

MALFORMED = "malformed JSON"
NO_INSTRUCTION = "no instruction"
MISSING_IMAGE = "missing image"
NO_GROUND_TRUTH = "no ground truth"
OFF_SCALE = "ground truth off scale"
SKIP_REASONS = (
    MALFORMED,
    NO_INSTRUCTION,
    MISSING_IMAGE,
    NO_GROUND_TRUTH,
    OFF_SCALE,
)


@dataclass(frozen=True)
class VLMSample:
    """One usable sample. ``point`` is in the sample's own coordinates."""

    instruction: str
    image_path: str
    point: tuple[float, float]
    scale: float


def load_samples(jsonl_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Return the samples in ``jsonl_path`` and the number of malformed lines."""
    samples: list[dict[str, Any]] = []
    malformed = 0
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(sample, dict):
                samples.append(sample)
            else:
                malformed += 1
    return samples, malformed


def read_sample(sample: dict[str, Any]) -> VLMSample | str:
    """Return the sample's parts, or the reason (a ``SKIP_REASONS`` entry) it is
    not usable."""
    instruction = prompt_text_from_sample(sample)
    if not instruction:
        return NO_INSTRUCTION
    image_path = image_path_from_sample(sample)
    if not image_path or not Path(image_path).is_file():
        return MISSING_IMAGE
    point = gt_point_from_sample(sample)
    if point is None:
        return NO_GROUND_TRUTH
    scale = point_scale(instruction)
    if not all(0.0 <= value <= scale for value in point):
        return OFF_SCALE
    return VLMSample(instruction, image_path, point, scale)


def parse_point(text: str | None) -> tuple[float, float] | None:
    """Extract ``(x, y)`` from ``<point>x y</point>``. Mirror of
    ``qontinui_train.evaluation.grounding_eval.parse_point``."""
    if not text:
        return None
    m = POINT_RE.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def format_point(x: float, y: float) -> str:
    """Write a 0-to-1 point the way the exporter writes its answers."""
    return f"<point>{x:.2f} {y:.2f}</point>"


def gt_point_from_sample(sample: dict[str, Any]) -> tuple[float, float] | None:
    """Extract the ground-truth point from a VLM SFT sample record."""
    for msg in sample.get("messages", []):
        if msg.get("role") == "assistant":
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        return parse_point(part.get("text", ""))
            elif isinstance(content, str):
                return parse_point(content)
    return None


def prompt_text_from_sample(sample: dict[str, Any]) -> str:
    for msg in sample.get("messages", []):
        if msg.get("role") == "user":
            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        return str(part.get("text", ""))
            elif isinstance(content, str):
                return content
    return ""


def image_path_from_sample(sample: dict[str, Any]) -> str | None:
    for msg in sample.get("messages", []):
        if msg.get("role") == "user":
            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        path: str = image_path_from_uri(str(part.get("image", "")))
                        return path
    return None
