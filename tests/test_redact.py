"""Tests for qontinui_finetune.redact and the exporter's centralized mode.

Covers the four cases called out in VGA follow-up plan §Phase 2 Item 3:

1. ``preserve_ui_labels=True`` preserves short UI chrome strings while
   masking longer body text.
2. ``preserve_ui_labels=False`` masks every detected text region.
3. :meth:`RedactionPolicy.policy_hash` is stable across runs.
4. The exporter refuses a centralized export when a private entry is
   reachable — even via the ``include_private=True`` flag.

OCR-dependent assertions are gated behind a backend probe. If no OCR
backend is installed, those tests are skipped but the policy-hash,
argparse, and manifest tests still run.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from qontinui_finetune.redact import RedactionPolicy, redact_image

# ---------------------------------------------------------------------------
# OCR backend probe
# ---------------------------------------------------------------------------


def _ocr_backend_available() -> bool:
    """Check whether at least one OCR backend can actually run.

    Uses the module's private selector — if it raises RuntimeError, no
    backend works. We catch broadly because the selector probes binary
    availability for pytesseract and can fail with several error shapes.
    """
    try:
        from qontinui_finetune.redact import _select_backend
    except Exception:
        return False
    try:
        _select_backend()
        return True
    except Exception:
        return False


OCR_AVAILABLE = _ocr_backend_available()
ocr_required = pytest.mark.skipif(
    not OCR_AVAILABLE, reason="No OCR backend available (easyocr/tesseract)"
)


# ---------------------------------------------------------------------------
# Synthetic image fixture
# ---------------------------------------------------------------------------


def _pick_font(size: int):
    """Find a readable TrueType font across Windows / Linux / macOS.

    Falls back to PIL's built-in font at the same size, so the text is
    large enough for OCR on a machine with none of these.
    """
    from PIL import ImageFont  # type: ignore[import-not-found]

    candidates = [
        # Windows
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        # macOS
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _text_bbox(draw, xy, text, font) -> tuple[int, int, int, int]:
    """Whole-pixel box around *text* drawn at *xy*."""
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    return int(left), int(top), math.ceil(right), math.ceil(bottom)


@pytest.fixture
def synthetic_image(
    tmp_path: Path,
) -> tuple[Path, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Render a 512x256 image with a short "Save" label and a long body.

    Returns ``(image_path, save_bbox, body_bbox)`` where the bboxes are the
    pixel regions the text covers, so the test can sample the redacted output.
    """
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    width, height = 512, 256
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    short_font = _pick_font(size=28)
    long_font = _pick_font(size=20)

    # Short UI label in upper-left.
    save_xy = (20, 20)
    draw.text(save_xy, "Save", fill=(0, 0, 0), font=short_font)
    save_bbox = _text_bbox(draw, save_xy, "Save", short_font)

    # Long body text lower down.
    body_xy = (20, 120)
    body = "The quick brown fox jumps over the lazy dog"
    draw.text(body_xy, body, fill=(0, 0, 0), font=long_font)
    body_bbox = _text_bbox(draw, body_xy, body, long_font)

    image_path = tmp_path / "synthetic.png"
    img.save(image_path)
    return image_path, save_bbox, body_bbox


def _region_is_blacked_out(
    image_path: Path, bbox: tuple[int, int, int, int], threshold: float = 0.5
) -> bool:
    """Sample *bbox* and return True when at least *threshold* of pixels are near-black.

    We don't require 100% because redaction uses OCR-reported bounds
    which may not cover every rendered anti-aliased pixel. A majority
    check is the right invariant: "this text is not readable anymore".
    """
    from PIL import Image  # type: ignore[import-not-found]

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(rgb.width, x2)
        y2 = min(rgb.height, y2)
        if x2 <= x1 or y2 <= y1:
            return False
        region = rgb.crop((x1, y1, x2, y2))
    pixels = list(region.getdata())
    if not pixels:
        return False
    black = sum(1 for r, g, b in pixels if r < 32 and g < 32 and b < 32)
    return (black / len(pixels)) >= threshold


# ---------------------------------------------------------------------------
# Test 1: preserve_ui_labels keeps short labels, masks long text
# ---------------------------------------------------------------------------


@ocr_required
def test_preserve_ui_labels_true_keeps_short_masks_long(
    synthetic_image: tuple[Path, tuple[int, int, int, int], tuple[int, int, int, int]],
    tmp_path: Path,
) -> None:
    image_path, save_bbox, body_bbox = synthetic_image
    out_path = tmp_path / "redacted.png"

    redact_image(
        image_path=image_path,
        policy=RedactionPolicy(preserve_ui_labels=True, min_confidence=0.3),
        out_path=out_path,
    )

    assert out_path.exists()
    # "Save" region should NOT be mostly black — label preserved.
    assert not _region_is_blacked_out(
        out_path, save_bbox, threshold=0.5
    ), "Short 'Save' label should be preserved with preserve_ui_labels=True"
    # Body region should be mostly black — long text masked.
    assert _region_is_blacked_out(
        out_path, body_bbox, threshold=0.3
    ), "Long body text should be blacked out with preserve_ui_labels=True"


# ---------------------------------------------------------------------------
# Test 2: preserve_ui_labels=False blacks out everything
# ---------------------------------------------------------------------------


@ocr_required
def test_preserve_ui_labels_false_masks_all(
    synthetic_image: tuple[Path, tuple[int, int, int, int], tuple[int, int, int, int]],
    tmp_path: Path,
) -> None:
    image_path, save_bbox, body_bbox = synthetic_image
    out_path = tmp_path / "redacted_all.png"

    redact_image(
        image_path=image_path,
        policy=RedactionPolicy(preserve_ui_labels=False, min_confidence=0.3),
        out_path=out_path,
    )

    assert out_path.exists()
    assert _region_is_blacked_out(
        out_path, save_bbox, threshold=0.3
    ), "Save label should be masked when preserve_ui_labels=False"
    assert _region_is_blacked_out(
        out_path, body_bbox, threshold=0.3
    ), "Body text should be masked when preserve_ui_labels=False"


# ---------------------------------------------------------------------------
# Text the OCR is unsure of
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("confidence", "masked"), [(0.49, True), (0.5, False)])
def test_label_is_kept_only_when_the_ocr_is_sure(
    tmp_path: Path, confidence: float, masked: bool
) -> None:
    from PIL import Image  # type: ignore[import-not-found]

    image_path = tmp_path / "shot.png"
    Image.new("RGB", (100, 50), color=(255, 255, 255)).save(image_path)

    class Backend:
        def detect(
            self, image_path: Path
        ) -> list[tuple[str, int, int, int, int, float]]:
            return [("Save", 10, 10, 40, 20, confidence)]

    out_path = redact_image(image_path, RedactionPolicy(), backend=Backend())
    assert _region_is_blacked_out(out_path, (10, 10, 50, 30)) is masked


def test_tesseract_words_are_judged_as_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image  # type: ignore[import-not-found]

    from qontinui_finetune import redact

    # Line 1 is a sentence, line 2 a label, line 3 a label without a confidence.
    rows = [(1, word, 95) for word in "Dear Alice your password is hunter2".split()]
    rows += [(2, "Save", 95), (2, "as", 95), (3, "Open", -1)]
    data: dict[str, list[object]] = {
        "text": [text for _, text, _ in rows],
        "conf": [conf for _, _, conf in rows],
        "left": [10 + 40 * (i if i < 6 else i - 6) for i in range(len(rows))],
        "top": [30 * line for line, _, _ in rows],
        "width": [30] * len(rows),
        "height": [15] * len(rows),
        "block_num": [1] * len(rows),
        "par_num": [1] * len(rows),
        "line_num": [line for line, _, _ in rows],
    }
    fake = SimpleNamespace(
        get_tesseract_version=lambda: "5",
        image_to_data=lambda image, output_type: data,
        Output=SimpleNamespace(DICT="dict"),
    )
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    image_path = tmp_path / "shot.png"
    Image.new("RGB", (300, 150), color=(255, 255, 255)).save(image_path)

    backend = redact._try_pytesseract_backend()
    out_path = redact_image(image_path, RedactionPolicy(), backend=backend)

    assert _region_is_blacked_out(out_path, (10, 30, 240, 45))
    assert not _region_is_blacked_out(out_path, (10, 60, 80, 75))
    assert _region_is_blacked_out(out_path, (10, 90, 120, 105), threshold=0.2)


# ---------------------------------------------------------------------------
# Test 3: policy_hash is stable and sensitive to config changes
# ---------------------------------------------------------------------------


def test_policy_hash_stable_across_runs() -> None:
    p1 = RedactionPolicy()
    p2 = RedactionPolicy()
    assert p1.policy_hash() == p2.policy_hash()

    p3 = RedactionPolicy(preserve_ui_labels=True, min_confidence=0.5)
    p4 = RedactionPolicy(preserve_ui_labels=True, min_confidence=0.5)
    assert p3.policy_hash() == p4.policy_hash()

    # Different config → different hash.
    p5 = RedactionPolicy(preserve_ui_labels=False)
    assert p5.policy_hash() != p1.policy_hash()

    p6 = RedactionPolicy(min_confidence=0.7)
    assert p6.policy_hash() != p1.policy_hash()

    p7 = RedactionPolicy(max_ui_label_chars=50)
    assert p7.policy_hash() != p1.policy_hash()

    p8 = RedactionPolicy(fill=(255, 0, 0))
    assert p8.policy_hash() != p1.policy_hash()

    # Exports made under the first rules carry this hash for the default policy.
    assert p1.policy_hash() != (
        "4fe696aba2312c5668ece43ffd67dec46e122cf1bad80e1aaf25a6a64ea61b26"
    )

    # Hash is hex-64 (SHA-256).
    h = p1.policy_hash()
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# Test 4: Exporter refuses centralized export with private entries
# ---------------------------------------------------------------------------


def _make_png(path: Path, width: int = 64, height: int = 48) -> None:
    from PIL import Image  # type: ignore[import-not-found]

    Image.new("RGB", (width, height), color=(200, 200, 200)).save(path)


def _write_entry(
    jsonl: Path,
    *,
    image_path: Path,
    private: bool,
    target_process: str = "notepad++.exe",
    prompt: str = "Save",
) -> None:
    entry = {
        "ts": "2026-04-21T12:00:00+00:00",
        "state_machine_id": str(uuid4()),
        "image_sha": "deadbeefcafebabe",
        "image_path": str(image_path),
        "prompt": prompt,
        "corrected_bbox": {"x": 5, "y": 5, "w": 20, "h": 20},
        "source": "test",
        "target_process": target_process,
        "private": private,
        "test_reserved": False,
    }
    with jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")))
        f.write("\n")


def test_centralized_export_refuses_include_private_via_api(tmp_path: Path) -> None:
    """Calling export_corrections(..., centralized_export=True, include_private=True) raises."""
    from scripts import export_corrections_to_vlm_sft as exporter

    corrections = tmp_path / "corrections"
    corrections.mkdir()
    jsonl = corrections / "corrections.jsonl"
    img = corrections / "img.png"
    _make_png(img)
    _write_entry(jsonl, image_path=img, private=True)

    with pytest.raises(ValueError, match="include_private"):
        exporter.export_corrections(
            corrections_jsonl=jsonl,
            output_dir=tmp_path / "out",
            include_private=True,
            split=(1.0, 0.0, 0.0),
            seed=42,
            centralized_export=True,
        )


def test_centralized_export_refuses_include_private_via_cli(tmp_path: Path) -> None:
    """Running the CLI with --centralized-export --include-private=true exits 2."""
    corrections = tmp_path / "corrections"
    corrections.mkdir()
    jsonl = corrections / "corrections.jsonl"
    img = corrections / "img.png"
    _make_png(img)
    _write_entry(jsonl, image_path=img, private=True)

    script = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "export_corrections_to_vlm_sft.py"
    )

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--corrections-jsonl",
            str(jsonl),
            "--output-dir",
            str(tmp_path / "out"),
            "--centralized-export",
            "--include-private",
            "true",
        ],
        capture_output=True,
        text=True,
    )
    # argparse.parser.error() exits with 2.
    assert (
        result.returncode == 2
    ), f"Expected exit 2, got {result.returncode}. stderr={result.stderr!r}"
    combined = result.stderr + result.stdout
    assert "centralized-export" in combined or "include-private" in combined


@ocr_required
def test_centralized_export_produces_manifest_and_redacts(tmp_path: Path) -> None:
    """End-to-end centralized export: JSONL points at redacted images + manifest written."""
    from scripts import export_corrections_to_vlm_sft as exporter

    corrections = tmp_path / "corrections"
    corrections.mkdir()
    jsonl = corrections / "corrections.jsonl"

    # Build a synthetic image with text so redaction has something to do.
    from PIL import Image, ImageDraw  # type: ignore[import-not-found]

    img_path = corrections / "sample.png"
    im = Image.new("RGB", (400, 200), color=(255, 255, 255))
    ImageDraw.Draw(im).text((20, 20), "Save", fill=(0, 0, 0), font=_pick_font(24))
    ImageDraw.Draw(im).text(
        (20, 100),
        "The quick brown fox jumps over the lazy dog",
        fill=(0, 0, 0),
        font=_pick_font(18),
    )
    im.save(img_path)

    _write_entry(jsonl, image_path=img_path, private=False, prompt="Save button")

    output_dir = tmp_path / "out"
    summary = exporter.export_corrections(
        corrections_jsonl=jsonl,
        output_dir=output_dir,
        include_private=False,
        split=(1.0, 0.0, 0.0),
        seed=42,
        centralized_export=True,
    )

    assert summary["redacted"] is True
    assert summary["redaction_policy_hash"] is not None
    assert summary["redacted_image_count"] == 1

    manifest = output_dir / "manifest.jsonl"
    assert manifest.exists()
    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    record = records[0]
    assert Path(record["original_image"]) == img_path
    assert Path(record["redacted_image"]).exists()
    assert Path(record["redacted_image"]).parent.name == "redacted-images"
    assert record["policy_hash"] == summary["redaction_policy_hash"]

    # JSONL references the redacted copy, not the original.
    train = (output_dir / "vlm_train.jsonl").read_text(encoding="utf-8").strip()
    assert train, "train JSONL should not be empty"
    sample = json.loads(train.splitlines()[0])
    image_uri = next(
        p["image"]
        for msg in sample["messages"]
        for p in (msg.get("content") or [])
        if isinstance(p, dict) and p.get("type") == "image"
    )
    assert "redacted-images" in image_uri
    assert str(img_path.resolve().as_posix()).lstrip("/") not in image_uri


def test_export_drops_images_redacted_by_an_earlier_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qontinui_finetune import redact
    from scripts import export_corrections_to_vlm_sft as exporter

    class Backend:
        def detect(
            self, image_path: Path
        ) -> list[tuple[str, int, int, int, int, float]]:
            return [("Save", 0, 0, 64, 48, 0.2)]

    img = tmp_path / "img.png"
    _make_png(img)
    jsonl = tmp_path / "corrections.jsonl"
    _write_entry(jsonl, image_path=img, private=False)
    redacted_dir = tmp_path / "out" / "redacted-images"
    redacted_dir.mkdir(parents=True)
    _make_png(redacted_dir / "deadbeefcafebabe.png")  # this entry, never masked
    _make_png(redacted_dir / "no-longer-exported.png")
    old_test_split = tmp_path / "out" / "vlm_test.jsonl"
    old_test_split.write_text("{}\n", encoding="utf-8")

    def export() -> None:
        exporter.export_corrections(
            corrections_jsonl=jsonl,
            output_dir=tmp_path / "out",
            include_private=False,
            split=(1.0, 0.0, 0.0),
            seed=42,
            centralized_export=True,
        )

    # Without OCR the export fails and leaves the earlier one alone.
    with monkeypatch.context() as no_ocr:
        no_ocr.setattr(redact, "_try_qontinui_hal_backend", lambda: None)
        no_ocr.setattr(redact, "_try_pytesseract_backend", lambda: None)
        with pytest.raises(RuntimeError, match="No OCR backend"):
            export()
    assert len(list(redacted_dir.iterdir())) == 2

    monkeypatch.setattr(redact, "_select_backend", Backend)
    export()

    assert not old_test_split.exists()
    (image,) = redacted_dir.iterdir()
    assert _region_is_blacked_out(image, (0, 0, 64, 48))


def test_local_export_removes_an_earlier_redaction_manifest(tmp_path: Path) -> None:
    from scripts import export_corrections_to_vlm_sft as exporter

    img = tmp_path / "img.png"
    _make_png(img)
    jsonl = tmp_path / "corrections.jsonl"
    _write_entry(jsonl, image_path=img, private=False)
    manifest = tmp_path / "out" / "manifest.jsonl"
    manifest.parent.mkdir()
    manifest.write_text("{}\n", encoding="utf-8")

    exporter.export_corrections(
        corrections_jsonl=jsonl,
        output_dir=tmp_path / "out",
        include_private=False,
        split=(1.0, 0.0, 0.0),
        seed=42,
    )

    assert not manifest.exists()


def test_local_only_skips_redaction(tmp_path: Path) -> None:
    """--local-only (default) path does not redact and emits no manifest."""
    from scripts import export_corrections_to_vlm_sft as exporter

    corrections = tmp_path / "corrections"
    corrections.mkdir()
    jsonl = corrections / "corrections.jsonl"
    img = corrections / "img.png"
    _make_png(img)
    _write_entry(jsonl, image_path=img, private=False)

    output_dir = tmp_path / "out_local"
    summary = exporter.export_corrections(
        corrections_jsonl=jsonl,
        output_dir=output_dir,
        include_private=False,
        split=(1.0, 0.0, 0.0),
        seed=42,
        centralized_export=False,
    )

    assert summary["redacted"] is False
    assert summary["redaction_policy_hash"] is None
    assert summary["redacted_image_count"] == 0
    assert not (output_dir / "manifest.jsonl").exists()
    assert not (output_dir / "redacted-images").exists()
