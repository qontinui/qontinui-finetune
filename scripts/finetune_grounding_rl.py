#!/usr/bin/env python3
"""GRPO-based RL polish for the grounding VLM — second stage after SFT LoRA.

READ ME FIRST
-------------
This script is a **second-stage polish** for the grounding VLM. It must run
AFTER the supervised LoRA fine-tune (``scripts/finetune_grounding_lora.py``)
and needs:

1. A **base model** — ideally the SFT adapter's merged (bf16) directory from
   the first stage. Passed via ``--sft-adapter`` (preferred) or ``--model``
   (raw HF id, useful only for smoke tests).
2. A **trained PRM checkpoint** (``--prm-checkpoint``). Train one with
   ``python -m prm.train --grounding-jsonl ...`` first. Without it the RL
   step reduces to outcome-only reward, and a warning is logged.
3. **WSM-stamped training data** (``--grounding-jsonl``) — the same
   grounding.jsonl consumed by the PRM. RL rollouts need per-step rewards and
   those come from the PRM, which in turn needs ``success_source="wsm"``
   labels to be meaningful (see ``prm/dataset.py``).

Algorithmic notes (ClawGUI GiGPO, paper-described math only — we do not
vendor their code)::

    For each prompt p, we generate K candidate completions c_1..c_K using
    model.generate(num_return_sequences=K). Each candidate is parsed into
    action steps (the VLM output format from grounding_to_vlm.py is a single
    <point> today; if multi-step completions appear later, the parser in
    ``parse_action_steps`` will fan them out). Every step gets a PRM score
    on the partial rollout up to that step. The total candidate reward is::

        R(c) = R_outcome(c) + step_reward_weight * mean_k(PRM(step_k))

    GRPO then computes group-relative advantages::

        A(c_i) = (R(c_i) - mean_j R(c_j)) / (std_j R(c_j) + eps)

    and optimises the policy under the KL-regularised objective (trl's
    ``GRPOTrainer`` handles the clipping + β-KL term).

    Reference: ClawGUI / GiGPO (ZJU-REAL), but the implementation below is a
    clean-room port expressed in trl terms.

Usage::

    python scripts/finetune_grounding_rl.py \\
        --train-data dataset/vlm_sft/vlm_train.jsonl \\
        --sft-adapter models/qontinui-grounding-v1/merged \\
        --prm-checkpoint models/grounding-prm-v1/prm_checkpoint.pt \\
        --output-dir models/qontinui-grounding-rl-v1 \\
        --epochs 1 --lr 1e-5 --num-rollouts 8 --grpo-beta 0.04 \\
        --step-reward-weight 0.5
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import warnings
from pathlib import Path
from typing import Any

from qontinui_train.vlm_sample import (
    element_description,
    image_path_from_uri,
    point_scale,
)

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


# ---------------------------------------------------------------------------
# trl compatibility check
# ---------------------------------------------------------------------------


def _import_grpo() -> tuple[Any, Any]:
    """Import ``GRPOTrainer`` + ``GRPOConfig``, or raise a helpful error.

    ``pyproject.toml`` pins ``trl>=1.9``: trl 0.18 cannot import
    ``GRPOTrainer`` beside transformers 5 unless vllm is installed.
    """
    try:
        import trl
    except ImportError as exc:
        raise RuntimeError(
            "trl is not installed. Install with `poetry install` in "
            "qontinui-finetune/ (pyproject.toml pins trl>=1.9)."
        ) from exc

    GRPOTrainer = getattr(trl, "GRPOTrainer", None)
    GRPOConfig = getattr(trl, "GRPOConfig", None)
    if GRPOTrainer is None or GRPOConfig is None:
        trl_version = getattr(trl, "__version__", "?")
        raise RuntimeError(
            f"Installed trl {trl_version} is missing GRPOTrainer/GRPOConfig. "
            "Upgrade with `pip install -U 'trl>=1.9'`."
        )
    return GRPOTrainer, GRPOConfig


# ---------------------------------------------------------------------------
# Ground-truth parsing
# ---------------------------------------------------------------------------

_POINT_RE = re.compile(r"<point>\s*([\d.]+)\s+([\d.]+)\s*</point>")


def parse_point(text: str | None) -> tuple[float, float] | None:
    """Extract ``(x, y)`` from ``<point>x y</point>``. Mirror of
    ``qontinui_train.evaluation.grounding_eval.parse_point``."""
    if not text:
        return None
    m = _POINT_RE.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def _gt_point_from_sample(sample: dict[str, Any]) -> tuple[float, float] | None:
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


def _prompt_text_from_sample(sample: dict[str, Any]) -> str:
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


def _image_path_from_sample(sample: dict[str, Any]) -> str | None:
    for msg in sample.get("messages", []):
        if msg.get("role") == "user":
            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        path: str = image_path_from_uri(str(part.get("image", "")))
                        return path
    return None


# ---------------------------------------------------------------------------
# Outcome reward: Acc@center-style tolerance check
# ---------------------------------------------------------------------------


def outcome_reward(
    completion: str,
    gt_point: tuple[float, float] | None,
    tolerance: float,
    *,
    scale: float,
) -> float:
    """Reward 1.0 if predicted point is within ``tolerance`` of GT, else 0.

    ``tolerance`` is a fraction of a screen side; ``scale`` is the length of
    that side in the points' own coordinates (1 or 1000).

    Mirrors ``grounding_eval.is_within_tolerance`` so training-time rewards
    stay consistent with eval-time accuracy.
    """
    if gt_point is None:
        return 0.0
    pred = parse_point(completion)
    if pred is None:
        return 0.0
    dx = pred[0] - gt_point[0]
    dy = pred[1] - gt_point[1]
    return 1.0 if math.sqrt(dx * dx + dy * dy) <= tolerance * scale else 0.0


# ---------------------------------------------------------------------------
# Action-step parsing (GiGPO step-level reward plumbing)
# ---------------------------------------------------------------------------


def parse_action_steps(completion: str) -> list[str]:
    """Split a completion into action steps.

    The current grounding VLM output is single-shot — one ``<point>x y</point>``
    per completion (see ``grounding_to_vlm.record_to_samples``). We return
    a single-element list in that case so the GiGPO machinery still works.

    If downstream experiments start emitting multi-action trajectories
    (e.g. ``<action>click</action><point>…</point><action>type</action>…``),
    extend this parser rather than reworking the reward function.
    """
    points = _POINT_RE.findall(completion or "")
    if not points:
        # No parseable structure — treat the whole completion as one "step"
        # so the PRM still scores it.
        return [completion or ""] if completion else []
    # Preserve the raw <point>…</point> strings as the step tokens so PRM
    # scoring sees the actual emitted syntax.
    return [f"<point>{x} {y}</point>" for x, y in points]


def _prm_step(step: str, scale: float) -> str:
    """Return ``step`` with its point in the 0-to-1 coordinates the PRM knows."""
    point = parse_point(step)
    if scale == 1.0 or point is None:
        return step
    x, y = point
    return f"<point>{x / scale:.2f} {y / scale:.2f}</point>"


# ---------------------------------------------------------------------------
# Reward function factory
# ---------------------------------------------------------------------------


def _completion_text(completion: list[dict[str, Any]]) -> str:
    """Return the text of a completion, which trl passes as a message list."""
    return str(completion[0].get("content") or "")


def make_reward_fn(
    prm_inferencer: Any | None,
    tolerance: float,
    step_reward_weight: float,
) -> Any:
    """Build the reward function consumed by ``GRPOTrainer``.

    trl passes every dataset column to the reward function as a keyword list
    with one entry per completion, so each completion is scored against the
    ground truth, coordinate scale and screenshot of its own row (see
    :func:`build_dataset`).

    The PRM is trained on bare element descriptions and 0-to-1 points, and it
    truncates long text, so it is given those rather than the full prompt and
    the raw completion.

    Parameters
    ----------
    prm_inferencer:
        Optional :class:`prm.infer.PRMInferencer`. When ``None``, step reward
        is skipped and a warning is logged once.
    tolerance:
        Passed to :func:`outcome_reward`.
    step_reward_weight:
        Coefficient applied to the mean step PRM score before adding to the
        outcome reward.

    Returns
    -------
    callable
        ``reward_fn(completions, gt_point, point_scale, instruction, image,
        **kwargs) -> list[float]`` as expected by ``GRPOTrainer``.
    """
    warned_no_prm = {"flag": False}
    warned_fallback_single_step = {"flag": False}

    def reward_fn(
        completions: list[list[dict[str, Any]]],
        gt_point: list[list[float]],
        point_scale: list[float],
        instruction: list[str],
        image: list[Any],
        **_: Any,
    ) -> list[float]:
        texts = [_completion_text(c) for c in completions]
        outcome = [
            outcome_reward(text, (gt[0], gt[1]), tolerance, scale=scale)
            for text, gt, scale in zip(texts, gt_point, point_scale, strict=True)
        ]

        if prm_inferencer is None:
            if not warned_no_prm["flag"]:
                logger.warning(
                    "PRM not loaded — using outcome-only reward. Pass "
                    "--prm-checkpoint to enable the GiGPO step-level term."
                )
                warned_no_prm["flag"] = True
            return outcome

        # Collect the PRM inputs of all completions for one batched call.
        prm_images: list[Any] = []
        prm_instructions: list[str] = []
        prm_steps: list[str] = []
        prm_owner: list[int] = []  # maps each PRM input back to completion idx
        for idx, (text, instr, img, scale) in enumerate(
            zip(texts, instruction, image, point_scale, strict=True)
        ):
            description = element_description(instr)
            steps = parse_action_steps(text)
            if len(steps) <= 1 and not warned_fallback_single_step["flag"]:
                logger.warning(
                    "Completion is single-step — GiGPO step reward reduces "
                    "to a single PRM score. This is expected for today's "
                    "single-<point> output format."
                )
                warned_fallback_single_step["flag"] = True
            for step in steps:
                prm_images.append(img)
                prm_instructions.append(description)
                prm_steps.append(_prm_step(step, scale))
                prm_owner.append(idx)

        if not prm_steps:
            return outcome

        scores: dict[int, list[float]] = {}
        step_scores = prm_inferencer.score_batch(
            prm_images, prm_instructions, prm_steps
        )
        for owner_idx, score in zip(prm_owner, step_scores, strict=True):
            scores.setdefault(owner_idx, []).append(float(score))
        return [
            out_r
            + step_reward_weight
            * (sum(scores[idx]) / len(scores[idx]) if idx in scores else 0.0)
            for idx, out_r in enumerate(outcome)
        ]

    return reward_fn


# ---------------------------------------------------------------------------
# Model + LoRA loading (layered on top of SFT adapter, not replacing it)
# ---------------------------------------------------------------------------


def load_policy_model(
    args: argparse.Namespace,
) -> tuple[Any, Any]:
    """Load the policy model for RL.

    If ``--sft-adapter`` is provided, we load the merged SFT model (bf16 HF
    checkpoint) and stack a **fresh** LoRA adapter on top for the RL polish.
    This deliberately does not stomp the SFT weights: the SFT merge lives in
    that directory untouched, and the RL adapter is a separate, additive
    delta.

    If ``--sft-adapter`` is missing, we fall back to ``--model`` (raw HF id)
    with a warning — useful for smoke tests but not a supported production
    path.
    """
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    sft_dir = Path(args.sft_adapter) if args.sft_adapter else None
    if sft_dir is None or not sft_dir.exists():
        if args.require_sft_adapter:
            raise RuntimeError(
                "--sft-adapter is required (see --require-sft-adapter). "
                f"Got: {sft_dir!r}. Run finetune_grounding_lora.py first and "
                "pass its output_dir/merged directory here."
            )
        logger.warning(
            "No --sft-adapter provided — loading raw base model %s. RL on top "
            "of an un-SFT'd base is a smoke-test configuration; accuracy "
            "will not improve. Run finetune_grounding_lora.py first and "
            "pass --sft-adapter <output_dir>/merged for real runs.",
            args.model,
        )
        base_path = args.model
    else:
        logger.info("Loading SFT-merged base from %s", sft_dir)
        base_path = str(sft_dir)

    processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
        bias="none",
    )
    # New LoRA adapter on top of the (already-SFT-merged) base — the SFT
    # weights are preserved; this adapter only learns the RL delta.
    model = get_peft_model(model, lora_config)  # type: ignore[assignment]

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "RL LoRA parameters: %s trainable / %s total (%.2f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100.0 * trainable / max(total, 1),
    )

    return model, processor


# ---------------------------------------------------------------------------
# PRM loading
# ---------------------------------------------------------------------------


def load_prm(checkpoint: str | None) -> Any | None:
    if not checkpoint:
        logger.warning(
            "No --prm-checkpoint provided — RL will use outcome-only reward. "
            "Train a PRM with `python -m prm.train --grounding-jsonl ...` "
            "and re-run with --prm-checkpoint <path> to enable GiGPO step "
            "rewards."
        )
        return None

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"PRM checkpoint not found: {ckpt_path}. Train one first with "
            "`python -m prm.train --grounding-jsonl ... --output-dir ...` "
            "or pass an existing checkpoint path."
        )

    from prm.infer import PRMInferencer

    return PRMInferencer(ckpt_path)


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------


def _load_samples(jsonl_path: Path) -> tuple[list[dict[str, Any]], int]:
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


def build_dataset(samples: list[dict[str, Any]], malformed: int = 0) -> Any:
    """Build the trl dataset: one row per usable sample.

    ``prompt`` holds the instruction as plain string content. trl puts the
    ``image`` column in front of it, which is the turn the SFT stage trains on.
    Copying the SFT record's own image part instead makes trl raise, because
    that part already carries a path. ``gt_point``, ``point_scale`` and
    ``instruction`` are read by the reward function.
    """
    from datasets import Dataset, Image

    rows: list[dict[str, Any]] = []
    skipped = {
        "malformed JSON": malformed,
        "no instruction": 0,
        "missing image": 0,
        "no ground truth": 0,
        "ground truth off scale": 0,
    }
    for sample in samples:
        instruction = _prompt_text_from_sample(sample)
        image_path = _image_path_from_sample(sample)
        gt_point = _gt_point_from_sample(sample)
        scale = point_scale(instruction)
        if not instruction:
            skipped["no instruction"] += 1
        elif not image_path or not Path(image_path).is_file():
            skipped["missing image"] += 1
        elif gt_point is None:
            skipped["no ground truth"] += 1
        elif not all(0.0 <= value <= scale for value in gt_point):
            skipped["ground truth off scale"] += 1
        else:
            rows.append(
                {
                    "prompt": [{"role": "user", "content": instruction}],
                    "image": image_path,
                    "gt_point": list(gt_point),
                    "point_scale": scale,
                    "instruction": instruction,
                }
            )

    summary = ", ".join(f"{reason}: {n}" for reason, n in skipped.items())
    logger.info("Built %d training rows (skipped: %s)", len(rows), summary)
    if not rows:
        raise RuntimeError(f"No usable training samples (skipped: {summary})")
    # Decoded lazily, row by row.
    return Dataset.from_list(rows).cast_column("image", Image(mode="RGB"))


def build_grpo_config(args: argparse.Namespace, output_dir: Path) -> Any:
    """Build the ``GRPOConfig`` used by the RL polish stage."""
    import torch

    _, GRPOConfig = _import_grpo()
    use_cpu = not torch.cuda.is_available()
    if use_cpu:
        logger.warning(
            "No CUDA device available: training on the CPU. That is only "
            "practical for a smoke test with a tiny model."
        )
    return GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        num_generations=args.num_rollouts,
        beta=args.grpo_beta,
        # Keep trl 0.18's behaviour, which this script was written against. trl 1.20
        # defaults to "dapo", 512 and True (0.18 had no KL bias correction).
        loss_type="bnpo",
        max_completion_length=256,
        use_bias_correction_kl=False,
        bf16=True,
        # transformers refuses bf16 without a GPU unless the CPU is asked for.
        use_cpu=use_cpu,
        max_steps=args.max_steps,
    )


def run_training(args: argparse.Namespace) -> None:
    import torch

    GRPOTrainer, _ = _import_grpo()

    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load samples ─────────────────────────────────────────────────────
    logger.info("Loading RL training samples from %s", args.train_data)
    train_dataset = build_dataset(*_load_samples(Path(args.train_data)))

    # ── Model ────────────────────────────────────────────────────────────
    model, processor = load_policy_model(args)

    # ── PRM ──────────────────────────────────────────────────────────────
    prm = load_prm(args.prm_checkpoint)

    # ── Reward ───────────────────────────────────────────────────────────
    reward_fn = make_reward_fn(
        prm_inferencer=prm,
        tolerance=args.tolerance,
        step_reward_weight=args.step_reward_weight,
    )

    # ── GRPO config ──────────────────────────────────────────────────────
    grpo_config = build_grpo_config(args, output_dir / "checkpoints")

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        reward_funcs=[reward_fn],
        train_dataset=train_dataset,
        processing_class=processor,
    )

    logger.info(
        "Starting GRPO RL (%d epochs, K=%d rollouts, β=%g, step_w=%g)",
        args.epochs,
        args.num_rollouts,
        args.grpo_beta,
        args.step_reward_weight,
    )
    trainer.train()

    # Save the RL LoRA adapter separately — this is the "polish" delta on top
    # of the SFT merge.
    adapter_dir = output_dir / "rl_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    # With beta != 0, trl adds a frozen "ref" copy of the adapter; leave it out.
    model.save_pretrained(str(adapter_dir), selected_adapters=["default"])
    logger.info("RL adapter saved to %s", adapter_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "GRPO-based RL polish for the grounding VLM (second stage after "
            "SFT). Combines outcome reward (Acc@center tolerance) with PRM "
            "step reward (ClawGUI-style GiGPO)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data / model — mirror finetune_grounding_lora.py
    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        help="Path to vlm_train.jsonl (same format as SFT).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ByteDance-Seed/UI-TARS-1.5-7B",
        help="HuggingFace model ID (used only when --sft-adapter is not set).",
    )
    parser.add_argument(
        "--sft-adapter",
        type=str,
        default=None,
        help=(
            "Path to the merged bf16 SFT model "
            "(output-dir/merged from finetune_grounding_lora.py). Strongly "
            "preferred — RL starts from an SFT'd base."
        ),
    )
    parser.add_argument(
        "--require-sft-adapter",
        action="store_true",
        help="Fail hard if --sft-adapter is missing or the path does not exist.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/qontinui-grounding-rl-v1",
        help="Output directory for checkpoints and the RL LoRA adapter.",
    )

    # RL-specific
    parser.add_argument(
        "--prm-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a trained PRM checkpoint (prm/train.py output). When "
            "absent, RL falls back to outcome-only reward (with a warning)."
        ),
    )
    parser.add_argument(
        "--num-rollouts",
        type=int,
        default=8,
        help="K — number of completions sampled per prompt for GRPO.",
    )
    parser.add_argument(
        "--grpo-beta",
        type=float,
        default=0.04,
        help="β — KL penalty coefficient in GRPO.",
    )
    parser.add_argument(
        "--step-reward-weight",
        type=float,
        default=0.5,
        help="Weight for the GiGPO step-level PRM term vs outcome reward.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Outcome-reward tolerance, as a fraction of a screen side.",
    )

    # Training knobs
    parser.add_argument("--epochs", type=int, default=1, help="RL epochs.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Stop after this many optimizer steps; overrides --epochs. -1 = off.",
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Per-device batch size."
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps.",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="RL LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="RL LoRA alpha.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

    args = parse_args(argv)
    logger.info("=== Qontinui Grounding RL (GRPO + GiGPO PRM) ===")
    logger.info("Train data      : %s", args.train_data)
    logger.info("SFT adapter     : %s", args.sft_adapter or "(none — smoke test)")
    logger.info("PRM checkpoint  : %s", args.prm_checkpoint or "(none — outcome only)")
    logger.info("Output dir      : %s", args.output_dir)
    logger.info("Epochs          : %d", args.epochs)
    logger.info("Num rollouts K  : %d", args.num_rollouts)
    logger.info("GRPO β          : %g", args.grpo_beta)
    logger.info("Step weight     : %g", args.step_reward_weight)
    logger.info("Tolerance       : %g", args.tolerance)

    run_training(args)


if __name__ == "__main__":
    main()
