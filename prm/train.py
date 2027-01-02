"""Standalone PRM training entrypoint.

Usage::

    python -m prm.train \\
        --vlm-jsonl dataset/vlm_sft/vlm_train.jsonl \\
        --grounding-jsonl dataset/grounding.jsonl \\
        --output-dir models/grounding-prm-v1 \\
        --epochs 3 --lr 1e-4 --batch-size 16

``--vlm-jsonl`` is the RL script's ``--train-data`` file. Either input alone is
enough, but action records rarely give wrong points, so training on them alone
usually raises (see ``dataset.py``).

Uses HuggingFace ``Trainer`` with a custom ``compute_loss`` that weights each
example by ``PRMExample.confidence``. The trained head, the backbone identifier
and the text format are saved to ``<output-dir>/prm_checkpoint.pt`` for
consumption by :class:`PRMInferencer`.

The backbone stays frozen (see ``model.py``); only the linear head is updated,
so training is fast and cheap even on modest GPUs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from prm.dataset import PRMDataset
from prm.text import MAX_TEXT_TOKENS, prm_text

logger = logging.getLogger(__name__)


def _build_hf_dataset(
    examples: list[Any],
    processor: Any,
) -> Any:
    """Wrap the PRMExample list as a ``torch.utils.data.Dataset``.

    Declared as a local factory (rather than a module-level class) so that
    ``train.py`` can be imported without torch — the CLI parser tests in
    ``tests/scripts/`` exercise ``parse_args`` only.
    """
    from PIL import Image
    from torch.utils.data import Dataset

    class _PRMTorchDataset(Dataset):
        def __init__(self, items: list[Any]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            ex = self.items[idx]
            img = Image.open(ex.image_path).convert("RGB")
            text = prm_text(ex.description, ex.predicted_grounding)
            enc = processor(
                text=[text],
                images=[img],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=MAX_TEXT_TOKENS,
            )
            # Trainer expects flat tensors per example; drop the batch dim.
            out = {k: v.squeeze(0) for k, v in enc.items()}
            out["labels"] = float(ex.label)
            out["confidence"] = float(ex.confidence)
            return out

    return _PRMTorchDataset(examples)


def _build_trainer(
    model_wrapper: Any,
    train_dataset: Any,
    output_dir: Path,
    args: argparse.Namespace,
) -> Any:
    """Construct the HuggingFace ``Trainer`` with a confidence-weighted loss."""
    import torch
    from transformers import Trainer, TrainingArguments

    training_args = TrainingArguments(
        output_dir=str(output_dir / "hf_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=10,
        # Nothing resumes from a Trainer checkpoint, and each one would hold a
        # copy of the frozen backbone. run_training saves the head afterwards.
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
    )

    class _HeadOnlyTrainableModule(torch.nn.Module):
        """Thin ``nn.Module`` wrapper so ``Trainer`` can manage the PRM."""

        def __init__(self, prm: Any) -> None:
            super().__init__()
            self.prm = prm
            # ``prm`` is not a Module, so register both parts: Trainer moves only
            # registered modules to the GPU.
            self.backbone = prm.backbone
            self.head = prm.head

        def train(self, mode: bool = True) -> Any:
            super().train(mode)
            # The backbone is frozen: keep it in eval mode.
            self.backbone.eval()
            return self

        def forward(self, **inputs: Any) -> Any:
            labels = inputs.pop("labels", None)
            confidence = inputs.pop("confidence", None)
            reward = self.prm.score(self.backbone, self.head, inputs)
            if labels is None:
                return {"reward": reward}
            loss_per = (reward - labels.to(reward.dtype)) ** 2
            if confidence is not None:
                loss_per = loss_per * confidence.to(reward.dtype)
            loss = loss_per.mean()
            return {"loss": loss, "reward": reward}

    wrapped = _HeadOnlyTrainableModule(model_wrapper)
    trainer = Trainer(
        model=wrapped,
        args=training_args,
        train_dataset=train_dataset,
    )
    return trainer, wrapped


def load_training_data(
    grounding_jsonl: Path | None, vlm_jsonl: Path | None
) -> PRMDataset:
    """Load the examples, or raise when the PRM could learn nothing from them."""
    ds = PRMDataset(grounding_jsonl, vlm_jsonl=vlm_jsonl)
    labels = {ex.label for ex in ds.examples}
    if len(labels) < 2:
        problem = (
            f"all {len(ds)} examples have the label {labels.pop():+g}"
            if labels
            else "there are no examples"
        )
        raise RuntimeError(
            f"The PRM needs right and wrong points, but {problem} "
            f"(skipped: {ds.skip_summary()}). Wrong points come from images with "
            "several described elements; pass the exporter's train split with "
            "--vlm-jsonl. See prm/dataset.py."
        )
    return ds


def run_training(args: argparse.Namespace) -> None:
    """Full pipeline: load dataset → build PRM → train head → checkpoint."""
    import torch
    from transformers import AutoProcessor

    from prm.model import DEFAULT_BACKBONE, GroundingPRM

    # ── Data ────────────────────────────────────────────────────────────
    ds = load_training_data(args.grounding_jsonl, args.vlm_jsonl)
    logger.info("Loaded %d labeled examples", len(ds))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Backbone + processor ────────────────────────────────────────────
    backbone = args.backbone or DEFAULT_BACKBONE
    logger.info("Loading processor for backbone %s", backbone)
    processor = AutoProcessor.from_pretrained(backbone)

    prm = GroundingPRM(backbone_name=backbone, freeze_backbone=True)

    # ── Trainer ─────────────────────────────────────────────────────────
    torch_ds = _build_hf_dataset(ds.examples, processor)
    trainer, wrapped = _build_trainer(prm, torch_ds, output_dir, args)

    logger.info("Starting PRM training (%d epochs)…", args.epochs)
    result = trainer.train()
    logger.info("Training loss: %.4f", result.training_loss)

    # ── Checkpoint (head only + backbone identifier) ────────────────────
    ckpt_path = output_dir / "prm_checkpoint.pt"
    torch.save(prm.state_dict(), ckpt_path)
    processor.save_pretrained(str(output_dir / "processor"))
    logger.info("Saved PRM checkpoint → %s", ckpt_path)
    print(f"PRM checkpoint saved to: {ckpt_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the grounding Process Reward Model (PRM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--grounding-jsonl",
        type=Path,
        default=None,
        help=(
            "Path to grounding.jsonl, for its action records (rotated *.jsonl "
            "siblings are also read). Needs --vlm-jsonl, or this, or both."
        ),
    )
    parser.add_argument(
        "--vlm-jsonl",
        type=Path,
        default=None,
        help=(
            "VLM samples: the train split given to the RL script as "
            "--train-data. Do not pass a held-out split."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where prm_checkpoint.pt and processor/ are written.",
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Number of training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate for the head."
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Per-device batch size."
    )
    parser.add_argument(
        "--backbone",
        default=None,
        help=(
            "HuggingFace model ID for the PRM encoder. Defaults to "
            "openai/clip-vit-base-patch32."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.grounding_jsonl is None and args.vlm_jsonl is None:
        parser.error("pass --vlm-jsonl, --grounding-jsonl or both")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s – %(message)s",
    )
    run_training(args)


if __name__ == "__main__":
    main()
