"""Process Reward Model (PRM) for grounding v2 RL polish.

The PRM scores a point as the answer to "where is this element?". It is trained
on right and wrong points for described elements and consumed by the GRPO-based
RL fine-tuning pipeline in ``scripts/finetune_grounding_rl.py``, which gives it
the same descriptions.

Public API::

    from prm import GroundingPRM, PRMDataset, PRMInferencer

Training entrypoint::

    python -m prm.train --vlm-jsonl dataset/vlm_sft/vlm_train.jsonl \\
        --output-dir models/grounding-prm-v1 --epochs 3 --lr 1e-4

Design notes
------------
- Backbone: a small frozen vision+language encoder (default CLIP ViT-B/32,
  ~150 M params) paired with a trainable linear head. The VLM backbone used
  for SFT is *not* reused — PRM inference needs to be cheap (runs K times per
  rollout at RL time), and reusing the 7 B grounding VLM would dominate the
  RL step cost. See ``model.py`` for the rationale.
- Right points come from successful action records that name their target and from
  the exporter's train split; wrong points are other elements on the same image.
  Nothing is made up for a record that lacks a description or a target box. See
  ``dataset.py``.
- One function, ``text.prm_text``, writes the text for training and scoring. A
  checkpoint trained on another text format is refused.
"""

from __future__ import annotations

from prm.dataset import PRMDataset, PRMExample
from prm.infer import PRMInferencer
from prm.model import GroundingPRM

__all__ = [
    "GroundingPRM",
    "PRMDataset",
    "PRMExample",
    "PRMInferencer",
]
