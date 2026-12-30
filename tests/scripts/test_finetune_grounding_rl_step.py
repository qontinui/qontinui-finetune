"""One real GRPO step on the CPU: the screenshot must reach the vision tower.

Needs the Hugging Face hub for a tiny random Qwen2.5-VL, and fails without it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from scripts.finetune_grounding_rl import build_dataset, parse_args, run_training

TINY_MODEL = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"


def _samples(folder: Path) -> list[dict[str, Any]]:
    samples = []
    for name, color, answer in [
        ("a", "red", "<point>0.10 0.10</point>"),
        ("b", "blue", "<point>0.90 0.90</point>"),
    ]:
        path = folder / f"{name}.png"
        Image.new("RGB", (112, 56), color).save(path)
        samples.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": path.as_uri()},
                            {"type": "text", "text": "click OK"},
                        ],
                    },
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    return samples


def test_prompt_renders_like_the_sft_turn(tmp_path: Path) -> None:
    from transformers import AutoProcessor
    from trl.data_utils import prepare_multimodal_messages

    processor = AutoProcessor.from_pretrained(TINY_MODEL)
    sample = _samples(tmp_path)[0]
    row = build_dataset([sample])[0]
    rl_turn = prepare_multimodal_messages(row["prompt"], images=[row["image"]])

    def render(messages: list[dict[str, Any]]) -> str:
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # The SFT collator renders the record's own user turn.
    assert render(rl_turn) == render(sample["messages"][:1])


def test_one_step_feeds_the_image_to_generation_and_training(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    generating = False
    seen: dict[str, list[int]] = {"generate": [], "train": []}

    real_generate = Qwen2_5_VLForConditionalGeneration.generate

    def generate(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal generating
        generating = True
        try:
            return real_generate(self, *args, **kwargs)
        finally:
            generating = False

    tower = modeling_qwen2_5_vl.Qwen2_5_VisionTransformerPretrainedModel
    real_forward = tower.forward

    def forward(self: Any, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        if generating:
            seen["generate"].append(hidden_states.numel())
        elif torch.is_grad_enabled():
            seen["train"].append(hidden_states.numel())
        return real_forward(self, hidden_states, *args, **kwargs)

    monkeypatch.setattr(Qwen2_5_VLForConditionalGeneration, "generate", generate)
    monkeypatch.setattr(tower, "forward", forward)

    train = tmp_path / "train.jsonl"
    train.write_text(
        "\n".join(json.dumps(s) for s in _samples(tmp_path)), encoding="utf-8"
    )
    out = tmp_path / "out"
    argv = ["--train-data", str(train), "--model", TINY_MODEL]
    argv += ["--output-dir", str(out), "--max-steps", "1"]
    argv += ["--num-rollouts", "2", "--grad-accum", "2"]
    run_training(parse_args(argv))

    assert seen["generate"] and all(seen["generate"])
    assert seen["train"] and all(seen["train"])
    assert (out / "rl_adapter" / "adapter_model.safetensors").is_file()
