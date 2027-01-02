"""Tests for scripts/correction_loop_daemon.py.

Covers the retrain + ship state machine end-to-end with heavy mocking:
- subprocess.Popen is patched so no real trainer ever spawns
- shadow_eval.run_shadow_eval is patched so no real PG hit
- _reload_llama_swap is patched so no real docker restart
- _wait_until_served is patched, and tested apart against a local server
- _apply_post_merge_patches is patched so no real JSON edits

Split into four groups:
1. Gate evaluation (no side effects)
2. Retrain state transitions (lockfile lifecycle)
3. Ship state transitions (gate block vs pass)
4. The export commands (--carry-ship and --withdraw-ship)
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import DEFAULT, MagicMock, create_autospec, patch

import pytest
import yaml  # type: ignore[import-not-found]
from PIL import Image
from qontinui_train.evaluation.shadow_eval import (
    run_shadow_eval as real_run_shadow_eval,
)

from scripts import correction_loop_daemon as daemon_mod
from scripts.correction_loop_daemon import (
    CorrectionStats,
    DaemonConfig,
    _evaluate_retrain_gate,
    _evaluate_ship_gate,
    tick,
)
from scripts.export_corrections_to_vlm_sft import _iter_entries

# A copy of docker/llama-swap/config.yaml in the qontinui repository.
_DEPLOYED_CONFIG = Path(__file__).parent / "data" / "llama-swap-config.yaml"

# The run timestamp used in the lockfiles written here.
_RUN_TS = "20260421T000000Z"


def _run_dir(config: DaemonConfig) -> Path:
    return config.models_dir / f"qontinui-grounding-v6-candidate-{_RUN_TS}"


@contextlib.contextmanager
def _inject_shadow_eval(return_value: Any = None, side_effect: Any = None):
    """Inject a fake qontinui_train.evaluation.shadow_eval into sys.modules.

    The real one needs a database and a running model. The daemon imports it
    lazily inside ``_trigger_ship`` so we can route around it at test time by
    stocking sys.modules with a shim that provides run_shadow_eval. The fake has
    the real one's signature, so it refuses a wrong call.
    """
    mock_mod = types.ModuleType("qontinui_train.evaluation.shadow_eval")
    mock_mod.run_shadow_eval = create_autospec(  # type: ignore[attr-defined]
        real_run_shadow_eval, return_value=return_value, side_effect=side_effect
    )

    # Build the parent package chain so the import machinery resolves.
    parent = types.ModuleType("qontinui_train")
    parent_eval = types.ModuleType("qontinui_train.evaluation")
    parent_eval.shadow_eval = mock_mod  # type: ignore[attr-defined]
    parent.evaluation = parent_eval  # type: ignore[attr-defined]

    saved = {
        name: sys.modules.get(name)
        for name in (
            "qontinui_train",
            "qontinui_train.evaluation",
            "qontinui_train.evaluation.shadow_eval",
        )
    }
    sys.modules["qontinui_train"] = parent
    sys.modules["qontinui_train.evaluation"] = parent_eval
    sys.modules["qontinui_train.evaluation.shadow_eval"] = mock_mod
    try:
        yield mock_mod
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _write_corrections(
    corrections_dir: Path,
    entries: list[dict[str, Any]],
) -> None:
    """Write a list of correction entries to corrections.jsonl."""
    corrections_dir.mkdir(parents=True, exist_ok=True)
    jsonl = corrections_dir / "corrections.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry))
            f.write("\n")


def _add_corrections(corrections_dir: Path, count: int) -> None:
    entry = {"target_process": "notepad++.exe", "private": False}
    with (corrections_dir / "corrections.jsonl").open("a", encoding="utf-8") as f:
        f.write(f"{json.dumps(entry)}\n" * count)


def _write_lock(config: DaemonConfig, **content: Any) -> None:
    config.corrections_dir.mkdir(parents=True, exist_ok=True)
    (config.corrections_dir / ".retrain.lock").write_text(
        json.dumps({"status": "training", **content})
    )


def _make_config(
    tmp_path: Path,
    *,
    auto_retrain: bool = False,
    auto_ship: bool = False,
    per_domain_budget: int = 200,
    aggregate_budget: int = 500,
    pg_url: str | None = None,
    candidate_version: str = "v6",
) -> DaemonConfig:
    return DaemonConfig(
        corrections_dir=tmp_path / "corrections",
        models_dir=tmp_path / "models",
        per_domain_budget=per_domain_budget,
        aggregate_budget=aggregate_budget,
        auto_retrain=auto_retrain,
        auto_ship=auto_ship,
        tick_seconds=300,
        baseline_model=None,
        candidate_version=candidate_version,
        api_base="http://localhost:8100/v1",
        llama_swap_container="llama-swap-test",
        llama_swap_config=tmp_path / "config.yaml",
        pg_url=pg_url,
    )


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------


class TestRetrainGate:
    def test_below_thresholds_does_not_retrain(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path)
        stats = CorrectionStats(total=10, per_target_process={"notepad.exe": 10})
        decision = _evaluate_retrain_gate(stats, config)
        assert decision.should_retrain is False
        assert "below-thresholds" in decision.reason

    def test_per_domain_budget_triggers(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, per_domain_budget=200)
        stats = CorrectionStats(
            total=250, per_target_process={"notepad++.exe": 200, "obs64.exe": 50}
        )
        decision = _evaluate_retrain_gate(stats, config)
        assert decision.should_retrain is True
        assert "notepad++.exe" in decision.reason

    def test_aggregate_budget_triggers(self, tmp_path: Path) -> None:
        config = _make_config(tmp_path, aggregate_budget=500)
        stats = CorrectionStats(
            total=500,
            per_target_process={"a": 100, "b": 100, "c": 100, "d": 100, "e": 100},
        )
        decision = _evaluate_retrain_gate(stats, config)
        assert decision.should_retrain is True
        assert "aggregate-budget" in decision.reason


class TestShipGate:
    def test_empty_report_blocks(self) -> None:
        assert _evaluate_ship_gate({}) == (False, [])

    def test_missing_overall_gate_pass_blocks(self) -> None:
        report = {
            "per_domain_results": {"obs64.exe": {"delta_pp": 8.0, "gate": "passed"}}
        }
        assert _evaluate_ship_gate(report) == (False, [])

    def test_overall_pass_passes_whatever_the_deltas_are(self) -> None:
        """The report owns the rule; the daemon applies no floor of its own."""
        report = {
            "overall_gate_pass": True,
            "per_domain_results": {"obs64.exe": {"delta_pp": 1.0, "gate": "passed"}},
        }
        assert _evaluate_ship_gate(report) == (True, [])

    def test_lists_every_domain_that_did_not_pass(self) -> None:
        report = {
            "overall_gate_pass": False,
            "per_domain_results": {
                "notepad++.exe": {"delta_pp": 10.0, "gate": "passed"},
                "obs64.exe": {"delta_pp": 9.0, "gate": "failed"},
                "blender.exe": {"delta_pp": None, "gate": "not_enough_evidence"},
                "gimp.exe": {"delta_pp": 7.0},
            },
        }
        assert _evaluate_ship_gate(report) == (
            False,
            [("obs64.exe", 9.0), ("blender.exe", None), ("gimp.exe", 7.0)],
        )


# ---------------------------------------------------------------------------
# Retrain lifecycle
# ---------------------------------------------------------------------------


def _seed_high_correction_count(tmp_path: Path) -> Path:
    corrections_dir = tmp_path / "corrections"
    entries = [
        {
            "ts": "2026-04-21T00:00:00Z",
            "state_machine_id": "abc",
            "image_sha": f"sha{i}",
            "image_path": "/non/existent.png",
            "prompt": "a",
            "corrected_bbox": {"x": 0, "y": 0, "w": 10, "h": 10},
            "target_process": "notepad++.exe",
            "private": False,
        }
        for i in range(205)
    ]
    _write_corrections(corrections_dir, entries)
    return corrections_dir


class TestRetrainTick:
    def test_intent_only_when_flag_disabled(self, tmp_path: Path) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=False, auto_ship=False)

        tick(config)

        # No lockfile should be written.
        assert not (config.corrections_dir / ".retrain.lock").exists()

    def test_spawns_trainer_when_gate_fires_and_flag_enabled(
        self, tmp_path: Path
    ) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True, auto_ship=False)

        popen_calls: list[list[str]] = []
        exporter_calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> MagicMock:
            exporter_calls.append(cmd)
            result = MagicMock()
            result.returncode = 0
            result.stdout = ""
            result.stderr = ""
            return result

        class FakePopen:
            _next_pid = 12345

            def __init__(self, cmd: list[str], **kwargs: Any) -> None:
                popen_calls.append(cmd)
                self.pid = FakePopen._next_pid
                FakePopen._next_pid += 1

        with (
            patch.object(daemon_mod.subprocess, "run", side_effect=fake_run),
            patch.object(daemon_mod.subprocess, "Popen", FakePopen),
            patch.object(daemon_mod, "_is_pid_alive", return_value=True),
        ):
            tick(config)

        # Exporter was invoked.
        assert len(exporter_calls) == 1
        assert any(
            "export_corrections_to_vlm_sft.py" in arg for arg in exporter_calls[0]
        )
        assert "--corrections-jsonl" in exporter_calls[0]
        assert "--include-private" in exporter_calls[0]

        # Trainer was spawned.
        assert len(popen_calls) == 1
        assert any("finetune_grounding_lora.py" in arg for arg in popen_calls[0])
        assert "--train-data" in popen_calls[0]
        assert "--val-data" in popen_calls[0]
        assert "--output-dir" in popen_calls[0]

        # Lockfile written with the fake pid.
        lock_path = config.corrections_dir / ".retrain.lock"
        assert lock_path.exists()
        lock = json.loads(lock_path.read_text())
        assert lock["pid"] == 12345
        assert lock["status"] == "training"
        assert lock["candidate_model"] == "qontinui-grounding-v6"
        assert lock["correction_counts"] == {"notepad++.exe": 205}

    def test_second_tick_while_training_is_a_noop(self, tmp_path: Path) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True)

        # Pre-write a lockfile to simulate "training in progress".
        config.corrections_dir.mkdir(parents=True, exist_ok=True)
        (config.corrections_dir / ".retrain.lock").write_text(
            json.dumps(
                {
                    "pid": 99999,
                    "started_at": "2026-04-21T00:00:00Z",
                    "reason": "domain-budget",
                    "output_dir": str(_run_dir(config)),
                    "log_path": "logs/retrain.log",
                    "dataset_dir": "datasets/corrections/vlm-sft",
                    "candidate_model": "qontinui-grounding-v6",
                    "status": "training",
                }
            )
        )

        popen_calls: list[Any] = []

        def fake_popen(*args: Any, **kwargs: Any) -> MagicMock:
            popen_calls.append(args)
            m = MagicMock()
            m.pid = 0
            return m

        with (
            patch.object(daemon_mod.subprocess, "Popen", side_effect=fake_popen),
            patch.object(daemon_mod, "_is_pid_alive", return_value=True),
        ):
            tick(config)

        # No new trainer spawned.
        assert popen_calls == []
        # Lockfile still present and unmodified pid.
        lock = json.loads((config.corrections_dir / ".retrain.lock").read_text())
        assert lock["pid"] == 99999


# ---------------------------------------------------------------------------
# Ship lifecycle
# ---------------------------------------------------------------------------


def _make_ready_candidate(tmp_path: Path, config: DaemonConfig) -> Path:
    """Simulate trainer-finished state: dead PID, export and merged dir."""
    dataset_dir = tmp_path / "vlm-sft"
    dataset_dir.mkdir()
    for name in ("vlm_train.jsonl", "vlm_val.jsonl", "vlm_test.jsonl"):
        (dataset_dir / name).write_text("{}\n")

    output_dir = _run_dir(config)
    merged_dir = output_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "MERGE_COMPLETE").touch()
    (merged_dir / "config.json").write_text('{"model_type": "qwen2_5_vl"}')
    (merged_dir / "tokenizer_config.json").write_text('{"extra_special_tokens": {}}')

    config.corrections_dir.mkdir(parents=True, exist_ok=True)
    (config.corrections_dir / ".retrain.lock").write_text(
        json.dumps(
            {
                "pid": 99999,  # dead pid (mocked via _is_pid_alive)
                "started_at": "2026-04-21T00:00:00Z",
                "reason": "domain-budget",
                "output_dir": str(output_dir),
                "log_path": "logs/retrain.log",
                "dataset_dir": str(dataset_dir),
                "candidate_model": config.candidate_model_name,
                "status": "training",
            }
        )
    )
    return merged_dir


def _make_fake_shadow_report(
    gate_verdict: str, per_domain: dict[str, dict[str, Any]]
) -> MagicMock:
    """Build a stand-in for ShadowEvalReport, which the daemon reads as a dict."""
    report = MagicMock(spec=["to_dict"])
    report.to_dict.return_value = {
        "candidate_model": "qontinui-grounding-v6",
        "baseline_model": "qontinui-grounding-v5",
        "overall_gate_pass": gate_verdict == "passed",
        "gate_verdict": gate_verdict,
        "per_domain_results": per_domain,
    }
    return report


_PASSING_DOMAIN = {"delta_pp": 8.0, "gate": "passed", "gate_failures": []}


def _passing_report() -> MagicMock:
    return _make_fake_shadow_report("passed", {"a.exe": _PASSING_DOMAIN})


def _shipping_config(tmp_path: Path) -> DaemonConfig:
    """A config with shipping on, and the llama-swap config file it edits."""
    config = _make_config(
        tmp_path, auto_ship=True, pg_url="postgresql://user:pw@localhost/x"
    )
    _make_config_yaml(config.llama_swap_config)
    return config


@contextlib.contextmanager
def _fake_world(
    *,
    reload: Any = None,
    wait: Any = None,
    database: Any = None,
    container: Any = None,
    **shadow_eval: Any,
) -> Iterator[types.SimpleNamespace]:
    """Replace everything a ship reaches outside its files.

    Each argument is the mock's side effect. The trainer has ended.
    """
    with (
        patch.object(daemon_mod, "_is_pid_alive", return_value=False),
        patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
        patch.object(
            daemon_mod, "_reload_llama_swap", return_value="fake", side_effect=reload
        ) as reload_mock,
        patch.object(daemon_mod, "_wait_until_served", side_effect=wait) as wait_mock,
        patch.object(daemon_mod, "_check_database", side_effect=database),
        patch.object(daemon_mod, "_check_container", side_effect=container),
        patch.dict(sys.modules, {"psycopg": MagicMock()}),
        _inject_shadow_eval(**shadow_eval) as shadow_mod,
    ):
        yield types.SimpleNamespace(
            reload=reload_mock, wait=wait_mock, evaluate=shadow_mod.run_shadow_eval
        )


def _tick_ready(config: DaemonConfig, **world: Any) -> MagicMock:
    """Tick once with a finished trainer. Returns the run_shadow_eval mock."""
    with _fake_world(**world) as fake:
        tick(config)
    evaluate: MagicMock = fake.evaluate
    return evaluate


def _history(config: DaemonConfig) -> list[dict[str, Any]]:
    lines = (config.corrections_dir / ".ship-history.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _last_decision(config: DaemonConfig) -> dict[str, Any]:
    """Return the one decision in the ship history."""
    history = (config.corrections_dir / ".ship-history.jsonl").read_text()
    (line,) = history.splitlines()
    record: dict[str, Any] = json.loads(line)
    return record


def _assert_restored(config: DaemonConfig, original: bytes) -> None:
    """Check that no trace of an evaluation is left."""
    assert config.llama_swap_config.read_bytes() == original
    assert not config.candidate_live_dir.exists()
    assert (_run_dir(config) / "merged" / "config.json").exists()
    assert not _evaluation_file(config).exists()


def _assert_not_shipped(config: DaemonConfig, original: bytes) -> dict[str, Any]:
    """Check nothing was swapped. Returns the one recorded decision."""
    _assert_restored(config, original)
    assert not _lock_file(config).exists()
    record = _last_decision(config)
    assert record["shipped"] is False
    return record


def _evaluation_file(config: DaemonConfig) -> Path:
    return config.corrections_dir / ".evaluation.json"


def _lock_file(config: DaemonConfig) -> Path:
    return config.corrections_dir / ".retrain.lock"


def _models(config: DaemonConfig) -> dict[str, Any]:
    models: dict[str, Any] = yaml.safe_load(config.llama_swap_config.read_text())[
        "models"
    ]
    return models


_RUN_MODEL_PATH = f"/models/qontinui-grounding-v6-candidate-{_RUN_TS}/merged"
_VLLM = "/opt/venvs/vllm/bin/vllm serve "


def _config_entry(name: str, server: str, model_path: str, aliases: list[str]) -> str:
    """One grounding entry, laid out as in the deployed llama-swap config."""
    alias_lines = "".join(f"      - {alias}\n" for alias in aliases)
    return f"""
  {name}:
    cmd: >
      {server}{model_path}
      --served-model-name {name}
      --host 127.0.0.1
      --port ${{PORT}}
      --dtype bfloat16
      --max-model-len 8192
    proxy: "http://127.0.0.1:${{PORT}}"
    checkEndpoint: /health
    ttl: 300
    useModelName: "{name}"
    aliases:
{alias_lines}"""


def _make_config_yaml(
    path: Path,
    *,
    key: str | None = None,
    alias: str = "grounding-v6",
    model_path: str = _RUN_MODEL_PATH,
    server: str = _VLLM,
) -> None:
    """Write a llama-swap config, with a third entry when ``key`` is given.

    ``server`` is how the baseline's command names its model.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "# A comment, which YAML libraries drop.\n"
        "healthCheckTimeout: 900\nlogLevel: info\nstartPort: 5800\n\nmodels:"
        + _config_entry(
            "qontinui-grounding-v1",
            _VLLM,
            "/models/qontinui-grounding-v1",
            ["grounding-v1"],
        )
        + _config_entry(
            "qontinui-grounding-v5",
            server,
            "/models/qontinui-grounding-v5",
            ["qontinui-grounding", "grounding-v5"],
        )
    )
    if key is not None:
        text += _config_entry(key, _VLLM, model_path, [alias])
    path.write_text(text, encoding="utf-8")


class TestShipTick:
    def test_ship_blocks_when_gate_fails(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        report = _make_fake_shadow_report(
            "failed",
            {
                "notepad++.exe": _PASSING_DOMAIN,
                "obs64.exe": {"delta_pp": 2.0, "gate": "failed"},
            },
        )

        with _fake_world(return_value=report) as fake:
            tick(config)

        record = _assert_not_shipped(config, original)
        assert [d["target_process"] for d in record["blocking_domains"]] == [
            "obs64.exe"
        ]
        # Once to add the candidate and once to remove it.
        assert fake.reload.call_count == 2

    def test_ship_from_the_deployed_config(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        shutil.copy(_DEPLOYED_CONFIG, config.llama_swap_config)
        before = _models(config)
        merged_dir = _make_ready_candidate(tmp_path, config)

        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)

        # The daemon renames the merged dir, not the run's directory.
        assert (config.candidate_live_dir / "config.json").exists()
        assert not merged_dir.exists()
        assert list(tmp_path.glob("*.new")) == []

        after = _models(config)
        candidate = after.pop("qontinui-grounding-v6")
        assert candidate["cmd"].split() == [
            "/opt/venvs/vllm/bin/vllm",
            "serve",
            "/models/qontinui-grounding-v6",
            "--served-model-name",
            "qontinui-grounding-v6",
            "--host",
            "127.0.0.1",
            "--port",
            "${PORT}",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
        ]
        assert candidate["useModelName"] == "qontinui-grounding-v6"
        assert candidate["aliases"] == ["grounding-v6", "qontinui-grounding"]
        # Nothing else changed but the holder of the shipping alias.
        before["qontinui-grounding-v5"]["aliases"].remove("qontinui-grounding")
        assert after == before

        assert fake.reload.call_count == 2
        assert not _lock_file(config).exists()
        assert not _evaluation_file(config).exists()
        record = _last_decision(config)
        assert record["shipped"] is True
        assert record["swapped_from"] == "qontinui-grounding-v5"
        assert record["swapped_to"] == "qontinui-grounding-v6"
        assert record["alias_taken_from"] == "qontinui-grounding-v5"

    def test_ship_intent_only_when_flag_disabled(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        config.auto_ship = False
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)

        fake.reload.assert_not_called()
        fake.evaluate.assert_not_called()
        _assert_restored(config, original)

    def test_missing_merged_config_clears_lock(self, tmp_path: Path) -> None:
        """Trainer died without producing a merged checkpoint."""
        config = _shipping_config(tmp_path)
        _run_dir(config).mkdir(parents=True)
        _write_lock(config, pid=99999, output_dir=str(_run_dir(config)))

        _tick_ready(config, return_value=_passing_report()).assert_not_called()

        assert not _lock_file(config).exists()


class TestShipObeysReport:
    def test_large_gains_do_not_ship_when_the_report_fails(
        self, tmp_path: Path
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        domain = {
            "delta_pp": 8.0,
            "gate": "failed",
            "gate_failures": ["agreement 80.0% is below 95%"],
        }
        report = _make_fake_shadow_report("failed", {"a.exe": domain, "b.exe": domain})

        _tick_ready(config, return_value=report)

        record = _assert_not_shipped(config, original)
        assert record["reason"] == "gate-blocked: failed"
        assert record["blocking_domains"] == [
            {"target_process": "a.exe", "delta_pp": 8.0},
            {"target_process": "b.exe", "delta_pp": 8.0},
        ]
        assert record["report"] == report.to_dict()

    def test_domain_without_a_delta_is_recorded(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        report = _make_fake_shadow_report(
            "not_enough_evidence",
            {"a.exe": {"delta_pp": None, "gate": "not_enough_evidence"}},
        )

        _tick_ready(config, return_value=report)

        record = _assert_not_shipped(config, original)
        assert record["reason"] == "gate-blocked: not_enough_evidence"
        assert record["blocking_domains"] == [
            {"target_process": "a.exe", "delta_pp": None}
        ]

    def test_eval_receives_corrections_and_training_files(self, tmp_path: Path) -> None:
        """The held-out test split is not training data, so it is not passed."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_called_once_with(
            pg_url="postgresql://user:pw@localhost/x",
            candidate_model="qontinui-grounding-v6",
            baseline_model="qontinui-grounding-v5",
            api_base="http://localhost:8100/v1",
            corrections_dir=tmp_path / "corrections",
            trained_on=[
                tmp_path / "vlm-sft" / "vlm_train.jsonl",
                tmp_path / "vlm-sft" / "vlm_val.jsonl",
            ],
        )

    def test_empty_validation_file_is_accepted(self, tmp_path: Path) -> None:
        """A small export has no validation rows."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        (tmp_path / "vlm-sft" / "vlm_val.jsonl").write_text("")

        _tick_ready(config, return_value=_passing_report()).assert_called_once()


class TestRefusedBeforeLlamaSwapIsTouched:
    """Waiting would not help, so these end the run at once."""

    def _refusal(self, config: DaemonConfig) -> str:
        """Tick, check that llama-swap was left alone, and return the reason."""
        original = config.llama_swap_config.read_bytes()
        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)
        fake.reload.assert_not_called()
        fake.evaluate.assert_not_called()
        return str(_assert_not_shipped(config, original)["reason"])

    def test_lockfile_without_dataset_dir(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        lock = json.loads(_lock_file(config).read_text())
        del lock["dataset_dir"]
        _lock_file(config).write_text(json.dumps(lock))

        assert "no dataset_dir" in self._refusal(config)

    @pytest.mark.parametrize(
        ("name", "content", "problem"),
        [
            ("vlm_train.jsonl", None, "is missing"),
            ("vlm_val.jsonl", None, "is missing"),
            ("vlm_train.jsonl", "", "is empty"),
        ],
    )
    def test_incomplete_training_files(
        self, tmp_path: Path, name: str, content: str | None, problem: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        path = tmp_path / "vlm-sft" / name
        path.unlink()
        if content is not None:
            path.write_text(content)

        assert f"{name} {problem}" in self._refusal(config)

    def test_no_database_url(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        config.pg_url = None
        _make_ready_candidate(tmp_path, config)

        assert self._refusal(config) == "QONTINUI_PG_URL missing"

    def test_no_database_driver(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with (
            _fake_world(return_value=_passing_report()),
            patch.dict(sys.modules, {"psycopg": None}),
        ):
            tick(config)

        reason = _assert_not_shipped(config, original)["reason"]
        assert reason.startswith("cannot run shadow-eval")

    @pytest.mark.parametrize("text", ["models: [", "", "logLevel: info\n"])
    def test_unreadable_config(self, tmp_path: Path, text: str) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        config.llama_swap_config.write_text(text)

        assert "cannot serve the candidate" in self._refusal(config)

    @pytest.mark.parametrize(
        ("old", "new", "problem"),
        [
            # An alias that repeats the candidate's name.
            ("- grounding-v5", "- qontinui-grounding-v6", "the qontinui-grounding-v5"),
            # Entries named like an alias that shipping adds.
            ("  qontinui-grounding-v1:", "  grounding-v6:", "the grounding-v6 entry"),
            ("  qontinui-grounding-v1:", "  qontinui-grounding:", "clashes"),
            ("      - qontinui-grounding\n", "", "holds qontinui-grounding"),
            ("--served-model-name qontinui-grounding-v5", "", "0 of --served-model"),
        ],
    )
    def test_config_the_candidate_does_not_fit(
        self, tmp_path: Path, old: str, new: str, problem: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        text = config.llama_swap_config.read_text()
        assert text.count(old) == 1
        config.llama_swap_config.write_text(text.replace(old, new))

        assert problem in self._refusal(config)

    def test_chosen_baseline_without_an_entry(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        config.baseline_model = "other"
        _make_ready_candidate(tmp_path, config)

        assert "no other entry to copy" in self._refusal(config)

    @pytest.mark.parametrize(
        ("server", "count"),
        [
            ("vllm serve /models/other --model ", 2),
            ("python3 /opt/serve.py ", 0),
            ("myvllm serve ", 0),
            ("python3 /opt/serve.py --draft--model ", 0),
        ],
    )
    def test_baseline_command_without_exactly_one_path(
        self, tmp_path: Path, server: str, count: int
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(config.llama_swap_config, server=server)

        assert f"{count} of model path" in self._refusal(config)

    def test_unfinished_checkpoint(self, tmp_path: Path) -> None:
        """config.json is written before the weights, so it proves nothing."""
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        (merged_dir.parent / "MERGE_COMPLETE").unlink()

        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)

        fake.reload.assert_not_called()
        assert (merged_dir / "config.json").exists()
        assert not config.candidate_live_dir.exists()
        assert not _lock_file(config).exists()

    def test_live_directory(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        config.candidate_live_dir.mkdir()
        original = config.llama_swap_config.read_bytes()

        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)

        fake.reload.assert_not_called()
        assert config.llama_swap_config.read_bytes() == original
        assert merged_dir.exists()
        assert list(config.candidate_live_dir.iterdir()) == []
        assert (
            "raise QONTINUI_VGA_CANDIDATE_VERSION" in _last_decision(config)["reason"]
        )


class TestCandidateIsServed:
    """The candidate is in the llama-swap config only while it is evaluated."""

    def test_entry_during_the_evaluation(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        before = _models(config)
        seen: list[Any] = []

        def look(*_args: Any, **_kwargs: Any) -> Any:
            seen.append(_models(config))
            return DEFAULT

        with _fake_world(
            reload=look, wait=look, side_effect=look, return_value=_passing_report()
        ) as fake:
            tick(config)

        reloaded, waited, evaluated, _shipped = seen
        assert reloaded == waited == evaluated
        candidate = evaluated.pop("qontinui-grounding-v6")
        assert evaluated == before
        baseline = before["qontinui-grounding-v5"]
        assert "aliases" not in candidate
        assert candidate["cmd"] == baseline["cmd"].replace(
            "/models/qontinui-grounding-v5", _RUN_MODEL_PATH
        ).replace("qontinui-grounding-v5", "qontinui-grounding-v6")
        assert candidate["useModelName"] == "qontinui-grounding-v6"
        for name in ("proxy", "checkEndpoint", "ttl"):
            assert candidate[name] == baseline[name]
        fake.wait.assert_called_once()

    @pytest.mark.parametrize("option", ["--model ", "--model="])
    def test_model_option_is_accepted_and_kept(
        self, tmp_path: Path, option: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        server = f"python3 -m vllm.entrypoints.openai.api_server {option}"
        _make_config_yaml(config.llama_swap_config, server=server)

        _tick_ready(config, return_value=_passing_report()).assert_called_once()

        command = " ".join(_models(config)["qontinui-grounding-v6"]["cmd"].split())
        assert command.startswith(
            f"{server}/models/qontinui-grounding-v6 --served-model-name"
        )

    @pytest.mark.parametrize("verdict", ["passed", "failed"])
    def test_entry_a_person_added_is_replaced(
        self, tmp_path: Path, verdict: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(
            config.llama_swap_config,
            key="qontinui-grounding-v6",
            alias="mine",
            model_path="/models/something-else",
        )
        original = config.llama_swap_config.read_bytes()
        report = _make_fake_shadow_report(verdict, {"a.exe": _PASSING_DOMAIN})

        _tick_ready(config, return_value=report).assert_called_once()

        if verdict == "failed":
            _assert_not_shipped(config, original)
        else:
            candidate = _models(config)["qontinui-grounding-v6"]
            assert "/models/qontinui-grounding-v6" in candidate["cmd"].split()
            assert candidate["aliases"] == ["grounding-v6", "qontinui-grounding"]

    def test_versioned_alias_is_taken_from_another_entry(self, tmp_path: Path) -> None:
        """llama-swap refuses to load a config with a duplicate alias."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        text = config.llama_swap_config.read_text()
        config.llama_swap_config.write_text(
            text.replace("- grounding-v5", "- grounding-v6")
        )

        _tick_ready(config, return_value=_passing_report()).assert_called_once()

        assert {name: entry["aliases"] for name, entry in _models(config).items()} == {
            "qontinui-grounding-v1": ["grounding-v1"],
            "qontinui-grounding-v5": [],
            "qontinui-grounding-v6": ["grounding-v6", "qontinui-grounding"],
        }


class TestBaseline:
    """The model a candidate is compared with, read once for each evaluation."""

    def _baseline_of(self, config: DaemonConfig) -> str:
        evaluate = _tick_ready(config, return_value=_passing_report())
        return str(evaluate.call_args.kwargs["baseline_model"])

    def test_next_evaluation_compares_with_the_shipped_model(
        self, tmp_path: Path
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        assert self._baseline_of(config) == "qontinui-grounding-v5"

        shutil.rmtree(tmp_path / "vlm-sft", ignore_errors=True)
        config.candidate_version = "v7"
        _make_ready_candidate(tmp_path, config)
        assert self._baseline_of(config) == "qontinui-grounding-v6"

        newest = _history(config)[-1]
        assert newest["swapped_from"] == "qontinui-grounding-v6"
        assert newest["alias_taken_from"] == "qontinui-grounding-v6"

    def test_variable_wins(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        config.baseline_model = "qontinui-grounding-v1"
        _make_ready_candidate(tmp_path, config)

        assert self._baseline_of(config) == "qontinui-grounding-v1"
        record = _last_decision(config)
        assert record["swapped_from"] == "qontinui-grounding-v1"
        assert record["alias_taken_from"] == "qontinui-grounding-v5"

    @pytest.mark.parametrize("value", [None, ""])
    def test_variable_is_optional(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> None:
        monkeypatch.delenv("QONTINUI_VGA_BASELINE_MODEL", raising=False)
        if value is not None:
            monkeypatch.setenv("QONTINUI_VGA_BASELINE_MODEL", value)
        assert DaemonConfig.from_env().baseline_model is None

    def test_recovery_keeps_the_baseline(self, tmp_path: Path) -> None:
        """After a ship the alias is on the candidate, so it must not be asked."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        with (
            _fake_world(reload=[DEFAULT, _Killed], return_value=_passing_report()),
            pytest.raises(_Killed),
        ):
            tick(config)
        saved = json.loads(_evaluation_file(config).read_text())
        assert saved["baseline_model"] == "qontinui-grounding-v5"
        config.baseline_model = "qontinui-grounding-v1"

        _tick_ready(config)

        assert _last_decision(config)["swapped_from"] == "qontinui-grounding-v5"


def _fail_once(error: Exception) -> list[Any]:
    """A side effect that raises the first time."""
    return [error, *[DEFAULT] * 5]


class TestEvaluationThatDoesNotWork:
    @pytest.mark.parametrize(
        "world",
        [
            {"reload": _fail_once(RuntimeError("no docker"))},
            {"wait": _fail_once(RuntimeError("not ready"))},
            {"side_effect": _fail_once(RuntimeError("no answer"))},
            {"database": _fail_once(OSError("no database"))},
        ],
        ids=["reload", "wait", "evaluation", "database"],
    )
    def test_config_is_restored_and_the_next_tick_ships(
        self, tmp_path: Path, world: dict[str, Any]
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with _fake_world(**world, return_value=_passing_report()):
            tick(config)
            _assert_restored(config, original)
            assert _lock_file(config).exists()
            assert not (config.corrections_dir / ".ship-history.jsonl").exists()

            tick(config)

        assert _last_decision(config)["shipped"] is True
        assert not _lock_file(config).exists()

    def test_two_failures_and_then_a_ship(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        error = RuntimeError("no answer")

        with _fake_world(side_effect=[error, error, _passing_report()]):
            for _ in range(3):
                tick(config)

        assert _last_decision(config)["shipped"] is True

    def test_three_failures_end_the_run(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with _fake_world(side_effect=RuntimeError("database query failed")) as fake:
            for _ in range(4):
                tick(config)

        assert fake.evaluate.call_count == 3
        record = _assert_not_shipped(config, original)
        assert "database query failed" in record["reason"]
        assert record["swapped_from"] == "qontinui-grounding-v5"
        assert "report" not in record

    def test_alias_removed_during_the_evaluation(self, tmp_path: Path) -> None:
        """A ship that took the alias from nobody could not be carried over."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)

        def edit(**_kwargs: Any) -> Any:
            text = config.llama_swap_config.read_text()
            alias = "    - qontinui-grounding\n"
            assert text.count(alias) == 1
            config.llama_swap_config.write_text(text.replace(alias, ""))
            return _passing_report()

        _tick_ready(config, side_effect=edit)
        _tick_ready(config).assert_not_called()

        record = _last_decision(config)
        assert record["shipped"] is False
        assert "holds qontinui-grounding" in record["reason"]
        assert not config.candidate_live_dir.exists()

    def test_edit_made_during_the_evaluation_is_kept(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        expected = {**yaml.safe_load(config.llama_swap_config.read_text()), "x": 1}
        report = _make_fake_shadow_report("failed", {})

        def edit(**_kwargs: Any) -> Any:
            with config.llama_swap_config.open("a") as f:
                f.write("x: 1\n")
            return report

        _tick_ready(config, side_effect=edit)

        assert yaml.safe_load(config.llama_swap_config.read_text()) == expected
        assert not _evaluation_file(config).exists()

    def test_config_broken_during_the_evaluation(self, tmp_path: Path) -> None:
        """Nothing is guessed: the daemon waits until a person has repaired it."""
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        def break_config(**_kwargs: Any) -> Any:
            config.llama_swap_config.write_text("models: [")
            return _passing_report()

        with _fake_world(side_effect=break_config) as fake:
            tick(config)
            tick(config)
            fake.evaluate.assert_called_once()
            assert config.llama_swap_config.read_text() == "models: ["
            assert (merged_dir / "config.json").exists()
            assert not config.candidate_live_dir.exists()

            config.llama_swap_config.write_bytes(original)
            fake.evaluate.side_effect = [_passing_report()]
            tick(config)

        assert _last_decision(config)["shipped"] is True

    def test_failed_swap_moves_the_candidate_back(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with patch.object(
            daemon_mod, "_atomic_swap_llama_swap_config", side_effect=OSError("full")
        ):
            _tick_ready(config, return_value=_passing_report())

        _assert_restored(config, original)
        assert _lock_file(config).exists()

    def test_failed_restore_is_repeated(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        report = _make_fake_shadow_report("failed", {})

        broken = RuntimeError("no docker")
        with _fake_world(
            reload=[DEFAULT, broken, broken, DEFAULT], return_value=report
        ) as fake:
            tick(config)
            assert _evaluation_file(config).exists()
            tick(config)
            assert _evaluation_file(config).exists()
            tick(config)

        fake.evaluate.assert_called_once()
        _assert_not_shipped(config, original)

    def test_failed_reload_after_a_ship_is_repeated(self, tmp_path: Path) -> None:
        """The config already names the candidate, so it has shipped."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)

        with _fake_world(
            reload=[DEFAULT, RuntimeError("no docker"), DEFAULT],
            return_value=_passing_report(),
        ) as fake:
            tick(config)
            record = _last_decision(config)
            assert record["shipped"] is True
            assert record["reason"] == "config swapped but reload failed: no docker"
            tick(config)
            tick(config)

        assert fake.reload.call_count == 3
        assert _last_decision(config) == record
        assert not _evaluation_file(config).exists()
        assert (config.candidate_live_dir / "config.json").exists()
        assert (
            "qontinui-grounding" in _models(config)["qontinui-grounding-v6"]["aliases"]
        )

    @pytest.mark.parametrize("what", ["database", "container"])
    def test_candidate_waits_for_what_it_needs(self, tmp_path: Path, what: str) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()

        with _fake_world(**{what: RuntimeError("down")}) as fake:
            for _ in range(5):
                tick(config)
        fake.reload.assert_not_called()
        _assert_restored(config, original)

        _tick_ready(config, return_value=_passing_report()).assert_called_once()
        assert _last_decision(config)["shipped"] is True

    @pytest.mark.parametrize("earlier_attempts", [0, 2])
    def test_ship_that_could_not_be_recorded(
        self, tmp_path: Path, earlier_attempts: int
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        lock = json.loads(_lock_file(config).read_text())
        lock["evaluation_attempts"] = earlier_attempts
        _lock_file(config).write_text(json.dumps(lock))

        with patch.object(
            daemon_mod, "_append_ship_history", side_effect=OSError("disk full")
        ):
            _tick_ready(config, return_value=_passing_report())
        _tick_ready(config).assert_not_called()

        assert _last_decision(config)["shipped"] is True
        assert (config.candidate_live_dir / "config.json").exists()
        assert not _evaluation_file(config).exists()

    def test_history_that_cannot_be_written_restarts_nothing(
        self, tmp_path: Path
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        with (
            _fake_world(return_value=_passing_report()) as fake,
            patch.object(
                daemon_mod, "_append_ship_history", side_effect=OSError("disk full")
            ),
        ):
            for _ in range(4):
                tick(config)
        assert fake.reload.call_count == 2

    def test_cut_off_record_does_not_swallow_the_next(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        history = config.corrections_dir / ".ship-history.jsonl"

        def cut_off(*_args: Any) -> None:
            history.write_text('{"ts":"2027-01-01","shipped":tr')
            raise OSError("disk full")

        with patch.object(daemon_mod, "_append_ship_history", side_effect=cut_off):
            _tick_ready(config, return_value=_passing_report())
        _tick_ready(config)

        _, line = history.read_text().splitlines()
        assert json.loads(line)["shipped"] is True

    def test_entry_of_a_person_returns_beside_an_edit(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(
            config.llama_swap_config,
            key="qontinui-grounding-v6",
            alias="mine",
            model_path="/models/something-else",
        )
        before = _models(config)

        def edit(**_kwargs: Any) -> Any:
            with config.llama_swap_config.open("a") as f:
                f.write("x: 1\n")
            return _make_fake_shadow_report("failed", {})

        _tick_ready(config, side_effect=edit)

        assert yaml.safe_load(config.llama_swap_config.read_text())["x"] == 1
        assert _models(config) == before

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_permissions_and_symlink_are_kept(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        link = config.llama_swap_config
        target = tmp_path / "real.yaml"
        link.rename(target)
        target.chmod(0o640)
        link.symlink_to(target)
        modes: list[int] = []

        def look(**_kwargs: Any) -> Any:
            for path in (target, _evaluation_file(config)):
                modes.append(path.stat().st_mode & 0o777)
            return _make_fake_shadow_report("failed", {})

        _tick_ready(config, side_effect=look)

        assert modes == [0o640, 0o600]
        assert link.is_symlink()
        assert target.stat().st_mode & 0o777 == 0o640


class _Killed(BaseException):
    """The process ends here: nothing in the daemon may handle this."""


class TestDaemonThatDied:
    def _die(self, config: DaemonConfig, where: str) -> None:
        """Tick, and stop at the call of ``where`` without any clean-up."""
        with (
            _fake_world(return_value=_passing_report()),
            patch.object(daemon_mod, "_remove_evaluation"),
            patch.object(daemon_mod, where, side_effect=_Killed),
            pytest.raises(_Killed),
        ):
            tick(config)
        assert _evaluation_file(config).exists()

    @pytest.mark.parametrize(
        "where",
        [
            "_reload_llama_swap",
            "_wait_until_served",
            "_evaluate_ship_gate",
            # After the checkpoint moved to its live place.
            "_atomic_swap_llama_swap_config",
        ],
    )
    def test_evaluation_is_undone_and_repeated(
        self, tmp_path: Path, where: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        self._die(config, where)
        promoted = where == "_atomic_swap_llama_swap_config"
        assert config.candidate_live_dir.exists() is promoted

        config.auto_ship = False  # recovery does not depend on the flags
        with _fake_world() as fake, patch.object(daemon_mod, "_tick"):
            tick(config)
        fake.reload.assert_called_once()
        _assert_restored(config, original)

        config.auto_ship = True
        _tick_ready(config, return_value=_passing_report()).assert_called_once()
        assert _last_decision(config)["shipped"] is True

    def test_way_back_is_saved_before_the_config_changes(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        real = daemon_mod._rename

        def die_after_the_config(source: Path, target: Path) -> None:
            real(source, target)
            if target == config.llama_swap_config:
                raise _Killed

        with (
            _fake_world(return_value=_passing_report()),
            patch.object(daemon_mod, "_remove_evaluation"),
            patch.object(daemon_mod, "_rename", side_effect=die_after_the_config),
            pytest.raises(_Killed),
        ):
            tick(config)
        assert config.llama_swap_config.read_bytes() != original

        with _fake_world(), patch.object(daemon_mod, "_tick"):
            tick(config)
        _assert_restored(config, original)

    def test_shipped_config_is_known_before_it_is_written(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        known: list[bool] = []
        real = daemon_mod._rename

        def look(source: Path, target: Path) -> None:
            if target == config.llama_swap_config:
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                known.append(digest in _evaluation_file(config).read_text())
            real(source, target)

        with patch.object(daemon_mod, "_rename", side_effect=look):
            _tick_ready(config, return_value=_passing_report())
        # The evaluation entry, then the shipped one.
        assert known == [True, True]

    def test_earlier_ship_of_the_name_is_not_this_one(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        history = config.corrections_dir / ".ship-history.jsonl"
        earlier = {
            "shipped": True,
            "alias_taken_from": "qontinui-grounding-v5",
            "swapped_to": "qontinui-grounding-v6",
            "candidate_dir": "/models/an-earlier-run/merged",
        }
        history.write_text(json.dumps(earlier) + "\n")
        with (
            _fake_world(reload=[DEFAULT, _Killed], return_value=_passing_report()),
            pytest.raises(_Killed),
        ):
            tick(config)
        _tick_ready(config)

        assert len(history.read_text().splitlines()) == 2

    def test_shipped_config_without_its_model_is_undone(self, tmp_path: Path) -> None:
        """As after a power loss that kept one rename and lost the other."""
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        with (
            _fake_world(reload=[DEFAULT, _Killed], return_value=_passing_report()),
            pytest.raises(_Killed),
        ):
            tick(config)
        config.candidate_live_dir.rename(merged_dir)
        assert config.llama_swap_config.read_bytes() != original

        with _fake_world(), patch.object(daemon_mod, "_tick"):
            tick(config)
        _assert_restored(config, original)

    def test_ship_is_finished(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        calls: list[Any] = [DEFAULT, _Killed]
        with (
            _fake_world(reload=calls, return_value=_passing_report()),
            pytest.raises(_Killed),
        ):
            tick(config)
        shipped = config.llama_swap_config.read_bytes()

        with _fake_world() as fake:
            tick(config)

        fake.reload.assert_called_once()
        fake.evaluate.assert_not_called()
        assert config.llama_swap_config.read_bytes() == shipped
        assert (config.candidate_live_dir / "config.json").exists()
        assert not _lock_file(config).exists()
        assert not _evaluation_file(config).exists()
        record = _last_decision(config)
        assert record["shipped"] is True
        assert record["alias_taken_from"] == "qontinui-grounding-v5"

    def test_dying_every_time_ends_the_run(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original = config.llama_swap_config.read_bytes()
        for _ in range(3):
            self._die(config, "_wait_until_served")
            with _fake_world(), patch.object(daemon_mod, "_tick"):
                tick(config)

        _tick_ready(config, return_value=_passing_report()).assert_not_called()

        record = _assert_not_shipped(config, original)
        assert "3 attempts" in record["reason"]
        assert record["swapped_from"] == "qontinui-grounding-v5"


def test_second_tick_waits_for_the_first(tmp_path: Path) -> None:
    config = _shipping_config(tmp_path)
    _make_ready_candidate(tmp_path, config)

    def tick_again(**_kwargs: Any) -> Any:
        before = config.llama_swap_config.read_bytes()
        tick(config)
        assert config.llama_swap_config.read_bytes() == before
        return _passing_report()

    with _fake_world(side_effect=tick_again) as fake:
        tick(config)

    fake.evaluate.assert_called_once()
    assert _last_decision(config)["shipped"] is True


class _LlamaSwap:
    """Answers like llama-swap with one vLLM model behind it."""

    def __init__(self) -> None:
        self.listed = ["qontinui-grounding-v5", "qontinui-grounding-v6"]
        self.root: str | None = _RUN_MODEL_PATH
        self.completion: dict[str, Any] = {"choices": [{"message": {}}]}
        self.load_status = 200
        self.requests: list[str] = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self) -> None:
                fake.requests.append(self.path)
                status, body = 200, fake.completion
                if self.path == "/v1/models":
                    body = {"data": [{"id": name} for name in fake.listed]}
                elif self.path == "/upstream/qontinui-grounding-v6/v1/models":
                    status = fake.load_status
                    body = {"data": [{"id": "x", "root": fake.root}]}
                content = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self) -> None:
                self._answer()

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self._answer()

            def log_message(self, *_args: Any) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@pytest.fixture
def llama_swap() -> Iterator[_LlamaSwap]:
    fake = _LlamaSwap()
    thread = threading.Thread(target=fake.server.serve_forever, args=(0.01,))
    thread.start()
    yield fake
    fake.server.shutdown()
    thread.join()
    fake.server.server_close()


class TestWaitUntilServed:
    def _wait(self, tmp_path: Path, llama_swap: _LlamaSwap) -> None:
        config = _shipping_config(tmp_path)
        config.api_base = f"http://127.0.0.1:{llama_swap.server.server_port}/v1"
        evaluation, _ = daemon_mod._plan_evaluation(
            config, _run_dir(config) / "merged", "qontinui-grounding-v5"
        )
        daemon_mod._wait_until_served(config, evaluation)

    @pytest.mark.parametrize("root", [_RUN_MODEL_PATH, None])
    def test_loads_and_asks_the_candidate(
        self, tmp_path: Path, llama_swap: _LlamaSwap, root: str | None
    ) -> None:
        llama_swap.root = root

        self._wait(tmp_path, llama_swap)

        assert llama_swap.requests == [
            "/v1/models",
            "/upstream/qontinui-grounding-v6/v1/models",
            "/v1/chat/completions",
        ]

    def test_loading_may_take_as_long_as_llama_swap_allows(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        real = daemon_mod._request_json
        with patch.object(daemon_mod, "_request_json", wraps=real) as request:
            self._wait(tmp_path, llama_swap)
        # healthCheckTimeout is 900 in the config.
        assert [call.kwargs["timeout"] for call in request.call_args_list[1:]] == [
            960,
            960,
        ]

    def test_waits_for_llama_swap_to_start(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        real = daemon_mod._request_json
        answers = [ConnectionRefusedError("starting"), DEFAULT, DEFAULT, DEFAULT]
        with (
            patch.object(
                daemon_mod, "_request_json", wraps=real, side_effect=answers
            ) as request,
            patch.object(daemon_mod.time, "sleep"),
        ):
            self._wait(tmp_path, llama_swap)
        assert request.call_count == 4

    def test_gives_up_when_llama_swap_does_not_start(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        with (
            patch.object(daemon_mod, "_LLAMA_SWAP_START_SECONDS", 0),
            patch.object(
                daemon_mod, "_request_json", side_effect=ConnectionRefusedError("down")
            ),
            pytest.raises(RuntimeError, match="does not answer: down"),
        ):
            self._wait(tmp_path, llama_swap)

    def test_config_of_another_container(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        llama_swap.listed = ["qontinui-grounding-v5"]

        with pytest.raises(RuntimeError, match="may mount another file") as caught:
            self._wait(tmp_path, llama_swap)
        assert str(tmp_path / "config.yaml") in str(caught.value)

    def test_another_checkpoint(self, tmp_path: Path, llama_swap: _LlamaSwap) -> None:
        llama_swap.root = "/models/qontinui-grounding-v5"

        with pytest.raises(RuntimeError, match="serves /models/qontinui-grounding-v5"):
            self._wait(tmp_path, llama_swap)

    def test_model_that_does_not_load(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        llama_swap.load_status = 502

        with pytest.raises(OSError, match="502"):
            self._wait(tmp_path, llama_swap)

    def test_model_that_does_not_answer(
        self, tmp_path: Path, llama_swap: _LlamaSwap
    ) -> None:
        llama_swap.completion = {"error": "out of memory"}

        with pytest.raises(RuntimeError, match="out of memory"):
            self._wait(tmp_path, llama_swap)


def test_tick_ships_through_a_server_that_reads_the_config(
    tmp_path: Path, llama_swap: _LlamaSwap
) -> None:
    """Only docker, the database and the evaluation itself are replaced."""
    config = _shipping_config(tmp_path)
    config.api_base = f"http://127.0.0.1:{llama_swap.server.server_port}/v1"
    _make_ready_candidate(tmp_path, config)
    llama_swap.listed, llama_swap.root = [], None
    asked: list[Any] = []

    def restart(command: list[str], **_kwargs: Any) -> Any:
        assert command[0] == "docker" and command[-1] == config.llama_swap_container
        if command[1:-1] == ["container", "inspect"]:
            return subprocess.CompletedProcess(command, 0, "[]", "")
        assert command[1:-1] == ["restart"]
        models = _models(config)
        llama_swap.listed = list(models)
        llama_swap.root = models["qontinui-grounding-v6"]["cmd"].split()[2]
        return subprocess.CompletedProcess(command, 0, "", "")

    def evaluate(**_kwargs: Any) -> Any:
        asked.extend(llama_swap.requests)
        return _passing_report()

    with (
        patch.object(daemon_mod, "_is_pid_alive", return_value=False),
        patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
        patch.object(daemon_mod.subprocess, "run", side_effect=restart),
        patch.dict(sys.modules, {"psycopg": MagicMock()}),
        _inject_shadow_eval(side_effect=evaluate),
    ):
        tick(config)

    assert _last_decision(config)["shipped"] is True
    assert asked[-1] == "/v1/chat/completions"
    assert llama_swap.root == "/models/qontinui-grounding-v6"


class TestNewCorrections:
    """A run starts only for corrections that the last one did not have."""

    def _finish_run(self, config: DaemonConfig) -> None:
        """Let the trainer end with a checkpoint, and the daemon notice."""
        lock = daemon_mod._read_lockfile(config)
        assert lock is not None
        output_dir = Path(lock["output_dir"])
        output_dir.mkdir(parents=True)
        (output_dir / "MERGE_COMPLETE").touch()
        _tick_ready(config)
        assert not _lock_file(config).exists()

    def test_same_corrections_start_no_second_run(self, tmp_path: Path) -> None:
        corrections_dir = _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True)
        assert _tick_idle(config) is not None
        self._finish_run(config)

        assert _tick_idle(config) is None

        _add_corrections(corrections_dir, 199)
        assert _tick_idle(config) is None
        _add_corrections(corrections_dir, 1)
        assert _tick_idle(config) is not None

    def test_log_that_was_started_again(self, tmp_path: Path) -> None:
        corrections_dir = _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True)
        _tick_idle(config)
        self._finish_run(config)

        (corrections_dir / "corrections.jsonl").unlink()
        assert _tick_idle(config) is None
        _add_corrections(corrections_dir, 10)
        assert _tick_idle(config) is None
        _add_corrections(corrections_dir, 200)
        assert _tick_idle(config) is not None

    def test_crashed_trainer_is_tried_three_times(self, tmp_path: Path) -> None:
        corrections_dir = _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True)
        for _ in range(3):
            assert _tick_idle(config) is not None
            _tick_ready(config)
            assert not _lock_file(config).exists()

        assert _tick_idle(config) is None

        _add_corrections(corrections_dir, 200)
        assert _tick_idle(config) is not None

    @pytest.mark.parametrize("how", ["flag", "no flag", "file"])
    def test_private_corrections_do_not_count(self, tmp_path: Path, how: str) -> None:
        corrections_dir = tmp_path / "corrections"
        entry: dict[str, Any] = {"target_process": "a.exe"}
        if how == "flag":
            entry["private"] = True
        elif how == "file":
            entry |= {"private": False, "image_path": str(tmp_path / "a.png")}
            (tmp_path / "a.png.private").touch()
        _write_corrections(corrections_dir, [entry] * 200)

        assert _tick_idle(_make_config(tmp_path, auto_retrain=True)) is None
        # The exporter leaves them out by the same rule.
        jsonl = corrections_dir / "corrections.jsonl"
        assert list(_iter_entries(jsonl, include_private=False)) == []


def test_split_holds_out_twice_what_the_gate_needs(tmp_path: Path) -> None:
    """Run the real exporter on the corrections that start a run."""
    png = tmp_path / "a.png"
    Image.new("RGB", (100, 100)).save(png)
    config = _make_config(tmp_path)
    entries = [
        {
            "ts": "2026-04-21T00:00:00Z",
            "state_machine_id": "abc",
            "image_sha": f"sha{i}",
            "image_path": str(png),
            "prompt": f"button {i}",
            "corrected_bbox": {"x": 0, "y": 0, "w": 10, "h": 10},
            "target_process": "a.exe",
            "private": False,
        }
        for i in range(200)
    ]
    _write_corrections(config.corrections_dir, entries)

    daemon_mod._run_exporter_sync(config, tmp_path / "out")

    rows = {
        name: len((tmp_path / "out" / f"vlm_{name}.jsonl").read_text().splitlines())
        for name in ("train", "val", "test")
    }
    assert sum(rows.values()) == 200
    assert rows["test"] >= 40


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no zombies")
def test_tick_notices_that_its_own_trainer_has_ended(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    proc = subprocess.Popen([sys.executable, "-c", ""])
    # Wait for it to end, and leave it a zombie.
    os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
    config.corrections_dir.mkdir(parents=True, exist_ok=True)
    lockfile = config.corrections_dir / ".retrain.lock"
    lockfile.write_text(
        json.dumps({"pid": proc.pid, "output_dir": str(tmp_path), "status": "training"})
    )

    tick(config)

    assert not lockfile.exists()


def _tick_idle(config: DaemonConfig) -> dict[str, Any] | None:
    """Tick with faked exporter and trainer. Returns the lockfile, if readable."""
    finished = MagicMock(returncode=0, stdout="", stderr="")
    with (
        patch.object(daemon_mod.subprocess, "run", return_value=finished),
        patch.object(daemon_mod.subprocess, "Popen", return_value=MagicMock(pid=12345)),
        patch.object(daemon_mod, "_is_pid_alive", return_value=True),
    ):
        tick(config)
    return daemon_mod._read_lockfile(config)


class TestRunDirectories:
    OLDEST = "qontinui-grounding-v6-candidate-20260101T000000Z"
    OLDER = "qontinui-grounding-v6-candidate-20260102T000000Z"
    NEWEST = "qontinui-grounding-v6-candidate-20260103T000000Z"

    def _config_with_dirs(self, tmp_path: Path, names: list[str]) -> DaemonConfig:
        """A config that retrains on the next tick, and finished run directories."""
        _seed_high_correction_count(tmp_path)
        config = _make_config(tmp_path, auto_retrain=True)
        _make_config_yaml(config.llama_swap_config)
        for name in names:
            (config.models_dir / name / "checkpoints").mkdir(parents=True)
            (config.models_dir / name / "MERGE_COMPLETE").touch()
        return config

    def _left(self, config: DaemonConfig) -> set[str]:
        return {path.name for path in config.models_dir.iterdir()}

    def test_run_trains_in_its_own_new_directory(self, tmp_path: Path) -> None:
        config = self._config_with_dirs(tmp_path, [self.NEWEST])

        lock = _tick_idle(config)

        assert lock is not None
        run_ts = Path(lock["dataset_dir"]).name.removeprefix("vlm-sft-")
        assert Path(lock["output_dir"]) == (
            config.models_dir / f"qontinui-grounding-v6-candidate-{run_ts}"
        )
        assert not Path(lock["output_dir"]).exists()

    def test_only_old_run_directories_are_removed(self, tmp_path: Path) -> None:
        kept = [
            self.NEWEST,
            "qontinui-grounding-v5",
            "qontinui-grounding-v6-candidate",
            "qontinui-grounding-v5-candidate-20260101T000000Z",
            "qontinui-grounding-v6-candidate-20260101T000000Z.bak",
            "my-qontinui-grounding-v6-candidate-20260101T000000Z",
            "qontinui-grounding-v6-candidate-20260101",
        ]
        config = self._config_with_dirs(tmp_path, [self.OLDEST, self.OLDER, *kept])

        _tick_idle(config)

        assert self._left(config) == set(kept)

    def test_link_does_not_count_as_the_newest_run(self, tmp_path: Path) -> None:
        config = self._config_with_dirs(tmp_path, [self.OLDER])
        target = tmp_path / "elsewhere"
        target.mkdir()
        (target / "MERGE_COMPLETE").touch()
        (config.models_dir / self.NEWEST).symlink_to(target, target_is_directory=True)

        _tick_idle(config)

        assert (config.models_dir / self.OLDER).is_dir()
        assert (config.models_dir / self.NEWEST).is_symlink()
        assert target.exists()

    def test_nothing_is_removed_while_a_lockfile_exists(self, tmp_path: Path) -> None:
        """An unreadable lockfile may belong to a run that is still writing."""
        config = self._config_with_dirs(tmp_path, [self.OLDEST, self.NEWEST])
        (config.corrections_dir / ".retrain.lock").write_text("{")

        _tick_idle(config)

        assert (config.models_dir / self.OLDEST).exists()

    def test_unfinished_runs_are_kept_and_do_not_count(self, tmp_path: Path) -> None:
        """Later crashed runs must not push out the only finished candidate."""
        names = [self.OLDEST, self.OLDER, self.NEWEST]
        config = self._config_with_dirs(tmp_path, names)
        for name in names[1:]:
            (config.models_dir / name / "MERGE_COMPLETE").unlink()

        _tick_idle(config)

        assert self._left(config) == set(names)

    def test_served_run_directory_is_kept(self, tmp_path: Path) -> None:
        names = [self.OLDEST, self.OLDER, self.NEWEST]
        config = self._config_with_dirs(tmp_path, names)
        _make_config_yaml(
            config.llama_swap_config,
            key="qontinui-grounding-v6",
            model_path=f"/models/{self.OLDEST}/merged",
        )

        _tick_idle(config)

        assert self._left(config) == {self.OLDEST, self.NEWEST}

    @pytest.mark.parametrize("text", [None, "models: ["])
    def test_nothing_is_removed_without_a_readable_config(
        self, tmp_path: Path, text: str | None
    ) -> None:
        names = [self.OLDEST, self.NEWEST]
        config = self._config_with_dirs(tmp_path, names)
        config.llama_swap_config.unlink()
        if text is not None:
            config.llama_swap_config.write_text(text)

        lock = _tick_idle(config)

        assert lock is not None  # the run still starts
        assert self._left(config) == set(names)

    def test_no_run_starts_once_the_name_is_live(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        names = [self.OLDEST, self.NEWEST]
        config = self._config_with_dirs(tmp_path, names)
        config.candidate_live_dir.mkdir()

        with caplog.at_level("WARNING"):
            lock = _tick_idle(config)

        assert lock is None
        assert self._left(config) == {*names, "qontinui-grounding-v6"}
        assert "raise QONTINUI_VGA_CANDIDATE_VERSION" in caplog.text


# ---------------------------------------------------------------------------
# The export commands
# ---------------------------------------------------------------------------


def _name(version: str) -> str:
    return f"qontinui-grounding-{version}"


def _ship_record(taken_from: str, to: str) -> dict[str, Any]:
    return {
        "shipped": True,
        "alias_taken_from": _name(taken_from),
        "swapped_to": _name(to),
    }


class TestExportCommands:
    """Run through main(), as an export step runs them."""

    HEADING = "# RENDERED, do not edit\n# source: abc:docker/llama-swap/config.yaml\n"

    @pytest.fixture
    def config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DaemonConfig:
        """A host with no history, and its daemon's environment."""
        config = _shipping_config(tmp_path)
        config.corrections_dir.mkdir()
        for name, path in (
            ("CORRECTIONS_DIR", config.corrections_dir),
            ("MODELS_DIR", config.models_dir),
            ("LLAMA_SWAP_CONFIG", config.llama_swap_config),
        ):
            monkeypatch.setenv(f"QONTINUI_VGA_{name}", str(path))
        return config

    @pytest.fixture
    def staged(self, config: DaemonConfig, tmp_path: Path) -> Path:
        """The spec as exported: v5 holds the alias."""
        path = tmp_path / "staging" / "config.yaml"
        path.parent.mkdir()
        path.write_text(self.HEADING + _DEPLOYED_CONFIG.read_text("utf-8"), "utf-8")
        return path

    def _record(self, config: DaemonConfig, *records: dict[str, Any]) -> None:
        with (config.corrections_dir / ".ship-history.jsonl").open("a") as f:
            f.writelines(json.dumps(record) + "\n" for record in records)

    def _live(self, config: DaemonConfig, *versions: str) -> None:
        for version in versions:
            directory = config.models_dir / _name(version)
            directory.mkdir(parents=True)
            (directory / "config.json").write_text("{}")

    def _holder(self, path: Path) -> str | None:
        return daemon_mod._shipping_alias_holder(yaml.safe_load(path.read_text()))

    def _carry(self, staged: Path) -> int:
        return daemon_mod.main(["--carry-ship", str(staged)])

    def _withdraw(self) -> int:
        return daemon_mod.main(["--withdraw-ship"])

    def _assert_carry_fails(
        self, staged: Path, capsys: pytest.CaptureFixture[str], problem: str
    ) -> None:
        before = staged.read_bytes()
        assert self._carry(staged) == 1
        assert staged.read_bytes() == before
        assert list(staged.parent.iterdir()) == [staged]
        out, err = capsys.readouterr()
        assert out == ""
        assert problem in err

    def _assert_unchanged(self, staged: Path) -> None:
        before = staged.read_bytes()
        assert self._carry(staged) == 0
        assert staged.read_bytes() == before

    def test_export_after_a_real_ship_keeps_it(
        self, config: DaemonConfig, staged: Path, tmp_path: Path
    ) -> None:
        shutil.copy(staged, config.llama_swap_config)
        _make_ready_candidate(tmp_path, config)
        _tick_ready(config, return_value=_passing_report())
        live = _models(config)
        assert self._holder(config.llama_swap_config) == _name("v6")

        assert self._carry(staged) == 0

        assert yaml.safe_load(staged.read_text())["models"] == live
        assert staged.read_text().startswith(self.HEADING)

    def test_two_ships_lead_to_the_second(
        self, config: DaemonConfig, staged: Path
    ) -> None:
        self._record(
            config,
            _ship_record("v5", "v6"),
            {"shipped": False, "swapped_to": _name("v7"), "reason": "gate-blocked"},
            _ship_record("v6", "v7"),
        )
        self._live(config, "v7")
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v7")
        models = yaml.safe_load(staged.read_text())["models"]
        assert "/models/qontinui-grounding-v7" in models[_name("v7")]["cmd"].split()
        assert models[_name("v5")]["aliases"] == ["grounding-v5"]

    def test_ship_from_an_earlier_model_replaces_the_later_ones(
        self, config: DaemonConfig, staged: Path
    ) -> None:
        self._record(
            config,
            _ship_record("v5", "v6"),
            _ship_record("v6", "v7"),
            _ship_record("v6", "v8"),
        )
        self._live(config, "v6", "v7", "v8")
        spec = staged.read_bytes()
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v8")

        assert self._withdraw() == 0
        staged.write_bytes(spec)
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v6")

    def test_ship_after_the_alias_was_moved_back_by_hand(
        self, config: DaemonConfig, staged: Path, tmp_path: Path
    ) -> None:
        original = config.llama_swap_config.read_bytes()
        _make_ready_candidate(tmp_path, config)
        _tick_ready(config, return_value=_passing_report())
        config.llama_swap_config.write_bytes(original)
        self._next_candidate(config, tmp_path)
        _tick_ready(config, return_value=_passing_report())
        spec = staged.read_bytes()

        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v7")

        assert self._withdraw() == 0
        staged.write_bytes(spec)
        self._assert_unchanged(staged)
        # v6 was undone, not withdrawn.
        ships = daemon_mod._read_ships(config)
        assert ships is not None
        assert ships.withdrawn == {_name("v7")}

    def test_spec_with_a_new_holder_wins(
        self, config: DaemonConfig, staged: Path
    ) -> None:
        text = staged.read_text()
        staged.write_text(text.replace("qontinui-grounding-v5", _name("v9")))
        self._record(config, _ship_record("v5", "v6"))
        self._live(config, "v6")
        self._assert_unchanged(staged)

    def test_ships_in_a_circle_end(self, config: DaemonConfig, staged: Path) -> None:
        self._record(config, _ship_record("v5", "v6"), _ship_record("v6", "v5"))
        self._assert_unchanged(staged)
        self._record(config, _ship_record("v5", "v6"))
        self._live(config, "v6")
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v6")

    def test_no_history_file_means_no_ship(
        self,
        config: DaemonConfig,
        staged: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self._assert_unchanged(staged)
        assert "no ship history" in capsys.readouterr().out

    def test_missing_live_directory(
        self, config: DaemonConfig, staged: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._record(config, _ship_record("v5", "v6"))
        self._assert_carry_fails(staged, capsys, "there is no model in")

    @pytest.mark.parametrize(
        "line",
        [
            b'{"shipped":tr',
            b"[]",
            b"\xff",
            b'{"withdrawn":"x"}',
            b'{"shipped":true,"alias_taken_from":"a"}',
            b'{"shipped":true,"alias_taken_from":"a","swapped_to":null}',
            b'{"shipped":true,"swapped_to":"b"}',
            b'{"shipped":true,"alias_taken_from":null,"swapped_to":"b"}',
        ],
    )
    def test_corrupt_line(
        self,
        config: DaemonConfig,
        staged: Path,
        capsys: pytest.CaptureFixture[str],
        line: bytes,
    ) -> None:
        self._record(config, _ship_record("v5", "v6"))
        self._live(config, "v6")
        with (config.corrections_dir / ".ship-history.jsonl").open("ab") as f:
            f.write(line)
        self._assert_carry_fails(staged, capsys, "line 2 of ")
        assert self._withdraw() == 1

    def test_history_that_cannot_be_read(
        self, config: DaemonConfig, staged: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (config.corrections_dir / ".ship-history.jsonl").mkdir()
        self._assert_carry_fails(staged, capsys, ".ship-history.jsonl")

    def test_staged_config_without_a_holder(
        self, config: DaemonConfig, staged: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        text = staged.read_text()
        staged.write_text(text.replace("      - qontinui-grounding\n", ""))
        self._record(config, _ship_record("v5", "v6"))
        self._assert_carry_fails(staged, capsys, "holds qontinui-grounding")

    @pytest.mark.parametrize("directory", [None, "corrections", "/no/such/directory"])
    def test_corrections_directory_must_be_named(
        self,
        config: DaemonConfig,
        staged: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        directory: str | None,
    ) -> None:
        monkeypatch.chdir(config.corrections_dir.parent)
        monkeypatch.delenv("QONTINUI_VGA_CORRECTIONS_DIR")
        if directory is not None:
            monkeypatch.setenv("QONTINUI_VGA_CORRECTIONS_DIR", directory)
        self._assert_carry_fails(staged, capsys, "QONTINUI_VGA_CORRECTIONS_DIR")
        assert self._withdraw() == 1
        assert "QONTINUI_VGA_CORRECTIONS_DIR" in capsys.readouterr().err

    def test_commands_stay_out_of_an_evaluation(
        self, config: DaemonConfig, staged: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._record(config, _ship_record("v5", "v6"))
        self._live(config, "v6")
        history = _history(config)
        with daemon_mod._only_tick(config):
            self._assert_carry_fails(staged, capsys, "in the middle of a tick")
            assert self._withdraw() == 1
        _evaluation_file(config).write_text("{}")
        self._assert_carry_fails(staged, capsys, "unfinished evaluation or ship")
        assert self._withdraw() == 1
        assert _history(config) == history

    def test_withdraw_takes_back_one_ship_at_a_time(
        self, config: DaemonConfig, staged: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._record(config, _ship_record("v5", "v6"), _ship_record("v6", "v7"))
        self._live(config, "v6", "v7")
        live = config.llama_swap_config.read_bytes()
        spec = staged.read_bytes()

        assert self._withdraw() == 0
        assert "withdrew the ship of qontinui-grounding-v7" in capsys.readouterr().out
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v6")

        assert self._withdraw() == 0
        staged.write_bytes(spec)
        self._assert_unchanged(staged)

        history = _history(config)
        capsys.readouterr()
        assert self._withdraw() == 1
        assert "no ship is in force" in capsys.readouterr().err
        assert _history(config) == history
        assert config.llama_swap_config.read_bytes() == live

    def test_ship_after_a_withdrawal_is_carried(
        self, config: DaemonConfig, staged: Path
    ) -> None:
        self._record(config, _ship_record("v5", "v6"))
        assert self._withdraw() == 0
        self._record(config, _ship_record("v5", "v7"))
        self._live(config, "v6", "v7")
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v7")

    def test_withdraw_without_a_history(self, config: DaemonConfig) -> None:
        assert self._withdraw() == 1
        assert not (config.corrections_dir / ".ship-history.jsonl").exists()

    def _next_candidate(self, config: DaemonConfig, tmp_path: Path) -> None:
        shutil.rmtree(tmp_path / "vlm-sft", ignore_errors=True)
        config.candidate_version = "v7"
        _make_ready_candidate(tmp_path, config)

    def _ship_v6_and_withdraw_it(self, config: DaemonConfig, tmp_path: Path) -> None:
        """Leaves v6 as the live holder, and v7 as the finished candidate."""
        _make_ready_candidate(tmp_path, config)
        _tick_ready(config, return_value=_passing_report())
        assert self._withdraw() == 0
        self._next_candidate(config, tmp_path)

    def test_withdrawn_model_may_ship_again(
        self, config: DaemonConfig, tmp_path: Path
    ) -> None:
        self._ship_v6_and_withdraw_it(config, tmp_path)
        self._record(config, _ship_record("v5", "v6"))
        _tick_ready(config, return_value=_passing_report()).assert_called_once()

    def test_candidate_does_not_wait_for_a_name_that_is_in_force_again(
        self, config: DaemonConfig, staged: Path, tmp_path: Path
    ) -> None:
        # Its directory was deleted by hand, so v6 could ship twice.
        for taken_from, to in (("v5", "v6"), ("v6", "v7"), ("v7", "v6")):
            self._record(config, _ship_record(taken_from, to))
        assert self._withdraw() == 0
        assert self._withdraw() == 0
        self._live(config, "v6")
        assert self._carry(staged) == 0
        assert self._holder(staged) == _name("v6")

        config.llama_swap_config.write_bytes(staged.read_bytes())
        self._next_candidate(config, tmp_path)
        _tick_ready(config, return_value=_passing_report()).assert_called_once()

    def test_nothing_ships_until_a_withdrawal_is_exported(
        self, config: DaemonConfig, staged: Path, tmp_path: Path
    ) -> None:
        self._ship_v6_and_withdraw_it(config, tmp_path)
        live = config.llama_swap_config.read_bytes()

        with _fake_world(return_value=_passing_report()) as fake:
            tick(config)
            tick(config)
        fake.reload.assert_not_called()
        fake.evaluate.assert_not_called()
        assert config.llama_swap_config.read_bytes() == live
        # Recorded once, and the candidate waits.
        _shipped, _withdrawn, refused = _history(config)
        assert refused["shipped"] is False
        assert "export the spec first" in refused["reason"]
        assert refused["swapped_from"] == _name("v6")
        assert _lock_file(config).exists()

        assert self._carry(staged) == 0
        os.replace(staged, config.llama_swap_config)
        _tick_ready(config, return_value=_passing_report()).assert_called_once()
        newest = _history(config)[-1]
        assert newest["shipped"] is True
        assert newest["alias_taken_from"] == _name("v5")

    def test_spec_may_name_a_withdrawn_model(
        self, config: DaemonConfig, staged: Path, tmp_path: Path
    ) -> None:
        """Then the alias on it is no leftover, and the daemon goes on."""
        self._ship_v6_and_withdraw_it(config, tmp_path)
        shutil.copy(config.llama_swap_config, staged)
        self._assert_unchanged(staged)
        self._assert_unchanged(staged)
        assert [r.get("named_by_spec") for r in _history(config)] == [
            None,
            None,
            _name("v6"),
        ]

        _tick_ready(config, return_value=_passing_report()).assert_called_once()
        assert _history(config)[-1]["alias_taken_from"] == _name("v6")

    def test_nothing_ships_beside_an_unreadable_history(
        self, config: DaemonConfig, tmp_path: Path
    ) -> None:
        history = config.corrections_dir / ".ship-history.jsonl"
        history.write_text('{"withdr')
        _make_ready_candidate(tmp_path, config)
        _tick_ready(config, return_value=_passing_report()).assert_not_called()
        torn, refused = history.read_text().splitlines()
        assert torn == '{"withdr'
        assert "line 1 of " in json.loads(refused)["reason"]
        assert _lock_file(config).exists()


def test_failed_append_leaves_no_part_of_a_record(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    daemon_mod._append_history_record(config, {"a": 1})
    with (
        patch.object(daemon_mod.os, "fsync", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        daemon_mod._append_history_record(config, {"b": 2})
    assert _history(config) == [{"a": 1}]


def test_short_write_leaves_no_part_of_a_record(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    daemon_mod._append_history_record(config, {"a": 1})

    class AlmostFull(io.FileIO):
        def write(self, data: Any) -> int:
            return super().write(data[:3])

    def open_almost_full(path: Path, mode: str, buffering: int) -> io.FileIO:
        return AlmostFull(path, mode)

    with (
        patch.object(Path, "open", open_almost_full),
        pytest.raises(OSError, match="whole record"),
    ):
        daemon_mod._append_history_record(config, {"b": 2})
    assert _history(config) == [{"a": 1}]
