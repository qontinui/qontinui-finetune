"""Tests for scripts/correction_loop_daemon.py.

Covers the retrain + ship state machine end-to-end with heavy mocking:
- subprocess.Popen is patched so no real trainer ever spawns
- shadow_eval.run_shadow_eval is patched so no real PG hit
- _reload_llama_swap is patched so no real docker restart
- _apply_post_merge_patches is patched so no real JSON edits

Split into three groups:
1. Gate evaluation (no side effects)
2. Retrain state transitions (lockfile lifecycle)
3. Ship state transitions (gate block vs pass)
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec, patch

import pytest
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
        baseline_model="qontinui-grounding-v5",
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


def _tick_ready(
    config: DaemonConfig, *, reload_error: Exception | None = None, **shadow_eval: Any
) -> MagicMock:
    """Tick once with a finished trainer. Returns the run_shadow_eval mock."""
    with (
        patch.object(daemon_mod, "_is_pid_alive", return_value=False),
        patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
        patch.object(
            daemon_mod,
            "_reload_llama_swap",
            return_value="fake-reload",
            side_effect=reload_error,
        ),
        _inject_shadow_eval(**shadow_eval) as shadow_mod,
    ):
        tick(config)
    run_shadow_eval: MagicMock = shadow_mod.run_shadow_eval
    return run_shadow_eval


def _last_decision(config: DaemonConfig) -> dict[str, Any]:
    """Return the one decision in the ship history."""
    history = (config.corrections_dir / ".ship-history.jsonl").read_text()
    (line,) = history.splitlines()
    record: dict[str, Any] = json.loads(line)
    return record


def _assert_not_shipped(config: DaemonConfig, original_yaml: str) -> dict[str, Any]:
    """Check nothing was swapped. Returns the one recorded decision."""
    assert config.llama_swap_config.read_text() == original_yaml
    assert not config.candidate_live_dir.exists()
    assert not (config.corrections_dir / ".retrain.lock").exists()
    record = _last_decision(config)
    assert record["shipped"] is False
    return record


_RUN_MODEL_PATH = f"/models/qontinui-grounding-v6-candidate-{_RUN_TS}/merged"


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
    key: str = "qontinui-grounding-v6",
    alias: str = "grounding-v6",
    server: str = "/opt/venvs/vllm/bin/vllm serve ",
    model_path: str = _RUN_MODEL_PATH,
) -> None:
    """Write a llama-swap config in which a person has added the candidate."""
    vllm = "/opt/venvs/vllm/bin/vllm serve "
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "healthCheckTimeout: 900\nlogLevel: info\nstartPort: 5800\n\nmodels:"
        + _config_entry(
            "qontinui-grounding-v1",
            vllm,
            "/models/qontinui-grounding-v1",
            ["qontinui-grounding", "grounding-v1"],
        )
        + _config_entry(
            "qontinui-grounding-v5",
            vllm,
            "/models/qontinui-grounding-v5",
            ["grounding-v5"],
        )
        + _config_entry(key, server, model_path, [alias]),
        encoding="utf-8",
    )


class TestShipTick:
    def test_ship_blocks_when_gate_fails(self, tmp_path: Path) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(
            tmp_path,
            auto_retrain=True,
            auto_ship=True,
            pg_url="postgresql://user:pw@localhost/x",
        )
        _make_config_yaml(config.llama_swap_config)
        merged_dir = _make_ready_candidate(tmp_path, config)

        # Capture the original config text for the post-assertion.
        original_yaml = config.llama_swap_config.read_text()

        failing_report = _make_fake_shadow_report(
            "failed",
            {
                "notepad++.exe": _PASSING_DOMAIN,
                "obs64.exe": {"delta_pp": 2.0, "gate": "failed"},
            },
        )

        reload_calls: list[Any] = []
        with (
            patch.object(daemon_mod, "_is_pid_alive", return_value=False),
            patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
            _inject_shadow_eval(
                return_value=failing_report,
            ),
            patch.object(
                daemon_mod,
                "_reload_llama_swap",
                side_effect=lambda c: reload_calls.append(c),
            ),
        ):
            tick(config)

        # Config YAML must NOT be modified.
        assert config.llama_swap_config.read_text() == original_yaml
        # Reload must NOT be triggered.
        assert reload_calls == []
        # Lockfile cleared (training cycle done, blocked ship or not).
        assert not (config.corrections_dir / ".retrain.lock").exists()
        # Candidate dir stays in *-candidate form (not promoted).
        assert not config.candidate_live_dir.exists()
        assert merged_dir.exists()

        # Ship history records the block.
        history = (config.corrections_dir / ".ship-history.jsonl").read_text()
        records = [json.loads(line) for line in history.splitlines() if line]
        assert len(records) == 1
        assert records[0]["shipped"] is False
        assert any(
            d["target_process"] == "obs64.exe" for d in records[0]["blocking_domains"]
        )

    def test_ship_succeeds_when_all_domains_lift(self, tmp_path: Path) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(
            tmp_path,
            auto_retrain=True,
            auto_ship=True,
            pg_url="postgresql://user:pw@localhost/x",
        )
        _make_config_yaml(config.llama_swap_config)
        merged_dir = _make_ready_candidate(tmp_path, config)

        passing_report = _make_fake_shadow_report(
            "passed",
            {"notepad++.exe": _PASSING_DOMAIN, "obs64.exe": _PASSING_DOMAIN},
        )

        reload_calls: list[Any] = []

        def _fake_reload(c: Any) -> str:
            reload_calls.append(c)
            return "fake-reload"

        with (
            patch.object(daemon_mod, "_is_pid_alive", return_value=False),
            patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
            _inject_shadow_eval(
                return_value=passing_report,
            ),
            patch.object(
                daemon_mod,
                "_reload_llama_swap",
                side_effect=_fake_reload,
            ),
        ):
            tick(config)

        # Candidate promoted: output_dir/merged → live_dir.
        # (The daemon renames the merged dir, not the candidate output_dir.)
        assert config.candidate_live_dir.exists()
        assert not merged_dir.exists()

        # Config YAML rewritten.
        new_text = config.llama_swap_config.read_text()
        # atomic rename leaves no .new file behind
        assert not config.llama_swap_config.with_name(
            config.llama_swap_config.name + ".new"
        ).exists()

        import yaml  # type: ignore[import-not-found]

        parsed = yaml.safe_load(new_text)
        assert parsed["models"]["qontinui-grounding-v6"]["cmd"].split() == [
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
        # The shipping alias moved; everyone kept their own.
        assert {k: v["aliases"] for k, v in parsed["models"].items()} == {
            "qontinui-grounding-v1": ["grounding-v1"],
            "qontinui-grounding-v5": ["grounding-v5"],
            "qontinui-grounding-v6": ["grounding-v6", "qontinui-grounding"],
        }

        # Reload was triggered.
        assert len(reload_calls) == 1
        # Lockfile cleared.
        assert not (config.corrections_dir / ".retrain.lock").exists()
        # History recorded the ship.
        history = (config.corrections_dir / ".ship-history.jsonl").read_text()
        records = [json.loads(line) for line in history.splitlines() if line]
        assert len(records) == 1
        assert records[0]["shipped"] is True
        assert records[0]["swapped_from"] == "qontinui-grounding-v5"
        assert records[0]["swapped_to"] == "qontinui-grounding-v6"

    def test_ship_intent_only_when_flag_disabled(self, tmp_path: Path) -> None:
        _seed_high_correction_count(tmp_path)
        config = _make_config(
            tmp_path,
            auto_retrain=True,
            auto_ship=False,
            pg_url="postgresql://user:pw@localhost/x",
        )
        _make_config_yaml(config.llama_swap_config)
        merged_dir = _make_ready_candidate(tmp_path, config)

        original_yaml = config.llama_swap_config.read_text()

        with (
            patch.object(daemon_mod, "_is_pid_alive", return_value=False),
            patch.object(daemon_mod, "_apply_post_merge_patches", return_value=True),
        ):
            tick(config)

        # Config untouched; candidate still at *-candidate.
        assert config.llama_swap_config.read_text() == original_yaml
        assert not config.candidate_live_dir.exists()
        assert merged_dir.exists()

    def test_missing_merged_config_clears_lock(self, tmp_path: Path) -> None:
        """Trainer died without producing a merged checkpoint."""
        _seed_high_correction_count(tmp_path)
        config = _make_config(
            tmp_path, auto_retrain=True, auto_ship=True, pg_url="postgresql://u:p@h/x"
        )

        # Lockfile with dead PID but an empty output directory.
        _run_dir(config).mkdir(parents=True, exist_ok=True)
        config.corrections_dir.mkdir(parents=True, exist_ok=True)
        (config.corrections_dir / ".retrain.lock").write_text(
            json.dumps(
                {
                    "pid": 99999,
                    "started_at": "2026-04-21T00:00:00Z",
                    "output_dir": str(_run_dir(config)),
                    "status": "training",
                }
            )
        )

        with patch.object(daemon_mod, "_is_pid_alive", return_value=False):
            tick(config)

        assert not (config.corrections_dir / ".retrain.lock").exists()


class TestShipObeysReport:
    def test_large_gains_do_not_ship_when_the_report_fails(
        self, tmp_path: Path
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original_yaml = config.llama_swap_config.read_text()
        domain = {
            "delta_pp": 8.0,
            "gate": "failed",
            "gate_failures": ["agreement 80.0% is below 95%"],
        }
        report = _make_fake_shadow_report("failed", {"a.exe": domain, "b.exe": domain})

        _tick_ready(config, return_value=report)

        record = _assert_not_shipped(config, original_yaml)
        assert record["reason"] == "gate-blocked: failed"
        assert record["blocking_domains"] == [
            {"target_process": "a.exe", "delta_pp": 8.0},
            {"target_process": "b.exe", "delta_pp": 8.0},
        ]
        assert record["report"] == report.to_dict()

    def test_domain_without_a_delta_is_recorded(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original_yaml = config.llama_swap_config.read_text()
        report = _make_fake_shadow_report(
            "not_enough_evidence",
            {"a.exe": {"delta_pp": None, "gate": "not_enough_evidence"}},
        )

        _tick_ready(config, return_value=report)

        record = _assert_not_shipped(config, original_yaml)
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

    def test_lockfile_without_dataset_dir_does_not_ship(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        lock_path = config.corrections_dir / ".retrain.lock"
        lock = json.loads(lock_path.read_text())
        del lock["dataset_dir"]
        lock_path.write_text(json.dumps(lock))
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, original_yaml)
        assert "no dataset_dir" in record["reason"]

    @pytest.mark.parametrize(
        ("name", "content", "problem"),
        [
            ("vlm_train.jsonl", None, "is missing"),
            ("vlm_val.jsonl", None, "is missing"),
            ("vlm_train.jsonl", "", "is empty"),
        ],
    )
    def test_incomplete_training_files_do_not_ship(
        self, tmp_path: Path, name: str, content: str | None, problem: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        path = tmp_path / "vlm-sft" / name
        path.unlink()
        if content is not None:
            path.write_text(content)
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, original_yaml)
        assert f"{name} {problem}" in record["reason"]

    def test_eval_that_could_not_measure_does_not_ship(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        original_yaml = config.llama_swap_config.read_text()

        _tick_ready(config, side_effect=RuntimeError("database query failed"))

        record = _assert_not_shipped(config, original_yaml)
        assert record["reason"] == "shadow_eval failed: database query failed"
        assert "report" not in record

    def test_unfinished_checkpoint_does_not_ship(self, tmp_path: Path) -> None:
        """config.json is written before the weights, so it proves nothing."""
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        (merged_dir.parent / "MERGE_COMPLETE").unlink()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        assert (merged_dir / "config.json").exists()
        assert not config.candidate_live_dir.exists()
        assert not (config.corrections_dir / ".retrain.lock").exists()


class TestCandidateNameAlreadyLive:
    def test_live_directory_refuses(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        config.candidate_live_dir.mkdir()
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        assert config.llama_swap_config.read_text() == original_yaml
        assert merged_dir.exists()
        assert list(config.candidate_live_dir.iterdir()) == []
        history = (config.corrections_dir / ".ship-history.jsonl").read_text()
        record = json.loads(history)
        assert record["shipped"] is False
        assert "raise QONTINUI_VGA_CANDIDATE_VERSION" in record["reason"]


class TestCandidateIsServed:
    """The name must stand for this run's checkpoint in the llama-swap config."""

    @pytest.mark.parametrize(
        "model_path",
        [
            "/models/qontinui-grounding-v6-candidate-20260101T000000Z/merged",
            "/models/qontinui-grounding-v5",
            "/models/qontinui-grounding-v6",
            f"{_RUN_MODEL_PATH}-old",
        ],
    )
    def test_name_serving_another_model_refuses(
        self, tmp_path: Path, model_path: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(config.llama_swap_config, model_path=model_path)
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, original_yaml)
        assert (
            f"serves {model_path}; it must serve {_RUN_MODEL_PATH}" in record["reason"]
        )

    def test_name_nobody_serves_refuses(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(config.llama_swap_config, key="other", alias="another")
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, original_yaml)
        assert "no qontinui-grounding-v6 entry" in record["reason"]
        assert f"must serve {_RUN_MODEL_PATH}" in record["reason"]

    @pytest.mark.parametrize(
        ("old", "new", "clash"),
        [
            # An alias that repeats the candidate's name.
            ("- grounding-v5", "- qontinui-grounding-v6", "qontinui-grounding-v5"),
            # Entries named like an alias that shipping adds.
            ("  qontinui-grounding-v5:", "  grounding-v6:", "grounding-v6"),
            ("  qontinui-grounding-v5:", "  qontinui-grounding:", "qontinui-grounding"),
        ],
    )
    def test_clash_with_another_entry_refuses(
        self, tmp_path: Path, old: str, new: str, clash: str
    ) -> None:
        """llama-swap would not load the config, or would serve the other entry."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        text = config.llama_swap_config.read_text()
        assert text.count(old) == 1
        config.llama_swap_config.write_text(text.replace(old, new))

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, text.replace(old, new))
        assert f"the {clash} entry" in record["reason"]

    @pytest.mark.parametrize("option", ["--model ", "--model="])
    def test_model_option_is_accepted_and_kept(
        self, tmp_path: Path, option: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        server = f"python3 -m vllm.entrypoints.openai.api_server {option}"
        _make_config_yaml(config.llama_swap_config, server=server)

        _tick_ready(config, return_value=_passing_report()).assert_called_once()

        text = " ".join(config.llama_swap_config.read_text().split())
        assert f"{server}/models/qontinui-grounding-v6 --served-model-name" in text

    @pytest.mark.parametrize(
        ("server", "served"),
        [
            (
                "vllm serve /models/qontinui-grounding-v5 --model ",
                f"/models/qontinui-grounding-v5 and {_RUN_MODEL_PATH}",
            ),
            ("python3 /opt/serve.py ", "no model path"),
            ("vllm serve --model '", f"'{_RUN_MODEL_PATH}"),
            ("myvllm serve ", "no model path"),
            ("python3 /opt/serve.py --draft--model ", "no model path"),
        ],
    )
    def test_command_without_exactly_one_path_refuses(
        self, tmp_path: Path, server: str, served: str
    ) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(config.llama_swap_config, server=server)
        original_yaml = config.llama_swap_config.read_text()

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, original_yaml)
        assert f"serves {served}; it must serve" in record["reason"]

    def test_trailing_slash_on_the_path_is_accepted(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        _make_config_yaml(config.llama_swap_config, model_path=f"{_RUN_MODEL_PATH}/")

        _tick_ready(config, return_value=_passing_report()).assert_called_once()

        text = " ".join(config.llama_swap_config.read_text().split())
        assert "vllm serve /models/qontinui-grounding-v6 --served-model-name" in text

    def test_versioned_alias_is_taken_from_another_entry(self, tmp_path: Path) -> None:
        """llama-swap refuses to load a config with a duplicate alias."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        text = config.llama_swap_config.read_text()
        text = text.replace("- grounding-v6", "- something-else")
        text = text.replace("- grounding-v5", "- grounding-v6")
        config.llama_swap_config.write_text(text)

        _tick_ready(config, return_value=_passing_report()).assert_called_once()

        import yaml  # type: ignore[import-not-found]

        models = yaml.safe_load(config.llama_swap_config.read_text())["models"]
        assert {name: entry["aliases"] for name, entry in models.items()} == {
            "qontinui-grounding-v1": ["grounding-v1"],
            "qontinui-grounding-v5": [],
            "qontinui-grounding-v6": [
                "something-else",
                "grounding-v6",
                "qontinui-grounding",
            ],
        }

    @pytest.mark.parametrize("text", ["models: [", "", "logLevel: info\n"])
    def test_unreadable_config_refuses(self, tmp_path: Path, text: str) -> None:
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)
        config.llama_swap_config.write_text(text)

        run_shadow_eval = _tick_ready(config, return_value=_passing_report())

        run_shadow_eval.assert_not_called()
        record = _assert_not_shipped(config, text)
        assert "does not serve this run" in record["reason"]

    def test_failed_config_swap_moves_the_candidate_back(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)

        def break_config(**_kwargs: Any) -> MagicMock:
            config.llama_swap_config.write_text("models: [")
            return _passing_report()

        _tick_ready(config, side_effect=break_config)

        record = _assert_not_shipped(config, "models: [")
        assert record["reason"].startswith("config swap failed")
        assert (merged_dir / "config.json").exists()

    def test_candidate_that_cannot_be_moved_back_is_named(self, tmp_path: Path) -> None:
        config = _shipping_config(tmp_path)
        merged_dir = _make_ready_candidate(tmp_path, config)
        live_dir = config.candidate_live_dir

        def break_config(**_kwargs: Any) -> MagicMock:
            config.llama_swap_config.write_text("models: [")
            return _passing_report()

        real_replace = os.replace

        def refuse_undo(src: Any, dst: Any) -> None:
            if Path(src) == live_dir:
                raise OSError("disk trouble")
            real_replace(src, dst)

        with patch.object(daemon_mod.os, "replace", side_effect=refuse_undo):
            _tick_ready(config, side_effect=break_config)

        record = _last_decision(config)
        assert record["shipped"] is False
        assert record["reason"].startswith("config swap failed")
        assert f"candidate left at {live_dir}: disk trouble" in record["reason"]
        assert (live_dir / "config.json").exists()
        assert not merged_dir.exists()

    def test_failed_reload_is_recorded_as_shipped(self, tmp_path: Path) -> None:
        """The config already names the candidate, so the next start serves it."""
        config = _shipping_config(tmp_path)
        _make_ready_candidate(tmp_path, config)

        _tick_ready(
            config,
            reload_error=RuntimeError("no docker"),
            return_value=_passing_report(),
        )

        record = _last_decision(config)
        assert record["shipped"] is True
        assert record["swapped_to"] == "qontinui-grounding-v6"
        assert record["reason"] == "config swapped but reload failed: no docker"
        assert (config.candidate_live_dir / "config.json").exists()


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
            config.llama_swap_config, model_path=f"/models/{self.OLDEST}/merged"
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
