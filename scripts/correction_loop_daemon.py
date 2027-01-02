#!/usr/bin/env python3
"""Correction-loop daemon — the self-healing retrain + ship pipeline.

Plan §13 architectural call E: a long-running service, supervised by
the qontinui supervisor, that watches the VGA correction log + PG
metrics, decides when to retrain the grounding model, runs the shadow
evaluation, and swaps the llama-swap config only when the evaluation
report says its gate passed.

State machine
-------------
The daemon's tick loop is a simple three-state machine keyed off a
lockfile at ``<corrections_dir>/.retrain.lock``:

- ``idle``:      no lockfile. If the gate (plan §13) fires and
                 ``QONTINUI_VGA_AUTO_RETRAIN=1``, spawn a detached
                 retrain subprocess, write the lockfile, transition to
                 ``training``.
- ``training``:  lockfile present, PID still alive. Nothing to do —
                 training will take hours.
- ``ready``:     lockfile present, PID dead. Training finished. Apply
                 the post-merge vLLM compat patch. If the candidate
                 dir looks healthy AND ``QONTINUI_VGA_AUTO_SHIP=1``,
                 serve it from llama-swap and run shadow-eval. If its
                 report passes, move the candidate into the live model path
                 and atomically swap the llama-swap config; otherwise put
                 the config back. Clear the lock, unless the evaluation
                 could not be carried out: that is tried three times.

Activation knobs (env vars)
---------------------------
``QONTINUI_VGA_CORRECTIONS_DIR``
    Source correction log directory. Default ``datasets/vga-corrections``.

``QONTINUI_VGA_MODELS_DIR``
    Where merged models live (bind-mounted into llama-swap as ``/models``).
    Default ``D:/qontinui-root/models`` on Windows,
    ``/data/qontinui-root/models`` otherwise.

``QONTINUI_VGA_RETRAIN_PER_DOMAIN_BUDGET`` (int, default 200)
    A single ``target_process`` with this many corrections that the last
    finished run did not have triggers a retrain attempt (plan §13
    v6-retrain-trigger). Private corrections do not count.

``QONTINUI_VGA_RETRAIN_AGGREGATE_BUDGET`` (int, default 500)
    The same across all domains.

``QONTINUI_VGA_AUTO_RETRAIN``
    When ``"true"``/``"1"``, the gate decision kicks off a retrain.
    Default ``"false"`` (log intent only).

``QONTINUI_VGA_AUTO_SHIP``
    When ``"true"``/``"1"``, the daemon evaluates a finished candidate, which
    restarts llama-swap twice, and if the shadow-eval gate passes, points the
    shipping alias at it. Default ``"false"`` (log intent only).

``QONTINUI_VGA_TICK_SECONDS``
    How often to re-evaluate gate conditions. Default 300s (5 min).

``QONTINUI_PG_URL``
    Postgres connection string for shadow-eval. Required when
    ``QONTINUI_VGA_AUTO_SHIP=1``.

``QONTINUI_VGA_BASELINE_MODEL`` (default: the entry that holds the
    ``qontinui-grounding`` alias in the llama-swap config).
    The model the candidate must beat, read once at the start of each
    evaluation. The evaluation compares logged calls, so when you set this,
    name the model that answers clients.

``QONTINUI_VGA_CANDIDATE_VERSION`` (default ``v6``).
    Appended to ``qontinui-grounding-`` to form the candidate model
    served-model-name.

``QONTINUI_VGA_API_BASE`` (default ``http://localhost:8100/v1``).

``QONTINUI_VGA_LLAMA_SWAP_CONTAINER`` (default ``llama-swap-llama-swap-1``).

``QONTINUI_VGA_LLAMA_SWAP_CONFIG``
    Absolute path to the ``config.yaml`` that the llama-swap container
    mounts. Default ``D:/qontinui-root/.deploy/llama-swap/config.yaml``
    on Windows, ``/opt/qontinui-root/qontinui/docker/llama-swap/config.yaml``
    otherwise.

Run
---
``python -m qontinui_finetune.correction_loop_daemon --once`` (one tick)
or ``python scripts/correction_loop_daemon.py --watch`` (long-running).

Two commands serve a host whose llama-swap config is exported from a tracked
spec. Both need ``QONTINUI_VGA_CORRECTIONS_DIR`` as an absolute path. They print
what they did and exit 0, or print the reason to stderr, change nothing and
exit 1.

``--carry-ship <staged config>``
    Run on a newly exported config before it replaces the live file. Follows
    the recorded ships from the model that holds the alias in it, and gives the
    alias to the model they lead to.

``--withdraw-ship``
    Take back the latest ship that is still in force. The live config changes
    with the next export. Until then the daemon evaluates no candidate.

Operational notes
-----------------
- The training subprocess is detached: SIGINT-ing the daemon does NOT
  kill an in-flight training run. Use ``kill <pid-from-lockfile>`` if
  you need to abort training.
- The lockfile is a JSON blob keyed by PID + start time + output-dir.
  If the daemon crashes mid-retrain, the next daemon tick will see a
  live PID and keep waiting. If the PID is dead but the output dir is
  incomplete (no ``MERGE_COMPLETE``), the lock is treated as a failed
  retrain and cleared.
- Each run trains in its own directory under the models dir. Starting a run
  removes the directories of earlier finished runs, except the newest one and
  any the llama-swap config names.
- While a candidate is evaluated, the llama-swap config has an entry for it.
  ``.evaluation.json`` holds the way back. A tick that finds this file was
  preceded by one that did not finish, and puts things right first.
- ``.ship-history.jsonl`` at the top of ``corrections_dir`` is an
  append-only log of every ship decision (pass or block) and withdrawal. Use
  it to audit automatic deployments. ``--carry-ship`` reads it, so keep it.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger("vga.correction_loop_daemon")

_DEFAULT_CORRECTIONS_DIR = Path("datasets/vga-corrections")
_ENV_CORRECTIONS_DIR = "QONTINUI_VGA_CORRECTIONS_DIR"
_ENV_MODELS_DIR = "QONTINUI_VGA_MODELS_DIR"
_ENV_PER_DOMAIN_BUDGET = "QONTINUI_VGA_RETRAIN_PER_DOMAIN_BUDGET"
_ENV_AGGREGATE_BUDGET = "QONTINUI_VGA_RETRAIN_AGGREGATE_BUDGET"
_ENV_AUTO_RETRAIN = "QONTINUI_VGA_AUTO_RETRAIN"
_ENV_AUTO_SHIP = "QONTINUI_VGA_AUTO_SHIP"
_ENV_TICK_SECONDS = "QONTINUI_VGA_TICK_SECONDS"
_ENV_BASELINE_MODEL = "QONTINUI_VGA_BASELINE_MODEL"
_ENV_CANDIDATE_VERSION = "QONTINUI_VGA_CANDIDATE_VERSION"
_ENV_API_BASE = "QONTINUI_VGA_API_BASE"
_ENV_LLAMA_SWAP_CONTAINER = "QONTINUI_VGA_LLAMA_SWAP_CONTAINER"
_ENV_LLAMA_SWAP_CONFIG = "QONTINUI_VGA_LLAMA_SWAP_CONFIG"
_ENV_PG_URL = "QONTINUI_PG_URL"

_LOCKFILE_NAME = ".retrain.lock"
_SHIP_HISTORY_NAME = ".ship-history.jsonl"
# Held for the length of a tick, so that only one runs at a time.
_TICK_LOCK_NAME = ".tick.lock"
# Exists while the llama-swap config holds an evaluation entry.
_EVALUATION_NAME = ".evaluation.json"
# What the last finished run was exported from.
_LAST_RUN_NAME = ".last-run.json"
# finetune_grounding_lora.py writes this in its output dir as its last step.
_MERGE_COMPLETE_NAME = "MERGE_COMPLETE"

# How often one candidate's evaluation, and a trainer that dies, is tried.
_MAX_ATTEMPTS = 3

# How long a restarted llama-swap may take to answer, before any model loads.
_LLAMA_SWAP_START_SECONDS = 120
# llama-swap's own limit for loading a model when its config sets none, and what
# is added to that limit.
_LLAMA_SWAP_DEFAULT_LOAD_SECONDS = 120
_LOAD_MARGIN_SECONDS = 60

# The alias that a ship moves to the candidate.
_SHIPPING_ALIAS = "qontinui-grounding"

# Where llama-swap's container sees models_dir.
_CONTAINER_MODELS_DIR = "/models"

# The model path in a server command, as `vllm serve <path>` or `--model <path>`.
# Group 1 is what comes before the path, group 2 the path.
_MODEL_PATH_RE = re.compile(
    r"((?<![^\s/])vllm\s+serve\s+(?!-)|(?<!\S)--model(?:=|\s+))(\S+)"
)
_SERVED_NAME_RE = re.compile(r"((?<!\S)--served-model-name(?:=|\s+))(\S+)")


# ---------------------------------------------------------------------------
# Path defaults — platform-aware
# ---------------------------------------------------------------------------


def _default_models_dir() -> Path:
    if sys.platform == "win32":
        return Path("D:/qontinui-root/models")
    return Path("/data/qontinui-root/models")


def _default_llama_swap_config() -> Path:
    if sys.platform == "win32":
        # The file the deployed container mounts, not the one in the checkout.
        return Path("D:/qontinui-root/.deploy/llama-swap/config.yaml")
    return Path("/opt/qontinui-root/qontinui/docker/llama-swap/config.yaml")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DaemonConfig:
    corrections_dir: Path
    models_dir: Path
    per_domain_budget: int
    aggregate_budget: int
    auto_retrain: bool
    auto_ship: bool
    tick_seconds: int
    # None means the model that holds the shipping alias.
    baseline_model: str | None
    candidate_version: str
    api_base: str
    llama_swap_container: str
    llama_swap_config: Path
    pg_url: str | None

    @property
    def candidate_model_name(self) -> str:
        return f"qontinui-grounding-{self.candidate_version}"

    def run_output_dir(self, run_timestamp: str) -> Path:
        """Return the directory one training run writes to.

        It is never shared: the trainer resumes from any checkpoint it finds
        in its output directory, which would carry over what an earlier run
        was trained on.
        """
        return (
            self.models_dir / f"{self.candidate_model_name}-candidate-{run_timestamp}"
        )

    @property
    def candidate_live_dir(self) -> Path:
        return self.models_dir / self.candidate_model_name

    @classmethod
    def from_env(cls) -> DaemonConfig:
        corrections_dir = Path(
            os.environ.get(_ENV_CORRECTIONS_DIR, str(_DEFAULT_CORRECTIONS_DIR))
        )
        models_dir = Path(os.environ.get(_ENV_MODELS_DIR, str(_default_models_dir())))
        llama_swap_config = Path(
            os.environ.get(_ENV_LLAMA_SWAP_CONFIG, str(_default_llama_swap_config()))
        )
        return cls(
            corrections_dir=corrections_dir,
            models_dir=models_dir,
            per_domain_budget=int(os.environ.get(_ENV_PER_DOMAIN_BUDGET, "200")),
            aggregate_budget=int(os.environ.get(_ENV_AGGREGATE_BUDGET, "500")),
            auto_retrain=_parse_bool_env(_ENV_AUTO_RETRAIN, default=False),
            auto_ship=_parse_bool_env(_ENV_AUTO_SHIP, default=False),
            tick_seconds=int(os.environ.get(_ENV_TICK_SECONDS, "300")),
            baseline_model=os.environ.get(_ENV_BASELINE_MODEL) or None,
            candidate_version=os.environ.get(_ENV_CANDIDATE_VERSION, "v6"),
            api_base=os.environ.get(_ENV_API_BASE, "http://localhost:8100/v1"),
            llama_swap_container=os.environ.get(
                _ENV_LLAMA_SWAP_CONTAINER, "llama-swap-llama-swap-1"
            ),
            llama_swap_config=llama_swap_config,
            pg_url=os.environ.get(_ENV_PG_URL),
        )


def _parse_bool_env(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("true", "1", "yes", "y")


# ---------------------------------------------------------------------------
# Correction stats + retrain gate
# ---------------------------------------------------------------------------


@dataclass
class CorrectionStats:
    total: int
    per_target_process: dict[str, int]

    @property
    def max_domain_count(self) -> int:
        if not self.per_target_process:
            return 0
        return max(self.per_target_process.values())


def _read_correction_stats(corrections_dir: Path) -> CorrectionStats:
    """Count the corrections that a run could train on.

    Private ones are left out by the rule of the exporter's ``_iter_entries``.
    """
    jsonl = corrections_dir / "corrections.jsonl"
    if not jsonl.exists():
        return CorrectionStats(total=0, per_target_process={})

    total = 0
    per_target: dict[str, int] = {}
    with jsonl.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("private", True):
                continue
            image_path = entry.get("image_path")
            if image_path and Path(f"{image_path}.private").exists():
                continue
            total += 1
            tp = str(entry.get("target_process") or "unknown")
            per_target[tp] = per_target.get(tp, 0) + 1
    return CorrectionStats(total=total, per_target_process=per_target)


@dataclass
class RetrainDecision:
    should_retrain: bool
    reason: str
    stats: CorrectionStats


def _evaluate_retrain_gate(
    stats: CorrectionStats, config: DaemonConfig
) -> RetrainDecision:
    """Apply the plan §13 trigger rule to the corrections no run has had."""
    if stats.max_domain_count >= config.per_domain_budget:
        top_domain = max(stats.per_target_process.items(), key=lambda kv: kv[1])
        return RetrainDecision(
            should_retrain=True,
            reason=(
                f"domain-budget: {top_domain[0]}={top_domain[1]} "
                f">= {config.per_domain_budget}"
            ),
            stats=stats,
        )
    if stats.total >= config.aggregate_budget:
        return RetrainDecision(
            should_retrain=True,
            reason=(
                f"aggregate-budget: total={stats.total} >= {config.aggregate_budget}"
            ),
            stats=stats,
        )
    return RetrainDecision(
        should_retrain=False,
        reason=(
            f"below-thresholds: total={stats.total} max_domain={stats.max_domain_count}"
        ),
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Lockfile + PID liveness
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _only_tick(config: DaemonConfig) -> Iterator[bool]:
    """Yield whether this is the only tick running on the correction log.

    The operating system drops the lock when its process ends, however it ends.
    """
    path = config.corrections_dir / _TICK_LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            alone = True
        except OSError:
            alone = False
        yield alone


def _rename(source: Path, target: Path) -> None:
    """Rename, and return once the rename would survive a power loss."""
    os.replace(source, target)
    if sys.platform == "win32":
        return  # Windows cannot sync a directory.
    for directory in {source.parent, target.parent}:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _replace_file(path: Path, content: bytes, *, mode: int | None = None) -> None:
    """Write then rename, so a reader sees the old file or the new one.

    A file that exists keeps its permissions, and a symlink stays one. ``mode``
    is for a file that does not exist yet.
    """
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        mode = path.stat().st_mode
    new_path = path.with_name(path.name + ".new")
    with new_path.open("wb") as f:
        if mode is not None:
            new_path.chmod(mode)
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    _rename(new_path, path)


def _write_json(
    path: Path, payload: dict[str, Any], *, mode: int | None = None
) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _replace_file(path, content, mode=mode)


def _lockfile_path(config: DaemonConfig) -> Path:
    return config.corrections_dir / _LOCKFILE_NAME


def _is_pid_alive(pid: int) -> bool:
    """Return True if ``pid`` is running. Cross-platform, dep-free."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        # Use the Win32 API: OpenProcess with PROCESS_QUERY_LIMITED_INFORMATION.
        # If the handle is non-null we can GetExitCodeProcess; STILL_ACTIVE
        # (259) means the process is running.
        try:
            import ctypes
            from ctypes import wintypes
        except ImportError:  # pragma: no cover - ctypes always present on Windows
            return False

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    else:
        # A trainer this process started stays a zombie until it is waited for,
        # and a zombie still accepts signals.
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return False
        except ChildProcessError:
            pass  # started by another process
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # Process exists but we don't own it — still "alive".
            return True
        return True


def _read_lockfile(config: DaemonConfig) -> dict[str, Any] | None:
    path = _lockfile_path(config)
    if not path.exists():
        return None
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Corrupt lockfile at %s: %s; treating as absent", path, exc)
        return None


def _write_lockfile(config: DaemonConfig, payload: dict[str, Any]) -> None:
    _write_json(_lockfile_path(config), payload)


def _clear_lockfile(config: DaemonConfig) -> None:
    path = _lockfile_path(config)
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _check_retrain_lock(config: DaemonConfig) -> dict[str, Any] | None:
    """Return the lockfile contents if training is (or was) in progress.

    Adds a computed ``pid_alive`` field so callers can distinguish
    "still training" from "process died, need to reconcile".
    """
    payload = _read_lockfile(config)
    if payload is None:
        return None
    pid = int(payload.get("pid", 0))
    payload["pid_alive"] = _is_pid_alive(pid)
    return payload


@dataclass
class LastRun:
    """What the last finished run was exported from, and failures since."""

    correction_counts: dict[str, int] = field(default_factory=dict)
    failed_runs: int = 0


def _read_last_run(config: DaemonConfig) -> LastRun:
    path = config.corrections_dir / _LAST_RUN_NAME
    if not path.exists():
        return LastRun()
    return LastRun(**json.loads(path.read_text(encoding="utf-8")))


def _write_last_run(config: DaemonConfig, last: LastRun) -> None:
    _write_json(config.corrections_dir / _LAST_RUN_NAME, asdict(last))


def _new_corrections(config: DaemonConfig, stats: CorrectionStats) -> CorrectionStats:
    """Return the corrections that the last finished run did not have.

    When the log has shrunk, the saved counts are lowered to it: otherwise the
    corrections added next would not count. An empty log lowers nothing, since
    it may only be out of reach.
    """
    last = _read_last_run(config)
    now = stats.per_target_process
    if now:
        lowered = {d: min(n, now.get(d, 0)) for d, n in last.correction_counts.items()}
        if lowered != last.correction_counts:
            last.correction_counts = lowered
            _write_last_run(config, last)
    growth = {
        domain: count - last.correction_counts.get(domain, 0)
        for domain, count in now.items()
        if count > last.correction_counts.get(domain, 0)
    }
    return CorrectionStats(total=sum(growth.values()), per_target_process=growth)


def _record_run_end(
    config: DaemonConfig, lock: dict[str, Any], *, finished: bool
) -> None:
    """Save the run's correction counts, unless a failed run is to be repeated."""
    last = _read_last_run(config)
    last.failed_runs = 0 if finished else last.failed_runs + 1
    if last.failed_runs >= _MAX_ATTEMPTS:
        logger.error(
            "%d training runs in a row failed; waiting for new corrections",
            last.failed_runs,
        )
        last.failed_runs = 0
    if last.failed_runs == 0:
        # A lockfile of an older daemon has no counts.
        last.correction_counts = lock.get("correction_counts", last.correction_counts)
    _write_last_run(config, last)


# ---------------------------------------------------------------------------
# Retrain action
# ---------------------------------------------------------------------------


@dataclass
class RetrainStatus:
    spawned: bool
    pid: int | None = None
    log_path: Path | None = None
    dataset_dir: Path | None = None
    output_dir: Path | None = None
    reason: str | None = None
    started_at: datetime | None = None


def _run_exporter_sync(config: DaemonConfig, dataset_dir: Path) -> None:
    """Run export_corrections_to_vlm_sft.py as a blocking subprocess.

    Exporter is fast (seconds). We run it inline so the lockfile + the
    detached trainer both see a complete dataset.
    """
    scripts_dir = Path(__file__).resolve().parent
    exporter = scripts_dir / "export_corrections_to_vlm_sft.py"
    if not exporter.exists():
        raise FileNotFoundError(f"Exporter not found at {exporter}")

    corrections_jsonl = config.corrections_dir / "corrections.jsonl"
    cmd = [
        sys.executable,
        str(exporter),
        "--corrections-jsonl",
        str(corrections_jsonl),
        "--output-dir",
        str(dataset_dir),
        "--include-private",
        "false",
        "--split",
        "0.7,0.1,0.2",
        "--seed",
        "42",
    ]
    logger.info("running exporter: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"exporter failed (rc={result.returncode})\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


def _spawn_trainer_detached(
    config: DaemonConfig,
    dataset_dir: Path,
    output_dir: Path,
    log_path: Path,
) -> int:
    """Spawn finetune_grounding_lora.py as a detached subprocess.

    Returns the spawned PID. Training runs independently of the daemon —
    killing the daemon does NOT kill the trainer.
    """
    scripts_dir = Path(__file__).resolve().parent
    trainer = scripts_dir / "finetune_grounding_lora.py"
    if not trainer.exists():
        raise FileNotFoundError(f"Trainer not found at {trainer}")

    cmd = [
        sys.executable,
        str(trainer),
        "--train-data",
        str(dataset_dir / "vlm_train.jsonl"),
        "--val-data",
        str(dataset_dir / "vlm_val.jsonl"),
        "--model",
        "ByteDance-Seed/UI-TARS-1.5-7B",
        "--output-dir",
        str(output_dir),
        "--epochs",
        "1",
        "--lr",
        "2e-4",
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
        "--seed",
        "42",
    ]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("a", encoding="utf-8")
    log_fp.write(
        f"\n=== retrain started at {datetime.now(UTC).isoformat()} ===\n"
        f"cmd: {' '.join(cmd)}\n\n"
    )
    log_fp.flush()

    popen_kwargs: dict[str, Any] = {
        "stdout": log_fp,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "cwd": str(scripts_dir.parent),  # repo root
    }
    if sys.platform == "win32":
        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP — survives daemon exit.
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        popen_kwargs["creationflags"] = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
        popen_kwargs["close_fds"] = True
    else:
        # start_new_session puts the child in its own session, so SIGINT
        # to the daemon's terminal doesn't also SIGINT the trainer.
        popen_kwargs["start_new_session"] = True
        popen_kwargs["close_fds"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
    logger.info("trainer spawned: pid=%d log=%s", proc.pid, log_path)
    return proc.pid


def _remove_old_run_dirs(config: DaemonConfig) -> None:
    """Delete this candidate's earlier finished runs except the newest.

    Only real directories named exactly as ``run_output_dir`` names them, with
    the trainer's completion marker, are considered: one without it may still
    be training. A directory the llama-swap config mentions is kept, and
    nothing is deleted when that config cannot be read or a lockfile exists.
    """
    if _lockfile_path(config).exists() or not config.models_dir.is_dir():
        return
    try:
        _load_llama_swap_config(config.llama_swap_config)
        served = config.llama_swap_config.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - any unreadable config counts
        logger.warning("keeping all earlier run directories: %s", exc)
        return
    name = re.compile(
        re.escape(config.candidate_model_name) + r"-candidate-[0-9]{8}T[0-9]{6}Z"
    )
    finished = sorted(
        path
        for path in config.models_dir.iterdir()
        if name.fullmatch(path.name)
        and not path.is_symlink()
        and (path / _MERGE_COMPLETE_NAME).exists()
    )
    for old in finished[:-1]:
        if old.name in served:
            continue
        try:
            shutil.rmtree(old)
            logger.info("removed earlier run directory %s", old)
        except OSError:
            logger.exception("could not remove earlier run directory %s", old)


def _trigger_retrain(
    config: DaemonConfig, decision: RetrainDecision, correction_counts: dict[str, int]
) -> RetrainStatus:
    """Orchestrate an async v6 retrain. Returns immediately.

    Steps:
        1. Refuse if the candidate's name has already shipped, or if another
           retrain is already in progress.
        2. Run exporter synchronously.
        3. Delete old run directories.
        4. Spawn trainer as DETACHED subprocess.
        5. Write lockfile with PID + output_dir + log_path.
        6. Return RetrainStatus.

    Subsequent daemon ticks inspect the lockfile + PID liveness and, on
    death, apply post-merge compat patches and (optionally) ship.
    """
    if not config.auto_retrain:
        logger.info(
            "RETRAIN INTENT (QONTINUI_VGA_AUTO_RETRAIN=false): %s",
            decision.reason,
        )
        return RetrainStatus(
            spawned=False,
            reason="auto_retrain disabled",
        )

    if config.candidate_live_dir.exists():
        reason = _name_is_used_up(config)
        logger.warning("not retraining, the result could not ship: %s", reason)
        return RetrainStatus(spawned=False, reason=reason)

    existing = _check_retrain_lock(config)
    if existing and existing.get("pid_alive"):
        logger.warning(
            "retrain already in progress: pid=%s started_at=%s; skipping",
            existing.get("pid"),
            existing.get("started_at"),
        )
        return RetrainStatus(
            spawned=False,
            reason="retrain already in progress",
            pid=int(existing.get("pid") or 0) or None,
        )

    ts = datetime.now(UTC)
    ts_str = ts.strftime("%Y%m%dT%H%M%SZ")
    dataset_dir = config.corrections_dir / f"vlm-sft-{ts_str}"
    output_dir = config.run_output_dir(ts_str)
    log_path = config.corrections_dir / "logs" / f"retrain-{ts_str}.log"

    # 2. Run exporter.
    try:
        _run_exporter_sync(config, dataset_dir)
    except Exception as exc:
        logger.exception("exporter failed; aborting retrain")
        return RetrainStatus(
            spawned=False,
            reason=f"exporter failed: {exc}",
            dataset_dir=dataset_dir,
        )

    # 3. Make room for the new checkpoints.
    _remove_old_run_dirs(config)

    # 4. Spawn trainer detached.
    try:
        pid = _spawn_trainer_detached(config, dataset_dir, output_dir, log_path)
    except Exception as exc:
        logger.exception("trainer spawn failed")
        return RetrainStatus(
            spawned=False,
            reason=f"trainer spawn failed: {exc}",
            dataset_dir=dataset_dir,
            output_dir=output_dir,
            log_path=log_path,
        )

    # 5. Write lockfile.
    _write_lockfile(
        config,
        {
            "pid": pid,
            "started_at": ts.isoformat(),
            "reason": decision.reason,
            "dataset_dir": str(dataset_dir),
            "output_dir": str(output_dir),
            "log_path": str(log_path),
            "candidate_model": config.candidate_model_name,
            "correction_counts": correction_counts,
            "status": "training",
        },
    )

    return RetrainStatus(
        spawned=True,
        pid=pid,
        log_path=log_path,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        reason=decision.reason,
        started_at=ts,
    )


def _apply_post_merge_patches(merged_dir: Path) -> bool:
    """Apply the two transformers-5 → vLLM compat patches.

    Returns True on success. Logs + returns False on failure so the
    caller can record a ship-blocked reason.
    """
    scripts_dir = Path(__file__).resolve().parent
    patcher = scripts_dir / "patch_merged_for_vllm.py"
    if not patcher.exists():
        logger.error("patch_merged_for_vllm.py not found at %s", patcher)
        return False

    cmd = [sys.executable, str(patcher), str(merged_dir)]
    logger.info("applying vLLM compat patches: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.error(
            "patch_merged_for_vllm failed (rc=%d)\nstdout: %s\nstderr: %s",
            result.returncode,
            result.stdout,
            result.stderr,
        )
        return False
    logger.info("patches applied: %s", result.stdout.strip())
    return True


# ---------------------------------------------------------------------------
# Ship action
# ---------------------------------------------------------------------------


@dataclass
class ShipStatus:
    shipped: bool
    timestamp: datetime | None = None
    swapped_from: str | None = None
    swapped_to: str | None = None
    # The entry that held the shipping alias before the candidate.
    alias_taken_from: str | None = None
    # Where the run left its checkpoint. No two runs share it.
    candidate_dir: str | None = None
    # Nothing was decided, and a later tick tries again.
    retry: bool = False
    blocking_domains: list[tuple[str, float | None]] = field(default_factory=list)
    reason: str | None = None
    eval_report_path: Path | None = None


def _evaluate_ship_gate(
    report: dict[str, Any],
) -> tuple[bool, list[tuple[str, float | None]]]:
    """Read the ship decision out of a shadow-eval report.

    ``report`` is ``ShadowEvalReport.to_dict()``. The evaluation owns the gate
    rule, so the decision is its ``overall_gate_pass`` and nothing is
    recomputed from the scores here. A report without that field does not pass.

    Returns (pass, blocking_domains). ``blocking_domains`` lists
    (domain, delta_pp) for every domain whose ``gate`` is not ``"passed"``.
    ``delta_pp`` is ``None`` when the domain had no corrected rows to score.
    """
    blocking = [
        (domain, result.get("delta_pp"))
        for domain, result in report.get("per_domain_results", {}).items()
        if result.get("gate") != "passed"
    ]
    return report.get("overall_gate_pass") is True, blocking


def _trained_on_files(dataset_dir: Path | None) -> list[Path]:
    """Return the exported files the candidate was trained and validated on.

    Raises ``ValueError`` when they are not all there. The evaluation must leave
    out the corrections the candidate has already seen, and without these files
    it would score the candidate on them. The exporter always writes both, and
    an empty validation file is normal for a small export.
    """
    if dataset_dir is None:
        raise ValueError("lockfile has no dataset_dir")
    train = dataset_dir / "vlm_train.jsonl"
    val = dataset_dir / "vlm_val.jsonl"
    for path in (train, val):
        if not path.is_file():
            raise ValueError(f"{path} is missing")
    if train.stat().st_size == 0:
        raise ValueError(f"{train} is empty")
    return [train, val]


def _name_is_used_up(config: DaemonConfig) -> str:
    return (
        f"{config.candidate_model_name} is already live at "
        f"{config.candidate_live_dir}; raise {_ENV_CANDIDATE_VERSION}"
    )


def _parse_llama_swap_config(path: Path, text: str) -> dict[str, Any]:
    """Parse the text of the config at ``path``. Raises when it is not one."""
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML required to read the llama-swap config. "
            "Install with: pip install pyyaml"
        ) from exc

    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise ValueError(f"{path} has no models section")
    return data


def _load_llama_swap_config(path: Path) -> dict[str, Any]:
    return _parse_llama_swap_config(path, path.read_text(encoding="utf-8"))


def _dump_llama_swap_config(data: dict[str, Any]) -> bytes:
    """Return the config as YAML. Comments of the original are lost."""
    import yaml  # type: ignore[import-not-found]

    text: str = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    return text.encode("utf-8")


def _shipped_aliases(model: str) -> list[str]:
    """Return the llama-swap aliases that ``model`` holds once it has shipped."""
    return [model.removeprefix("qontinui-"), _SHIPPING_ALIAS]


def _shipping_alias_holder(data: dict[str, Any]) -> str | None:
    for name, entry in data["models"].items():
        if _SHIPPING_ALIAS in (entry.get("aliases") or []):
            return str(name)
    return None


def _require_alias_holder(path: Path, data: dict[str, Any]) -> str:
    holder = _shipping_alias_holder(data)
    if holder is None:
        raise ValueError(f"no entry in {path} holds {_SHIPPING_ALIAS}")
    return holder


def _container_path(config: DaemonConfig, model_dir: Path) -> str:
    """Return where llama-swap's container sees a directory of models_dir."""
    relative = model_dir.relative_to(config.models_dir).as_posix()
    return f"{_CONTAINER_MODELS_DIR}/{relative}"


def _model_paths(data: dict[str, Any], name: str) -> list[str]:
    """Return the model paths in the command of the entry called ``name``."""
    command = str((data["models"].get(name) or {}).get("cmd", ""))
    return [path.rstrip("/") for _, path in _MODEL_PATH_RE.findall(command)]


def _refuse_name_clash(path: Path, data: dict[str, Any], name: str) -> None:
    """Raise when another entry's names stand in the way of the model ``name``.

    That is an alias that repeats its name, or an entry named like an alias that
    shipping gives it.
    """
    for key, entry in data["models"].items():
        if key == name:
            continue
        if name in (entry.get("aliases") or []) or key in _shipped_aliases(name):
            raise ValueError(f"the {key} entry in {path} clashes with {name}")


def _add_entry(
    path: Path, data: dict[str, Any], *, name: str, model_path: str, like: str
) -> None:
    """Add an entry called ``name`` that serves ``model_path``.

    ``data`` is the config at ``path``. The entry is the one called ``like`` with
    another model and no aliases, so that both models run with the same settings.
    It takes the place of an entry a person added under the same name.
    """
    _refuse_name_clash(path, data, name)
    if like == name or like not in data["models"]:
        raise ValueError(f"no {like} entry to copy in {path}")
    entry = copy.deepcopy(data["models"][like])
    command = str(entry.get("cmd", ""))
    for pattern, value, what in (
        (_MODEL_PATH_RE, model_path, "model path"),
        (_SERVED_NAME_RE, name, "--served-model-name"),
    ):
        command, found = pattern.subn(rf"\g<1>{value}", command)
        if found != 1:
            raise ValueError(
                f"the {like} entry in {path} has {found} of {what}; it must have one"
            )
    entry["cmd"] = command
    entry["useModelName"] = name
    entry.pop("aliases", None)
    data["models"][name] = entry


def _give_shipped_aliases(data: dict[str, Any], name: str) -> None:
    """Move the aliases of a shipped model to the entry called ``name``.

    llama-swap does not load a config in which two entries share an alias.
    """
    taken = _shipped_aliases(name)
    for entry in data["models"].values():
        aliases = entry.get("aliases") or []
        if set(taken) & set(aliases):
            entry["aliases"] = [a for a in aliases if a not in taken]
    shipped = data["models"][name]
    shipped["aliases"] = [*(shipped.get("aliases") or []), *taken]


def _atomic_swap_llama_swap_config(
    config: DaemonConfig, merged_dir: Path, evaluation: _Evaluation
) -> None:
    """Atomically rewrite llama-swap config.yaml to ship the candidate.

    The entry that serves ``merged_dir`` is pointed at the live directory and
    takes over ``qontinui-grounding`` and its own ``grounding-<version>`` from
    whichever entries have them. Comments in the file are lost.

    Raises ``ValueError`` when no entry of the candidate's name serves
    ``merged_dir``, which means that someone edited the file.
    """
    name = config.candidate_model_name
    data = _load_llama_swap_config(config.llama_swap_config)
    _refuse_name_clash(config.llama_swap_config, data, name)
    wanted = _container_path(config, merged_dir)
    if _model_paths(data, name) != [wanted]:
        raise ValueError(
            f"the {name} entry in {config.llama_swap_config} no longer serves {wanted}"
        )
    candidate = data["models"][name]
    live_path = _container_path(config, config.candidate_live_dir)
    candidate["cmd"] = _MODEL_PATH_RE.sub(rf"\g<1>{live_path}", candidate["cmd"])
    _give_shipped_aliases(data, name)

    content = _dump_llama_swap_config(data)
    evaluation.shipped_sha256 = hashlib.sha256(content).hexdigest()
    _save_evaluation(config, evaluation)
    _replace_file(config.llama_swap_config, content)


def _reload_llama_swap(config: DaemonConfig) -> str:
    """Force llama-swap to pick up the new config.

    The image starts llama-swap without ``--watch-config``, so it does not
    notice a changed file. The config is mounted as a single file and replaced
    by a rename, so the container sees the new one only after a restart. That
    unloads every model and cuts off running requests. It happens twice for each
    evaluation: when the candidate is added, and when it ships or is removed.

    Returns a short description of the reload path taken, for logging.
    """
    # Try docker restart of the llama-swap container.
    cmd = ["docker", "restart", config.llama_swap_container]
    logger.info("reloading llama-swap via docker restart: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"docker restart failed (rc={result.returncode})\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return f"docker restart {config.llama_swap_container}"


def _check_container(config: DaemonConfig) -> None:
    """Raise when docker does not know the llama-swap container."""
    cmd = ["docker", "container", "inspect", config.llama_swap_container]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {result.stderr.strip()}")


# ---------------------------------------------------------------------------
# Serving the candidate for its evaluation
# ---------------------------------------------------------------------------


@dataclass
class _Evaluation:
    """An evaluation entry in the llama-swap config, and the way back.

    Saved before the config is changed and removed once llama-swap runs without
    the entry, so one that a tick finds was left by a tick that did not finish.
    """

    config_path: str
    original_text: str
    evaluation_sha256: str
    candidate_model: str
    baseline_model: str
    # The run's checkpoint and the place a ship moves it to, each as this
    # machine and as the container sees it.
    candidate_dir: str
    candidate_path: str
    live_dir: str
    live_path: str
    # The config that ships the candidate, once that is about to be written.
    shipped_sha256: str | None = None


def _evaluation_path(config: DaemonConfig) -> Path:
    return config.corrections_dir / _EVALUATION_NAME


def _save_evaluation(config: DaemonConfig, evaluation: _Evaluation) -> None:
    # Only for its owner, since it holds a copy of the config.
    _write_json(_evaluation_path(config), asdict(evaluation), mode=0o600)


def _plan_evaluation(
    config: DaemonConfig, merged_dir: Path, baseline: str
) -> tuple[_Evaluation, bytes]:
    """Return the evaluation of ``merged_dir`` and its config. Changes nothing."""
    path = config.llama_swap_config
    original = path.read_bytes().decode("utf-8")
    data = _parse_llama_swap_config(path, original)
    _add_entry(
        path,
        data,
        name=config.candidate_model_name,
        model_path=_container_path(config, merged_dir),
        like=baseline,
    )
    content = _dump_llama_swap_config(data)
    evaluation = _Evaluation(
        config_path=str(path),
        original_text=original,
        evaluation_sha256=hashlib.sha256(content).hexdigest(),
        candidate_model=config.candidate_model_name,
        baseline_model=baseline,
        candidate_dir=str(merged_dir),
        candidate_path=_container_path(config, merged_dir),
        live_dir=str(config.candidate_live_dir),
        live_path=_container_path(config, config.candidate_live_dir),
    )
    return evaluation, content


def _remove_evaluation(config: DaemonConfig, evaluation: _Evaluation) -> None:
    """Put the checkpoint and the config back, and restart llama-swap.

    An edit that someone made during the evaluation is kept: then only the
    evaluation entry goes. Raises when any of it fails, and can be repeated.
    """
    candidate_dir = Path(evaluation.candidate_dir)
    live_dir = Path(evaluation.live_dir)
    if live_dir.exists() and not candidate_dir.exists():
        _rename(live_dir, candidate_dir)

    path = Path(evaluation.config_path)
    original = evaluation.original_text.encode("utf-8")
    current = path.read_bytes()
    if hashlib.sha256(current).hexdigest() in (
        evaluation.evaluation_sha256,
        evaluation.shipped_sha256,
    ):
        _replace_file(path, original)
    elif current != original:
        logger.warning("%s was edited during the evaluation; keeping the edit", path)
        name = evaluation.candidate_model
        data = _parse_llama_swap_config(path, current.decode("utf-8"))
        if _model_paths(data, name) == [evaluation.candidate_path]:
            before = _parse_llama_swap_config(path, evaluation.original_text)["models"]
            if name in before:
                data["models"][name] = before[name]
            else:
                del data["models"][name]
            _replace_file(path, _dump_llama_swap_config(data))

    _reload_llama_swap(config)
    _evaluation_path(config).unlink()


def _recover_evaluation(config: DaemonConfig) -> bool:
    """Finish what an interrupted evaluation left behind.

    Returns False when that did not work. Nothing else may run then, and the
    next tick tries again.
    """
    path = _evaluation_path(config)
    if not path.exists():
        return True
    try:
        evaluation = _Evaluation(**json.loads(path.read_text(encoding="utf-8")))
        config_path = Path(evaluation.config_path)
        served = _model_paths(
            _load_llama_swap_config(config_path), evaluation.candidate_model
        )
        # Without the directory nothing has shipped, whatever the config says.
        if served != [evaluation.live_path] or not Path(evaluation.live_dir).exists():
            logger.warning("removing what an unfinished evaluation left behind")
            _remove_evaluation(config, evaluation)
            return True

        logger.warning("finishing an interrupted ship")
        # Recorded first: if that fails on every tick, llama-swap keeps running.
        if not _ship_is_recorded(config, evaluation.candidate_dir):
            original = _parse_llama_swap_config(config_path, evaluation.original_text)
            _append_ship_history(
                config,
                ShipStatus(
                    shipped=True,
                    timestamp=datetime.now(UTC),
                    swapped_from=evaluation.baseline_model,
                    swapped_to=evaluation.candidate_model,
                    alias_taken_from=_shipping_alias_holder(original),
                    candidate_dir=evaluation.candidate_dir,
                    reason="shipped, but interrupted before it was recorded",
                ),
                None,
            )
        _reload_llama_swap(config)
        _clear_lockfile(config)
        path.unlink()
    except Exception:
        logger.exception("could not clean up after the evaluation in %s", path)
        return False
    return True


def _request_json(
    url: str, *, timeout: float, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return dict(json.load(response))


def _wait_until_served(config: DaemonConfig, evaluation: _Evaluation) -> None:
    """Return once the restarted llama-swap answers as this run's checkpoint.

    Raises when it does not. llama-swap lists a model that it has not loaded and
    answers its own health check without one, so the model is loaded and asked.
    """
    name = evaluation.candidate_model
    api_base = config.api_base.rstrip("/")
    deadline = time.monotonic() + _LLAMA_SWAP_START_SECONDS
    while True:
        try:
            models = _request_json(f"{api_base}/models", timeout=10)["data"]
            break
        except (OSError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"llama-swap does not answer: {exc}") from exc
            time.sleep(1)
    if name not in {model["id"] for model in models}:
        raise RuntimeError(
            f"llama-swap does not list {name}, which was added to "
            f"{evaluation.config_path}; its container may mount another file "
            f"({_ENV_LLAMA_SWAP_CONFIG})"
        )

    original = _parse_llama_swap_config(
        Path(evaluation.config_path), evaluation.original_text
    )
    limit = _LOAD_MARGIN_SECONDS + int(
        original.get("healthCheckTimeout", _LLAMA_SWAP_DEFAULT_LOAD_SECONDS)
    )
    root = api_base.removesuffix("/v1")
    loaded = _request_json(f"{root}/upstream/{name}/v1/models", timeout=limit)["data"]
    # vLLM reports the path it loaded as `root`.
    served = {model["root"].rstrip("/") for model in loaded if model.get("root")}
    if served and served != {evaluation.candidate_path}:
        raise RuntimeError(
            f"{name} serves {', '.join(sorted(served))}, not {evaluation.candidate_path}"
        )
    answer = _request_json(
        f"{api_base}/chat/completions",
        timeout=limit,
        body={
            "model": name,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1,
        },
    )
    if not answer.get("choices"):
        raise RuntimeError(f"{name} gave no answer: {answer}")


def _append_ship_history(
    config: DaemonConfig, status: ShipStatus, gate_report: dict[str, Any] | None
) -> None:
    """Append a decision record to ``.ship-history.jsonl``."""
    record: dict[str, Any] = {
        "ts": (status.timestamp or datetime.now(UTC)).isoformat(),
        "shipped": status.shipped,
        "swapped_from": status.swapped_from,
        "swapped_to": status.swapped_to,
        "alias_taken_from": status.alias_taken_from,
        "candidate_dir": status.candidate_dir,
        "blocking_domains": [
            {"target_process": tp, "delta_pp": dp} for tp, dp in status.blocking_domains
        ],
        "reason": status.reason,
        "eval_report_path": (
            str(status.eval_report_path) if status.eval_report_path else None
        ),
    }
    if gate_report is not None:
        record["report"] = gate_report

    _append_history_record(config, record)


def _append_history_record(config: DaemonConfig, record: dict[str, Any]) -> None:
    """Append one whole line to the ship history, or raise and add nothing.

    Only a crash or a power loss can leave part of a line. Such a last line is
    kept, on a line of its own.
    """
    path = config.corrections_dir / _SHIP_HISTORY_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":")).encode("utf-8") + b"\n"
    with path.open("a+b", buffering=0) as f:
        size = f.seek(0, os.SEEK_END)
        if size:
            f.seek(size - 1)
            if f.read(1) != b"\n":
                logger.warning("the last line of %s has no end; was it cut off?", path)
                line = b"\n" + line
        try:
            if f.write(line) != len(line):
                raise OSError(f"could not write a whole record to {path}")
            os.fsync(f.fileno())
        except OSError:
            f.truncate(size)
            raise


@dataclass
class _Ships:
    """What the ship history adds up to."""

    # (alias_taken_from, swapped_to) of each ship in force, oldest first. Each
    # one took the alias from the model that the one before it shipped.
    in_force: list[tuple[str, str]] = field(default_factory=list)
    # Models whose last ship was withdrawn and that no exported spec named since.
    withdrawn: set[str] = field(default_factory=set)

    def add(self, record: dict[str, Any]) -> None:
        """Apply the next record. Records of blocked ships change nothing."""
        if record.get("shipped"):
            model, taken_from = record["swapped_to"], record["alias_taken_from"]
            if not isinstance(model, str) or not isinstance(taken_from, str):
                raise ValueError("swapped_to and alias_taken_from must name models")
            # The alias was back on taken_from, or a spec had named it, so the
            # ships after it are out of force.
            while self.in_force and self.in_force[-1][1] != taken_from:
                self.in_force.pop()
            self.in_force.append((taken_from, model))
            self.withdrawn.discard(model)
        elif "withdrawn" in record:
            if not self.in_force or self.in_force[-1][1] != record["withdrawn"]:
                raise ValueError("it withdraws a ship that is not the latest in force")
            self.withdrawn.add(self.in_force.pop()[1])
            if self.in_force:
                # An earlier ship of the same name is in force again.
                self.withdrawn.discard(self.in_force[-1][1])
        elif "named_by_spec" in record:
            self.withdrawn.discard(record["named_by_spec"])

    def lead_from(self, holder: str) -> str:
        """Return the model that the ships lead to from ``holder``.

        Each ship is passed once, in order, so a cycle ends.
        """
        for taken_from, model in self.in_force:
            if taken_from == holder:
                holder = model
        return holder


def _read_ships(config: DaemonConfig) -> _Ships | None:
    """Read the ship history. Returns None when there is no such file.

    Raises when it cannot be read or a line in it is not a record.
    """
    path = config.corrections_dir / _SHIP_HISTORY_NAME
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    ships = _Ships()
    for number, line in enumerate(content.split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("not a JSON object")
            ships.add(record)
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"line {number} of {path} is not a usable record: {exc!r}"
            ) from exc
    return ships


def _refuse_unmeasured_ship(
    config: DaemonConfig, reason: str, baseline: str | None = None
) -> ShipStatus:
    """Record that the candidate was not shipped because it was not measured."""
    status = ShipStatus(
        shipped=False,
        timestamp=datetime.now(UTC),
        swapped_from=baseline or config.baseline_model,
        swapped_to=config.candidate_model_name,
        reason=reason,
    )
    _append_ship_history(config, status, None)
    return status


def _ship_is_recorded(config: DaemonConfig, candidate_dir: str) -> bool:
    """Return whether the newest record in the ship history is this ship."""
    path = config.corrections_dir / _SHIP_HISTORY_NAME
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        newest = json.loads(lines[-1])
    except (IndexError, ValueError):  # empty, or cut off by a crash
        return False
    return bool(newest["shipped"]) and newest.get("candidate_dir") == candidate_dir


def _check_database(pg_url: str) -> None:
    """Raise when the database does not answer."""
    import psycopg  # type: ignore[import-not-found]

    psycopg.connect(pg_url, connect_timeout=10).close()


def _count_attempt(config: DaemonConfig) -> int:
    """Count one more attempt in the lockfile, and return how many there are.

    Counted before the attempt, so one that kills the daemon counts too.
    """
    lock = _read_lockfile(config) or {}
    attempt = int(lock.get("evaluation_attempts", 0)) + 1
    _write_lockfile(config, {**lock, "evaluation_attempts": attempt})
    return attempt


def _why_alias_is_unsettled(config: DaemonConfig, holder: str) -> str | None:
    """Return why no ship may take the alias from ``holder`` yet, or None.

    An exported spec never leads to a withdrawn model, so a ship that follows
    one would be lost with the next export.
    """
    try:
        ships = _read_ships(config)
    except (OSError, ValueError) as exc:
        return f"cannot read the ship history: {exc}"
    if ships is not None and holder in ships.withdrawn:
        return (
            f"{holder} was withdrawn but still holds {_SHIPPING_ALIAS} in "
            f"{config.llama_swap_config}; export the spec first"
        )
    return None


def _wait_recorded(config: DaemonConfig, reason: str, baseline: str) -> ShipStatus:
    """Let the candidate wait, and record the reason once, not on every tick."""
    lock = _read_lockfile(config) or {}
    if lock.get("waiting_reason") != reason:
        _refuse_unmeasured_ship(config, reason, baseline)
        _write_lockfile(config, {**lock, "waiting_reason": reason})
    return ShipStatus(shipped=False, reason=reason, retry=True)


def _trigger_ship(
    config: DaemonConfig, candidate_dir: Path, dataset_dir: Path | None
) -> ShipStatus:
    """Serve and evaluate the candidate and, if its report passes, ship it.

    ``dataset_dir`` holds the export the candidate was trained on. A candidate
    that cannot be measured is not shipped. When a later attempt may succeed the
    status says ``retry``; otherwise the reason is recorded.
    """
    if not config.auto_ship:
        logger.info(
            "SHIP INTENT (QONTINUI_VGA_AUTO_SHIP=false): candidate ready at %s",
            candidate_dir,
        )
        return ShipStatus(shipped=False, reason="auto_ship disabled")

    # An evaluation interrupts production, so first refuse what cannot work.
    # Waiting changes none of these.
    if config.candidate_live_dir.exists():
        reason = _name_is_used_up(config)
        logger.error("not evaluating the candidate: %s", reason)
        return _refuse_unmeasured_ship(config, reason)

    if not config.pg_url:
        logger.error("QONTINUI_PG_URL not set; cannot run shadow-eval")
        return _refuse_unmeasured_ship(config, "QONTINUI_PG_URL missing")
    pg_url = config.pg_url

    try:
        trained_on = _trained_on_files(dataset_dir)
    except ValueError as exc:
        logger.error("cannot tell what the candidate was trained on: %s", exc)
        return _refuse_unmeasured_ship(config, f"training data unknown: {exc}")

    try:
        import psycopg  # type: ignore[import-not-found]  # noqa: F401
        from qontinui_train.evaluation.shadow_eval import run_shadow_eval
    except ImportError as exc:
        logger.error("cannot run shadow-eval: %s", exc)
        return _refuse_unmeasured_ship(config, f"cannot run shadow-eval: {exc}")

    try:
        path = config.llama_swap_config
        holder = _require_alias_holder(path, _load_llama_swap_config(path))
        # Read once: the whole evaluation compares with this model.
        baseline = config.baseline_model or holder
        _plan_evaluation(config, candidate_dir, baseline)
    except Exception as exc:  # noqa: BLE001 - any unusable config is refused
        logger.error("cannot add the candidate to the llama-swap config: %s", exc)
        return _refuse_unmeasured_ship(config, f"cannot serve the candidate: {exc}")

    unsettled = _why_alias_is_unsettled(config, holder)
    if unsettled is not None:
        logger.error("the candidate waits: %s", unsettled)
        return _wait_recorded(config, unsettled, baseline)

    # Without these no evaluation can begin. The candidate waits for them, which
    # costs production nothing, so it is not an attempt.
    try:
        _check_database(pg_url)
        _check_container(config)
    except Exception as exc:
        logger.exception("the candidate waits: it cannot be evaluated now")
        return ShipStatus(shipped=False, reason=str(exc), retry=True)

    attempt = _count_attempt(config)
    if attempt > _MAX_ATTEMPTS:
        reason = f"the daemon ended during the last of {_MAX_ATTEMPTS} attempts"
        logger.error("not evaluating the candidate: %s", reason)
        return _refuse_unmeasured_ship(config, reason, baseline)

    def evaluate() -> dict[str, Any]:
        report: dict[str, Any] = run_shadow_eval(
            pg_url=pg_url,
            candidate_model=config.candidate_model_name,
            baseline_model=baseline,
            api_base=config.api_base,
            corrections_dir=config.corrections_dir,
            trained_on=trained_on,
        ).to_dict()
        return report

    try:
        return _evaluate_and_ship(config, candidate_dir, baseline, evaluate)
    except Exception as exc:
        logger.exception("attempt %d of %d failed", attempt, _MAX_ATTEMPTS)
        if attempt < _MAX_ATTEMPTS:
            return ShipStatus(shipped=False, reason=str(exc), retry=True)
        return _refuse_unmeasured_ship(
            config,
            f"{_MAX_ATTEMPTS} attempts failed, the last with: {exc}",
            baseline,
        )


def _evaluate_and_ship(
    config: DaemonConfig,
    candidate_dir: Path,
    baseline: str,
    evaluate: Callable[[], dict[str, Any]],
) -> ShipStatus:
    """Serve the candidate, call ``evaluate`` for its report, and obey that.

    Unless the candidate ships, the llama-swap config is put back, also when
    this raises because something did not work.
    """
    evaluation, content = _plan_evaluation(config, candidate_dir, baseline)
    _save_evaluation(config, evaluation)
    swapped = False
    try:
        _replace_file(config.llama_swap_config, content)
        _reload_llama_swap(config)
        _wait_until_served(config, evaluation)
        report = evaluate()

        # Persist the eval report for auditing.
        ts = datetime.now(UTC)
        ts_str = ts.strftime("%Y%m%dT%H%M%SZ")
        report_path = config.corrections_dir / "logs" / f"shadow-eval-{ts_str}.json"
        try:
            _write_json(report_path, report)
        except Exception:  # noqa: BLE001 — best-effort persist
            logger.exception("failed to persist eval report")

        passed, blocking = _evaluate_ship_gate(report)
        status = ShipStatus(
            shipped=passed,
            timestamp=ts,
            swapped_from=baseline,
            swapped_to=config.candidate_model_name,
            candidate_dir=str(candidate_dir),
            blocking_domains=blocking,
            eval_report_path=report_path,
        )
        if passed:
            path = config.llama_swap_config
            status.alias_taken_from = _require_alias_holder(
                path, _load_llama_swap_config(path)
            )
            # The directory moves first, so that llama-swap finds the model at
            # its live path.
            _rename(candidate_dir, config.candidate_live_dir)
            _atomic_swap_llama_swap_config(config, candidate_dir, evaluation)
            swapped = True
    finally:
        if not swapped:
            try:
                _remove_evaluation(config, evaluation)
            except Exception:
                logger.exception("could not undo the evaluation; the next tick will")

    if passed:
        # The candidate has shipped, so nothing may raise from here on. While the
        # evaluation file exists, the next tick does what is missing.
        reloaded = True
        try:
            status.reason = f"reload-via:{_reload_llama_swap(config)}"
        except Exception as exc:
            logger.exception("llama-swap reload failed")
            status.reason = f"config swapped but reload failed: {exc}"
            reloaded = False
        try:
            _append_ship_history(config, status, report)
            if reloaded:
                _evaluation_path(config).unlink()
        except Exception:
            logger.exception("could not record the ship")
    else:
        verdict = report.get("gate_verdict", "no gate_verdict in report")
        logger.warning(
            "ship gate blocked (%s): %d domain(s) did not pass: %s",
            verdict,
            len(blocking),
            blocking,
        )
        status.reason = f"gate-blocked: {verdict}"
        _append_ship_history(config, status, report)
    return status


# ---------------------------------------------------------------------------
# Commands for the export of a tracked llama-swap config
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _settled_history(config: DaemonConfig) -> Iterator[None]:
    """Keep ticks out. Raises unless the ship history is there and up to date.

    A relative or missing directory would look like a host that never shipped.
    """
    directory = config.corrections_dir
    if not directory.is_absolute():
        raise ValueError(f"set {_ENV_CORRECTIONS_DIR} to an absolute path")
    if not directory.is_dir():
        raise ValueError(f"{directory} ({_ENV_CORRECTIONS_DIR}) is not a directory")
    with _only_tick(config) as alone:
        if not alone:
            raise RuntimeError("the daemon is in the middle of a tick; try again later")
        if _evaluation_path(config).exists():
            raise RuntimeError(
                f"{_evaluation_path(config)} shows an unfinished evaluation or ship; "
                "let the daemon finish it with its next tick"
            )
        yield


def carry_ship(config: DaemonConfig, staged: Path) -> str:
    """Apply the ships in force to the config at ``staged``.

    Returns what was done. Raises, with the file unchanged, when the ships
    cannot be read or the model they lead to cannot be served.
    """
    with _settled_history(config):
        text = staged.read_text(encoding="utf-8")
        data = _parse_llama_swap_config(staged, text)
        ships = _read_ships(config)
        if ships is None:
            return (
                f"no ship history in {config.corrections_dir}: nothing has shipped, "
                f"{staged} is unchanged"
            )
        holder = _require_alias_holder(staged, data)
        model = ships.lead_from(holder)
        if model == holder:
            if holder in ships.withdrawn:
                # The spec asks for it now, so the alias is no leftover there.
                _append_history_record(
                    config,
                    {
                        "ts": datetime.now(UTC).isoformat(),
                        "shipped": False,
                        "named_by_spec": holder,
                        "reason": "the exported spec gives the alias to this model",
                    },
                )
            return f"no ship to carry from {holder}: {staged} is unchanged"

        live_dir = config.models_dir / model
        if not (live_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"{model} has shipped, but there is no model in {live_dir} "
                f"({_ENV_MODELS_DIR})"
            )
        _add_entry(
            staged,
            data,
            name=model,
            model_path=_container_path(config, live_dir),
            like=holder,
        )
        _give_shipped_aliases(data, model)
        # The comment at the top says what the file was rendered from.
        heading = itertools.takewhile(
            lambda line: line.startswith("#"), text.splitlines(keepends=True)
        )
        content = "".join(heading).encode("utf-8") + _dump_llama_swap_config(data)
        _replace_file(staged, content)
        return f"carried the ship of {model}: it takes {_SHIPPING_ALIAS} from {holder}"


def withdraw_ship(config: DaemonConfig) -> str:
    """Record that the latest ship in force is withdrawn. Returns what was done."""
    with _settled_history(config):
        ships = _read_ships(config)
        if ships is None or not ships.in_force:
            raise ValueError("no ship is in force, so there is nothing to withdraw")
        taken_from, model = ships.in_force[-1]
        _append_history_record(
            config,
            {
                "ts": datetime.now(UTC).isoformat(),
                "shipped": False,
                "withdrawn": model,
                "reason": f"withdrawn; it had taken the alias from {taken_from}",
            },
        )
        return (
            f"withdrew the ship of {model}, which had taken {_SHIPPING_ALIAS} from "
            f"{taken_from}. The live config is unchanged: export the spec and "
            "recreate the container now"
        )


# ---------------------------------------------------------------------------
# Tick loop
# ---------------------------------------------------------------------------


_shutdown_requested = False


def _handle_shutdown(signum: int, _frame: Any) -> None:
    global _shutdown_requested
    logger.info("correction_loop_daemon: received signal %d; shutting down", signum)
    _shutdown_requested = True


def _log_retrain_status(status: RetrainStatus) -> None:
    if status.spawned:
        logger.info(
            "retrain spawned: pid=%s log=%s dataset=%s output=%s",
            status.pid,
            status.log_path,
            status.dataset_dir,
            status.output_dir,
        )
    else:
        logger.info("retrain not spawned: %s", status.reason)


def _log_ship_status(status: ShipStatus) -> None:
    if status.shipped:
        logger.info(
            "ship SUCCESS: %s → %s (report=%s)",
            status.swapped_from,
            status.swapped_to,
            status.eval_report_path,
        )
    else:
        logger.info(
            "ship blocked: reason=%s blocking=%s",
            status.reason,
            status.blocking_domains,
        )


def tick(config: DaemonConfig) -> None:
    """One iteration of the daemon loop — isolated for unit tests."""
    with _only_tick(config) as alone:
        if not alone:
            logger.info("another tick is running; skipping this one")
        elif _recover_evaluation(config):
            _tick(config)


def _tick(config: DaemonConfig) -> None:
    stats = _read_correction_stats(config.corrections_dir)
    new = _new_corrections(config, stats)
    decision = _evaluate_retrain_gate(new, config)
    lock = _check_retrain_lock(config)

    logger.info(
        "tick @%s total=%d new_per_domain=%s decision=%s reason=%s lock=%s "
        "pid_alive=%s",
        datetime.now(UTC).isoformat(),
        stats.total,
        new.per_target_process,
        decision.should_retrain,
        decision.reason,
        bool(lock),
        lock.get("pid_alive") if lock else None,
    )

    if lock is None:
        # State = idle. Gate fires → start retrain.
        if decision.should_retrain:
            status = _trigger_retrain(config, decision, stats.per_target_process)
            _log_retrain_status(status)
        return

    # Lockfile present.
    if lock.get("pid_alive"):
        # State = training. Nothing to do.
        return

    # State = ready (or crashed).
    output_dir_str = lock.get("output_dir")
    if not output_dir_str:
        logger.warning("lockfile has no output_dir; clearing")
        _clear_lockfile(config)
        return

    output_dir = Path(output_dir_str)
    merged_dir = output_dir / "merged"

    # merged/config.json is written before the weights, so only the marker
    # shows that the checkpoint is whole.
    finished = (output_dir / _MERGE_COMPLETE_NAME).exists()
    _record_run_end(config, lock, finished=finished)
    if not finished:
        # Clear and let the gate re-trigger on the next tick (with fresh data).
        logger.warning(
            "trainer exited without finishing the checkpoint at %s; clearing lock",
            merged_dir,
        )
        _clear_lockfile(config)
        return

    # Apply vLLM compat patches (idempotent).
    patched = _apply_post_merge_patches(merged_dir)
    if not patched:
        logger.error(
            "post-merge patches failed; leaving candidate at %s for manual fix",
            merged_dir,
        )
        _clear_lockfile(config)
        return

    # Ready to ship.
    dataset_dir_str = lock.get("dataset_dir")
    dataset_dir = Path(dataset_dir_str) if dataset_dir_str else None
    ship_status = _trigger_ship(config, merged_dir, dataset_dir)
    _log_ship_status(ship_status)
    if ship_status.retry:
        return
    # Whether or not the ship succeeded, the training cycle is done.
    # A blocked ship is a signal to gather more corrections, not to
    # keep the lockfile around.
    _clear_lockfile(config)


def run_forever(config: DaemonConfig) -> int:
    """Long-running entry point. Returns an exit code on shutdown."""
    logger.info(
        "correction_loop_daemon starting: corrections_dir=%s models_dir=%s "
        "tick=%ss per_domain=%d aggregate=%d auto_retrain=%s auto_ship=%s",
        config.corrections_dir,
        config.models_dir,
        config.tick_seconds,
        config.per_domain_budget,
        config.aggregate_budget,
        config.auto_retrain,
        config.auto_ship,
    )

    signal.signal(signal.SIGINT, _handle_shutdown)
    try:
        signal.signal(signal.SIGTERM, _handle_shutdown)
    except (AttributeError, ValueError):
        # SIGTERM unavailable on Windows in some contexts — ignore.
        pass

    while not _shutdown_requested:
        try:
            tick(config)
        except Exception:
            logger.exception("tick raised; continuing")
        # Chunked sleep so shutdown is responsive.
        for _ in range(max(1, config.tick_seconds)):
            if _shutdown_requested:
                break
            time.sleep(1)

    logger.info("correction_loop_daemon exited cleanly")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="Run one tick and exit — useful for smoke tests and cron.",
    )
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Long-running mode (the default).",
    )
    mode.add_argument(
        "--carry-ship",
        type=Path,
        metavar="STAGED_CONFIG",
        help="Apply the ships in force to an exported config that is not live yet.",
    )
    mode.add_argument(
        "--withdraw-ship",
        action="store_true",
        help="Take back the latest ship in force, from the next export on.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    config = DaemonConfig.from_env()

    if args.withdraw_ship or args.carry_ship is not None:
        try:
            if args.withdraw_ship:
                print(withdraw_ship(config))
            else:
                print(carry_ship(config, args.carry_ship))
        except Exception as exc:  # noqa: BLE001 - the caller stops on any failure
            print(f"FAILED, nothing was changed: {exc}", file=sys.stderr)
            return 1
        return 0

    if args.once:
        tick(config)
        return 0

    # --watch (or default).
    return run_forever(config)


# Re-export the status dataclasses for tests.
__all__ = [
    "CorrectionStats",
    "DaemonConfig",
    "RetrainDecision",
    "RetrainStatus",
    "ShipStatus",
    "main",
    "run_forever",
    "tick",
]


if __name__ == "__main__":
    sys.exit(main())
