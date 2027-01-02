# qontinui-finetune

Fine-tuning existing AI models for GUI element recognition and classification.

> **Where this fits.** Qontinui is a **software factory**: AI agents develop software autonomously and in parallel against a **digital twin of the software-development process**, built on a mathematical model of that process (observation space, transitions, effects, verification credibility — formalised in [`qontinui-research`](https://github.com/qontinui/qontinui-research)) and governed by served policy, gates and evidence. It *started* as model-based GUI automation ([Spinak 2025, *Model-Based GUI Automation*, SoSyM](https://link.springer.com/article/10.1007/s10270-025-01319-9)); that is its origin, not its focus, and [`qontinui`](https://github.com/qontinui/qontinui) is the only repo that still does GUI automation. `qontinui-finetune` comes from that GUI-automation origin: it fine-tunes pre-trained vision models for GUI element detection, with exports meant for `qontinui-runner` and the `qontinui` core library. It is a satellite ML tooling repo, not part of the factory's core; recent activity is dependency maintenance only, so treat it as experimental.


## Overview

This repository focuses on adapting pre-trained computer vision models for GUI element detection and classification. The approach leverages transfer learning to build upon existing models rather than training from scratch.

## Goals

1. **Fine-tune existing models** (YOLO, Detectron2, SAM, etc.) for GUI element detection
2. **Support multiple element types**: buttons, text fields, icons, checkboxes, dropdowns, etc.
3. **Handle various GUI frameworks**: desktop (Qt, WPF, Swing), web, mobile
4. **Achieve high accuracy** with limited training data (hundreds to thousands of examples)
5. **Fast inference** for real-time automation (< 100ms per frame)
6. **Export models** in formats compatible with qontinui-runner

## Target Use Cases

- Detecting standard GUI elements (buttons, text fields, icons)
- Recognizing specific patterns (health bars, mini-maps, status indicators)
- Adapting to new applications with minimal retraining
- Supporting qontinui's existing detection strategies

## Model Candidates for Fine-tuning

### Object Detection Models
- **YOLOv8/v9/v10**: Fast, accurate, well-supported for custom training
- **Faster R-CNN**: Higher accuracy, slower inference
- **EfficientDet**: Good balance of speed and accuracy
- **Detectron2**: Facebook's detection platform with many pre-trained models

### Segmentation Models
- **SAM (Segment Anything)**: Meta's powerful segmentation model
- **Mask R-CNN**: Instance segmentation
- **DeepLabv3+**: Semantic segmentation

### Specialized Models
- **UI-BERT**: Pre-trained on UI screenshots
- **Screen2Vec**: Embeddings for UI elements
- **Vision Transformers (ViT)**: Can be adapted for detection

## Research Prompts

### 1. Model Selection Research

**Prompt for initial research:**
```
Research state-of-the-art object detection models suitable for GUI element detection.
Focus on:

1. Models that can be fine-tuned with limited data (transfer learning)
2. Real-time inference performance (< 100ms per frame)
3. Support for bounding box + classification tasks
4. Available pre-trained weights on similar domains
5. Active maintenance and community support
6. Export formats (ONNX, TensorRT, CoreML, etc.)

Compare the following models:
- YOLOv8/v9/v10 (Ultralytics)
- Detectron2 (Facebook)
- EfficientDet
- Faster R-CNN
- SAM (Segment Anything Model)

For each model, provide:
- Architecture overview
- Pre-trained weights available
- Fine-tuning requirements (data, compute)
- Inference speed benchmarks
- Export/deployment options
- Integration complexity
- License considerations

Prioritize models that work well with:
- Small objects (icons, checkboxes)
- Cluttered scenes (complex UIs)
- Variable resolutions
- Limited training data
```

### 2. Dataset Creation Strategy

**Prompt:**
```
Design a dataset creation strategy for GUI element detection training. Consider:

1. Data sources:
   - Synthetic UI generation
   - Screenshot scraping with auto-labeling
   - Existing datasets (Rico, CLAY, UIBert)
   - Game-specific screenshots (for gaming automation)
   - Manual annotation tools

2. Annotation format:
   - Bounding boxes with element type labels
   - Hierarchical classifications (element type, subtype, state)
   - Additional attributes (text content, icons, states)
   - Compatibility with COCO, YOLO, Pascal VOC formats

3. Data augmentation:
   - Resolution changes
   - Color/brightness variations
   - Rotation and scaling
   - Occlusion simulation
   - Background variations

4. Quality assurance:
   - Annotation validation
   - Inter-annotator agreement
   - Edge case coverage
   - Balance across element types

Provide specific recommendations for:
- Minimum dataset size per element type
- Train/val/test splits
- Handling class imbalance
- Incremental dataset growth
```

### 3. Fine-tuning Pipeline Design

**Prompt:**
```
Design a complete fine-tuning pipeline for GUI element detection:

1. Data preprocessing:
   - Image normalization
   - Resizing strategies
   - Annotation format conversion
   - Data validation

2. Training configuration:
   - Learning rate schedules
   - Batch sizes for different GPUs
   - Augmentation strategies
   - Loss functions
   - Regularization techniques

3. Monitoring and evaluation:
   - Metrics (mAP, precision, recall, F1)
   - Validation strategies
   - Early stopping criteria
   - Model checkpointing

4. Hyperparameter optimization:
   - Grid search vs random search
   - Learning rate tuning
   - Architecture variations
   - Data augmentation parameters

5. Model export and optimization:
   - ONNX conversion
   - TensorRT optimization
   - Quantization (INT8, FP16)
   - Model pruning

Provide code structure and best practices.
```

### 4. Open Source Repository Research

**Prompt:**
```
Find and analyze open source repositories for GUI/UI element detection:

Search for repositories that:
1. Fine-tune object detection models on UI/GUI datasets
2. Provide annotation tools for GUI elements
3. Implement UI understanding models
4. Include pre-trained models for screen understanding
5. Offer deployment pipelines for CV models

Key repositories to research:
- Ultralytics YOLOv8 (object detection)
- Detectron2 (Facebook's detection platform)
- MMDetection (OpenMMLab toolkit)
- Screen Recognition (UI automation projects)
- Rico/CLAY dataset implementations
- UI-BERT and similar UI understanding models

For each repository:
- URL and description
- Relevance to GUI detection
- Code quality and documentation
- Reusable components
- License
- Active maintenance status
- Integration potential with qontinui

Prioritize repositories with:
- Clean, modular code
- Good documentation
- Training scripts
- Inference examples
- Model zoo with pre-trained weights
```

### 5. Integration with Qontinui

**Prompt:**
```
Design the integration between fine-tuned models and qontinui-runner:

1. Model format and export:
   - ONNX for cross-platform compatibility
   - TensorRT for GPU optimization
   - CoreML for macOS
   - OpenVINO for Intel CPUs

2. Inference API:
   - Input: screenshot (numpy array or PIL Image)
   - Output: List of detections (bbox, class, confidence)
   - Batch processing support
   - GPU/CPU fallback

3. Configuration:
   - Model selection (multiple models for different tasks)
   - Confidence thresholds
   - NMS parameters
   - Input preprocessing

4. Performance optimization:
   - Model caching
   - Batch inference
   - Async processing
   - Memory management

5. Fallback strategies:
   - Combine ML detection with traditional CV
   - Multi-model ensembles
   - Confidence-based switching

Provide Python interface design and usage examples.
```

## Repository Structure

```
qontinui-finetune/
├── README.md                          # This file
├── RESEARCH.md                        # Research findings and decisions
├── docs/
│   ├── model-selection.md            # Model comparison and selection
│   ├── dataset-creation.md           # Dataset strategy
│   ├── training-guide.md             # Training workflow
│   └── deployment.md                 # Export and deployment
├── data/
│   ├── datasets/                     # Training datasets
│   │   ├── gui-elements/            # General GUI elements
│   │   ├── game-ui/                 # Game-specific UI
│   │   └── web-ui/                  # Web application UI
│   ├── annotations/                  # Annotation files
│   └── README.md                     # Dataset documentation
├── models/
│   ├── yolov8/                      # YOLO fine-tuning
│   ├── detectron2/                  # Detectron2 fine-tuning
│   ├── sam/                         # SAM fine-tuning
│   └── configs/                     # Model configurations
├── scripts/
│   ├── prepare_dataset.py           # Dataset preparation
│   ├── train.py                     # Training script
│   ├── evaluate.py                  # Evaluation script
│   ├── export.py                    # Model export (ONNX, etc.)
│   └── inference.py                 # Inference testing
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Dataset analysis
│   ├── 02_training.ipynb            # Training experiments
│   └── 03_evaluation.ipynb          # Results analysis
├── reference/                        # Cloned reference repos
│   └── README.md                    # Reference repo list
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.12 to 3.14 (not 3.14.1)
- Poetry 2.4+ (older releases ignore the release-age setting in `poetry.toml`)
- CUDA 11.8+ (for GPU training)
- 16GB+ RAM
- 8GB+ VRAM (for training)

### Installation

```bash
# Install the package and the dev group (pytest, ruff, mypy, pre-commit)
# into a Poetry-managed virtual environment. The path dependencies expect
# sibling checkouts of qontinui, qontinui-train, qontinui-schemas and
# multistate (which qontinui depends on).
poetry install
```

`requirements.txt` stays for now: some scripts import packages it lists that
`pyproject.toml` does not declare yet (onnx, onnxruntime, seaborn). Install
them into the same environment with `poetry run pip install -r requirements.txt`
when you need those scripts.

### Quick Start

1. **Prepare dataset**:
```bash
python scripts/prepare_dataset.py --source data/raw --output data/processed
```

2. **Train model**:
```bash
python scripts/train.py --model yolov8 --data data/processed --epochs 100
```

3. **Evaluate**:
```bash
python scripts/evaluate.py --model models/best.pt --data data/processed/val
```

4. **Export for deployment**:
```bash
python scripts/export.py --model models/best.pt --format onnx
```

## Dataset Requirements

### Element Types to Detect

Based on qontinui's existing strategies:

1. **Interactive Elements**:
   - Buttons (standard, icon, toggle)
   - Text fields (input, search, password)
   - Checkboxes
   - Radio buttons
   - Dropdowns/Select menus
   - Sliders
   - Switches/Toggles

2. **Display Elements**:
   - Labels/Text
   - Images
   - Icons
   - Progress bars
   - Status indicators

3. **Container Elements**:
   - Panels/Cards
   - Tabs
   - Menus
   - Dialogs/Modals
   - Tooltips

4. **Game-Specific**:
   - Health/Mana bars
   - Mini-maps
   - Inventory slots
   - Action bars
   - Chat windows

### Minimum Dataset Sizes

- **Initial training**: 500-1000 examples per element type
- **Production quality**: 2000-5000 examples per element type
- **Validation set**: 20% of training data
- **Test set**: 10% of total data

## Performance Targets

- **Accuracy**: mAP@0.5 > 0.90 for common elements
- **Speed**: < 50ms inference time (1080Ti or better)
- **Model size**: < 100MB for deployment
- **Confidence**: > 0.85 for production use

## Contributing

1. Follow existing code structure
2. Document all experiments in notebooks
3. Update RESEARCH.md with findings
4. Add tests for new functionality
5. Follow Python best practices (PEP 8, type hints)

## VGA correction-loop daemon

`scripts/correction_loop_daemon.py` (also importable as
`python -m qontinui_finetune.correction_loop_daemon`) watches the VGA
correction log, retrains the grounding model when the per-domain budget
trips, runs shadow evaluation against the baseline, and atomically swaps
the llama-swap config when the evaluation report says its gate passed.

### Running

- One tick (smoke test / cron): `python scripts/correction_loop_daemon.py --once`
- Long-running: `python -m qontinui_finetune.correction_loop_daemon --watch`
- Keep a ship across a config export, or roll one back: see "Exporting the
  llama-swap config" below.

The default tick interval is 300s. Both the retrain and ship side-effects
are off by default — the daemon only logs intent until the flags are set.

### Environment flags

| Variable | Default | Effect |
|---|---|---|
| `QONTINUI_VGA_CORRECTIONS_DIR` | `datasets/vga-corrections` | Source correction log dir |
| `QONTINUI_VGA_MODELS_DIR` | `D:/qontinui-root/models` (Win) / `/data/qontinui-root/models` | Where merged models live (bind-mounted into llama-swap as `/models`) |
| `QONTINUI_VGA_RETRAIN_PER_DOMAIN_BUDGET` | `200` | Any one `target_process` with this many new corrections triggers retrain |
| `QONTINUI_VGA_RETRAIN_AGGREGATE_BUDGET` | `500` | New corrections across all domains triggering retrain |
| `QONTINUI_VGA_AUTO_RETRAIN` | `false` | Set to `1`/`true` to spawn real trainer subprocesses |
| `QONTINUI_VGA_AUTO_SHIP` | `false` | Set to `1`/`true` to serve and evaluate the candidate and, if its gate passes, ship it |
| `QONTINUI_VGA_TICK_SECONDS` | `300` | Tick interval in watch mode |
| `QONTINUI_PG_URL` | – | Postgres URL for shadow-eval; required when `AUTO_SHIP=1` |
| `QONTINUI_VGA_BASELINE_MODEL` | the entry that holds the `qontinui-grounding` alias in the llama-swap config | Model the candidate must beat, read once at the start of each evaluation. The evaluation compares logged calls, so when you set this, name the model that answers clients |
| `QONTINUI_VGA_CANDIDATE_VERSION` | `v6` | Suffix appended to `qontinui-grounding-` |
| `QONTINUI_VGA_API_BASE` | `http://localhost:8100/v1` | llama-swap OpenAI-compat endpoint |
| `QONTINUI_VGA_LLAMA_SWAP_CONTAINER` | `llama-swap-llama-swap-1` | Container name for reload (docker restart) |
| `QONTINUI_VGA_LLAMA_SWAP_CONFIG` | `D:/qontinui-root/.deploy/llama-swap/config.yaml` (Win) / `/opt/qontinui-root/qontinui/docker/llama-swap/config.yaml` | The config.yaml that the llama-swap container mounts |

### Lifecycle

The daemon is a simple 3-state machine keyed off `.retrain.lock`. Only one tick
runs at a time; another that starts meanwhile does nothing.

1. **idle** — no lockfile. Gate check runs each tick. When the §13 trigger fires
   (per-domain ≥200 OR aggregate ≥500) and `QONTINUI_VGA_AUTO_RETRAIN=1`, the
   daemon runs the exporter synchronously, spawns the trainer as a detached
   subprocess, and writes `.retrain.lock` with the PID + output dir + log path.

   Only corrections that the last finished run did not have count, and private
   ones never do. `.last-run.json` holds what that run had. A run that ends
   without a checkpoint is repeated; after three of those in a row the daemon
   waits for new corrections.

2. **training** — lockfile present, PID alive. Nothing to do. (Training takes
   ~5h on an RTX 5090 for the default 600-step, 1-epoch LoRA.) Killing the
   daemon does NOT kill the trainer: the subprocess is spawned with
   `DETACHED_PROCESS` (Windows) / `start_new_session=True` (Unix).

3. **ready** — lockfile present, PID dead. The trainer writes `MERGE_COMPLETE`
   in its output directory once the merged checkpoint is whole. Without it the
   daemon clears the lock and ships nothing. With it, the daemon applies the
   `patch_merged_for_vllm.py` compat patches to the merged checkpoint. If
   `QONTINUI_VGA_AUTO_SHIP=1`, the candidate is evaluated and, if its gate
   passes, shipped, as described below.

### Run directories

Each run trains in `<models_dir>/<candidate-model>-candidate-<timestamp>/`. The
trainer resumes from any checkpoint in its output directory, so sharing one
would carry over what an earlier run was trained on.

Starting a run deletes earlier run directories of the same candidate model that
contain `MERGE_COMPLETE`. It keeps the newest of them and any that the llama-swap
config mentions, and deletes nothing when that config cannot be read. Directories
of runs that never finished are left for you to delete.

### Serving the candidate for its evaluation

Shadow-eval asks llama-swap for the candidate by name. The daemon adds an entry
called `<candidate-model>` for it and takes it out again, so nobody has to edit
the config. The entry is a copy of the baseline's entry with this run's
checkpoint and no aliases, so both models run with the same settings. It
replaces an entry you added under that name until the evaluation ends.

What one evaluation does:

1. Save the config as it was in `.evaluation.json`, next to the lockfile.
2. Add the entry and restart llama-swap.
3. Wait until llama-swap serves this run's checkpoint and the model answers.
   Loading may take `healthCheckTimeout` from the config.
4. Run shadow-eval.
5. If the gate passes, move `merged/` to `<models_dir>/<candidate-model>`, point
   the entry at it and give it the aliases `qontinui-grounding` and
   `grounding-<version>`. Otherwise put the config back byte for byte; if you
   edited it meanwhile, your edit stays and only the entry goes.
6. Restart llama-swap again.

**This interrupts production.** Both restarts unload every model and cut off
running requests, and during the evaluation the two grounding models take turns
with whatever else llama-swap serves. Ticks run around the clock, so switch on
`QONTINUI_VGA_AUTO_SHIP` only where that is acceptable.

An evaluation that could not be carried out, for example because the candidate
did not load, is tried three times, one tick apart. While the database does not
answer or docker does not know the container, the candidate waits. What waiting
cannot change is refused at once, before llama-swap is touched: missing training
files, a config the candidate does not fit in or in which no entry holds
`qontinui-grounding`, or a name that is in use. A candidate that fails the gate is
not tried again.

If the daemon is stopped during an evaluation, `.evaluation.json` stays behind and
the next tick uses it to put things right, whatever the flags say. Do not delete
it. Until that has worked, the daemon does nothing else and logs the error on
every tick. The cause is a failing `docker restart`, a config that someone made
unreadable, or a ship history that cannot be written.

On Windows the checkpoint is renamed while the container has it mounted. The tests
do not cover that, so watch the first ship there.

A candidate name can ship only once. While `<models_dir>/<candidate-model>`
exists, the daemon neither retrains nor ships, and logs that
`QONTINUI_VGA_CANDIDATE_VERSION` must be raised.

### Exporting the llama-swap config

On a host whose config is exported from the qontinui-stack repository, a ship is
host state: it needs no pull request there. The export step must run `--carry-ship`
on the exported file before it replaces the live one. In Git Bash:

```bash
QONTINUI_VGA_CORRECTIONS_DIR=<the daemon's corrections dir, absolute> \
QONTINUI_VGA_MODELS_DIR=D:/qontinui-root/models \
  python D:/qontinui-root/qontinui-finetune/scripts/correction_loop_daemon.py \
  --carry-ship "$STAGE/config.yaml"
```

It starts at the model that holds `qontinui-grounding` in that file and follows the
recorded ships. If they lead to another model, it adds that model's entry, a copy of
the holder's, and moves the aliases to it. The comment at the top of the file stays;
the others are lost. If no ship starts at that holder, the spec wins and the file
does not change. So a spec that names a new holder replaces what has shipped.

Exit code 0 means the file is ready to go live now, and one line on stdout says what
was done. Replace the live file at once: the command keeps the daemon out only while
it runs, and the export undoes a ship that lands in between.

The ships in force form one chain. When a ship took the alias from a model that is
not at the end of it, the alias had been moved back on the host, or a spec had named
that model. The ships after that model no longer count; if it is not in the chain,
none of the earlier ships do, even when an older spec is exported again.

On any other exit code the file is unchanged, stderr says why, and the export must
stop. Exit code 1 means for example that:

- `QONTINUI_VGA_CORRECTIONS_DIR` is not set to an absolute path of a directory. A
  directory without a `.ship-history.jsonl` is a host where nothing has shipped.
- The history cannot be read. The message names the line; repair it as described
  under "Ship history".
- The model is not in `<models_dir>/<model>`.
- No entry in the file holds `qontinui-grounding`, the holder's entry cannot be
  copied, or another entry already uses one of the shipped model's names.
- A tick is running or an evaluation is unfinished. Run the export again later.

Python needs PyYAML.

To **roll back a ship**, run the same command with `--withdraw-ship` instead of
`--carry-ship <file>`, then export the spec and recreate the container at once. It
takes back the latest ship still in force: after v5 → v6 → v7, one withdrawal returns
to v6 and a second to the spec. It changes only the history, never the live config,
and exits with 1 when no ship is in force. Until the export, the live alias stays on
the withdrawn model. The daemon then lets a finished candidate wait, and records
`export the spec first` once. A candidate also waits while the ship history cannot be
read. The withdrawn model's directory stays, so the next run needs a new
`QONTINUI_VGA_CANDIDATE_VERSION`.

### Ship gate

`qontinui_train.evaluation.shadow_eval` owns the gate rule. The daemon ships
only when the report's `overall_gate_pass` is true and applies no threshold of
its own.

The daemon gives the evaluation the correction log directory and the
`vlm_train.jsonl` and `vlm_val.jsonl` the candidate was trained on, so that
corrections the candidate has already seen do not count. It finds those files
through `dataset_dir` in the lockfile. Keep that directory until the candidate
has been evaluated: the candidate is not shipped if either file is missing or
`vlm_train.jsonl` is empty.

The exporter holds out 20% of each domain's corrections as the test split, 70%
are trained on and 10% are the validation split. The gate needs 20 corrections
that the candidate has not seen in every domain it judges. So a domain that
triggered a run alone has about twice what it needs, and any other domain with
logged calls needs about 100 corrections before a candidate can pass.

### Lockfile

`.retrain.lock` JSON blob has: `pid`, `started_at`, `reason`, `output_dir`,
`log_path`, `dataset_dir`, `candidate_model`, `correction_counts`, `status`,
`evaluation_attempts` once an evaluation was tried, and `waiting_reason` once the
candidate had to wait for an export or a repair of the ship history. To clear a
stale lock (for example, if the daemon crashed mid-retrain and the trainer also
died):

```bash
rm datasets/vga-corrections/.retrain.lock
```

The daemon will re-evaluate the gate on the next tick.

### Ship history

With `QONTINUI_VGA_AUTO_SHIP=1`, every ship decision — pass or block — appends
one JSON line to `datasets/vga-corrections/.ship-history.jsonl`. Keep this file:
the export step reads it. Each record of a decision has:

```json
{
  "ts": "2026-04-21T19:10:22.481+00:00",
  "shipped": true,
  "swapped_from": "qontinui-grounding-v5",
  "swapped_to": "qontinui-grounding-v6",
  "alias_taken_from": "qontinui-grounding-v5",
  "candidate_dir": "/data/qontinui-root/models/qontinui-grounding-v6-candidate-20260421T140102Z/merged",
  "blocking_domains": [],
  "reason": "reload-via:docker restart llama-swap-llama-swap-1",
  "eval_report_path": "datasets/vga-corrections/logs/shadow-eval-20260421T191020Z.json",
  "report": { "candidate_model": "...", "overall_gate_pass": true, "gate_verdict": "passed", "per_domain_results": {...} }
}
```

`swapped_from` is the baseline. It can be `null` when the candidate was refused
before its evaluation was planned and `QONTINUI_VGA_BASELINE_MODEL` is not set.
`alias_taken_from` is the entry that had the `qontinui-grounding` alias before a
ship. `candidate_dir` is where the run left the checkpoint; a ship moves it from
there.

When the gate blocks, `reason` is `gate-blocked: failed` or
`gate-blocked: not_enough_evidence`, and `blocking_domains` lists each domain
that did not pass with its `delta_pp`, which is `null` when the domain had no
corrected rows to score. Each domain's `gate_failures` in `report` says why.
When the candidate could not be measured, `reason` says what went wrong and
there is no `report`.

Two other records have only `ts`, `shipped` (false), `reason` and one more field.
`withdrawn` names the model whose ship `--withdraw-ship` took back. `named_by_spec`
names a withdrawn model that an exported spec gives the alias to, which makes it an
ordinary holder again.

`--carry-ship`, `--withdraw-ship` and the next evaluation stop at a line they cannot
use and name it. Repair that line; do not delete the file:

- A crash can cut a line off. If the complete record follows it, delete the cut-off
  line. Otherwise complete it.
- A ship recorded by an older daemon has no `alias_taken_from`. Add it, with the name
  of the model that held `qontinui-grounding` before that ship.

Inspect with `jq`:

```bash
tail -20 datasets/vga-corrections/.ship-history.jsonl | jq -c \
  '{ts, shipped, reason, blocking: (.blocking_domains|length)}'
```

### llama-swap reload mechanism

The image starts llama-swap without `--watch-config`, so it does not notice a
changed config file. The daemon therefore runs `docker restart` of the
llama-swap container each time it changes the config: twice per evaluation.

## License

Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE) for full terms.

## Related Projects

- [qontinui-runner](../qontinui-runner): The main automation engine
- [qontinui-train](../qontinui-train): Training models from scratch
- [qontinui-web](../qontinui-web): Web interface for management
