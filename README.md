# DeskCheck

DeskCheck compares two photographs of the same desk and reports which target objects were added, removed or moved.

## Run the E0 application

Place A's released `best.pt` in `artifacts/`. The UI, single-pair CLI and batch runner use A's `YoloDetector` through `ComparisonService.for_real`. The E0 application settings and checkpoint digest are in `configs/app.json`. Follow the [real-model instructions](docs/REAL_MODEL_INTEGRATION.md) for setup, commands and real-photo verification, or the [batch instructions](docs/REAL_BATCH_EVALUATION.md) for evaluation manifests.

Both launchers default to the synthetic demo. `--real` additionally requires `artifacts/best.pt`, exports `DESKCHECK_REAL_CONFIG` as the absolute path of `configs/app.json` for that process only, and asks the setup checker to validate the real config. If the checkpoint is missing or the check fails, it stops instead of falling back to the synthetic demo.

### Start the real model with the launcher

1. Install the UI and vision extras in the project environment:
   ```bash
   python -m pip install -e ".[ui,vision]"
   ```
2. Put A's released `best.pt` in `artifacts/` (the location used by `configs/app.json`).
3. Run the setup checker with the real config:
   ```bash
   # macOS/Linux
   ./.venv/bin/python -B scripts/check_c_setup.py --profile ui --real-config configs/app.json
   ```
   ```powershell
   # Windows PowerShell
   .\.venv\Scripts\python.exe -B scripts/check_c_setup.py --profile ui --real-config configs/app.json
   ```
4. Start the launcher in real mode:
   ```bash
   # macOS/Linux
   bash "Start Jerry-C.sh" --real
   ```
   ```bat
   rem Windows Command Prompt
   "Start Jerry-C.cmd" --real
   ```
   ```powershell
   # Windows PowerShell
   & ".\Start Jerry-C.cmd" --real
   ```

Double-clicking `Start Jerry-C.cmd` or running `Start Jerry-C.sh` without `--real` keeps the synthetic demo. The checker's `--real-config` validates config/checkpoint hashes only; it does not run inference. Set `DESKCHECK_PORT` to serve another port (integer 1-65535).

### Manual real-model start (without the launcher)

```bash
DESKCHECK_REAL_CONFIG="$PWD/configs/app.json" python -m streamlit run app/streamlit_app.py
```

```powershell
$env:DESKCHECK_REAL_CONFIG = (Resolve-Path configs/app.json).Path
python -m streamlit run app/streamlit_app.py
```

The [Part C report draft](docs/C_INDIVIDUAL_REPORT_DRAFT.md) brings together the verified application results, the resolution experiment and its limitations.

## Setup
Python 3.11+. From repository root:
```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
```
The `dev` extra includes Streamlit for UI tests. No vision dependency or model is
needed for the synthetic demo. Do not install/download a model to satisfy a setup
check. For the tested Windows/Python 3.12 constraints and release procedure, see
[C source release](docs/C_SOURCE_RELEASE.md).

## Run and diagnose

On macOS/Linux, from the repository root:

```bash
./.venv/bin/python -B scripts/check_c_setup.py --profile ui --port 8503
./.venv/bin/python -B scripts/run_c_demo.py --output runs/demo-NEW-NAME
bash "Start Jerry-C.sh"
```

Then open `http://127.0.0.1:8503`. The launcher checks setup and port availability
first. Set `DESKCHECK_PORT` to use another port, or add `--real` after placing
`artifacts/best.pt` to start the local model instead of the synthetic demo. Keep
its terminal running; Ctrl+C stops the local server. If the port is occupied,
inspect the existing UI/service; the checker does not terminate it.

On Windows, from the repository root:

```powershell
.\.venv\Scripts\python.exe -B scripts/check_c_setup.py --profile ui --port 8503
.\.venv\Scripts\python.exe -B scripts/run_c_demo.py --output runs/demo-NEW-NAME
```

Then double-click `Start Jerry-C.cmd` and open `http://127.0.0.1:8503`.
The launcher checks setup and port availability first. Keep its window running;
Ctrl+C stops the local server. A connection error after stopping it requires a
new launch. If the port is occupied, inspect the existing UI/service; the checker
does not terminate it. JSON diagnostics are available with `--json`. For the real
model, place `artifacts/best.pt` and run `"Start Jerry-C.cmd" --real` from a
terminal; double-clicking passes no argument and starts the synthetic demo.

Images and the table share pair-local `object-N` correspondence labels; PNGs and
the table show selected detection confidence. JSON retains original oriented
pixel boxes, IDs and confidence. CSV keeps the B event fields and flattened boxes.
The serializer rejects contradictory retained-detection/event evidence before
rendering or export. Legacy event-only results remain supported, with unknown
confidence displayed as empty rather than invented.

`--real-config <path>` on the checker validates config/checkpoint hashes only.
It never loads a model, certifies its runtime, or substitutes synthetic output.
Post-B-filter diagnostic arrays are **not detector AP input**; A defines the
detector-level evaluation boundary. The additive result extension still needs
A/B review. B's batch `predictions.json` contains event records only.

Detector mAP runs on an isolated copy of the dataset, so backend validation can
never modify the original images:

```powershell
.\.venv\Scripts\python.exe -B scripts/evaluate_detector_map.py --weights <best.pt> `
    --dataset-yaml <dataset.yaml> --split val `
    --output artifacts/detector_map_val.json --copy-dir artifacts/dataset_copy_val
```

The report records mAP50, mAP50-95, per-class AP50/AP50-95, the split, the
backend name/version, the SHA-256 of the weights and dataset YAML, and a UTC
timestamp. `--split test` is the held-out final run and is refused unless
`--confirm-final-test` is passed; run it once, after the configuration is frozen.

Build and verify a C source archive from a clean, committed `Jerry-C` or
`feat/c-e0-detector-integration` checkout. These are the branches accepted by
the [packager's branch guard](https://github.com/moli0516/COMP4423_G1_Project/blob/429e27a79c3d78f60f1ababe141c02f14fc6bb63/scripts/package_c_release.py#L89-L94):

```powershell
.\.venv\Scripts\python.exe -B scripts/package_c_release.py --output runs/C_Source_NEW.zip
.\.venv\Scripts\python.exe -B scripts/package_c_release.py --verify runs/C_Source_NEW.zip
```

This archive excludes data, weights, environments and individual reports. It is
marked `C_SOURCE_ONLY`, **not a complete Canvas submission**. See
[contribution evidence](docs/C_CONTRIBUTION_EVIDENCE.md) for factual code/evidence
pointers; each student writes and verifies their own report.

## Evaluation manifests

The evaluation runner consumes a manifest, not A's raw annotations. Build one
split's manifest from the released pairs plus `splits.json`. Split membership
comes from `splits.json`; only that split's pairs are read, validated and
emitted, so other splits are never touched. Images are never opened or decoded;
a selected pair's paths are only checked for existence:

```powershell
.\.venv\Scripts\python.exe -B scripts/prepare_eval_manifest.py --pairs data/formal_photos/pairs.jsonl `
    --splits data/formal_photos/splits.json --split val --dataset-release <release-name> `
    --output artifacts/eval_manifest_val.json
```

`--split` accepts `val` or `test` only. `--dataset-release` must match the
`dataset_release` recorded in `splits.json`, and an empty split is refused.
`--output` must be a new file; an existing path is refused. Image paths are
written relative to the manifest, so the manifest and photos stay portable and
the same input yields identical bytes. Nothing is published unless the runner's
own `load_manifest` accepts the staged file. Build the test manifest the same
way with `--split test`, once, after the configuration is frozen.

## Ownership

- A owns data capture, audit, split and export, the detector, the shared trainer and the E0 baseline.
- B owns filtering, matching, change rules and evaluation.
- C owns application configuration, the comparison service, visualization, UI, CLI, release packaging and the 640/960 resolution experiment using A's trainer. [C's experiment protocol](docs/C_E2_RESOLUTION_PROTOCOL.md)

All members help collect/review data and write their own reports.

## Design
One class per snake_case.py file; PascalCase class names. Domain types are shared contracts. Match same-class objects before checking movement. Train/fine-tune a deep detector; pretrained inference alone is insufficient. See docs/implementation_plan.md.

## Data and rules
The class order is bottle, cup, keyboard, mouse, book, scissors. B reports movement when the center displacement divided by the oriented image diagonal exceeds 0.02152951369355096. Preserve capture-group splits for training and evaluation.

## Git

Status as of 2026-12-02 (after PR #24 merged):

- [PR #1](https://github.com/moli0516/COMP4423_G1_Project/pull/1): B object matcher, merged.
- [PR #2](https://github.com/moli0516/COMP4423_G1_Project/pull/2): change analyzer classifies object changes by normalized displacement, merged.
- [PR #3](https://github.com/moli0516/COMP4423_G1_Project/pull/3): detection filter and change pipeline, merged.
- [PR #4](https://github.com/moli0516/COMP4423_G1_Project/pull/4): event evaluator, merged.
- [PR #5](https://github.com/moli0516/COMP4423_G1_Project/pull/5): no-change evaluator, merged.
- [PR #6](https://github.com/moli0516/COMP4423_G1_Project/pull/6): injectable evaluation runner with JSON outputs, merged.
- [PR #7](https://github.com/moli0516/COMP4423_G1_Project/pull/7): A2 reuse handoff, merged.
- [PR #9](https://github.com/moli0516/COMP4423_G1_Project/pull/9) (Jerry-C): original Part C application, merged.
- [PR #10](https://github.com/moli0516/COMP4423_G1_Project/pull/10): E0 detector/trainer integration across UI, CLI and batch, merged.
- [PR #12](https://github.com/moli0516/COMP4423_G1_Project/pull/12): isolated detector mAP evaluator, merged.
- [PR #13](https://github.com/moli0516/COMP4423_G1_Project/pull/13): split-specific evaluation manifests, merged.
- [PR #14](https://github.com/moli0516/COMP4423_G1_Project/pull/14): read-only evaluation error analysis, merged.
- [PR #15](https://github.com/moli0516/COMP4423_G1_Project/pull/15): README branch and PR status refresh, merged.
- [PR #16](https://github.com/moli0516/COMP4423_G1_Project/pull/16): checkpoint verification bound to model loading, merged.
- [PR #17](https://github.com/moli0516/COMP4423_G1_Project/pull/17): read-only dataset split report and leakage check, merged.
- [PR #18](https://github.com/moli0516/COMP4423_G1_Project/pull/18): COCO baseline compared against E0 on the val split, merged.
- [PR #19](https://github.com/moli0516/COMP4423_G1_Project/pull/19): run provenance, failure records and manifest source hashes, merged.
- [PR #20](https://github.com/moli0516/COMP4423_G1_Project/pull/20): pilot tau evidence and real-model smoke/parity checklist, merged.
- [PR #21](https://github.com/moli0516/COMP4423_G1_Project/pull/21): final smoke gates clarified against existing evidence, merged.
- [PR #22](https://github.com/moli0516/COMP4423_G1_Project/pull/22): batch guide and report evidence aligned with the provenance review, merged.
- [PR #24](https://github.com/moli0516/COMP4423_G1_Project/pull/24): `--confirm-final-test` required for test manifests, merged.
- [PR #8](https://github.com/moli0516/COMP4423_G1_Project/pull/8): A's work, still open; no longer conflicts with main as of 2026-12-02.
- [PR #23](https://github.com/moli0516/COMP4423_G1_Project/pull/23): dataset YAML hash read from training artifacts, merged into PR #8's branch (`feat/a-catchup-contracts`) and not in main; it lands with #8.
- [PR #11](https://github.com/moli0516/COMP4423_G1_Project/pull/11): E1 experimental draft, not for merge.

For current status and newer PRs, see the [GitHub pull request list](https://github.com/moli0516/COMP4423_G1_Project/pulls).

Use the updated main as the base for new integration work. A merged PR is
not evidence of final runtime acceptance or held-out evaluation. Keep the
weights, photo releases and per-run outputs outside Git.
