# Jerry-C: Real Batch Evaluation (C-owned integration)

The batch CLI constructs the same real comparison service as the UI and single-pair CLI. It passes that service to B's `EvaluationRunner`. The detector receives only canonical RGB frames. Annotations and no-change eligibility go to the evaluator.

## Inputs

Run this batch command from a Git checkout with the `git` executable available
on `PATH`. The CLI records the source revision and working-tree status; it records
dirty paths rather than requiring a clean checkout. A standalone extracted C
source ZIP has no Git metadata and is not supported by this batch command.
The archive's setup, UI and demo workflow is documented separately in
[C source release and local setup](C_SOURCE_RELEASE.md).

Pass three explicit paths from the checkout root:

```powershell
.\.venv\Scripts\python.exe -B scripts/evaluate_real_pairs.py `
  --config configs/app.json `
  --manifest "C:\private\deskcheck\val_pairs_reviewed.json" `
  --output "runs\real-evaluation-unique-name"
```

- `--config` points to a **real, locally existing** checkpoint and SHA-256,
  the frozen class mapping, model identity and threshold. See
  [REAL_MODEL_INTEGRATION.md](REAL_MODEL_INTEGRATION.md).
- `--manifest` is a reviewed B-event manifest, containing a complete pair inventory,
  exact pair-keyed ground-truth events and a list of independently captured
  no-change controls. The schema below is a **C integration transport format**;
  it is not A's native `pairs.jsonl`. Use the validation helper below for A’s native v1 annotations.
- `--output` must be a **new** directory. No existing result is replaced.

Minimal shape (illustrative only; **do not use this as real gold or approved τ**):

```json
{
  "schema_version": "1.0",
  "dataset_release": "REPLACE_WITH_FROZEN_RELEASE_ID",
  "split": "val",
  "pairs": [
    {
      "pair_id": "p0001",
      "before_path": "data/p0001_before.png",
      "after_path": "data/p0001_after.png"
    }
  ],
  "ground_truth": {
    "p0001": [
      {
        "class_id": 0,
        "status": "moved",
        "before_box": [100, 100, 160, 240],
        "after_box": [180, 100, 240, 240]
      }
    ]
  },
  "eligible_no_change_pair_ids": []
}
```

Relative image paths are resolved against the manifest file's directory,
not the process's current working directory. The manifest must declare
`split` explicitly as `val` or `test`. Use the team's frozen split for a formal run. Missing/duplicate
pairs, mismatched truth inventory, missing files, missing checkpoint and
nonfinite JSON values all cause failure without a substitute result.

## Outputs and provenance

On success this C batch command creates **exactly five files**:

- `predictions.json`: one record list per pair, from `ComparisonService`.
- `ground_truth.json`: a snapshot of the reviewed event truth used for scoring.
- `image_detections.json`: the before/after detection arrays retained by B's
  per-class filter, grouped by pair. These are diagnostic evidence after B's
  filtering, not detector-level metric inputs.
- `metrics.json`: B's event-level and no-change metrics **only**;
  detector-level AP requires separate evaluation before B's per-class filter.
- `run_metadata.json`: run identity and timestamps, pair inventory and image
  hashes, explicit eligible controls, evaluation protocol, metric roles, rerun
  links and provenance.

The five-file contract applies to C's `ComparisonService`, which supplies both
detection arrays. Other `EvaluationRunner` integrations that supply only event
records omit `image_detections.json`.

The metadata's `provenance` object records `split`, `dataset_release`, config,
checkpoint and manifest SHA-256, model origin, rules version, thresholds, source
revision and dirty paths, Python/package versions and the command. Current
manifest preparation also supplies `source_annotations_sha256` and
`source_split_manifest_sha256` together. Older manifests without those fields
remain accepted; their provenance records both values as `null`. The batch loader
hashes each selected image, and the runner checks those hashes before and after
each comparison.

The primary event metric is `change_only_macro_f1`. Existing `macro_f1`,
`per_status` and no-change `false_alarm_rate` fields remain available.
`false_alarm_pair_rate` gives the same pair-based rate as `false_alarm_rate`;
`false_positive_event_count` counts individual predicted change events on the
eligible no-change pairs.

### Failure records and reruns

For failures caught inside `EvaluationRunner`, the CLI requests a
`failure_record.json` in a new sibling directory named
`<output-name>.failure-<generated-id>`. Use `--failure-output` to choose a different
new directory. A failed run does not publish a success bundle; writing the failure
record can itself fail, for example if its directory already exists or is not
writable. To link a rerun to an earlier validated record, pass
`--rerun-of path/to/failure_record.json` (repeatable) and a nonempty
`--rerun-reason`.

Failure recording covers the runner stage. Argument/rerun-link validation,
manifest or config loading, service construction and Git provenance collection
happen before that stage; failures there report a CLI error without creating a
failure record. Diagnose the error and use fresh output paths for the next run.

## Prepare A's formal validation manifest

From the checkout, supply paths to the released files and a new output directory.

```bash
python scripts/prepare_real_validation.py --annotations release/pairs.jsonl --splits release/splits.json --output runs/val_manifest.json
python scripts/evaluate_real_pairs.py --config configs/app.json --manifest runs/val_manifest.json --output runs/e0_val
```
The helper uses A's catalog and event conversion, selects the validation IDs, preserves missing sides and carries the independently captured control flags. B requires at least one eligible control with annotated unchanged objects to calculate the no-change rate.

## Formal v1 results

On 22 November 2026 the two commands above ran against the frozen four-pair validation split and A's E0 checkpoint. The eight original images were 4096 × 3072 pixels. Their 44 annotated boxes yielded 23 ground-truth events.

| Validation pair | Annotated changes | E0 result |
| --- | --- | --- |
| G01P1 | None | Reported scissors removed. The after-frame detector output had no scissors. |
| G01P2 | Scissors removed | Correct on all six events. |
| G03P1 | Bottle moved, cup added | Correct on all six events. |
| G03P2 | None, independently captured control | Correct on all five events. |

At event IoU 0.50, the evaluator matched 22 of 23 ground-truth events. Added and moved each had one true positive. Removed had one true positive and one false positive. Unchanged had 19 true positives and one false negative. Four-status macro-F1 was **0.9103** and change-only macro-F1 was **0.8889**. The release designates only G03P2 as an independent control, giving **0 alarms in 1 eligible pair**.

On G01P1 the before-frame scissors scored 0.6526 at IoU 0.9687 against the annotated box. In an after-frame diagnostic pass at confidence 0.001, the scissors candidate still localized the object at IoU 0.9425 but scored only 0.1929, below the released cutoff of 0.20. A cup prediction at the same position scored 0.2152. B retained the separate true cup at 0.8781. The false removal therefore arose at the detector's class/score decision. The formal results above use the original thresholds.

### E0 detector AP

Using Ultralytics 8.4.215's native validator on the eight released YOLO validation JPEGs and their 44 labels, C reproduced the detector AP reported for E0 epoch 64. At nominal size 640, evaluation confidence 0.001 and NMS IoU 0.70 on CPU, mAP50 was **0.99500** and mAP50–95 was **0.8778869**. The released training CSV rounds the latter to 0.87789. These metrics use detector predictions before B's one-per-class filter. The application uses the frozen thresholds and the original photographs for the event scores above.

| Input | Measured SHA-256 |
| --- | --- |
| Formal v1 ZIP (356,090,127 bytes) | `0a49f3bc1308f1d5ac292cfb6274c17ef89abcc616dc21c1dd1eea0eeafa63f9` |
| Native annotations `pairs.jsonl` | `066adf1eb1921c14bc7729fe577ef5da489102029d38a512cde33eae9c289588` |
| Native split `splits.json` | `6ff54612563c869dae24482c1cc219432c36c011bd3aef8237e7fe8fda982ebb` |

The model, app configuration, and entry-point parity checks are recorded in [the E0 integration handoff](REAL_MODEL_INTEGRATION.md).
