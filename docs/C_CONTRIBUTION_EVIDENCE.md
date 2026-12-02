# C factual contribution/evidence index

C validated the released E0 model in all three application entry points and reproduced its detector AP. The four validation pairs produced 23 matching event records across the entry points. Against ground truth, 22 were correct. [Application validation and detector AP](REAL_BATCH_EVALUATION.md#formal-v1-results)

C also prepares the formal training data for A's trainer and runs the matched resolution comparison. [Experiment methods and results](C_E2_RESOLUTION_PROTOCOL.md)

## Maintenance and split-interface review

| C work | Inspectable evidence | Evidence boundary |
|---|---|---|
| README status and packaging guidance | [Merged PR15](https://github.com/moli0516/COMP4423_G1_Project/pull/15) | Documentation only; dated PR status and the existing packaging branch guard, with no runtime change |
| Bind checkpoint verification to model loading | [Merged PR16](https://github.com/moli0516/COMP4423_G1_Project/pull/16) · [snapshot implementation](https://github.com/moli0516/COMP4423_G1_Project/blob/51564cb06dd2819496fbc674158c1bccd0a37966/src/deskcheck/application/comparison_service.py) · [stub regressions](https://github.com/moli0516/COMP4423_G1_Project/blob/51564cb06dd2819496fbc674158c1bccd0a37966/tests/c_real/test_yolo_real_pipeline.py) | Shared real UI/single-pair/batch service; separate detector-AP and training loaders are outside this fix |
| Fresh C interface review of B's split provenance change | [PR19](https://github.com/moli0516/COMP4423_G1_Project/pull/19) · [exact source reviewed](https://github.com/moli0516/COMP4423_G1_Project/tree/5fbacc5ff03856f4a8dac213cb7c687e7fcab86e) · [updated batch contract](REAL_BATCH_EVALUATION.md#outputs-and-provenance) | Five C batch files, retained metric keys, Git prerequisite and runner-stage failure-record boundary |

On 1 December 2026, C's fresh agent-assisted Windows check of PR19 head
`5fbacc5ff03856f4a8dac213cb7c687e7fcab86e` ran ten selected fixture/stub test files:
**186 passed in 64.93 seconds**; Ruff also passed. These are software regression
checks, not scientific results or held-out evaluation. They do not establish
released-model UI/CLI/batch acceptance on a frozen integration candidate or
affected-owner approval.

## Earlier synthetic and stub-based milestones

This is an index of code and verification, not an individually authored academic
report or a claim that the student personally wrote every line. Implementation and
tests in this chat are AI-assisted. Each student must inspect/run/explain the work,
record what they actually did, and write their own Statement of Contribution and
answers to the supplied report-template questions.

| C work | Inspectable source / test | Evidence boundary |
|---|---|---|
| Source-bound real settings | `real_settings.py`; commit `365cf13`; `test_real_settings_provenance.py` | Artifact/config consistency; not real inference |
| Real batch wiring to actual B runner | `scripts/evaluate_real_pairs.py`; commit `e317d5e` | STUB_ONLY; B metrics unchanged |
| Retained selected detections | commit `29af104`; `test_retained_detections_contract.py` | Post-B diagnostics; not detector AP |
| Oriented frame seam compatibility | commit `e896ace`; `test_frame_boundary_compatibility.py` | EXIF/pixel/geometry and representative A shape; no merged A adapter |
| Export/visual evidence consistency | `result_serializer.py`, `result_renderer.py`, `presentation.py`; `test_result_evidence_consistency.py` | Synthetic ID/box inventory checks and presentation; B classifications untouched |
| Setup/launch diagnosis | `scripts/check_c_setup.py`, `Start Jerry-C.cmd`; `test_setup_check.py` | Read-only imports/pip/config/port/hash checks; never loads model |
| Reproducible C source packaging | `scripts/package_c_release.py`; `test_source_release.py` | Allowlisted committed source/integrity/relocation; incomplete final submission |

For exact current file commits use `git log -1 -- <path>` and the source ZIP's
`RELEASE_MANIFEST.json`. Local full test/CLI/live-health outputs go in a fresh
ignored `runs/` verification directory; the final CODEX_RETURN_PACK supplies its
exact path, final SHA and CI links. Do not cite a test count as a scientific result.

Observed GenAI limitations in this increment: existing transport checks validated
arrays separately but missed contradictions with event records; long PNG labels
overlapped in the tiny demo despite passing text-capture tests. Negative export
tests plus actual generated-image inspection exposed these defects; serializer
cross-checks and compact label placement corrected them. A read-only reviewer
also identified the stale oracle fixture and cwd-dependent repair command.

The synthetic milestone did not evaluate a trained model. Later E0 and E2 evidence is linked at the top of this page.
