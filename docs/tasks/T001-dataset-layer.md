# T001 — Repo skeleton + dataset layer (v0.1, part 1)

Branch: `t001-dataset-layer`. Follow the Git workflow in `CLAUDE.md`.
Commit message for the final commit: `T001: repo skeleton + dataset layer (GSO)`.

## Goal
A Python package `rai` (in `ai/`) that can register, download (within budget), and convert
datasets into the unified record format from `docs/DATASETS.md`, starting with **GSO**.

## Scope
1. Repo skeleton: `ai/` (pyproject, `rai` package, tests), `.env.example` (extend the existing root `.gitignore` only if needed)
   (`RAI_DATA_ROOT`, `RAI_DATA_BUDGET_GB`), keep `scripts/calibration/` as is.
2. `rai.config`: reads env vars, validates the data root exists and is writable.
3. `rai.data.record`: dataclasses for the unified record + JSON (de)serialisation + validation.
4. `rai.data.registry`: `registry.json` read/write; tracks dataset, version, licence, licence URL, source URL, bytes.
5. `rai.data.budget`: disk usage of `RAI_DATA_ROOT` + free space; `check(estimated_bytes)` raises if over budget.
6. `rai.data.adapters.base`: `DatasetAdapter` interface: `info()`, `estimate_size(n)`, `download(n)`, `convert()`, `iter_records()`.
7. `rai.data.adapters.gso`: download **N objects** (default 20), convert each mesh to `mesh/gt.glb` normalised to metres,
   and render **K views** (default 36, 3 elevations) with known intrinsics/extrinsics into `images/` (+ masks).
   Licence and source URL are read from the official GSO source and stored, not hard-coded from memory.
8. CLI: `python -m rai.data list | info <ds> | download <ds> --n 20 | convert <ds> | validate`.

## Acceptance criteria
- `pytest` passes without network/GPU (tiny fixture mesh in `ai/tests/fixtures`).
- A fixture-based test renders views and checks that projecting mesh vertices with the stored K/T lands inside the masks (≥ 99% of visible vertices).
- `download gso --n 20` respects the budget and updates `registry.json`.
- `validate` reports per-object problems (missing files, bad matrices, wrong units) and exits non-zero on errors.
- Branch `t001-dataset-layer` pushed to `origin`; `main` untouched; no data, weights or `.env` in the commit.
- Report at the end: files changed, commands run, test output, disk used, branch + commit hash pushed, open problems.

## Out of scope
Other datasets, reconstruction, backend, app. (T002 = OmniObject3D adapter + reconstruction benchmark.)
