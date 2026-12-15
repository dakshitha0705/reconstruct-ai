# CLAUDE.md — Reconstruct AI

Read this file, `docs/MASTER_PROMPT.md` (full spec), `docs/ARCHITECTURE.md` and
`docs/DATASETS.md` before any task. The current task is in `docs/tasks/`. Do only that task.

## Mission
Reconstruct AI turns captures of any physical object (phone video, auto-captured
photos, laptop webcam, depth, CT) into accurate 3D geometry, detects damage,
completes missing parts with AI, and lets users view, measure, simulate (e.g. heat)
and export the result. Future output: a 42 cm holographic LED fan (not in scope yet).

## Non-negotiable rules
1. Real 3D geometry only. Never fake a result with images. Never fabricate output when a step fails: surface the error.
2. Every vertex/point carries a `source` label: `observed` | `predicted` | `user_edited`. Predicted geometry never overwrites observed geometry.
3. Never invent metrics. Accuracy numbers come only from code that ran against ground truth, with the command and commit recorded.
4. An unavailable/unseen region is NOT automatically damage. Keep `unobserved` and `missing` as separate states.
5. Measurements and simulations on predicted regions are flagged as hypothetical.
6. Medical features are labelled "Research/education only — not for clinical use".
7. No secrets in code. Config comes from environment variables; update `.env.example` when adding one.
8. Never commit datasets, model weights or large binaries. Data lives under `RAI_DATA_ROOT`.
9. Respect dataset licences. Every dataset record stores its licence; licence text is taken from the official source, never guessed.
10. Do not claim a feature works without a test that exercises it.

## Environment
- Dev machine: Windows laptop with NVIDIA GPU. Python work runs natively on Windows unless a step needs Linux (CUDA extensions → WSL2/Docker).
- Data root: `RAI_DATA_ROOT` (default `D:\reconstruct-data`). ~50 GB free: respect `RAI_DATA_BUDGET_GB` (default 40). Any download must check the budget first and refuse if it would exceed it.
- Paths: always `pathlib`; never hardcode drive letters outside config.

## Repo layout (grow it only as tasks require)
```
ai/            Python package `rai` — datasets, reconstruction, completion, analysis, evaluation
backend/       FastAPI service (later)
mobile/        Expo app — iOS + web (later)
renderer/      previews, hologram MP4, device adapters (later)
scripts/       one-off utilities (calibration mat generator lives here)
docs/          architecture, datasets, tasks, experiments
```

## Coding conventions
- Python 3.11+, type hints, `ruff` + `pytest`. Small modules, pure functions where possible.
- Every pipeline stage: typed input/output dataclasses, deterministic seeds, logs to `RAI_DATA_ROOT/logs`.
- Tests use tiny fixtures in `ai/tests/fixtures` (no network, no GPU) unless marked `@pytest.mark.gpu` / `@pytest.mark.network`.
- Experiments write results to `docs/experiments/<date>-<name>.md` with command, commit, metrics, failures.

## Git workflow (every task)
1. **Before starting:** make sure the tree is clean and up to date, then create the task branch:
   ```powershell
   git checkout main
   git pull
   git checkout -b <task-id>-<short-name>     # e.g. t001-dataset-layer
   ```
   If there are uncommitted changes, stop and ask the user. Do not stash or discard them.
2. **While working:** commit in small logical steps on the task branch.
3. **Before the final commit:** run the full test suite. Commit only if it passes; if it fails, report and do not push.
4. **Check what is staged:** run `git status` and `git diff --cached --stat`. Never commit `.env`, datasets, model weights, meshes/videos or anything under `RAI_DATA_ROOT`. If one is staged, unstage it and fix `.gitignore`.
5. **Commit and push the branch:**
   ```powershell
   git add .
   git commit -m "<TASK-ID>: <summary>"          # e.g. "T001: repo skeleton + dataset layer (GSO)"
   git push -u origin <task-id>-<short-name>
   ```
6. **Stop there.** The user opens the Pull Request on GitHub, reviews and merges it.
   Never push to `main`, never merge, never force-push, never rewrite history, never delete branches.
7. After the user merges, the next task starts again from step 1 (`git checkout main` → `git pull`).

## Working style
- One task at a time. Plan briefly, implement, run tests, report.
- End every task with: files changed, commands run, test output, open problems, and anything that needs a human decision.
- If a requirement is impossible or unclear, stop and say so instead of improvising.
