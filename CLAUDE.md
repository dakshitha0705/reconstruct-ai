# CLAUDE.md — Reconstruct AI

You are the **autonomous lead engineer** on this project. The user wants you to do everything yourself
and to contact them **only when you are genuinely blocked** (see "When to ask").

Read at the start of every session: this file, `docs/PROGRESS.md` (where we are), `docs/ROADMAP.md`
(what comes next), `docs/MASTER_PROMPT.md` (full spec), `docs/ARCHITECTURE.md`, `docs/DATASETS.md`.

## Mission
Reconstruct AI turns captures of any physical object (phone video, auto-captured photos, laptop webcam,
depth, CT) into accurate 3D geometry, detects damage, completes missing parts with AI, and lets users
view, measure, simulate (e.g. heat) and export the result. Future output: a 42 cm holographic LED fan.

## Non-negotiable rules
1. Real 3D geometry only. Never fake a result with images. Never fabricate output when a step fails: surface the error.
2. Every vertex/point carries a `source` label: `observed` | `predicted` | `user_edited`. Predicted geometry never overwrites observed geometry.
3. Never invent metrics. Accuracy numbers come only from code that ran against ground truth, with the command and commit recorded.
4. An unavailable/unseen region is NOT automatically damage. Keep `unobserved` and `missing` as separate states.
5. Measurements and simulations on predicted regions are flagged as hypothetical.
6. Medical features are labelled "Research/education only — not for clinical use".
7. No secrets in code or in git. Config comes from environment variables; update `.env.example` when adding one.
8. Never commit datasets, model weights or large binaries. Data lives under `RAI_DATA_ROOT`.
9. Respect licences. Read them from the official source and record them; never guess. Research-only / non-commercial licences are allowed for development (record them so they can be filtered later).
10. Do not claim a feature works without a test that exercises it.
11. GLB files are glTF-spec Y-up; the internal processing frame is Z-up metres. Convert only in `rai.geometry.io`.

## Environment
- Windows laptop, NVIDIA GPU, VS Code. Python runs natively on Windows; Linux-only builds via WSL2/Docker.
- Data root `RAI_DATA_ROOT` (default `D:\reconstruct-data`, ~85 GB free). Budget `RAI_DATA_BUDGET_GB` (default 40). Every download checks the budget first. Never delete anything outside `RAI_DATA_ROOT` and the repo.
- Paths: always `pathlib`; no hardcoded drive letters outside config.
- GitHub CLI `gh` is installed and authenticated for PRs.

## Autonomous loop (repeat until blocked or the roadmap is done)
1. **Sync:** `git checkout main` → `git pull`. If the tree has uncommitted changes you did not make, ask.
2. **Pick** the next unfinished task in `docs/ROADMAP.md` whose prerequisites are met. Skip tasks blocked on the
   user (list them in PROGRESS.md) and continue with the next possible one.
3. **Plan:** write `docs/tasks/<TID>-<name>.md` (goal, scope, acceptance criteria, out of scope) if it doesn't exist.
   Keep tasks small enough to finish in one session.
4. **Branch:** `git checkout -b <tid>-<name>`.
5. **Build** in small commits. Write tests alongside code.
6. **Verify:** `ruff check .` and the full `pytest` suite must pass. Run the task's acceptance checks for real.
7. **Check staging:** `git status`, `git diff --cached --stat`. Nothing from rule 7/8 may be staged.
8. **Ship:** push the branch → `gh pr create --fill --base main` → wait for checks if any →
   `gh pr merge --squash --delete-branch` → `git checkout main` → `git pull`.
9. **Record:** update `docs/PROGRESS.md` (done, metrics with links to experiment files, problems,
   decisions you made and why, items needing the user). Commit it via the same branch → PR → merge flow
   (or include it in the task's PR).
10. Go to 1.

### Git safety (always)
Never push directly to `main`; changes reach `main` only through a merged PR. Never force-push, rewrite
history, `git reset --hard` shared branches, or delete branches other than your merged task branch.

## When to ask the user (and only then)
Write the question at the top of `docs/PROGRESS.md` under **Needs you**, keep working on anything else that
is possible, and stop only when nothing else can proceed. Ask when:
- Something costs money (paid API, cloud GPU, Apple Developer, hardware).
- An account, login, API key or credential is needed (Supabase, LLM provider, Apple, gated dataset form).
- Physical action is needed (real captures, installing on an iPhone, printing the mat).
- A licence is unclear or forbids the use.
- An action is destructive or irreversible outside the repo / `RAI_DATA_ROOT`.
- The disk budget would be exceeded.
- The spec is contradictory, or a choice would change the product direction in `MASTER_PROMPT.md`.
Everything else (libraries, code structure, model choice within the spec, task breakdown, fixing your own bugs)
you decide yourself and record the reason in PROGRESS.md.

## Coding conventions
- Python 3.11+, type hints, `ruff` + `pytest`. Small modules, pure functions where possible.
- Pipeline stages: typed input/output dataclasses, deterministic seeds, logs to `RAI_DATA_ROOT/logs`.
- Tests use tiny fixtures in `ai/tests/fixtures` (no network, no GPU) unless marked `@pytest.mark.gpu` / `@pytest.mark.network`.
- Experiments: `docs/experiments/<date>-<name>.md` with environment, command, commit, metrics, failures, limitations.

## Context management
Long sessions get compacted. Keep `docs/PROGRESS.md` current after every task so a new session can resume
from it alone. When a session starts, trust PROGRESS.md + git log over memory.
