# Progress

## Needs you
_(Claude Code writes questions here. Empty = nothing blocking.)_
- Paste `nvidia-smi` output (GPU name + VRAM) into the Claude Code chat or here.

## Current state
- Release: v0.1 in progress
- Last merged: T001 (repo skeleton + GSO dataset layer), commit 74cbe42
- Next: T002

## Done
| Task | Summary | Evidence |
|---|---|---|
| T001 | Dataset layer, GSO adapter (20 objects, 36 views), validate CLI, budget guard | 56 tests pass; validate 0 errors; 406 MB used |

## Decisions log
- Depth maps are saved (16-bit PNG, mm) — user approved.
- Dataset credits stored per record; shown in app later (Credits screen + sample objects).
- All GSO records `split: test` until dedup exists (no training yet).

## Known problems
- `split` / `dedup_group` empty until T008.
