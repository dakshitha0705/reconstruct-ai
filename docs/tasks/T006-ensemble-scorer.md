# T006 — Reconstruction ensemble scorer (choose best method per object; record why)

Branch: `t006-ensemble-scorer` (stacked on `t005-charuco-mat` until PRs can be merged).

## Goal
MASTER_PROMPT §7: several reconstructions per object; pick one with reasons, without ground truth,
and refuse ("ask for more captures", §5.5) when none is trustworthy. Replaces the GT-based
bad-pose flag of the benchmark with a GT-free pose check for the product.

## Scope
- `rai.ensemble.scorer`: per-run signals (registered ratio, camera agreement between independent
  methods after Sim(3), SIFT bundle-adjustment pose change), suspect verdicts with reasons, choice
  by a configurable preference among trusted runs, or no result.
- `python -m rai.bench ensemble`: evaluate on cached benchmark runs (sparse rig, video rig) against
  the benchmark's GT bad-pose flag and Chamfer; compare with always-one-method and an oracle.
- Mat-based scale check (§7) joins once T005 cameras are in all runs (follow-up).

## Acceptance
- Unit tests with synthetic camera sets (agreement invariance, tie-breaking, refusal, failures).
- Report in `docs/experiments/` from real cached runs: bad-pose recall and false-flag rate; the
  scorer returns fewer bad-pose results than any single method. Settings fixed before evaluation
  (`agree_rel = 0.10`); any tuning is reported as such.

## Out of scope
Learned scorers, point-cloud fusion across methods, completeness/accuracy predictors.
