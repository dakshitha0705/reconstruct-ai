# T008a: Cross-dataset dedup + train/val/test splits

T008 is split in two. T008b (Fantastic Breaks + ShapeNet adapters) is blocked:
- Fantastic Breaks states no licence (project page and Drive folder checked 2026-12-18).
- ShapeNet is gated on Hugging Face (account and form) and limited to non-commercial research.

## Goal
Every processed record gets a `dedup_group` and a `split`. A group never spans splits, so no
near-duplicate object can be in both train and test (MASTER_PROMPT §12, DATASETS.md rules).

## Scope
- `rai.data.dedup`: a D2 shape-distribution descriptor per GT mesh (invariant to scale, rotation
  and translation). Pairs with L1 < 0.1 are linked, and connected records form a group.
- Splits:
  - An assigned split never changes.
  - A group with any `test` member is all test, so objects already used in benchmark reports
    stay test.
  - New groups get a stable hash split (80/10/10).
  - Records without a GT mesh (DTU) are their own group.
- `python -m rai.data splits [--report path.json]`: updates `record.json` and writes
  `RAI_DATA_ROOT/splits/{train,val,test}.txt`.
- The GSO adapter no longer hard-codes `split: test` for new conversions.

## Acceptance
- Tests:
  - A moved, scaled and resampled copy of a shape is a duplicate.
  - Distinct primitive shapes are not duplicates.
  - Groups link transitively.
  - A test member pulls its whole group into test.
  - Splits are stable on a rerun.
  - The hash fractions come out at about 80/10/10.
- Run on the real data root: each `gso-video:X` is grouped with its `gso:X`.

## Out of scope
- Learned shape embeddings. The descriptor can be replaced when Objaverse-scale data arrives.
- Category-balanced splits.
