# T007: synthetic damage generator

## Goal
Turn complete meshes into damaged training / evaluation samples with labels that keep physical
damage and scan gaps apart (MASTER_PROMPT §8, §12; CLAUDE.md rule 4).

## Scope
- `rai.damage.synth.damage(mesh, DamageSpec)`:
  - physical damage by boolean difference with a noisy watertight cutter (manifold3d,
    Apache-2.0): `chip`, `rim_break`, `missing_region` (extremity, e.g. a handle), `fracture`
    (rough half-space), `none`;
  - scan gaps from camera visibility: a rig on a sphere above the ground with an azimuth sector
    left out; exact per-face-centre ray visibility on the damaged mesh.
- Labels: per original face `intact` / `missing`; per damaged face `original` / `fracture` and
  `observed` / `unobserved`; points sampled on the observed damaged surface with their label.
- Meshes that are not watertight after welding get an open cut (no fracture surface), flagged.
- `python -m rai.damage synth`: N samples per GSO object (kinds cycle; every other sample has a
  90-degree gap), budget-checked, written under `RAI_DATA_ROOT/derived/gso-damage/` (moved from `processed/` in T008a).

## Acceptance criteria
- Tests on synthetic meshes: damage removes volume and creates fracture surface inside the
  original; kept faces lie on the original surface; a scan gap alone produces no damage labels;
  full coverage leaves only the ground-facing bottom unobserved; the open-cut path; determinism;
  file round trip.
- The generator runs on the 20 GSO objects; counts, failures and label statistics are recorded
  in an experiment file.
- `ruff check .` and the full `pytest` suite pass.

## Out of scope
- Fantastic Breaks / real fractures (T008), damage detection (T009), completion (T010+).
