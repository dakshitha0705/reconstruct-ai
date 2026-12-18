# Datasets Plan

All sizes and licences must be confirmed from the official source at download time
and recorded in `RAI_DATA_ROOT/registry.json`. Nothing here is assumed.

## Roles
| Dataset | Role | Tier |
|---|---|---|
| Google Scanned Objects (GSO) | Clean ground-truth meshes; synthetic captures + synthetic damage | 1 |
| DTU MVS 2014 (15 scans) | Real-image reconstruction benchmark, structured-light GT points, official metric (citeware) | 1 |
| Stanford-ORB (14 objects, 1 scene each) | Real handheld captures + masks + scanned meshes (MIT; scale unknown) | 1 |
| OmniObject3D (subset) | **Blocked: no access** (OpenXLab unavailable from India; Drive mirror over quota) | — |
| Fantastic Breaks | Real broken objects with restorations: real-damage test set. **Deferred: licence/gated** (no licence stated) | 1 |
| ShapeNet (subset) | Shape-completion benchmark comparable with PoinTr papers. **Deferred: licence/gated** (HF gated, non-commercial) | 1 |
| SkullBreak / SkullFix | Medical pack: cranial implant completion | 1 (small) |
| CO3D v2 (10–20 categories) | Casual real phone video inputs | 2 |
| MVImgNet (subset) | Breadth of real object videos | 2 |
| Breaking Bad (subset) | Fracture training data | 2 |
| Objaverse-XL | "Every object" retrieval index (embeddings only) + on-demand fetch | 3 |
| MedShapeNet, Teeth3DS | Medical/dental packs | 3 |

## Storage layout
```
RAI_DATA_ROOT/            (default D:\reconstruct-data)
  registry.json           dataset → version, licence, source URL, bytes on disk
  raw/<dataset>/          untouched downloads
  processed/<dataset>/<object_id>/
      record.json         unified record (below)
      images/             RGB frames
      masks/              optional object masks
      mesh/gt.glb         ground truth (if any)
  splits/                 train/val/test lists after dedup (`python -m rai.data splits`)
  derived/<name>/         generated training samples, not unified records (e.g. gso-damage, T007)
  index/                  embeddings (Objaverse-XL etc.)
  logs/
```
Budget: `RAI_DATA_BUDGET_GB` (default 40 of ~50 GB free). Downloaders estimate size
first and refuse to exceed the budget.

## Unified record (`record.json`)
```json
{
  "object_id": "gso:Android_Figure_Panda",
  "source": "gso", "source_id": "...", "license": "...", "license_url": "...",
  "category": "toy", "units": "m", "scale_known": true,
  "images": [{"path": "images/000.png", "K": [[...]], "T_world_cam": [[...]], "synthetic": true}],
  "gt_mesh": "mesh/gt.glb",
  "damage": null,
  "split": "test",
  "dedup_group": "d2:<smallest object_id in the group>"
}
```
`damage` (when present): `{"type": "missing_region|fracture|chip", "source": "synthetic|real", "complete_mesh": "..."}`.

## Rules
- **Dedup across datasets** by shape embedding before splitting; one `dedup_group` never spans train and test.
- Synthetic scan gaps (`unobserved`) and physical damage (`missing`) are labelled separately.
- Research-only licences are allowed for development; the registry makes them filterable.
