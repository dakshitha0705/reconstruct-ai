# T007: synthetic damage on the 20 GSO objects

- **Date:** 2026-12-18
- **Command:** `python -m rai.damage synth --per-object 5` (defaults: dataset gso, 240-degree gap)
- **Commit:** `097db8988b1125183b5b0fe0f15cce5166fedf97`
- **Output:** `D:\reconstruct-data\derived\gso-damage\` (moved from `processed\` in T008a) (100 samples, 126 MB); log
  `D:\reconstruct-data\logs\t007-synth.log`
- **Environment:** Windows 11, Python 3.11.9, trimesh 5.2.5, manifold3d 4.0.0, open3d 0.20.0.
- **Runtime:** about 5 minutes for 100 samples on the CPU.

## What a sample is
One GSO object, welded (UV seams merged), with one kind of physical damage (or none) and a scan
gap (or none). Every kind occurs with and without a gap (the gap alternates per object).
Labels are separate: physical damage is `missing` (original faces) / `fracture` (new
surface); scan gaps are `unobserved` (damaged-mesh faces no camera sees).
Areas below are relative to the original surface area; medians per group.

| kind | scan gap | samples | open cut | volume removed (median, watertight) | missing area (median) | fracture area (median) | unobserved area (median) |
|---|---|---|---|---|---|---|---|
| chip | none | 10 | 1 | 4.6 % | 4.9 % | 3.6 % | 15.0 % |
| chip | 240 deg | 10 | 1 | 5.7 % | 6.6 % | 4.6 % | 27.3 % |
| fracture | none | 10 | 1 | 4.1 % | 10.6 % | 3.4 % | 13.3 % |
| fracture | 240 deg | 10 | 1 | 4.9 % | 10.7 % | 2.8 % | 32.2 % |
| missing_region | none | 10 | 1 | 6.6 % | 8.5 % | 2.9 % | 14.1 % |
| missing_region | 240 deg | 10 | 1 | 10.5 % | 9.0 % | 3.6 % | 29.0 % |
| none | none | 10 | 0 | - | 0.0 % | 0.0 % | 15.7 % |
| none | 240 deg | 10 | 0 | - | 0.0 % | 0.0 % | 29.7 % |
| rim_break | none | 10 | 1 | 2.2 % | 4.5 % | 1.5 % | 13.1 % |
| rim_break | 240 deg | 10 | 1 | 2.8 % | 4.1 % | 2.5 % | 36.1 % |

Volume removed over all damaged watertight samples: min 0.30 %, max 16.9 %.

## Findings
- 100 of 100 samples generated, 0 failures.
- 18 of 20 objects are watertight after welding and get real boolean cuts with fracture
  surfaces. Two (Black_Decker toaster: 2 components; My_Little_Pony: 3 components) are not;
  they get open cuts (no fracture surface), flagged `open_cut` in meta.json (the 8 "open cut"
  rows above).
- Even without a scan gap, 13 to 16 % of the surface is unobserved: the ground-facing bottom and
  concave regions no camera of the rig sees. This is correct: unobserved is not damage.
- **A 90-degree gap barely matters.** Same 6 objects, undamaged, unobserved area at gap 0 / 90 /
  180 / 270 degrees: AMBERLIGHT 16.2 / 16.8 / 19.8 / 29.8 %, Asus 8.9 / 8.9 / 9.2 / 49.6 %,
  toaster 23.2 / 23.4 / 25.2 / 49.8 %, Fruit Snacks 8.6 / 8.6 / 8.7 / 48.6 %, D_ROSE 14.8 /
  15.2 / 19.0 / 31.7 %, Epson 6.3 / 6.4 / 6.7 / 37.9 % (seed 7). Cameras 45 degrees to either
  side of a missing sector still see faces pointing into it. The default gap is therefore 240
  degrees (cameras on a 120-degree arc, a one-sided capture), which roughly doubles the
  unobserved area (table).

## Limitations
- Damage shapes are procedural (noisy blobs and rough planes), not real breaks; real fractures
  come with Fantastic Breaks (T008).
- `missing_region` removes the object's extremity in a random horizontal direction; it is a
  handle only when the object has one there.
- Visibility is checked at face centres: a face whose centre is hidden but whose corner is seen
  counts as unobserved.
- One sample per kind and object; volume removed ranges from 0.3 % to 16.9 %.
