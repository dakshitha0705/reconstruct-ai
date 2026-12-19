# Retrieval completion: nearest GSO shape, registered to the scan (T012b)

- **Date:** 2026-12-19
- **Commands:**
  - `python -m rai.completion index`
  - `python -m rai.completion eval --retrieval --symmetry-from D:/reconstruct-data/bench/t010-completion.csv --out D:/reconstruct-data/bench/t012b-completion.csv --report D:/reconstruct-data/tmp/t012b-table.md`
- **Code:** branch `t012b-retrieval-completion` (commit `a1181cb` and later) on top of `main` `15f535c`. The symmetry rows are reused from the T010 run.
- **Library:** Google Scanned Objects. The Fuel catalogue lists 1032 entries, but two names appear twice, so there are 1030 unique objects.
  - All are CC-BY 4.0 according to the Fuel API (checked 2026-12-19), and retrieved geometry needs attribution wherever it reaches a user.
  - Only `model.sdf`, the mesh and `metadata.pbtxt` were read from each zip, using HTTP Range requests: about 0.5 GB of the 8.7 GB of zips.
  - The index is 222 MB under `D:\reconstruct-data\derived\gso-index` and took ~1.8 h to build.
- **Data:** the 100 T007 samples, with the same 13 tune / 7 test object split as T010–T012.
- **Leak guard:** each sample's own object, and every library shape the T008a dedup rule calls the same shape, is excluded from that sample's library. 56 of 96 retrievals excluded more than the object itself (up to 11, mostly shoe colour variants).
- **Environment:** CPU only. ~80 s per sample (8 candidates × 80 ICP starts); ~2 h for the eval.
- **Results:** `D:\reconstruct-data\bench\t012b-completion.csv`

## Method

1. **Size filter:** keep library shapes whose yaw-free extents (principal axes of the footprint, plus height) are each within 1.3× of the scan's. For 4 of 100 samples no library shape passed.
2. **Rank:** sort the survivors by D2 distance to the scan and keep the top 8.
3. **Register:** rigid (no scale; both sides are in metres), one-sided trimmed ICP. Every scan point is paired with the library surface, and the worst 10 % are dropped.
   - The fit starts from 16 turns (+z or −z up, 45° steps) × 5 translations: centred, or with one end of the footprint lined up with the scan's.
   - The pose that explains the most of the scan wins, and then the candidate that does.
   - On a box test, T012's two-sided similarity fit slid the shape away from the broken end and shrank it. The design above came from fixing that, using only the synthetic test.
4. **Propose:** the 20k registered points go through the same proposal step as T011/T012 (fill gap, damage-map states, visible agreement as confidence), named `retrieval:gso`.

## Result: helps on shoes, not shown to generalize, off by default

- **On its own, most of its fills are wrong.** At fill gap 2, the median precision over damaged samples is 0.10 on the tune half (52 samples) and 0.13 on the test half (25). Median coverage is 0.34 and 0.47.
- **Its confidence separates good from bad:**

  | confidence | damaged samples | median precision |
  |---|---|---|
  | < 0.5 | 27 | 0.02 |
  | 0.5–0.7 | 19 | 0.10 |
  | 0.7–0.8 | 11 | 0.19 |
  | ≥ 0.8 | 20 | 0.85 |

- **Behind symmetry at 0.80 (chosen on the tune half), it adds 10 routed tune samples:**
  - precision stays 0.99 (symmetry alone: 1.00), and median coverage rises from 0.42 to 0.50;
  - but undamaged samples with a fill go from 3 to 5;
  - on the test half it adds 2 samples: one damaged (Womens Angelfish rim break, precision 0.42) and one undamaged (no fill).
- **What it takes over (both halves, symmetry < 0.9, retrieval ≥ 0.8):** 12 samples.
  - 10 are shoes matched to other shoes; GSO holds many. The 7 damaged ones have precision 0.81–1.00 on the tune half (6 samples, coverage 0.34–0.57) and 0.42 on the test half (1 sample).
  - Of the 3 undamaged shoes, two get wrong fills (TZX Runner: 600 points from a Reebok; Billfish: 14 from a Timberland), and one gets none.
  - The other 2 are `Retail_Leadership_Summit_tQFCizMt6g0`, matched to `Retail_Leadership_Summit`. That looks like the same product scanned twice, which the D2 dedup rule did not catch. The damaged one's precision of 0.94 is flattered.

**Decision:** retrieval stays in the code and in the eval (`--retrieval`), but `route` runs it only if it is passed in.
- The tune-half gain is almost all from one category the library covers well, and the test half has a single damaged sample it routes, at 0.42.
- The threshold of 0.80 is a tune-half candidate, not validated.
- Of the strategies tried after symmetry (PoinTr, TripoSR, retrieval), retrieval is the only one with a tune-half coverage gain at unchanged precision. It is the one to revisit with a bigger, licence-filtered library (e.g. Objaverse CC-BY subset) or real captures.

## Limitations
- **20 objects, synthetic damage.** At least 5 of the 20 benchmark objects are shoes, a category GSO covers densely, so this benchmark probably favours retrieval more than real use would.
- **D2 dedup misses same-product re-scans** (e.g. Retail_Leadership_Summit). The exclusion is only as good as the T008a rule.
- **Undamaged objects still get wrong fills,** as with every strategy so far. The router must run only on objects judged damaged (T010 decision, not enforced yet).
- **The one-sided trim (0.9) was set on one synthetic test,** not tuned.

## Tables (from `t012b-table.md`)

**Router** (symmetry ≥ 0.90, then `retrieval:gso`), fill gap 2

| retrieval threshold | half | symmetry | retrieval | ask | precision | removed coverage | undamaged with a fill |
|---|---|---|---|---|---|---|---|
| 0.50 | tune | 25 | 21 | 19 | 0.88 | 0.41 | 7 |
| 0.50 | test | 24 | 9 | 2 | 0.91 | 0.53 | 2 |
| 0.70 | tune | 25 | 11 | 29 | 0.98 | 0.47 | 5 |
| 0.70 | test | 24 | 8 | 3 | 0.92 | 0.53 | 2 |
| 0.80 | tune | 25 | 10 | 30 | 0.99 | 0.50 | 5 |
| 0.80 | test | 24 | 2 | 9 | 0.99 | 0.53 | 0 |
| 0.85 | tune | 25 | 7 | 33 | 1.00 | 0.43 | 4 |
| 0.85 | test | 24 | 1 | 10 | 0.99 | 0.52 | 0 |
| 0.90 | tune | 25 | 5 | 35 | 1.00 | 0.40 | 4 |
| 0.90 | test | 24 | 1 | 10 | 0.99 | 0.52 | 0 |

Precision and coverage are medians over the routed damaged samples. The full sweep (fill gap 1/2, `-all` variant) is in `D:\reconstruct-data\tmp\t012b-table.md`.

## Tests
`ai/tests/test_completion_retrieval.py` (3 tests):
- indexing from fixture zips: the millimetre fixture comes out in metres, the licence is kept, and a rerun adds nothing;
- retrieval picks the nearest *different* box, registers it, and covers the broken-off end;
- an empty prediction gives an empty proposal.

The HTTP Range change (a ranged GET instead of HEAD, which Gazebo Fuel rejects with 405) was checked by hand against Fuel and the DTU server; it has no automated test.
