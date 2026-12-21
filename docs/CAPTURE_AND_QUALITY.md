# Capture levels, scale without a mat, and scan quality

User requirement from real testing, 2026-12-20: most users will not film for 60–90 s, print a mat
or measure anything, and the first real capture (`D:\scans\mug1.mp4`) came out mostly background
and sparse dots. This document is the design the roadmap tasks T013c–T013h and T019–T019c build to.

## Targets

| target | how it is checked |
|---|---|
| Object only (no table, wall, hands) | real-capture benchmark: share of model points on the object |
| Solid, textured surface | watertight mesh + texture from the frames; recognisable-shape score |
| Size error ≤ 2 % with the mat | ruler measurements vs model (real bench), GT meshes (GSO) |
| Size error ≤ 5 % with AR tracking or a known-size reference | same |
| Works on 15–20 s guided clips | short-capture benchmark (T013x) and the casual real captures |

## Capture levels

| level | what the user does | output | labelled |
|---|---|---|---|
| **Quick** | one photo | generative preview (single-image 3D, T020) | "AI preview: shape guessed from one photo, not measured" |
| **Standard** (default) | 10–20 s guided clip, one loop around the object, a second loop higher if the guide asks | reconstruction from the video, scale from AR tracking / card / typed dimension | scale source + expected accuracy |
| **Precise** | object on the printed mat, longer capture (two loops at two heights) | metric reconstruction from the mat | mat scale + measured accuracy |

Every model carries its capture level. A Quick preview is predicted geometry (rule 2) and can never
be measured as if observed (rule 5).

## Scale without a mat

Every model records `scale = {source, expected_rel_error, evidence}`:

| source | how | expected accuracy |
|---|---|---|
| `mat` | ChArUco A4 / A3 (T005, T005a) | measured: median 2.74 % (A4), 5.75 % (A3) on rendered scenes; real captures pending (T013h) |
| `ar_tracking` | ARKit / ARCore camera poses are metric; scale = Sim(3) fit of reconstruction cameras to AR cameras | to be measured on real captures before any number is shown |
| `lidar` | ARKit scene depth (LiDAR iPhones / iPads) aligned to the reconstruction | to be measured |
| `card` | an ID-1 card (ISO/IEC 7810: 85.60 × 53.98 mm) detected in frames; scale from its corners | to be measured; needs the card flat and fully visible |
| `user_dimension` | the user types one known dimension (e.g. height) and picks the axis | as good as their measurement; reported as "user-supplied" |
| `none` | no reference | model shown in relative units; measurements disabled |

`expected_rel_error` comes only from a benchmark that ran (rule 3); until one exists the app says
"accuracy not yet measured" rather than a number. Several sources can agree or disagree; the
report keeps all of them and uses the most accurate measured one.

## Live capture guidance (app)

- **Coverage ring:** azimuth (and elevation band) of each accepted frame around the object, from the
  AR/IMU pose; the ring fills as the user walks around.
- **Blur / speed:** per-frame sharpness (the T004 Laplacian measure) and angular speed; warn
  "slow down" / "hold steady" before frames are wasted.
- **Missing views:** after one loop, point to the largest gap ("move higher", "the back is missing").
  A view the user marks unavailable (object against a wall) is recorded as `unavailable`, not damage
  (rule 4; `PUT /v1/captures/{id}/views/{slot}`).
- **Auto-stop:** stop when coverage reaches the threshold the short-capture benchmark shows is
  enough (T013x), or at 20 s with a "good enough / add a loop" choice.

## Quality pipeline (T013c–T013g)

1. **Video object segmentation (T013c):** SAM 2 video predictor (Apache-2.0, already recorded)
   tracks the object through every frame from an automatic prompt (centre of frame / largest
   salient object, or the mat-frame prompt when a mat is present) or one user click. Masks go to
   COLMAP (feature masks), VGGT (points masked per frame) and the point filter by default.
2. **More frames (T013d):** 100–150 sharp keyframes from the full-resolution video; VGGT in
   overlapping chunks beyond the ~31-frame VRAM cap, chunks joined by their shared frames; COLMAP
   dense on more reference frames.
3. **Hybrid (T013e):** when COLMAP SfM registers too few cameras, VGGT poses seed COLMAP dense MVS.
4. **Surface + texture (T013f):** watertight mesh from the cleaned points, textured from the frames;
   evaluate a 2DGS-style surface method within 8 GB (licence and memory checked first).
5. **Newer models (T013g):** VGGT successors and metric-scale feed-forward models are adopted only if
   they beat VGGT on DTU, GSO and the real captures.

## Real-capture benchmark (T013h)

Expected layout (provided by the user):

```
D:\scans\real-bench\
  <object>\                      e.g. mug, shoe, bottle, toy, box
    careful.mp4                  slow, two loops (or more)
    casual.mp4                   15–20 s, one loop, as a typical user would
    measurements.json            {"units": "mm", "dims": {"height": 95.0, "diameter": 82.0},
                                  "how": "steel ruler", "notes": "..."}
```

Scores per capture and method: object-only share (points inside the object's mask hull vs all),
recognisable shape (the solid's extents vs the measured dims, plus a rendered side-by-side for a
human check), dimension error per measured dim (%). Every change in T013c–T013g reports its scores
here next to GSO and DTU.
