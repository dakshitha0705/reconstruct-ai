# T006b: end-to-end command for real captures

## Goal
`python -m rai.pipeline run <video or image folder>` turns a phone video (or photos) into a
point-cloud GLB plus a short report, so the user can test with their own captures.

## Scope
video -> keyframe selection (T004) -> COLMAP, VGGT and VGGT + BA -> GT-free choice (T006) ->
metric scale and Z-up frame from the A4 or A3 mat, detected automatically (T005, T005a) ->
`model.glb` with every point `source = observed` -> `report.md` / `report.json`.

- Output is the observed point cloud (glTF POINTS, Y-up per spec, per-point `_SOURCE` attribute
  and a legend in `asset.extras`). No surface mesh: a surface fitted over gaps would be
  predicted geometry, which belongs to the completion stage (rule 2).
- With the mat: points above the mat and within its diagonal of its centre are kept (no object
  masks exist for real captures yet). Without the mat: nothing is cropped, units are "unknown".
- No trustworthy reconstruction: no model, exit code 3, the report says to capture again.

## Acceptance criteria
- Tests (no GPU, stand-in reconstructors on a rendered mat + box capture): metric GLB with only
  observed points and the box's true size within 2 mm; no model when methods contradict each
  other or all fail; unknown scale without the mat; an unreadable capture is an input error.
- GLB round trip (writer and reader) is tested, and the file loads in trimesh.
- A real run of the command on a capture (a rendered video if the user has not sent one).
- `ruff check .` and the full `pytest` suite pass.

## Out of scope
- Object segmentation (masks) for real captures, meshing, completion, the viewer.
