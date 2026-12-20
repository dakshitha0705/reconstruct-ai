# Roadmap

Claude Code works through this top to bottom, writing a detailed task file for each before starting.
It may split, reorder (respecting prerequisites) or add tasks, recording why in PROGRESS.md.
**[user]** = needs something from the user; skip and continue if not yet provided.

## v0.1 — Data + reconstruction benchmark
- [x] T001 Repo skeleton + dataset layer (GSO)
- [x] T002 T001 follow-ups + COLMAP/VGGT benchmark on GSO renders (merged)
- [x] T002b Dense video-like render rig; COLMAP / VGGT / VGGT+BA; bad-pose flag (user-requested, before T003)
- [x] T003 Real-image benchmarks without accounts: DTU MVS 2014 + Stanford-ORB adapters; rerun COLMAP / VGGT / VGGT+BA + T006 scorer on them (replaces OmniObject3D, user decision 2026-12-16)
- [ ] T003x OmniObject3D subset adapter — **blocked: no access** (OpenXLab does not work from India; Drive mirror over quota). Dropped for now.
- [x] T004 Frame selection from video (blur, duplicates, overlap, elevation coverage) + tests on CO3D-style sequences
- [x] T005 ChArUco mat detection → metric scale + world frame; validated on synthetic renders with a mat
- [x] T006 Reconstruction ensemble scorer (choose best method per object; record why)
- [x] T006a DTU gap diagnosis: VGGT 2.5 mm vs paper 0.38 mm (user-requested)
- [x] T005a A3 ChArUco mat for objects over ~25 cm (user-requested)
- [x] T006b End-to-end `python -m rai.pipeline run <video|folder>` for real captures (user-requested)
- [x] T005b Mat benchmark: robust GT reference scale (the T005a +16 % was a benchmark artefact, not a mat error)

## v0.2 — Damage + completion
- [x] T007 Synthetic damage generator (missing region, fracture, chip, scan gap) with separate labels
- [x] T008a Cross-dataset dedup (D2 shape descriptor) + train/val/test splits
- [ ] T008b Fantastic Breaks + ShapeNet subset adapters — **deferred: licence/gated** (Fantastic Breaks licence unstated; ShapeNet gated; user decision 2026-12-18)
- [x] T009 Damage map: observed / unobserved / missing / fractured (visibility + fracture edges; symmetry moved to T010)
- [x] T010 Completion router + symmetry strategy
- [x] T011 Learned completion baseline (PoinTr family) — evaluated; does not help, off by default
- [x] T012 Generative completion (free models only: TripoSR) registered to scan, gap-fill only — evaluated; does not help, off by default
- [x] T012b Retrieval completion: nearest GSO shape (CC-BY), registered to the scan, gap-fill only — evaluated; helps on shoes only, off by default
- [x] T013 Merge + meshing + watertight solid; per-vertex `source`; completion benchmark report

## v0.2b — Follow-ups found by T014
- [x] T013b Object isolation before solids: SAM 2 masks + VGGT cross-view depth check; pipeline solid on by default
- [x] T012c Generative completion with Hunyuan3D-2mv (multi-view, Tencent community licence accepted by the user), same eval as T012

## v0.3 — Backend
- [x] T014 FastAPI skeleton, config, health, Postgres job queue, GPU worker running the pipeline
- [x] T015 Supabase schema + RLS migrations, signed uploads **[user: Supabase project URL + keys]**
- [x] T016 Project/capture/job/result APIs + tests
- [ ] T016b Worker runs `reconstruct` jobs: download the capture from Storage, run the pipeline, upload results, record versions + artifacts

## v0.3b — Scan quality (user priority 2026-12-20, before T017)
Real capture `D:\scans\mug1.mp4` came out mostly background and sparse dots. Targets: object
only; solid textured surface; size error ≤ 2 % with the mat, ≤ 5 % with AR tracking or a
known-size reference; works on 15–20 s guided clips. Every change is scored on the real-capture
benchmark (T013h) as well as GSO / DTU. Design: [CAPTURE_AND_QUALITY.md](CAPTURE_AND_QUALITY.md).
- [ ] T013x Short-capture benchmark: pipeline on 10 s / 20 s / full portions of `mug1.mp4` and of the GSO video-rig sequences; report how quality drops with shorter clips
- [ ] T013h Real-capture benchmark: 5 objects × 2 captures (careful + casual) with ruler measurements in `D:\scans\real-bench`; scores object-only share, recognisable shape, dimension error **[user: captures + measurements]**
- [ ] T013c Video object segmentation: SAM 2 video predictor tracks the object through the whole video from an automatic (or one-click) prompt; masks used by COLMAP, VGGT and point filtering by default
- [ ] T013d More frames: 100–150 sharp keyframes from full-resolution video; chunked VGGT with overlap beyond the VRAM cap; COLMAP dense on more reference frames
- [ ] T013e Hybrid: VGGT poses → COLMAP dense MVS when COLMAP SfM registers too few cameras
- [ ] T013f Surface + texture: watertight mesh from the cleaned points, textured from the frames; evaluate a 2DGS-style surface method on the 8 GB GPU (licence + memory check)
- [ ] T013g Newer feed-forward models (VGGT successors, metric-scale models): adopt only if they beat VGGT on DTU, GSO and real captures

## v0.4 — App
- [ ] T017 Expo app shell, theme, navigation, auth: **web first** (user, 2026-12-20); iOS after T018 web
- [ ] T018 3D viewer on web (iOS later) with layers, highlight, touch + arrows; Hunyuan3D-2mv as an opt-in, user-confirmed "AI suggestion" labelled low confidence (user, 2026-12-20)
- [ ] T017i iOS build of the app shell + viewer **[user: iPhone model, Mac / Apple Developer]**
- [ ] T019 Capture levels (user, 2026-12-20): **Quick** (1 photo → labelled generative preview), **Standard** (10–20 s guided clip, default), **Precise** (mat + longer capture); video + webcam on web, auto-capture on iOS **[user: iPhone model, Mac / Apple Developer, real-device test]**
- [ ] T019b Scale without a mat: ARKit/ARCore metric tracking (LiDAR when available), credit-card detection (ISO/IEC 7810 ID-1, 85.60 × 53.98 mm), or a user-entered dimension; every model records its scale source and expected accuracy
- [ ] T019c Live capture guidance: coverage ring, blur / speed warnings, missing-view hints, auto-stop when coverage is sufficient
- [ ] T020 Quick Preview (single-image generative 3D, labelled): the Quick capture level

## v0.5 — Analysis
- [ ] T021 Measurements (distance, thickness, volume) with scale awareness
- [ ] T022 Heat FEA (steady + transient) validated against analytic cases; heatmap in GLB + viewer

## v0.6 — Chat + history
- [ ] T023 Project-aware chatbot (pluggable provider) **[user: provider choice / API key if not local]**
- [ ] T024 History, versions, corrections as constraints, deletion

## v0.7 — Hologram-ready
- [ ] T025 MP4 turntable renderer (presets) + device adapter interface; Send to Hologram disabled

## v0.8 — Medical pack
- [ ] T026 DICOM import + SkullBreak adapter + implant completion benchmark (research-only labels)

## Later
Hand gestures, detail layer devices, transparent/reflective objects, other domain packs, LED fan hardware **[user]**.
