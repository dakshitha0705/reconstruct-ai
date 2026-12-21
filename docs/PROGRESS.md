# Progress

## Needs you
_(Claude Code writes questions here. Empty = nothing blocking.)_
1. *(no action)* **OmniObject3D: blocked: no access.** OpenXLab does not work from India (your
   message, 2026-12-16) and the Drive mirror is over quota. Dropped for now; T003 now uses DTU MVS
   and Stanford-ORB instead (no accounts).
2. *(no action)* **T008b: deferred: licence/gated** (your message, 2026-12-18). Fantastic Breaks
   states no licence (project page and Drive folder); ShapeNetCore is gated on Hugging Face
   (account + form, non-commercial). Neither is downloaded. Revisit if the authors publish terms
   or you request ShapeNet access.
3. *(optional)* **NVIDIA driver update to R580+** would allow COLMAP 4.x (built with CUDA 13.2).
   Driver is still 560.94 (checked again 2026-12-18 after your update), so COLMAP stays at 3.12.6
   and the COLMAP 4.x DTU comparison is not run.
4. *(done)* **Page file** is on D: (`D:\pagefile.sys`, verified by you after a restart, 2026-12-18).
5. *(info)* **Python 3.11 was partly uninstalled** during the C: cleanup (`python.exe` and DLLs
   gone from `AppData\Local\Programs\Python\Python311`). The project venv now uses an official
   Python 3.11.9 (nuget.org package) unpacked at `D:\reconstruct-data\tools\python-3.11.9`; nothing
   was reinstalled. If you reinstall Python 3.11 system-wide, nothing needs to change.
6. *(later, before any commercial use)* **VGGT-1B-Commercial** weights need an application form on
   Hugging Face (account). The benchmark uses the non-commercial VGGT-1B (allowed for development).
   The PoinTr ShapeNet-55 weights (T011) state no licence and were trained on ShapeNet, so they are
   treated as non-commercial too; they are off by default in the router.
7. *(optional, whenever you like)* **Try the pipeline on your own phone video:** print
   `scripts/calibration/charuco_mat_A4.pdf` (or `_A3.pdf` for objects over ~25 cm) at 100 %, stand the
   object on it, film 2 slow turns at two heights, then run
   `cd ai && .venv\Scripts\python -m rai.pipeline run <video.mp4>`. Only rendered videos are tested so far.
8. *(optional, free)* **Colab free-tier** run (T4) for larger generative models needs your Google
   login. Hunyuan3D-2mv was evaluated locally in T012c (off by default).

9. **Real-capture benchmark (T013h):** 5 objects × 2 captures (careful + casual 15–20 s) with ruler
   measurements in `D:\scans\real-bench\<object>\{careful.mp4, casual.mp4, measurements.json}`
   (format in [CAPTURE_AND_QUALITY.md](CAPTURE_AND_QUALITY.md#real-capture-benchmark-t013h)). Film at
   your phone's full resolution: `mug1.mp4` is 1024 × 576, which limits detail.
## Current state
- Release: v0.1 in progress
- `main`: T001–T006 (#1–#7), T006a (#8), T005a (#9), T006b (#10), T007 (#11), T005b (#12), T008a (#13), T009 (#14), T010 (#15), T011 (#16), T012 (#17), T012b (#18), T013 (#19), T014 (#20). `ruff` clean, 202 `ai` tests + 14 `backend` tests pass (GPU and network tests run separately; the T012 GPU test passes).
- Driver still 560.94 on 2026-12-18 → COLMAP stays 3.12.6; no COLMAP 4.x DTU rerun.
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, driver 560.94. RAM 24 GB; C: has ~16 GB free and
  the page file is on D:. Heavy jobs run one at a time; temp files go to D:.
- Caches: `PIP_CACHE_DIR`, `HF_HOME`, `TORCH_HOME` set (user environment) to
  `D:\reconstruct-data\cache\{pip,huggingface,torch}`.
- Next (user priority 2026-12-20): scan quality before the app: T013f surface + texture (next), T013g newer models; T013h real-capture benchmark when your captures arrive. Then T017 web. T008b: deferred: licence/gated.
- Heavy temp files: queue scripts set `TMP`/`TEMP` to `D:\reconstruct-data\tmp`; pytest runs with `--basetemp` on D:.
- Blocked: OmniObject3D (blocked: no access — OpenXLab unavailable from India).

## Done
| Task | Summary | Evidence |
|---|---|---|
| T001 | Dataset layer, GSO adapter (20 objects, 36 views), validate CLI, budget guard | 56 tests; validate 0 errors; 406 MB (merged in #1) |
| T002 | GLB Y-up I/O, depth PNGs, credits, split=test; COLMAP + VGGT behind `rai.recon`; `rai.eval` metrics; `rai.bench` runner | 81 tests (+2 gpu/network); [benchmark report](experiments/2026-12-15-recon-gso-baseline.md): VGGT 60/60 runs ok, Chamfer median 4.64 / 6.04 / 5.45 mm at 36 / 12 / 8 views; COLMAP 11/20, 4/20, 1/20 succeed. Peak VRAM 6586 MB (VGGT). Data root 6.2 GB |
| T002b | Dense video-like rig (216 frames: 3 rings × 72 azimuths, 5° steps); VGGT+BA (VGGT poses refined by COLMAP bundle adjustment) as third method; bad-pose runs (cam RMSE > 0.25 × rig scale) reported separately from the medians | [video-rig report](experiments/2026-12-16-recon-gso-video-rig.md), Chamfer median of good runs: COLMAP 3.37 mm (18 good / 2 bad pose / 0 failed at 216 frames), VGGT 7.58 mm (19/1/0), VGGT+BA 7.15 mm (16/3/1); [sparse-rig rerun](experiments/2026-12-16-recon-gso-sparse-rig.md) |
| T004 | Frame selection (blur, exposure, duplicates, coverage) for video | [report](experiments/2026-12-17-frame-selection.md): 876 of 5220 degraded frames selected, 0 degraded and 0 repeats selected. COLMAP on selected frames 13 good / 4 bad / 3 failed (28.0 cameras registered on average) vs. the same number of evenly spaced frames 9 / 4 / 7 (18.1); paired over 9 objects good in both: selected wins 6, median −0.36 mm |
| T005 | ChArUco A4 mat: detection, triangulation with the method's own cameras, Sim(3) to the mat frame = metric scale + Z-up world | [report](experiments/2026-12-17-mat-scale.md): scale from the mat alone, no GT alignment: abs. scale error median COLMAP 0.20 % (p90 0.62 %, max 1.65 %), VGGT 2.74 % (p90 8.32 %, max 11.7 %); object accuracy median 0.45 / 1.03 mm. Runs: COLMAP 15 ok / 5 failed, VGGT 14 / 6. Failures: 10 = mat hidden or reduced to a line by objects 274–318 mm long, 1 = fit rejected by the new RMS gate |
| T006 | GT-free ensemble scorer: picks a run per object or asks for more captures | [GSO report](experiments/2026-12-17-ensemble-scorer-gso.md): video rig 32 good / 2 bad pose / 6 asked, Chamfer median 3.66 mm (always VGGT 38/2/0, 7.58 mm; always COLMAP 26/6/8, 3.41 mm); sparse rig 43/8/9 vs always VGGT 52/8/0 (worse). [Real-image report](experiments/2026-12-17-ensemble-scorer-real.md): DTU = oracle (0.94 mm official); Stanford-ORB 24 good / 1 bad / 3 asked vs always VGGT 28/0/0 (worse) |
| T003 | Real-image benchmarks without accounts: DTU MVS 2014 (15 scans, official metric reimplemented) and Stanford-ORB (14 objects, scale unknown → % of GT diagonal); OmniObject3D blocked | [DTU report](experiments/2026-12-17-recon-dtu.md): official overall mean COLMAP 0.95 / 1.40 mm (49 / 12 views), VGGT+BA 1.65 / 2.08, VGGT 2.52 / 2.70; 1 failure in 90 runs. [Stanford-ORB report](experiments/2026-12-17-recon-stanford-orb.md): Chamfer median (% GT diag.) at 48 views COLMAP 1.47 (10 good / 0 / 4 failed), VGGT 3.99 (14/0/0), VGGT+BA 14.6 (7/2/5); at 12 views COLMAP fails 12/14. Data: DTU 3.2 GB raw + 1.8 GB processed, ORB 3.5 GB + 1.0 GB |
| T006a | DTU gap: our metric vs. the official protocol, step by step | [report](experiments/2026-12-17-dtu-gap.md): no metric bug (GT scored as prediction: acc 0.00 mm, comp ≤ 0.05 mm). Overall mean with camera-centre alignment vs. ICP onto GT: COLMAP 0.95 → 0.74, VGGT 2.52 → 0.88, VGGT+BA 1.65 → 0.95 mm. Alignment explains ~77 % of VGGT's gap; the rest (0.88 vs. paper 0.38) cannot be attributed (paper protocol unspecified). Other benchmarks unchanged (they already use the same alignment) |
| T005a | A3 ChArUco mat (9 × 12 × 30 mm, ids 100–153), auto-selected vs. A4 | [report](experiments/2026-12-18-mat-scale-a3.md): 19/20 ok for COLMAP and VGGT (A4: 15/20, 14/20); only the toaster (288 × 318 mm footprint) fails. Abs. scale error median COLMAP 0.07 %, VGGT 5.71 %. One COLMAP "+16.3 % scale error" turned out to be a benchmark artefact (T005b: 0.13 %); max now 0.36 % |
| T006b | `python -m rai.pipeline run <video\|folder>`: frames → COLMAP / VGGT / VGGT+BA → scorer → mat scale → point-cloud GLB (`source = observed`) + report | [report](experiments/2026-12-18-pipeline-videos.md): rendered videos, GT only afterwards: Whey tub (A4) acc. median 0.32 mm, F@2 mm 0.76, extent within 5 mm; TZX shoe (A3) 0.51 mm, F@2 mm 0.67, but leftover background inflates the bounding box |
| T007 | Synthetic damage generator: chip, rim break, missing region, fracture (manifold3d booleans) + scan gaps, labelled separately (original_state / surface / visibility) | [report](experiments/2026-12-18-damage-synth-gso.md): 100 GSO samples (5 per object), 0 failed, 126 MB, ~5 min. 18/20 meshes watertight after welding; 2 get open cuts (no fracture surface). 240° camera gap → 27–36 % unobserved area, never labelled as damage |
| T005b | Mat benchmark: robust GT reference scale (`umeyama_robust`, column `cam_outliers`); `--rescore-colmap` re-scores from cached cameras | [A3 report](experiments/2026-12-18-mat-scale-a3.md): Black_Forest +16.30 % → +0.13 % (3 COLMAP cameras ~910 mm off had biased the reference; the mat fit had already rejected them). COLMAP A3 abs. scale error median/p90/max 0.08 / 0.17 / 0.36 %. [A4 report](experiments/2026-12-17-mat-scale.md) summary unchanged. VGGT rows rerun after C: was freed: A4 median 2.74 % (unchanged), A3 5.71 → 5.75 %. OOM retry verified on the GPU (36 → 27 → 20 frames, succeeded) |
| T008a | Cross-dataset dedup (D2 shape distribution, 4096 points, L1 < 0.03) + splits (assigned split never changes; a group with a test member is all test; new groups hash 80/10/10); `python -m rai.data splits` | [report](experiments/2026-12-18-dedup-splits.md): 69 records → 49 groups; each `gso-video:X` grouped with `gso:X`, no different objects merged (closest different pair L1 0.044; resampling noise ≤ 0.023). All 69 test (all are benchmark objects). T007 samples moved to `derived/gso-damage`; `validate` 0 errors |
| T009 | Damage map without learning: free-space votes of the cameras (front side only, voxelized scan, ≥ 2 votes = missing, 1 = uncertain, 0 = unobserved); observed points next to a missing place and turned away from it = fractured; `python -m rai.damage map-eval` | [report](experiments/2026-12-18-damage-map.md), 100 T007 samples: observable missing points → missing 1.00 (median), all missing → missing 0.89 (the rest unobserved/uncertain, never seen); unobserved → missing 0.00; fracture precision 0.66, recall 0.28; false damage verdict 2/20 undamaged samples (thin overhangs). 185 tests |
| T010 | Completion router + symmetry strategy: mirror planes and rotation axes detected on the observed points, scored only where a camera could see; the first candidate that fills ≥ 20 points wins, else "ask the user"; fills only places the cameras saw empty, `source = predicted`, observed points untouched; `python -m rai.completion eval` | [report](experiments/2026-12-19-completion-router.md), 100 T007 samples, test half (7 objects) at fill gap 2, threshold 0.9: 24/35 routed, precision 0.99, removed coverage 0.52, unseen coverage 0.00 (never-seen surface left to T011/T012). Undamaged objects: 3/20 still get a wrong fill above the threshold. 189 tests |
| T011 | Learned completion baseline: PoinTr (MIT code, ShapeNet-55 weights treated as non-commercial) loaded with pure-torch stand-ins for its CUDA ops; router step after symmetry; `python -m rai.completion eval --learned` | [report](experiments/2026-12-19-learned-completion.md): **does not help, off by default.** Its confidence is ≥ 0.93 on 90/100 samples, but its gap points are 0.02 precise on the tune half (0.33 on the test half). Behind symmetry it drops tune-half router precision from 1.00 to 0.13–0.35. Cause: the checkpoint completes only in the complete shape's frame (sphere: 2122 gap points vs 0 with the partial normalized). 192 tests |
| T012 | Generative completion, free models only (user, 2026-12-19): TripoSR (MIT code + weights, 2.3 GB VRAM) generates a shape from the largest-silhouette view, registered to the scan by two-sided similarity ICP from 48 starts; router step after symmetry; `python -m rai.completion eval --generative` | [report](experiments/2026-12-19-generative-completion.md): **does not help, off by default.** Gap precision at fill gap 2: median 0.02 tune / 0.09 test. Its confidence is meaningful (≥ 0.8: median precision 0.60, < 0.7: 0.01) but only 15/80 damaged samples reach it. Behind symmetry at 0.85 on the tune half: +2 routed, precision/coverage unchanged (1.00 / 0.42), undamaged wrong fills 3 → 4. 195 tests |
| T012b | Retrieval completion: index of all 1030 GSO shapes (CC-BY 4.0; mesh only via HTTP Range, 222 MB); size filter + D2 rank, rigid one-sided ICP of the top 8, best fit wins; sample's own object and same-shape duplicates excluded; `python -m rai.completion index`, `eval --retrieval` | [report](experiments/2026-12-19-retrieval-completion.md): **helps on shoes only, off by default.** Confidence ≥ 0.8: median precision 0.85 (< 0.5: 0.02). Behind symmetry at 0.80 (tune): +10 routed, precision 0.99, coverage 0.42 → 0.50, undamaged wrong fills 3 → 5; 10 of the 12 samples it takes over are shoes. Test half: 1 damaged sample routed, precision 0.42. 198 tests |
| T012c | Generative completion with Hunyuan3D-2mv (Tencent community licence, accepted by you): shape model fp16 on the 8 GB GPU (peak 5.96 GB, ~3.8 min/sample), up to 4 rig views, registered like T012; `eval --hunyuan`; the eval now resumes from `<out>.partial.csv` | [report](experiments/2026-12-20-hunyuan-completion.md): **better than TripoSR, but does not help behind symmetry; off by default.** Median gap precision 0.46 over damaged samples (TripoSR 0.02/0.09); ≥ 0.95 confidence: 0.89, < 0.80: 0.02. Router at 0.90 (tune): +21 samples but precision 1.00 → 0.81, undamaged wrong fills 3 → 5; at 0.95: +6 tune / +3 test, precision unchanged, 6 of 9 without a useful fill, coverage 0.42 → 0.36. 5 new tests (1 GPU) |
| T013 | Watertight solids: observed + fill points, flat ground cap on the mat, screened Poisson, voxel rebuild from ray-cast occupancy when Poisson is not closed (reported not watertight if occupancy is unreliable); per-vertex `source` in GLB (`_SOURCE`); `python -m rai.completion mesh-eval`; pipeline writes `solid.glb` with the mat | [report](experiments/2026-12-19-solids.md): watertight 89/100 observed-only (all failures are 240° gap scans: 11/50); observed points within 0.38 tol of the solid (p95, every sample); median F@tol 0.844 tune / 0.884 test; router fill adds median +0.002–0.003 F (better on 30/46). Predicted vertices (cap, interpolation, fills) are 0.31–0.49 on the true surface. 202 tests |
| T014 | Backend: `backend/` (`rai_backend`): FastAPI (`/health`, `/jobs`), Postgres `jobs` table claimed with `FOR UPDATE SKIP LOCKED`, heartbeats + stale requeue, worker `python -m rai_backend.worker`; job sources must be inside the upload root; tests on an embedded Postgres 16 (`pgserver`, Apache-2.0) | [report](experiments/2026-12-19-backend-e2e.md): real run API → queue → GPU worker → pipeline on the rendered whey video, done in 42 s. Found: the pipeline solid wrapped background (480 mm wide for a 122 mm tub; 75 % of points are background), so `--solid` is now opt-in and experimental; T013b added. 14 backend tests |
| T013b | Object isolation before solids: VGGT cross-view depth check (≥ 2 other views agree within 1 %) + SAM 2.1-small silhouette vote (prompt from the mat frame) + small-component removal; pipeline solid now **on by default** (`--no-solid`), isolation on (`--no-isolate`), masks in `masks/` | [report](experiments/2026-12-19-object-isolation.md): rendered mat videos, solid extent vs. GT with both filters: Whey (VGGT) 123.5 × 122.8 × 173.7 vs 122 × 122 × 169 mm (no filter: 480 × 478 × 334), TZX (VGGT) 108 × 294 × 152 vs 107 × 293 × 146 (no filter: 518 × 510 × 403); default pipeline (COLMAP chosen) within 4.4 % on every axis on both; TZX model box 392 → 294 mm. Neither filter alone fixes VGGT. 6 new tests (+1 GPU) |
| T015 | Supabase schema: versioned SQL migrations (`database/migrations`, runner `python -m rai_backend.migrate`, advisory lock, one transaction, `schema_migrations`); 15 app tables with RLS on all (owner-only; jobs read-only to owners; categories/domain packs readable); private Storage buckets `captures`/`artifacts` with own-folder policies; signed upload/download URLs via `rai_backend.storage`; local tests stub `auth`/`storage` on plain Postgres | Applied to the real project 2026-12-19: 16 tables, RLS on every one, both buckets private, 4 storage policies; rerun applies nothing. Live checks (`pytest -m network tests/test_supabase_live.py`): signed upload → signed download returns the same bytes; the anon key reads no table rows and lists no objects. 31 backend tests (+2 network) |
| T016 | `/v1` API (`rai_backend.api`): Supabase access tokens verified with the project's public keys (JWKS, ES256; PyJWT, MIT), each request one transaction as role `authenticated` with the token's claims so the T015 RLS policies decide access; projects CRUD (delete removes Storage files first), captures with signed upload URLs, upload check against Storage, view availability, `reconstruct` jobs (inserted by the backend), job status, artifacts with signed download URLs; internal `/jobs` now hides users' jobs | 20 new tests: 7 bad-token cases → 401; user B gets 404 on user A's project, capture, view, job and artifacts; full flow with in-memory Storage; project delete removes its files; recursive Storage listing and a guard that refuses to delete a whole bucket or user. Live test on the real project (throwaway user, real token, DB and Storage; cleaned up: 0 users/rows/objects left). `reconstruct` jobs stay queued until T016b |
| T016b | Worker runs `reconstruct` jobs: capture downloaded from Storage, `rai.pipeline`, outputs uploaded to `artifacts/<user>/<project>/job-<id>/`, one version + artifact rows per job (units `m` only with mat scale; no model → reports kept, no version; requeue does not record twice) | 3 new tests + Storage download/upload test (45 backend tests). **Live end-to-end on the real project** (rendered whey-tub A4 video, throwaway user, all deleted after): with COLMAP: 11.4 min, COLMAP chosen, point cloud 122.0 × 126.9 × 169.2 mm, solid 121.9 × 124.3 × 174.4 mm vs GT 122.3 × 122.0 × 169.0; VGGT only (no `RAI_COLMAP_BIN`): 2.3 min, solid 123.1 × 122.8 × 173.6 mm but the point cloud keeps stray points (250 × 237 × 205 mm), which the viewer will show. The worker needs `RAI_COLMAP_BIN` set for the default result. Follow-up (user, 2026-12-20): a VGGT-only result because COLMAP is unavailable is flagged `fallback: VGGT only (COLMAP unavailable)` in the report (warning line), `report.json`, the job result and the version notes, for the viewer to warn; the worker logs a warning at startup when COLMAP cannot run |
| T013x | Short-capture benchmark: mug1 10/20/45 s through the pipeline; GSO video rig cut short (first 72/36 frames, new `--contiguous`) and as a faster full loop (216/72/36 spread) | [experiment](experiments/2026-12-21-short-captures.md). Coverage matters more than duration: 72 frames over the whole path ≈ all 216 (COLMAP chamfer 3.49 vs 3.37 mm); stopping after half a loop doubles it (7.69 mm). VGGT is flat with frame count (28-frame VRAM cap). mug1: 20 s as good as 45 s; all keep the background (T013c). First VGGT pass hit an unexplained VRAM shortage on 69 runs; that error is now transient and those runs were redone |
| T013c | SAM 2 video object segmentation, on by default (`--no-segment`, `--click FRAME,X,Y`): automatic prompt on the frame's centre line, tracked forward and backward; masks filter points only (poses use the whole image, `ReconInput.mask_features=False`); SAM 2 freed before reconstruction; far-away points dropped when there is no mat | [experiment](experiments/2026-12-21-video-segmentation.md). mug1 (no mat): mug tracked in 24/24 and 48/48 keyframes; the model is now the mug only (20 s: bbox 84 × 43 × 101 → 1.6 × 1.5 × 2.2 units; 45 s: rim and handle visible) instead of mostly room. With the mat (rendered whey tub / runner): unchanged vs. before (whey acc. median 0.25 mm, F@2mm 0.78; runner 0.50 mm, 0.67). Three failures found and fixed on the way: masked features left 2/31 cameras, SAM 2 on the GPU halved VGGT's frames, a single centre prompt kept only the tub's label |
| T013d | More frames: pipeline defaults now keyframe spacing 0.025 (was 0.05), at most 120 keyframes (was 48), COLMAP dense on 72 references (was 36); new `--target-motion`, `--colmap-dense-refs`. Chunked VGGT (`vggt_chunked`, up to 150 frames in 28-frame passes joined by a Sim(3) fit on 4 shared anchor frames) added but opt-in | [experiment](experiments/2026-12-21-more-frames.md). Pipeline: whey tub F@2mm 0.77 → 0.86, completeness p90 10.0 → 5.7 mm; runner F@2mm 0.67 → 0.71; mug1 every keyframe registered, 2.5–3x the points; solid size unchanged (within 0.4 %); COLMAP ~15 min instead of ~8. COLMAP 72 vs 36 dense refs (5 GSO objects, 216 views): chamfer median 4.47 → 3.84 mm. Chunked VGGT: after ICP better than VGGT (2.64 vs 3.78 mm), but not on the primary metric (7.45 vs 7.63 mm at 72 views, 8.28 vs 7.58 at 216), more bad-pose runs, 7–12x slower |
| T013e | Hybrid reconstructor (`hybrid`): VGGT cameras seed COLMAP triangulation, registration of the remaining frames and bundle adjustment, then COLMAP dense stereo. Pipeline runs it only when COLMAP places < 50 % of keyframes; it fails (pipeline keeps VGGT) below 5 triangulated seed points per view | [experiment](experiments/2026-12-21-hybrid.md). GSO video rig, 20 objects: where COLMAP is weak (17/20 at 36 views), with the gate the hybrid beat VGGT on 7, lost on 4, median chamfer 5.82 vs 7.42 mm; at 72 views 3/3 better (5.00 vs 12.39). Where COLMAP works, COLMAP beats it (14/14). ~8 min/object, ~7.9 GB VRAM peak. Gate threshold tuned on the same benchmark |

## Decisions log
- 2026-12-21 (T013e): the hybrid is a fallback for when COLMAP fails, not a replacement: COLMAP beat it on every object where COLMAP worked. It lost badly to VGGT on dark/plain objects with few triangulated points, so it now refuses to run below 5 points per view (chosen on the same benchmark; re-check on T013h). The GSO benchmark was interrupted once when another program took ~4 GB of the GPU; it resumed from cached runs.
- 2026-12-21 (T013d): chunked VGGT stays opt-in. Passes misplace each other slightly; that costs more than the extra frames gain until a joint refinement exists (revisit with T013e). More keyframes + dense references become the default despite ~2x COLMAP time, because the user's main complaint was sparse results and size accuracy did not change.
- 2026-12-21 (disk): `RAI_DATA_ROOT` had grown to 50 GB (budget 40). Freed: pip cache (5.5 GB), superseded chunked-VGGT runs (2.2 GB), frames/masks/workspaces of finished pipeline benches (2.2 GB, incl. mug1 frames), archived T002 29-frame point clouds (0.7 GB). Now 39.5 GB. Reports and CSVs kept.
- 2026-12-21 (T013c): object masks never restrict feature matching in the pipeline: a plain object alone has too few features for poses (2/31 cameras on the whey tub). Benchmarks keep masked features (`mask_features=True`) so earlier numbers stay comparable.
- Depth maps are saved (16-bit PNG, mm) — user approved.
- Dataset credits stored per record; shown in app later (Credits screen + sample objects).
- All GSO records `split: test` until dedup exists (no training yet).
- T002: T001 was unmerged and `gh` unauthenticated, so T002–T006 were stacked and merged forward.
  Once `gh` worked, each PR was squash-merged in order; before the next PR, `main` was merged into
  the next branch (no rebase/force-push), after checking that `main` equalled the previous branch's
  head and the next branch contained it, so each PR showed only its own task.
- T002: COLMAP 3.12.6 instead of latest 4.2.1 (4.x needs CUDA 13 / newer driver).
- T002: VGGT runs aggregator in bf16, camera/depth heads in fp32 (depth precision), no point/track
  head; frames capped from free VRAM at runtime and recorded per run.
- T002: both methods receive GT object masks (COLMAP: features; VGGT: point filter); poses and
  intrinsics are never given. COLMAP uses one shared SIMPLE_RADIAL camera (as for a phone video).
- T002: accuracy = exact point-to-mesh distance (100k samples would bias F@1mm); completeness =
  100k GT samples, as specified.
- T002: VGGT weights are streamed tensor by tensor onto the GPU (safetensors' loader needs ~5 GB
  free commit, which this machine did not have).
- T002: an anti-aliasing hypothesis for COLMAP's failures was tested (4×4 supersampling) and
  rejected; renders were left unchanged.
- T002: tools (COLMAP) and model weights live under `RAI_DATA_ROOT/tools` and `/models` so they
  count against the disk budget.

- T002b: VGGT+BA triangulates SIFT tracks with VGGT's cameras, bundle-adjusts, and re-poses VGGT's
  depth with the refined cameras (not COLMAP dense stereo), to isolate the effect of BA on poses.
- T002b: COLMAP on video uses keyframe MVS (≤ 36 dense references, each matched against its 10
  nearest keyframes by camera centre) so geometric consistency has depth maps to check against.
- T002b: CUDA errors, host-memory exhaustion and externally killed COLMAP are transient (not cached;
  the benchmark exits for a fresh-process retry) instead of recorded failures.
- T003: OmniObject3D replaced by DTU MVS 2014 (citeware: cite the papers; commercial terms not
  stated → benchmark only) and Stanford-ORB (MIT, stated in the paper's appendix). Licences read
  from the official pages and stored per record.
- T003: DTU members are read out of the official zips with HTTP range requests (one request per
  member, ~1.3 MB/s); the 100 GB+ archives are never downloaded whole. Stanford-ORB tarballs are
  streamed once, keeping only the first scene per object.
- T003: Stanford-ORB has no metric scale; records use units `normalized` (`scale_known: false`),
  and reports compare it via Chamfer as % of the GT bounding-box diagonal.
- T003: DTU's official MATLAB metric reimplemented in `rai.eval.dtu` (0.2 mm reduction, ObsMask,
  plane, 20 mm cutoff); the scorer is judged on it for DTU, since the generic Chamfer counts
  unmasked background against the reference points.
- T003: COLMAP's fused points are kept only inside the object masks (vote over COLMAP's own
  cameras), as VGGT's depth is. Without it COLMAP's ORB clouds included floor and walls (Chamfer
  median 76 → 12.5 at 48 views after the fix). GSO results predate the filter; their renders have
  empty backgrounds, so they were not rerun.
- T005: a mat fit with corner RMS > 1/4 square (6.25 mm) is rejected: one COLMAP run had a 39 mm
  fit and a 38 % scale error. The threshold comes from the square size, not from tuning on GT.
- T006a: camera-centre Sim(3) stays the primary alignment (no GT geometry used); ICP onto GT is
  reported only as a diagnostic.
- T005a: A3 markers use ids 100–153 of DICT_5X5_250, so neither mat's detector reads the other;
  the pipeline picks the mat with the most detected corners.
- T006b: the pipeline output is a point cloud (glTF POINTS + `_SOURCE` uint8 attribute) — a
  fitted surface would be predicted geometry. No model is written when the scorer trusts no method.
- T006b: VGGT uses 28 frames (as the benchmarks), retrying with 25 % fewer on OOM; finished,
  successful method runs are reused on a rerun.
- T007: the scan-gap default is 240°: a 90° gap barely changes the unobserved area (cameras see
  around it). Gap is alternated per object (not tied to the damage kind). Booleans via manifold3d
  (Apache-2.0). Inside tests use open3d occupancy (trimesh needs rtree, not installed).
- Repo: `.gitattributes` marks PDF/PNG/GLB/... binary (autocrlf had altered checked-out PDFs).
- Disk: COLMAP intermediates of finished runs deleted (−3.3 GB); CSVs, reports, result.json and
  point clouds kept.
- T006: scorer thresholds were not tuned on ground truth; where it does worse than a fixed method
  (GSO sparse rig, Stanford-ORB) the reports say so.

- T009: a camera votes only for the front side of a query surface. Without it, the 3-voxel blind
  spot at the end of each ray (needed so a hole's own rim does not block it) let cameras see
  through thin parts: 20/20 undamaged samples were called damaged. Cost: missing → missing 1.00 →
  0.89, the lost points being back-facing to every camera (unobserved is the honest answer).
- T009: fractured = within 3 voxels of a missing point and |cos| of the normals < 0.7, chosen on a
  grid over all 100 samples (precision 0.36 → 0.66, recall 0.42 → 0.28): a false fracture label
  misleads completion more than a missed one. Roughness (surface variation) rejected (AUC ≈ 0.5
  on the fracture kind) and removed.
- T009: symmetry moved to T010, where completion geometry exists to compare against. The damage
  map is not wired into `rai.pipeline` yet (needs completion query points).

- T010: symmetry fills only `missing` places. Run 1 showed fills in never-seen places were right
  only 0.45–0.58 of the time, against 0.93 in places the cameras saw empty.
- T010: candidates are tried in order until one fills ≥ 20 points. The best-supported mirror on a
  bitten cylinder passed through the bite (support 1.0, filled nothing). Test-half coverage went
  from 0.29 to 0.68 at gap 1.
- T010: fill gap 2 × tol, threshold 0.9, both chosen on the tune half (13 objects). Gap 2 gives
  precision 1.00 / coverage 0.42 against 0.80 / 0.57 at gap 1. A wrong predicted point costs more
  than a gap left for the next strategy.
- T010: the router must only run on objects judged damaged (damage map or user). Not enforced in
  code yet; to be enforced when it is wired into the pipeline.

- T011: PoinTr stays out of the default router. No threshold on its visible agreement made its
  fills trustworthy on the tune half. Kept in code and eval as a baseline for later models.
- T011: only the ShapeNet-55 checkpoint was tried. The PCN checkpoint's input scaling is
  undocumented, so it was deleted unevaluated; AdaPoinTr weights are partly unpublished. The two
  downloads (926 MB) exceeded my 500 MB budget estimate (11.4 GB was free); 416 MB is kept.

- T012: TripoSR chosen as the only candidate that is free, fits 8 GB and needs no account or licence
  acceptance. TRELLIS/TRELLIS.2 need 16/24 GB; SAM 3D and Stable Fast 3D are gated; Hunyuan3D-2's
  licence binds you (left in Needs you, not accepted for you). Colab needs your login.
- T014: the backend is its own package (`backend/`, spec layout) in the same venv. Tests start a real
  Postgres with `pgserver` (pip, no Docker or system install). No auth yet; binds to 127.0.0.1.
- T014: the pipeline solid is now opt-in (`--solid`). The T013 pipeline test used a clean rendered box;
  on a rendered video the background points made the solid meaningless.
- T014: `.env.example` got `RAI_DATABASE_URL` and four optional job settings. Checked 2026-12-19, after
  you allowed reading it (the deny rule is now `Read(./.env.local)`; `Read(./.env)` is kept): no
  duplicates, and every `RAI_*` variable the code reads is listed.
- T013: a vertex is `observed` only within tol of an observed point; all other surface (fill, ground
  cap, Poisson interpolation across holes) is `predicted`. Observed points are never moved; the
  mesh passes within 0.38 tol of them.
- T013: the ground cap (flat footprint on the mat) is an assumption, labelled predicted. It removed
  Poisson's balloon through the floor (PEPSI: F 0.73 -> 0.92).
- T013: when Poisson is not closed, a voxel solid from ray-cast occupancy replaces it; when that
  occupancy is unreliable, the solid is reported as not watertight instead of being forced closed.
- T013: the pipeline makes a solid only with the mat (the cap needs the mat plane), from observed
  points only; completion is not run in the pipeline (router only on objects judged damaged).
- T012b: retrieval stays out of the default router: its tune-half gain is almost all shoes (a category
  GSO covers densely) and the test half routes one damaged sample, at 0.42. Threshold 0.80 is a tune
  candidate. It is the strategy to revisit with a larger licence-filtered library or real captures.
- T012b: retrieval registration is rigid and one-sided (scan → library), with fit-chosen starts that
  line up footprint ends. T012's two-sided similarity fit slid and shrank a box away from its broken
  end (test).
- T012b: `HttpRangeFile` now opens with a 1-byte ranged GET instead of HEAD (Gazebo Fuel answers HEAD
  with 405); checked by hand against Fuel and DTU, no automated test.
- T012 (corrected): the registration uses 48 starts, not 192 as first reported.
- T012: it stays out of the default router, like PoinTr. Next is retrieval completion (T012b, added
  to the roadmap per your instruction) before T013.
- T012: scikit-image marching cubes stands in for `torchmcubes` (no compile); a test checks the axis
  order. Weights (1.68 GB) at `models/triposr`, pinned by sha256.
- T013b: SAM 2 masks are used only to filter points after reconstruction, never as
  reconstruction inputs (background texture helps the camera poses). Model: SAM 2.1-small
  (Apache-2.0, 184 MB), chosen for size; tiny and larger models were not compared. The largest valid mask is
  taken because SAM 2 ranks part masks (label, lid) higher.
- T013b: the VGGT depth check is off in the reconstructor (benchmarks unchanged) and on (2 views)
  in the pipeline; COLMAP's fusion already has its own.
- T013b: the solid is on by default again (both acceptance videos within 5 % on every axis).
- 2026-12-19: `.env.example` held your real Supabase/HF values (uncommitted); they were moved
  unchanged to a new gitignored `.env` and the example keeps names only (PR #22). Freed 1.6 GB on D:
  (old pytest temp folders, pip cache) before downloading Hunyuan3D-2mv (4.9 GB) and SAM 2.
- 2026-12-19: `diffusers` (for Hunyuan) pinned to 0.39.0 with `huggingface-hub` 0.36.2: the latest
  diffusers pulled huggingface-hub 2.x, which `transformers` 4.57 rejects.
- 2026-12-19 (T015): plain SQL migrations + a 40-line runner instead of the Supabase CLI or
  Alembic: no new tool or Docker, and the same files run on the test Postgres (with `auth`/`storage`
  stubs) and on Supabase. Large files live only in Storage, reached by signed URLs minted with the
  service-role key on the server; Storage policies also limit signed-in users to their own
  `<user id>/` folder. The live checks are `network`-marked and skip without the Supabase env.
- 2026-12-20 (T016): tokens are checked against Supabase's published public keys, not a shared
  JWT secret (this project signs with ES256), so the backend holds no extra secret. Access control
  stays in Postgres: the API runs each request as `authenticated` with the token's claims rather
  than filtering by owner in Python, so a missed `WHERE` cannot leak another user's rows.
- 2026-12-20 (user): Supabase project stays in Tokyo for now; revisit before real users or any
  medical data.
- 2026-12-20 (user): Hunyuan3D-2mv stays off for automatic completion. Plan it in the viewer as an
  opt-in, user-confirmed "AI suggestion", labelled low confidence (predicted geometry, never merged
  without confirmation).
- 2026-12-20 (user): build the web app first (T017 web + T018 viewer on web) before any iOS work.
- 2026-12-20 (user): product requirement from real testing: capture levels Quick / Standard
  (default, 10–20 s guided) / Precise (mat); scale without a mat from AR tracking (LiDAR when
  available), an ID-1 card or a typed dimension, always recorded with its source and expected
  accuracy; live capture guidance. Scan quality (T013c–T013h) comes before the app. Design in
  [CAPTURE_AND_QUALITY.md](CAPTURE_AND_QUALITY.md). Expected accuracy for AR / card / typed scale is
  shown only once measured (rule 3).

## Known problems
- Dedup uses D2, a weak descriptor with a thin margin (0.023 noise vs 0.042 closest different pair).
- COLMAP is not deterministic across runs on GPU: a rerun of Stanford-ORB changed which objects
  register (e.g. blocks 48 views: 10 → 2 cameras). Single runs per configuration.
- VGGT's poses on Stanford-ORB are off by ~5–10 % of the camera ring (12× COLMAP's), so the T006
  scorer sees COLMAP and VGGT "disagree" at its 10 % threshold and asks for more captures or picks
  an unconfirmed run (teapot 12 views: bad pose returned). Follow-up for T006: a pose check that
  does not depend on VGGT's accuracy (e.g. reprojection error of each method's own tracks).
- VGGT's DTU official error: 2.52 mm with our camera-centre alignment, 0.88 mm with ICP onto GT,
  paper 0.38 mm. The remaining gap cannot be attributed (T006a).
- `rai.bench.recon` (main reconstruction benchmark) still aligns with a plain fit over all cameras;
  runs with misplaced cameras are flagged as bad pose and reported separately, so the numbers stay
  comparable with earlier reports.
- Pipeline models can keep floating background points above the mat (TZX: box 301 × 392 mm for a
  107 × 293 mm shoe). Needs an outlier filter or segmentation.
- VGGT can hit CUDA out-of-memory when the GPU or host is busy; it retries with 25 % fewer frames.
- 2 of 20 GSO meshes are not watertight even after welding; T007 gives them open cuts without a
  fracture surface.
- The A4 mat (175 × 250 mm board) fails when the object hides it: all 10 mat failures are objects
  274–318 mm long whose renders show no mat or only one line of corners. Footprint alone does not
  predict it (PEPSI, 403 mm long, succeeds), so there is no simple size rule yet. Larger objects
  need a larger mat (e.g. A3); the app should warn when the mat is not detected.
- VGGT on 8 GB uses at most ~31 frames (measured cap); 36-view runs used 29 frames.
- Some VGGT runs "succeed" with failed poses (camera RMSE of hundreds of mm, see report). A pose
  sanity check belongs in the ensemble scorer (T006).
- Machine has only ~8 GB free commit (RAM + page file) while other apps run; large model loads must
  stream weights (done for VGGT).
- T009 damage map: hidden surfaces closer than 3 voxels to the lip or wall that hides them are
  still called missing (Surface Saver ring 0.25, toaster 0.13 of unobserved points); both false
  damage verdicts come from this. Fracture recall is low (0.28) and missing_region with a 240° gap
  has fracture precision 0.03. Tested on synthetic damage only (no licensed real set).
- T010 completion: a mirror image landing in seen-empty space looks like a hole. On undamaged
  objects 14/20 get wrong proposals at gap 2, 3/20 above the 0.9 threshold (43–84 points). Small
  or blocky objects can pick a wrong plane (Granimals: diagonal mirror). Never-seen surface is not
  completed. Synthetic damage only; 7 test objects.
- T011 learned completion: the PoinTr ShapeNet-55 checkpoint only completes partial clouds given
  in the complete shape's normalized frame, which a scan cannot provide. Making it useful would
  need fine-tuning on scan-like partials (needs licensed training data).
- Pipeline solid (T013/T014): background points left after the mat crop (75 % of points on the
  rendered whey video) are meshed with the object. Opt-in until T013b.
- T013 solids: sparse scans (240° gap) fail to close in 11/50 cases. Floating background points in
  real captures would be meshed (pipeline solid tested on a rendered box only).
- T012b retrieval completion: D2 dedup misses same-product re-scans (Retail_Leadership_Summit
  matched its twin), so exclusion is imperfect. Retrieved geometry is CC-BY and will need
  attribution in outputs once wired in (Library.info carries it).
- T012 generative completion: single-view TripoSR invents the hidden side and reproduces damage
  visible in its input view; it is run on grey untextured renders (off its training distribution).
  Registration fit is median 0.56. Synthetic data only.
