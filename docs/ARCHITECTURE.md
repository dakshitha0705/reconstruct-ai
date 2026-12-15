# Reconstruct AI — Architecture & Decisions (v0, 2026-12-15)

## 1. Product in one line
Capture any object → measured 3D model → damage map → AI-completed model (labelled) →
view / measure / simulate / export → (future) holographic LED fan.

## 2. Decisions log
| # | Decision | Reason |
|---|---|---|
| D1 | Scope is **any object**; implemented in priority order: rigid tabletop → small/fine detail → large → medical (CT) → transparent/reflective | One architecture, staged delivery |
| D2 | **Platform + domain packs** (industrial/repair first, medical second, then heritage, dental, prosthetics) | Add fields without rebuilding the core |
| D3 | **Two layers always**: scanned (measured) and AI-completed (plausible). User toggles; predicted regions are flagged everywhere | Accuracy *and* realism, honestly |
| D4 | **No manual photo clicking by default**: auto-capture (ARKit pose-triggered) → video with frame selection → manual as fallback. Laptop webcam supported (object moves, camera fixed) | Usability |
| D5 | **Quick Preview** mode: single-image generative 3D, labelled "AI-imagined", disabled for measurement/simulation | Instant feedback while real reconstruction runs |
| D6 | **Reconstruction ensemble**: classic SfM/MVS (COLMAP/GLOMAP) + feed-forward (VGGT family, metric-scale variants) + high-detail refinement (Gaussian splatting / neural surfaces). Score each result, keep the best | No single method handles every object |
| D7 | **Completion router**: symmetry → retrieval (Objaverse-XL index) → learned (PoinTr family) → generative prior (TRELLIS.2 / Pixal3D / SAM 3D, registered to the scan, gap-fill only) → user-guided | Pick the most trustworthy method per object |
| D8 | **Metric scale** via printed ChArUco mat (`scripts/calibration`), LiDAR when available, or metric feed-forward models | Measurements and simulation need real units |
| D9 | **Datasets first**: the pipeline is built and benchmarked on public datasets before real captures (see `DATASETS.md`) | Measurable progress without hardware |
| D10 | **Compute**: local Windows laptop GPU for now; cloud GPU only when a model doesn't fit | Zero cost to start |
| D11 | **Storage**: datasets on `D:` (~50 GB now, external HDD later) under `RAI_DATA_ROOT`; app data in Supabase Storage; DB in Supabase Postgres with RLS | Large files out of DB rows |
| D12 | **App**: Expo (React Native + TypeScript) for iOS **and web** from one codebase; native-only features (LiDAR, Object Capture, hand tracking) gated by platform | Phone + laptop |
| D13 | **Backend**: FastAPI + Postgres-backed job queue (`FOR UPDATE SKIP LOCKED`) + GPU worker | No blocking requests, no extra infra |
| D14 | **Interchange**: GLB with per-vertex attributes (`source`, `uncertainty`, simulation fields); also PLY/OBJ/STL | One file drives viewer highlights and heatmaps |
| D15 | **Model licences checked before adoption**; research-only assets tracked per record | Keeps a product path open |
| D16 | **Hardware adapters** (LED fan, thermal camera, microscope, turntable) behind one interface; "Send to Hologram" disabled until a device is verified | Spec section 18 |

## 3. Pipeline
```
Capture ─► Validate ─► Segment ─► Reconstruct (ensemble) ─► Scale ─► Mesh/solid
                                                    │
                     Identify (open-vocab + VLM) ───┤
                                                    ▼
                       Damage map: observed / unobserved / missing / fractured
                                                    ▼
                       Completion router ─► merge (observed preserved) ─► GLB
                                                    ▼
                 Analysis (measure, thickness, heat/stress FEA) ─► viewer / chat / export
```

## 4. Release plan
| Release | Goal | Proof |
|---|---|---|
| **v0.1** | Dataset layer + reconstruction benchmark | Chamfer / F-score vs ground truth on Tier-1 objects |
| v0.2 | Damage simulation + completion baselines (symmetry, PoinTr, generative) | Completion metrics on synthetic + real breaks |
| v0.3 | Backend API, jobs, Supabase schema | API tests, job lifecycle tests |
| v0.4 | App shell (iOS + web), capture modes, 3D viewer | Real-device run |
| v0.5 | Analysis: measurements, heat FEA | Validated against analytic test cases |
| v0.6 | Chatbot + history + corrections | Context-grounding tests |
| v0.7 | Hologram MP4 export + adapter interface | Export tests |
| v0.8 | Medical pack (CT → implant completion) | SkullBreak metrics |
| later | Transparent/reflective, microscope detail layer, LED fan hardware | — |

## 5. Open inputs (non-blocking for v0.1–v0.3)
- iPhone model (LiDAR?), Mac access, Apple Developer account
- GPU name + VRAM
- Team members
