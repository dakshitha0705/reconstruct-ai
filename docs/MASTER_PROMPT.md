# MASTER PROJECT CONTEXT & DEVELOPMENT INSTRUCTIONS — v2 (2026-12-15)

## Project Title
**Reconstruct AI — Universal 3D Capture, Damage Analysis, AI Shape Completion, Engineering Analysis & Holographic Visualization Platform**

> This document supersedes the v1 master prompt. It is the single source of truth for scope.
> `CLAUDE.md` holds the working rules; `docs/ARCHITECTURE.md` the decision log;
> `docs/DATASETS.md` the data plan; `docs/tasks/` the current task.

---

## 1. Project Overview

Reconstruct AI captures **any physical object** using phone or laptop cameras (and later depth sensors,
CT scans, microscopes and other devices), builds an **accurate, measured 3D model**, detects damaged,
missing or unobserved regions, **completes missing geometry with AI**, and lets users **view, measure,
simulate (e.g. heat transfer) and export** the result.

It is a **platform with domain packs**: one shared core (capture, reconstruction, completion, analysis,
viewer, chatbot, history) with pluggable fields — industrial/repair first, medical second, then heritage,
dental, prosthetics and others.

The core technical achievement is real 3D reconstruction plus AI-based shape completion with honest
labelling of what was **measured** versus what was **predicted**. It is not image restoration and not a
visual mockup.

Eventually the software drives a **42 cm holographic LED fan**. **Software comes first; hardware later**,
but the architecture supports it from day one.

There is **no fixed deadline**. The goal is an excellent product, delivered in **versioned releases**
so it always ships something working.

---

## 2. Main Objectives

The system must:

1. Capture objects with minimal effort: **auto-capture, video, laptop webcam**, manual photos as fallback, gallery import.
2. Track view coverage (front/back/left/right/top/bottom/angled) and tell the user what is still missing.
3. Allow views to be marked unavailable, with a reason, without fabricating images.
4. Identify **any** object (open-vocabulary), not a fixed class list.
5. Reconstruct visible geometry with an **ensemble of methods** and keep the best result.
6. Recover **real metric scale** (calibration mat, LiDAR, metric models).
7. Distinguish **observed / unobserved / missing / fractured** regions.
8. Complete missing geometry via a **completion router** (symmetry, retrieval, learned, generative, user-guided).
9. Keep **two layers**: scanned (measured) and AI-completed (plausible), always labelled.
10. Produce point clouds, meshes and **watertight solids** suitable for analysis and 3D printing.
11. Provide **engineering analysis**: measurements, wall thickness, volume, **heat (FEA)**, later stress.
12. Provide a **detail layer**: region-attached high-resolution captures (macro lens / microscope) with an honest resolution indicator.
13. Offer **Quick Preview** (single-image generative 3D), clearly labelled as AI-imagined.
14. Display results in an interactive floating-style 3D viewer (touch, arrows, hand gestures).
15. Provide a project-aware **AI chatbot** that separates verified observations from predictions.
16. Accept user corrections as structured constraints.
17. Keep persistent project history and versions.
18. Export GLB/OBJ/STL/PLY, and MP4 hologram animations.
19. Run on **iPhone and in a web browser (laptop)** from one codebase.
20. Be built and benchmarked on **public datasets** before relying on real captures.
21. Support future hardware (LED fan, turntable, thermal camera, microscope) through adapters.

---

## 3. Scope

### 3.1 Objects
"Everything", implemented in priority order:
1. Rigid tabletop objects (mugs, vases, tools, brackets, toys, parts)
2. Small / fine-detail objects
3. Large objects (furniture, sculptures)
4. Medical (from CT/MRI, research only)
5. Transparent / reflective / thin objects

### 3.2 Domain packs
| Pack | Input | Example | Analysis |
|---|---|---|---|
| Industrial / repair (**flagship**) | Phone/webcam + mat | Missing gear tooth, broken bracket | Heat FEA, stress, measurements, STL for printing |
| Medical (**second**) | CT (DICOM) | Cranial implant from skull defect | Fit, thickness, volume |
| Heritage | Phone | Missing vase fragment | Restoration planning, replica |
| Dental | Dental scans | Crown for broken tooth | Contact surfaces |
| Prosthetics / wounds | Phone / depth | Socket shape, wound tracking | Fit, area/volume over time |

Each pack contains: categories and shape priors, completion models, material/tissue library, domain checks,
disclaimers and export presets. Adding a pack never requires rebuilding the core.

### 3.3 Platforms
- **iPhone app** (primary scanner): auto-capture, video, LiDAR/Object Capture where supported.
- **Web app (laptop)**: webcam capture (object moves, camera fixed), viewer, analysis, chat, history.
- Native-only features are gated by platform capability checks, never assumed.

---

## 4. Example Scenarios

**A. Broken mug (repair).** User opens New Scan, picks Auto-Capture, walks the phone around the mug on the
printed mat. The coverage ring fills; the app says "bottom not covered" and the user marks it unavailable
("object cannot be repositioned"). Quick Preview shows an AI-imagined model in seconds (labelled). The
real reconstruction completes; the AI identifies a mug and flags the handle region as *missing* (fracture
edges detected) and the base as *unobserved*. The completion router proposes a handle (retrieval + generative,
registered to the scan). The viewer shows scanned geometry normally and the predicted handle in cyan.
The user says in chat "the original handle was square"; this is saved as a constraint and regeneration is offered.
STL of the handle is exported for 3D printing.

**B. Metal bracket (engineering).** Scanned with the mat for true scale. One arm is broken. After completion,
the user selects "aluminium" and runs a steady-state heat simulation with a heat source on one face. The viewer
shows a temperature heatmap; results on the predicted arm are marked hypothetical.

**C. Laptop webcam.** User holds a small figurine in front of the webcam and slowly rotates it. The app segments
the object from each frame and reconstructs it from the object's own motion.

**D. Medical research.** A public SkullBreak CT case is imported; the medical pack generates an implant shape.
Every screen shows "Research/education only — not for clinical use".

---

## 5. Capture System

### 5.1 Capture modes (in order of preference)
1. **Auto-capture**: ARKit pose tracking triggers a sharp photo at each new viewpoint; coverage ring shows progress. Uses Apple Object Capture + depth on LiDAR devices.
2. **Video**: 30–60 s walk-around (4K preferred); automatic frame selection (blur, duplicates, overlap, elevation coverage).
3. **Laptop webcam**: object rotates in hand or on turntable; segmentation-based reconstruction.
4. **Manual guided photos**: fallback, using the checkpoint list below.
5. **Gallery / file import**: photos, videos, depth, DICOM (medical).
6. **Turntable** (future add-on): tripod + motorised turntable, fully hands-free.
7. **Quick Preview**: one photo → generative 3D, labelled AI-imagined, excluded from measurement/simulation.

### 5.2 Coverage checkpoints
| View | Code |
|---|---|
| Front | FV |
| Back | BV |
| Left | LV |
| Right | RV |
| Top | TV |
| Bottom | BT |
| Front angled | F45 |
| Back angled | B45 |

In auto/video modes these are computed from camera poses and shown as a coverage ring. In manual mode each
checkpoint offers: Take, Upload, Retake, Preview, Mark Unavailable, Continue.

**Unavailable views** require a reason: missing/broken section · cannot physically access · object cannot be
repositioned · not captured · other. **An unavailable view is never equated with damage.** Users are never
forced to supply a fabricated image.

### 5.3 Scale and capture aids
- **ChArUco calibration mat** (`scripts/calibration/`): true mm scale, texture for pose estimation, world frame (Z up). Board config JSON must match between generator and backend.
- LiDAR depth where available; metric feed-forward models otherwise; scale marked *unknown* if none applies.

### 5.4 Capture guidance
Consistent diffuse light, no flash, minimal blur, high overlap, several elevations, limited reflections, stable
object, mat partly visible. For stationary scenes move the camera, not the object (except webcam/turntable modes).

### 5.5 Validation before processing
Resolution, blur, duplicates, overlap, coverage, file integrity, segmentation quality, mat detection. If reconstruction
is unlikely to succeed, **ask for more captures instead of producing a misleading result**. Progress is saved so
scans can be resumed.

---

## 6. Recognition & Segmentation
- **Open-vocabulary detection** (Grounding DINO / YOLO-World / OWLv2 class of models).
- **SAM-family segmentation** for object masks.
- **Vision-language model** for a description, likely material and category.
- Outputs: category, confidence, mask/box, description, material guess, `unknown/ambiguous` status.
- Categories are **data** (a table with optional priors), not code.
- Do not assume pretrained models recognise damaged objects; fine-tune when evaluation shows it is needed.

---

## 7. Reconstruction Engine (ensemble)
| Family | Examples | Use |
|---|---|---|
| Classic SfM/MVS | COLMAP, GLOMAP | Textured objects, highest geometric accuracy |
| Feed-forward | VGGT family, metric-scale variants (e.g. AMB3R) | Plain/glossy objects, few views, webcam |
| High-detail refinement | Gaussian splatting, 2DGS, neural surfaces | Fine detail and appearance |
| Depth fusion | LiDAR / RGB-D TSDF fusion | Depth-capable devices |
| Apple Object Capture | iOS/macOS API | LiDAR iPhones / Mac |
| Medical | CT segmentation → surface | Medical pack |

Each candidate result is scored (reprojection error, mat-based scale check, completeness, consistency); the
best is kept and the choice recorded. Segmentation masks alone are not sufficient for pose estimation.
Coordinate systems, intrinsics, scale and transforms are tracked explicitly.

Formats: PLY, OBJ, STL, **GLB (preferred for viewing)** with per-vertex attributes.

---

## 8. Damage Analysis
Every surface region gets a state: **observed · unobserved · missing · fractured · uncertain**.

Signals: open boundaries and sharp fracture edges, symmetry breaks, category/shape priors, visibility from
camera poses (was this region ever seen?), and user input. Distinguish physically missing parts from hidden,
out-of-coverage, or naturally open designs. If confidence is low, **ask the user to confirm or mark the region**.
Never assume every partial scan is a broken object.

---

## 9. Shape Completion (router)
| Strategy | When | Notes |
|---|---|---|
| Symmetry (rotational/mirror) | Symmetric objects | No training; exact preservation |
| Retrieval | A similar complete object exists in the index (Objaverse-XL etc.) | Fit + register, then fill gaps |
| Learned point completion | Covered categories | PoinTr family; research baseline |
| Generative prior | Anything | TRELLIS.2 / Pixal3D / SAM 3D class models, registered to the scan, **gap-fill only** |
| User-guided | Low confidence | Mark regions, add constraints, manual edit |

Rules: observed geometry is never silently modified; predicted geometry is merged and labelled `predicted`;
each result stores its strategy, confidence/uncertainty and inputs. Point-cloud completion ≠ watertight textured
mesh, so explicit meshing, refinement and texturing stages follow. User constraints ("square handle") condition
regeneration when supported; otherwise they are stored for later. **Never claim the completion recovers the
historical original exactly.** Model licences are checked before adoption.

---

## 10. Geometry Processing
Point cloud → mesh → repair → **watertight solid** → (for analysis) volume mesh (gmsh). Simplification for the
viewer; full resolution kept for analysis and export. GLB carries per-vertex `source`, `state`, `uncertainty` and
analysis fields.

---

## 11. Analysis Layer
- **Measurement**: distances, angles, wall thickness, area, volume (only meaningful with known scale).
- **Heat simulation (FEA)**: steady-state and transient conduction (FEniCSx / scikit-fem class tools); user-selected material from a library; results as a heatmap in the viewer.
- **Stress** (later), same infrastructure.
- **Detail layer**: macro/microscope captures attached to regions; the viewer shows the real resolution at the current zoom and where data runs out. A phone cannot capture microscopic detail; the app never invents it.
- Analysis results on predicted regions are flagged **hypothetical**. Solver results are validated against analytic test cases before being trusted.
- Real temperature measurement (thermal camera) is a future hardware adapter.

---

## 12. Datasets, Training & Evaluation
See `docs/DATASETS.md`. Summary:
- **Tier 1**: Google Scanned Objects, OmniObject3D subset, Fantastic Breaks, ShapeNet subset, SkullBreak/SkullFix.
- **Tier 2**: CO3D v2, MVImgNet (category subsets), Breaking Bad subset.
- **Tier 3**: Objaverse-XL (embedding index + on-demand fetch), MedShapeNet, Teeth3DS.
- Every dataset is converted by an adapter into one **unified record** format.
- **Dedup across datasets** before splitting; no near-duplicate object in both train and test.
- **Synthetic damage**: complete mesh → remove handle / break rim / fracture / scan gaps → predict → compare with original. Label artificial scan gaps separately from physical damage.
- Augmentations: rotation, translation, scale normalisation, sampling density, partial views, noise, missing regions.
- **Metrics**: Chamfer distance, F-score at thresholds, normal consistency, observed-geometry preservation, classification accuracy, damage localisation, mesh validity, processing time, success rate.
- A **benchmark suite** reruns after every pipeline change; results go to `docs/experiments/`.
- Report failures honestly. Never promise or invent accuracy numbers.

---

## 13. Interactive 3D Viewer
Dark floating environment with good lighting. Features: 360° rotation, zoom, pan, reset, auto-rotate, full-screen,
before/after, wireframe/solid, scanned layer, completed layer, predicted-part highlight toggle (observed = normal
or blue tint; predicted = cyan/orange), uncertainty view, analysis heatmaps, measurement tools, detail-layer
markers with resolution indicator. Three.js-based; iOS performance tested on a real device (native GL vs WebView
decided by measurement). Must render real 3D data.

### Navigation
- **Touch**: one-finger rotate, pinch zoom, two-finger pan, double-tap reset.
- **On-screen arrows**: rotate L/R/U/D, zoom in/out, reset. Always available.
- **Hand gestures** (camera): move hand to rotate, pinch to zoom/select, open hand to pause. iOS: Apple Vision hand pose via a VisionCamera frame processor; web: MediaPipe Hands. Must include on/off toggle, permission flow, calibration, smoothing, debouncing, low-confidence rejection, visible feedback and touch fallback. Camera frames are never uploaded or stored without a clear reason and permission.

---

## 14. AI Chatbot
Per-project chatbot with structured context: classification, capture metadata, unavailable views + reasons,
damage map, reconstruction strategy and quality scores, completion strategy + confidence, analysis results,
user descriptions, constraints, notes, conversation history.
It must separate **verified observations** from **AI predictions**, and never invent measurements, materials,
history or original features. Corrections become structured constraints; it never pretends a chat message
changed the mesh. The LLM provider is pluggable (free tiers / local models first).

---

## 15. Persistent History & Data Model
Supabase Postgres (+ Row Level Security), Supabase Storage for large files, never large files in DB rows.

Core tables: `projects`, `captures`, `view_slots` (availability + reason, separate from damage),
`jobs`, `reconstruction_versions`, `artifacts`, `damage_regions`, `completions`, `analyses`,
`user_constraints`, `detail_captures`, `chat_messages`, `exports`, `categories`, `domain_packs`.

Users can browse, reopen, resume, rename, compare versions, export, and delete projects with all media and chats.

---

## 16. Backend Architecture
Python, FastAPI, PyTorch, Open3D, COLMAP/GLOMAP, Trimesh, gmsh, FEA library, Supabase.
Long tasks run as **asynchronous jobs** (Postgres-backed queue, `FOR UPDATE SKIP LOCKED`) with persistent status;
GPU worker separate from the API. Modules (one codebase initially): API · Capture/Validation · Recognition ·
Reconstruction · Damage · Completion · Geometry · Analysis · Rendering · Chat · Device Adapters.

### API (versioned `/v1`)
Auth/session · projects CRUD · signed upload URLs · mark view unavailable · capture quality report ·
start reconstruction · job progress (polling, later realtime) · get models/layers · damage map ·
completion requests + constraints · analysis requests · chat send/history · exports · hologram video ·
delete project data. Explicit error states and retry.

---

## 17. App & UI
Expo + React Native + TypeScript + Expo Router (iOS **and web**), NativeWind, Reanimated, Gesture Handler.
Custom dev builds (Expo Go is not enough). Screens: Splash, Auth (Supabase; Apple Sign-In where required),
Dashboard (New Scan, Recent, History, Resume, Saved, Profile, Settings, statuses), New Scan, Capture,
Processing, Viewer, Analysis, Chat, History, Settings.

Design: dark navy/near-black default with cyan/blue/violet accents, functional light mode, glass panels where
useful, smooth transitions, skeleton loaders, clear errors, readable contrast, accessibility. Results are the
visual focus. Demo/sample content (dataset objects) is clearly labelled. **Never substitute fake results for
failed processing.**

---

## 18. Hardware Adapters (future)
One adapter interface for: **42 cm holographic LED fan**, turntable, thermal camera, microscope, structured-light
scanner. LED fan pipeline: completed GLB → renderer → fan-compatible MP4 (black background, centred, adjustable
speed, angles, resolution, fps, duration, manufacturer profiles) → device adapter. "Send to Hologram" stays
disabled until a real device is verified; never simulate a successful transfer. If no API exists, use an
export-and-manual-transfer workflow. The fan creates a floating-image illusion, not a volumetric hologram;
enclosure and mounting are mandatory during physical tests.

---

## 19. Environment, Storage & Compute
- Dev machine: Windows laptop with NVIDIA GPU; VS Code + Claude Code. Linux-only builds via WSL2/Docker.
- Data: `RAI_DATA_ROOT` = `D:\reconstruct-data` (~50 GB free now; external HDD later → change the variable). Budget `RAI_DATA_BUDGET_GB` = 40.
- Compute: local GPU first; cloud GPU only when a model doesn't fit (documented when it happens).
- Config via environment variables; `.env.example` kept current; no hardcoded credentials; HTTPS, private storage, auth.

---

## 20. Project Structure
```
reconstruct-ai/
├── CLAUDE.md
├── .gitignore
├── .env.example
├── ai/                 Python package `rai`
│   ├── rai/data/        adapters, records, registry, budget
│   ├── rai/capture/     frame selection, validation, calibration
│   ├── rai/recognition/ detection, segmentation, VLM
│   ├── rai/recon/       SfM, feed-forward, refinement, depth fusion
│   ├── rai/damage/
│   ├── rai/completion/  router + strategies
│   ├── rai/geometry/    meshing, repair, solids
│   ├── rai/analysis/    measurement, FEA
│   ├── rai/eval/        metrics, benchmark
│   └── tests/
├── backend/            FastAPI app, workers
├── mobile/             Expo app (iOS + web)
├── renderer/           previews, hologram MP4, device adapters
├── database/           migrations, RLS policies
├── scripts/            calibration mat generator, utilities
└── docs/               MASTER_PROMPT, ARCHITECTURE, DATASETS, tasks/, experiments/
```
Grow this only as tasks require.

---

## 21. Testing
- **Capture**: missing/blurry/duplicate frames, poor coverage, interrupted uploads, large files, permission denial, mat not detected.
- **AI**: known/unknown objects, partial clouds, real vs synthetic damage, unobserved vs missing, wrong damage predictions, reconstruction failures, mesh validity, observed-geometry preservation, licence filtering.
- **Analysis**: FEA vs analytic solutions, unit handling, flags on predicted regions.
- **App**: iPhone + web navigation, camera, webcam, gallery, background/resume, touch, gestures, API errors, slow network, history, chat, auth, deletion.
- **Hologram export**: GLB load, black background, MP4 encoding, rotation, aspect/resolution presets, playback.
- Hardware communication is tested only when hardware exists.

---

## 22. Release Plan
| Release | Goal |
|---|---|
| **v0.1** | Dataset layer + reconstruction benchmark with real metrics |
| v0.2 | Synthetic/real damage + completion baselines |
| v0.3 | Backend API, jobs, Supabase schema + RLS |
| v0.4 | App shell (iOS + web), capture modes, viewer |
| v0.5 | Measurements + heat FEA |
| v0.6 | Chatbot, history, corrections |
| v0.7 | Hologram MP4 export + adapter interface |
| v0.8 | Medical pack |
| later | Transparent/reflective, detail layer devices, LED fan hardware |

---

## 23. Engineering Constraints
1. No fake reconstruction from static images; outputs contain real 3D geometry.
2. Never claim completion recovers the historical original.
3. Preserve observed geometry; clearly distinguish scanned and AI-generated geometry.
4. Never present invented metrics as measured accuracy.
5. Do not assume a fixed number of views is sufficient.
6. Do not treat unseen regions as damage.
7. Do not claim untested hardware works.
8. No hardcoded credentials; avoid unnecessary paid services.
9. Prefer existing open-source tools and pretrained models; verify licences and compatibility.
10. Modular, deployable code, not notebook-only.
11. Never fabricate success when inference fails; failures, confidence and corrections are first-class.
12. Medical features: research/education only, anonymised public data, no clinical claims.
13. Microscopic detail only from devices that can actually capture it.

---

## 24. Git Workflow
**One-time (human):** repo `reconstruct-ai` on GitHub (private), `.gitignore` committed before anything else.

**Per task (Claude Code):** `git checkout main` → `git pull` → `git checkout -b <task-id>-<name>` →
work in small commits → full tests pass → check `git status` / `git diff --cached --stat` (no `.env`, data,
weights, meshes, videos) → final commit `"<TASK-ID>: <summary>"` → `git push -u origin <branch>` → **stop**.
Never push to `main`, merge, force-push, rewrite history or delete branches. Uncommitted changes at start → stop and ask.

**Per task (human):** on GitHub open a Pull Request from the branch into `main`, review, merge; then locally
`git checkout main` and `git pull`. Check that the repo shows no `.env` and no data. If a task goes wrong,
delete its branch; `main` stays clean.

---

## 25. How to Work With Me
- Develop step by step; one task file at a time from `docs/tasks/`.
- Do not generate hundreds of unrelated files.
- Give exact commands and complete working code; explain where files belong.
- Verify each significant step with a test; fix errors before moving on.
- Detailed implementation, straightforward instructions, minimal theory while coding.
- Never claim a feature is complete without a working implementation and test.
- Record limitations as future requirements instead of hiding them.
- Avoid decisions that would force a rebuild later.
- End every task with: files changed, commands run, test output, disk used, branch + commit pushed, open problems, decisions needed.

---

## 26. Open Inputs (not blocking v0.1–v0.3)
iPhone model (LiDAR?), Mac access, Apple Developer account, GPU name + VRAM, team members.

---

## 27. Expected Final Deliverable
An installable iPhone app and a web app; secure auth; effortless capture (auto/video/webcam/manual/import);
multi-method 3D reconstruction with real scale; open-vocabulary recognition; damage analysis; routed AI completion
with labelled layers; measurement and heat simulation; detail layer; interactive viewer with touch, arrows and
gestures; project-aware chatbot; persistent history and versions; GLB/OBJ/STL/PLY and hologram MP4 export;
domain packs (industrial, medical, more); hardware adapter layer for the LED fan and other devices; deployable
backend; benchmarks, documentation and tests. Genuinely functional, not a mockup.
