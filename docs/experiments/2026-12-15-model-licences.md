# Model and tool licences used in T002 (checked 2026-12-15)

Read from the official sources on the date above. Re-check before any commercial use.

| Item | Version used | Licence (as stated by the source) | Source | Our use |
|---|---|---|---|---|
| VGGT code | git `a288dd0f14786c93483e45524328726ab7b1b4ce` | "VGGT License v1" (Last Updated July 29, 2025): non-exclusive, worldwide, royalty-free licence to use/modify/distribute; Acceptable Use Policy applies (e.g. no military use) | https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt | Allowed |
| VGGT-1B weights | `facebook/VGGT-1B` @ `860abec7937da0a4c03c41d3c269c366e82abdf9` (`model.safetensors`, 5,026,367,224 bytes) | `cc-by-nc-4.0` (Hugging Face model card metadata). The repo README states the original checkpoint "remains non-commercial" | https://huggingface.co/facebook/VGGT-1B | **Development/benchmark only** (CLAUDE.md rule 9). Not for the product |
| VGGT-1B-Commercial weights | not downloaded | Per the VGGT README, the only checkpoint licensed for commercial use; access requires an application form | https://huggingface.co/facebook/VGGT-1B-Commercial | Needs the user (account + form), see PROGRESS.md |
| COLMAP | 3.12.6 official Windows CUDA build (commit 4d5b60e, 2025-09-17) | "new BSD license" for COLMAP itself; dependencies separately licensed | https://github.com/colmap/colmap/blob/main/LICENSE | Allowed |
| OpenCV (`opencv-python-headless`) | 5.1.0.95 (PyPI wheel) | "Apache 2.0" (package metadata, `pip show`); OpenCV is Apache-2.0 since 4.5.0 | https://pypi.org/project/opencv-python-headless/ , https://opencv.org/license/ | Allowed (T004 frame selection) |
| PoinTr code (T011, added 2026-12-19) | git `4603257ed3db9e7dad349b712e1b2fe0da207015`; only `models/`, `utils/`, `cfgs/` unpacked to `RAI_DATA_ROOT/tools/PoinTr-4603257` | "MIT License", Copyright (c) 2021 Xumin Yu (repo `LICENSE`, GitHub API `spdx_id: MIT`) | https://github.com/yuxumin/PoinTr | Allowed |
| PoinTr ShapeNet-55 weights (T011, added 2026-12-19) | `PoinTr_ShapeNet55.pth`, 415,876,271 bytes, sha256 `9ac02fa3…c0079` (Google Drive link in the README; the Tsinghua Cloud links say "Link does not exist") | No licence stated for the weights. Trained on ShapeNet, whose terms of use allow non-commercial research and education only | README "Pretrained Models" | Treated as **non-commercial: development/benchmark only** (rule 9). Re-check before any commercial use |
| TripoSR code (T012, added 2026-12-19) | git `107cefdc244c39106fa830359024f6a2f1c78871`; `tsr/` unpacked to `RAI_DATA_ROOT/tools/TripoSR-107cefd` | "MIT License", Copyright (c) 2024 Tripo AI & Stability AI (repo `LICENSE`, GitHub API `spdx_id: MIT`) | https://github.com/VAST-AI-Research/TripoSR | Allowed |
| TripoSR weights (T012) | `stabilityai/TripoSR` @ `5b521936b01fbe1890f6f9baed0254ab6351c04a`, `model.ckpt` 1,677,246,742 bytes, sha256 `429e2c6b…70ee` (matches the Hugging Face LFS oid) | `mit` (Hugging Face model card metadata), not gated | https://huggingface.co/stabilityai/TripoSR | Allowed |
| DINO ViT-B/16 config (T012) | `facebook/dino-vitb16` `config.json` only (TripoSR's checkpoint holds the weights) | `apache-2.0` (Hugging Face model card metadata) | https://huggingface.co/facebook/dino-vitb16 | Allowed |
| SAM 2 code + SAM 2.1-small checkpoint (T013b, added 2026-12-19) | git `2b90b9f5ceec907a1c18123530e92e794ad901a4` (pip package `SAM-2` 1.0, built without its optional CUDA extension); `sam2.1_hiera_small.pt` 184,416,285 bytes, sha256 `6d1aa6f3…4d38` (dl.fbaipublicfiles.com link in the README); deps `hydra-core` 1.3.8 (MIT), `iopath` 0.1.10 (MIT) | "Apache License 2.0" (repo `LICENSE`, GitHub API `spdx_id: Apache-2.0`); README: "The SAM 2 model checkpoints, SAM 2 demo code (front-end and back-end), and SAM 2 training code are licensed under Apache 2.0" (the demo's fonts are OFL-1.1; we do not use the demo) | https://github.com/facebookresearch/sam2 | Allowed |
| Not used for T012 (checked 2026-12-19) | TRELLIS (MIT, README: "at least 16GB" GPU), TRELLIS.2 (MIT, "at least 24GB"), SAM 3D Objects (gated: manual approval, needs your account), Stable Fast 3D (Stability AI Community licence, gated: account click-through), Hunyuan3D-2 / 2mv (Tencent Hunyuan 3D 2.0 Community License: excludes the EU, UK and South Korea, > 1M MAU needs a separate licence, outputs may not train other models, and using it means accepting the terms, including an indemnity clause) | GitHub / Hugging Face | Over 8 GB, or needs your account or acceptance (see PROGRESS Needs you) |

Notes
- VGGT README also states: if results are published, the use of the Research Materials must be
  acknowledged (licence section 1.b.ii).
- COLMAP 4.2.1 (latest) was downloaded first but could not run its CUDA stages on this machine:
  the Windows build is compiled with CUDA 13.2 (`Cuda compilation tools, release 13.2` in the
  binary; `CUDA_MAJOR_VERSION: 13` in its CI workflow) and every CUDA command exited with
  0xC0000409 under NVIDIA driver 560.94. 3.12.6 (CUDA 12.6.2) runs. It was removed from disk.
