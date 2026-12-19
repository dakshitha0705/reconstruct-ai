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

Notes
- VGGT README also states: if results are published, the use of the Research Materials must be
  acknowledged (licence section 1.b.ii).
- COLMAP 4.2.1 (latest) was downloaded first but could not run its CUDA stages on this machine:
  the Windows build is compiled with CUDA 13.2 (`Cuda compilation tools, release 13.2` in the
  binary; `CUDA_MAJOR_VERSION: 13` in its CI workflow) and every CUDA command exited with
  0xC0000409 under NVIDIA driver 560.94. 3.12.6 (CUDA 12.6.2) runs. It was removed from disk.
