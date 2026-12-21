"""Video object segmentation (T013c): one object mask per keyframe, before reconstruction.

Real captures without the mat (``D:\\scans\\mug1.mp4``) came out mostly background: the textured
table and newspaper give far more matches than a plain, glossy mug, and the T013b isolation needs
the mat to place its prompt. Here SAM 2's video predictor (github.com/facebookresearch/sam2, code
and SAM 2.1 checkpoints Apache-2.0) tracks the object through the clip, and the masks go to COLMAP
(feature masks + fusion vote) and VGGT (points outside the mask dropped).

Prompt, automatic: users film the object roughly centred, so the image predictor is asked about
the frame centre with multimask output, and the best-scored mask that looks like an object is
taken (area between MIN_AREA and MAX_AREA of the frame, touching at most one frame border: the
table, floor or a newspaper under the object touch several). The first prompt frame (of a few
spread over the clip) that yields such a mask seeds the tracker, which runs forward and backward.
A one-click prompt (``click``: frame index and pixel) replaces the automatic one.

Tracking runs on a denser sequence than the keyframes (keyframes plus evenly spaced frames, at
most TRACK_MAX, long side TRACK_SIDE) so that motion between tracked frames stays small. A
keyframe whose mask is (nearly) empty gets an empty mask: its pixels give no object points.
If fewer than MIN_TRACKED of the keyframes get a mask, segmentation is reported failed and not
used (the reconstruction then runs unmasked, as before).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from rai.capture.frames import iter_frames
from rai.geometry.isolate import SAM2_CFG, available, weights_path

MIN_AREA, MAX_AREA = 0.002, 0.5  # share of the frame an object mask may cover
MAX_BORDERS = 1  # an object mask touches at most this many frame borders
PROMPT_TRIES = (0.0, 0.25, 0.5, 0.75)  # where in the clip to look for a prompt frame
TRACK_MAX = 200  # frames the tracker sees
TRACK_SIDE = 1024  # px, long side of tracked frames (SAM 2 works at 1024)
MIN_TRACKED = 0.5  # share of keyframes that must get a mask
DILATE = 0.006  # masks grow by this share of the frame diagonal (keep the object's rim)


@dataclass
class Segmentation:
    ok: bool
    masks: list[Path]  # one per keyframe (empty list when not ok)
    message: str
    notes: dict[str, object] = field(default_factory=dict)


@lru_cache(maxsize=1)
def load_video_predictor(data_root: Path, device: str = "cuda"):
    from sam2.build_sam import build_sam2_video_predictor

    from rai.geometry.isolate import load_predictor

    load_predictor(data_root, device)  # checks the checkpoint's sha256
    return build_sam2_video_predictor(SAM2_CFG, str(weights_path(data_root)), device=device)


def borders_touched(mask: np.ndarray) -> int:
    return int(mask[0].any()) + int(mask[-1].any()) + int(mask[:, 0].any()) \
        + int(mask[:, -1].any())


def pick_object_mask(masks: np.ndarray, scores: np.ndarray) -> np.ndarray | None:
    """The best-scored mask that looks like an object (see module docstring), or None."""
    area = masks.reshape(len(masks), -1).mean(1)
    ok = [i for i in range(len(masks)) if MIN_AREA <= area[i] <= MAX_AREA
          and borders_touched(masks[i]) <= MAX_BORDERS]
    return masks[max(ok, key=lambda i: scores[i])] if ok else None


def tracking_indices(keyframes: list[int], n_frames: int, limit: int = TRACK_MAX) -> list[int]:
    """Keyframes plus evenly spaced frames between them, at most ``limit`` in all, sorted."""
    keys = sorted(set(keyframes))
    extra = max(0, limit - len(keys))
    lo, hi = keys[0], keys[-1]
    fill = np.linspace(lo, hi, extra + 2).round().astype(int)[1:-1] if extra and hi > lo else []
    return sorted(set(keys) | {int(i) for i in fill})


def _write_sequence(source: Path, indices: list[int], out: Path
                    ) -> tuple[tuple[int, int], tuple[int, int]]:
    """Write the frames ``indices`` as ``00000.jpg``...; returns (source, written) (w, h)."""
    out.mkdir(parents=True, exist_ok=True)
    pos, size, src = {i: j for j, i in enumerate(indices)}, (0, 0), (0, 0)
    for i, img in enumerate(iter_frames(source)):
        if i in pos:
            h, w = img.shape[:2]
            src = w, h
            f = TRACK_SIDE / max(h, w)
            if f < 1:
                img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
            size = img.shape[1], img.shape[0]
            cv2.imwrite(str(out / f"{pos[i]:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if i >= indices[-1]:
            break
    return src, size


def _prompt(image_predictor, frames: Path, n: int, click: tuple[int, float, float] | None):
    """(sequence position, mask) to seed the tracker, or None."""
    tries = [click[0]] if click else sorted({min(n - 1, int(t * n)) for t in PROMPT_TRIES})
    for j in tries:
        rgb = cv2.cvtColor(cv2.imread(str(frames / f"{j:05d}.jpg")), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        pt = np.array([[click[1], click[2]]] if click else [[w / 2, h / 2]], float)
        image_predictor.set_image(rgb)
        masks, scores, _ = image_predictor.predict(point_coords=pt, point_labels=np.ones(1),
                                                   multimask_output=True)
        masks = masks.astype(bool)
        m = masks[int(np.argmax(scores))] if click else pick_object_mask(masks, scores)
        if m is not None:
            return j, m
    return None


def segment_video(source: Path, keyframes: list[int], key_images: list[Path], out_dir: Path,
                  data_root: Path, click: tuple[int, float, float] | None = None,
                  predictors: tuple | None = None) -> Segmentation:
    """Masks for ``key_images`` (the exported keyframes ``keyframes`` of ``source``), written to
    ``out_dir/masks``. ``click``: (source frame index, x, y in that frame's pixels).
    ``predictors``: (image predictor, video predictor), for tests."""
    if predictors is None:
        ok, why = available(data_root)
        if not ok:
            return Segmentation(False, [], f"skipped: {why}")
        from rai.geometry.isolate import load_predictor

        predictors = (load_predictor(data_root), load_video_predictor(data_root))
    image_pred, video_pred = predictors
    n_total = max(keyframes) + 1
    idx = tracking_indices(keyframes + ([click[0]] if click else []), n_total)
    seq = out_dir / "track"
    if seq.exists():
        shutil.rmtree(seq)
    (w0, _), (tw, _) = _write_sequence(source, idx, seq)
    pos = {i: j for j, i in enumerate(idx)}
    if click:
        f = tw / w0
        click = (pos[click[0]], click[1] * f, click[2] * f)
    seed = _prompt(image_pred, seq, len(idx), click)
    if seed is None:
        return Segmentation(False, [], "no object found at the frame centre (try a click)",
                            {"tracked_frames": len(idx)})
    j0, m0 = seed

    import torch

    tracked: dict[int, np.ndarray] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = video_pred.init_state(str(seq), offload_video_to_cpu=True,
                                      offload_state_to_cpu=True)
        video_pred.add_new_mask(state, j0, 1, m0)
        for reverse in (False, True):
            for j, _, logits in video_pred.propagate_in_video(state, start_frame_idx=j0,
                                                              reverse=reverse):
                tracked[j] = (logits[0, 0] > 0).cpu().numpy()
        video_pred.reset_state(state)

    mdir = out_dir / "masks"
    mdir.mkdir(parents=True, exist_ok=True)
    paths, n_ok, areas = [], 0, []
    for k, img in zip(keyframes, key_images, strict=True):
        h, w = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE).shape
        m = tracked.get(pos[k])
        m = np.zeros((h, w), bool) if m is None else cv2.resize(
            m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        a = float(m.mean())
        if a < MIN_AREA:
            m[:] = False
        else:
            n_ok += 1
            r = max(1, round(DILATE * float(np.hypot(w, h))))
            m = cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        areas.append(a)
        p = mdir / f"{Path(img).stem}.png"
        cv2.imwrite(str(p), m.astype(np.uint8) * 255)
        paths.append(p)
    notes = {"masks": f"{n_ok}/{len(keyframes)}", "prompt_frame": idx[j0],
             "prompt": "click" if click else "auto (frame centre)", "tracked_frames": len(idx),
             "median_area": round(float(np.median(areas)), 4)}
    if n_ok < MIN_TRACKED * len(keyframes):
        return Segmentation(False, [], f"object tracked in only {n_ok}/{len(keyframes)} "
                            "keyframes; masks not used", notes)
    return Segmentation(True, paths, f"SAM 2 video tracking: object in {n_ok}/"
                        f"{len(keyframes)} keyframes", notes)

