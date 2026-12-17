"""Keyframe selection (T004) on synthetic panning sequences with known motion."""

import cv2
import numpy as np
import pytest

from rai.capture.frames import SelectionSettings, select_frames, select_from_path

W, H = 320, 240
DIAG = float(np.hypot(W, H))  # 400 px
STEP = 2  # px per frame


def texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    big = rng.integers(0, 256, size=(H + 40, 2400), dtype=np.uint8)
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    big = cv2.normalize(big, None, 30, 220, cv2.NORM_MINMAX)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def pan(n: int, step: int = STEP, seed: int = 0) -> list[np.ndarray]:
    t = texture(seed)
    return [t[20:20 + H, i * step: i * step + W].copy() for i in range(n)]


def test_keyframe_spacing_follows_target_motion():
    frames = pan(200)
    s = SelectionSettings(target_motion=0.05)
    sel = select_frames(frames, s)
    gaps = np.diff(sel.selected) * STEP / DIAG
    assert len(sel.selected) >= 15
    assert gaps.min() >= 0.035 and gaps.max() <= 0.055, gaps
    assert sel.selected[0] == 0
    # every frame has a status; nothing flagged on a clean sequence
    assert set(sel.counts()) <= {"selected", "skipped"}


def test_blurred_and_dark_frames_are_never_selected():
    frames = pan(200)
    blurred = set(range(5, 200, 7))
    dark = {12, 13, 40, 41, 90}
    for i in blurred:
        frames[i] = cv2.GaussianBlur(frames[i], (0, 0), 3.0)
    for i in dark:
        frames[i] = (frames[i] * 0.05).astype(np.uint8)
    sel = select_frames(frames)
    assert not (set(sel.selected) & (blurred | dark))
    for i in blurred - dark:
        assert sel.frames[i].status == "blurry", (i, sel.frames[i])
    for i in dark:
        assert sel.frames[i].status == "bad_exposure"
    gaps = np.diff(sel.selected) * STEP / DIAG
    assert gaps.max() <= 0.07  # spacing still controlled with bad frames around


def test_paused_camera_frames_are_duplicates_not_keyframes():
    base = pan(120)
    frames, source_idx = [], []
    for i, f in enumerate(base):
        reps = 8 if i in (30, 31, 80) else 1  # camera pauses: the same view repeated
        frames += [f.copy() for _ in range(reps)]
        source_idx += [i] * reps
    sel = select_frames(frames)
    picked = [source_idx[j] for j in sel.selected]
    assert len(picked) == len(set(picked)), "a paused view was selected twice"
    assert sel.counts().get("duplicate", 0) >= 15


def test_too_fast_motion_triggers_on_lost_overlap():
    frames = pan(60, step=30)  # 30 px/frame: target reached every frame or tracks lost
    sel = select_frames(frames, SelectionSettings(target_motion=0.05))
    assert len(sel.selected) >= 40  # nearly every frame is needed to keep overlap


def test_video_file_input(tmp_path):
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
    assert vw.isOpened()
    for f in pan(120):
        vw.write(f)
    vw.release()
    sel = select_from_path(path)
    assert len(sel.frames) == 120 and sel.size == (W, H)
    assert 8 <= len(sel.selected) <= 20
    js = sel.to_json()
    assert '"selected"' in js and str(path) in js.replace("\\\\", "\\")


def test_image_folder_input_and_cli(tmp_path):
    from rai.capture.__main__ import main

    src = tmp_path / "frames"
    src.mkdir()
    for i, f in enumerate(pan(80)):
        cv2.imwrite(str(src / f"{i:04d}.png"), f)
    out = tmp_path / "sel.json"
    assert main(["select", str(src), "--out", str(out), "--copy-to", str(tmp_path / "kf")]) == 0
    import json

    d = json.loads(out.read_text())
    assert len(d["frames"]) == 80
    assert sorted(p.name for p in (tmp_path / "kf").iterdir()) == \
        [f"{i:04d}.png" for i in d["selected"]]


def test_settings_validation_and_empty_input():
    with pytest.raises(ValueError):
        SelectionSettings(min_motion=0.1, target_motion=0.05)
    with pytest.raises(ValueError):
        select_frames([])


def test_degraded_video_is_deterministic_and_labelled(converted_gso):
    from rai.bench.frames import Degradation, degrade
    from rai.data.record import Record

    rp = sorted(converted_gso.processed_dir.glob("*/record.json"))[0]
    rec = Record.load(rp)
    d = Degradation(blur_frac=0.2, dark_frac=0.1, pause_frac=0.1, pause_len=(3, 4))
    a, b = degrade(rec, rp.parent, d), degrade(rec, rp.parent, d)
    assert a.source == b.source and a.kind == b.kind
    n = len(rec.images)
    assert a.kind.count("blur") == int(0.2 * n) and a.kind.count("dark") == int(0.1 * n)
    assert a.kind.count("repeat") == 2 * int(0.1 * n)  # each pause adds 2 repeated frames
    assert sorted(set(a.source)) == list(range(n)) and len(a.frames) == len(a.masks)
    i = a.kind.index("dark")
    assert a.frames[i].mean() < 0.1 * a.frames[a.kind.index("clean")].mean() + 1


def test_frames_report_counts_come_from_the_rows():
    from rai.bench.frames import FIELDS, summary_markdown

    def row(obj, method, status, bad, ch, reg):
        r = dict.fromkeys(FIELDS, "")
        r.update(object=obj, frames="100", selected="20", degraded_selected="0",
                 repeat_selected="0", duplicate_sources="0", rings="3", max_az_gap_deg="30",
                 flagged_blurry="5", blur_injected="5", flagged_bad_exposure="1",
                 dark_injected="1", flagged_duplicate="4", repeat_injected="4", method=method,
                 status=status, bad_pose=bad, chamfer_mm=ch, n_registered=reg, f5mm="0.5")
        return r

    rows = [row("a", "colmap/selected", "ok", "0", "2.0", "20"),
            row("a", "colmap/uniform", "ok", "0", "3.0", "10"),
            row("b", "colmap/selected", "ok", "1", "90", "20"),
            row("b", "colmap/uniform", "failed", "", "", "2")]
    md = summary_markdown(rows, {"title": "T", "date": "d", "command": "c", "commit": "x",
                                 "csv": "x"})
    assert "Objects: 2; frames in: 200; selected: 40" in md
    assert "| selected | 1 / 1 / 0 | 20.0 | 2.00 mm |" in md
    assert "| uniform | 1 / 0 / 1 | 6.0 | 3.00 mm |" in md
    assert "Paired, on the 1 objects where both are good: colmap/selected has the lower " \
           "Chamfer on 1" in md
