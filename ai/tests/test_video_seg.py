import numpy as np

from rai.geometry.video_seg import (
    borders_touched,
    drop_floaters,
    pick_object_mask,
    tracking_indices,
)


def test_object_mask_skips_masks_that_touch_several_borders_or_are_tiny():
    h, w = 60, 80
    table = np.zeros((h, w), bool)
    table[30:] = True  # touches left, right and bottom borders
    obj = np.zeros((h, w), bool)
    obj[20:40, 30:50] = True
    speck = np.zeros((h, w), bool)
    speck[5, 5] = True
    label = np.zeros((h, w), bool)
    label[28:38, 32:48] = True  # a part of the object (on the whey tub: the label, not the lid)
    background = np.zeros((h, w), bool)
    background[2:12, 60:75] = True  # an object-like mask elsewhere, larger than the label
    c = (30, 40)
    assert borders_touched(table) == 3 and borders_touched(obj) == 0
    assert (pick_object_mask(np.stack([table, label, obj, speck, background]), c) == obj).all()
    assert (pick_object_mask(np.stack([label, background]), c) == label).all()
    assert pick_object_mask(np.stack([table, speck, background]), c) is None


def test_tracking_indices_keep_keyframes_and_fill_gaps_up_to_the_limit():
    keys = [0, 100, 200]
    idx = tracking_indices(keys, 201, limit=11)
    assert set(keys) <= set(idx) and len(idx) == 11 and idx == sorted(idx)
    assert max(np.diff(idx)) <= 25
    assert tracking_indices(keys, 201, limit=2) == keys  # never drops a keyframe


def test_floaters_far_from_the_object_are_dropped_in_any_units():
    rng = np.random.default_rng(0)
    a, z = rng.uniform(0, 2 * np.pi, 5000), rng.uniform(0, 2, 5000)
    obj = np.c_[np.cos(a), np.sin(a), z]  # a mug-like surface, unknown units
    far = np.array([[25.0, 0, 0], [0, -30, 4], [3.5, 3.5, 9.0]])
    keep = drop_floaters(np.vstack([obj, far]))
    assert not keep[-3:].any() and keep[:-3].all()
    keep_mm = drop_floaters(np.vstack([obj, far]) * 1000)  # scale does not matter
    assert (keep_mm == keep).all()
