import numpy as np

from rai.geometry.video_seg import borders_touched, pick_object_mask, tracking_indices


def test_object_mask_skips_masks_that_touch_several_borders_or_are_tiny():
    h, w = 60, 80
    table = np.zeros((h, w), bool)
    table[30:] = True  # touches left, right and bottom borders
    obj = np.zeros((h, w), bool)
    obj[20:40, 30:50] = True
    speck = np.zeros((h, w), bool)
    speck[5, 5] = True
    masks, scores = np.stack([table, obj, speck]), np.array([0.99, 0.8, 0.95])
    assert borders_touched(table) == 3 and borders_touched(obj) == 0
    assert pick_object_mask(masks, scores) is obj or (pick_object_mask(masks, scores) == obj).all()
    assert pick_object_mask(np.stack([table, speck]), np.array([0.9, 0.9])) is None


def test_tracking_indices_keep_keyframes_and_fill_gaps_up_to_the_limit():
    keys = [0, 100, 200]
    idx = tracking_indices(keys, 201, limit=11)
    assert set(keys) <= set(idx) and len(idx) == 11 and idx == sorted(idx)
    assert max(np.diff(idx)) <= 25
    assert tracking_indices(keys, 201, limit=2) == keys  # never drops a keyframe
