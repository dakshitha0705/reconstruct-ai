"""Viewpoint coverage report (T004)."""

import numpy as np
import pytest

from rai.capture.coverage import assess_coverage, max_circular_gap, view_angles


def ring(n: int, elev: float, az0: float = 0.0, az_span: float = 360.0, r: float = 0.5,
         center=(0.1, -0.2, 0.05)) -> np.ndarray:
    az = np.radians(az0 + np.arange(n) * az_span / n)
    e = np.radians(elev)
    c = np.asarray(center)
    return c + r * np.stack([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az),
                             np.full(n, np.sin(e))], axis=1)


C = np.array([0.1, -0.2, 0.05])


def test_view_angles_relative_to_first_camera():
    az, el = view_angles(ring(4, 30.0, az0=70.0), C)
    assert np.allclose(az, [0, 90, 180, 270])
    assert np.allclose(el, 30.0)


def test_max_circular_gap():
    assert max_circular_gap(np.array([0, 90, 180, 270])) == pytest.approx(90)
    assert max_circular_gap(np.array([350, 10])) == pytest.approx(340)
    assert max_circular_gap(np.array([])) == 360


def test_full_multi_height_capture_is_fine():
    cams = np.concatenate([ring(24, 10), ring(24, 30), ring(24, 55)])
    cov = assess_coverage(cams, C)
    assert not cov.needs_more_captures, cov.problems
    assert cov.max_azimuth_gap_deg == pytest.approx(15)
    assert cov.bands["low"] == 24 and cov.bands["mid"] == 24 and cov.bands["high"] == 24
    assert cov.azimuth_bins_covered["mid"] == 1.0
    for code in ("FV", "F45", "RV", "B45", "BV", "LV"):
        assert cov.checkpoints[code] == "observed"
    assert cov.checkpoints["TV"] == "unobserved"  # no camera above 60 degrees
    assert cov.checkpoints["BT"] == "unobserved"


def test_half_orbit_asks_for_more_and_keeps_back_unobserved():
    cov = assess_coverage(np.concatenate([ring(12, 10, az_span=180), ring(12, 40, az_span=180)]),
                          C)
    assert cov.needs_more_captures
    assert any("azimuth gap" in p for p in cov.problems)
    assert cov.checkpoints["BV"] == "observed"  # 180 deg is the end of the half orbit
    assert cov.checkpoints["LV"] == "unobserved"
    # unobserved is a capture state, never a damage verdict
    assert set(cov.checkpoints.values()) <= {"observed", "unobserved"}


def test_single_height_asks_for_more_heights():
    cov = assess_coverage(ring(36, 15), C)
    assert cov.needs_more_captures
    assert any("elevation band" in p for p in cov.problems)


def test_top_view_and_too_few_views():
    cams = np.concatenate([ring(3, 25), ring(1, 80)])
    cov = assess_coverage(cams, C)
    assert cov.checkpoints["TV"] == "observed"
    assert any("only 4 views" in p for p in cov.problems)
