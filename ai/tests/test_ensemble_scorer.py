"""GT-free ensemble scorer (T006)."""

import numpy as np
from scipy.spatial.transform import Rotation

from rai.ensemble.scorer import Run, ScorerSettings, choose, judge, pose_agreement

RING = {i: np.array([np.cos(a), np.sin(a), 0.3 * (i % 2)])
        for i, a in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False))}


def similar(centers, s=2.5, seed=0, noise=0.0):
    R = Rotation.random(random_state=seed).as_matrix()
    rng = np.random.default_rng(seed)
    return {i: s * R @ c + [1, 2, 3] + rng.normal(0, noise, 3) for i, c in centers.items()}


def scrambled(centers):
    """Wrong poses: centres assigned to the wrong images in an irregular order (a regular shift
    of this ring would only rotate/reflect it, which is still a similarity)."""
    keys = sorted(centers)
    perm = np.random.default_rng(1).permutation(len(keys))
    return {k: centers[keys[perm[j]]] for j, k in enumerate(keys)}


def run(m, centers, status="ok", n_input=12, **notes):
    return Run(m, status, n_input, len(centers), centers, notes)


def test_pose_agreement_is_similarity_invariant():
    assert pose_agreement(run("a", similar(RING)), run("b", RING)) < 1e-9
    assert pose_agreement(run("a", scrambled(RING)), run("b", RING)) > 0.3
    few = {i: RING[i] for i in range(3)}
    assert pose_agreement(run("a", few), run("b", few)) is None


def test_independent_agreement_confirms_both():
    v = judge([run("colmap", similar(RING, noise=0.01)), run("vggt", similar(RING, seed=3))])
    assert not v["colmap"].suspect and not v["vggt"].suspect
    assert v["vggt"].reasons == ["confirmed by colmap"]
    assert choose([run("colmap", RING), run("vggt", RING)]).method == "colmap"


def test_ba_disagreement_breaks_a_tie_in_favour_of_colmap():
    runs = [run("colmap", RING), run("vggt", scrambled(RING)),
            run("vggt_ba", scrambled(RING), ba_pose_change_rel=0.5)]
    v = judge(runs)
    assert v["vggt"].suspect and v["vggt_ba"].suspect and not v["colmap"].suspect
    c = choose(runs)
    assert c.method == "colmap" and "no independent" not in c.reason


def test_vggt_contradicted_by_clean_colmap_and_vice_versa_means_ask_for_more():
    runs = [run("colmap", RING), run("vggt", scrambled(RING))]
    c = choose(runs)
    assert c.method is None and "ask for more captures" in c.reason
    assert "contradicted by" in c.reason


def test_poorly_registered_colmap_does_not_veto_vggt():
    partial = {i: RING[i] for i in range(4)}
    runs = [run("colmap", scrambled(partial), n_input=12), run("vggt", RING)]
    v = judge(runs)
    assert v["colmap"].suspect and "registered 0.33" in v["colmap"].reasons[0]
    assert not v["vggt"].suspect
    assert choose(runs).method == "vggt"


def test_only_failures_ask_for_more():
    c = choose([run("colmap", {}, status="failed"), run("vggt", {}, status="failed")])
    assert c.method is None and "failed: colmap, vggt" in c.reason


def test_preference_order_is_configurable():
    runs = [run("colmap", RING), run("vggt", similar(RING))]
    assert choose(runs, ScorerSettings(preference=("vggt", "colmap"))).method == "vggt"


def test_registration_is_judged_against_the_frames_a_method_used(tmp_path):
    from rai.bench.ensemble import load_runs
    from rai.bench.recon import run_folder
    from rai.config import Config
    from rai.recon.base import ReconOutput

    cfg = Config(data_root=tmp_path, budget_gb=1.0)
    centers = {i: RING[i].tolist() for i in range(12)}
    out = ReconOutput(method="vggt", status="ok", n_input=216, n_registered=12,
                      camera_centers=centers, notes={"frames_used": 12})
    path = run_folder(cfg, "ds", "vggt", "obj", 216) / "result.json"
    path.parent.mkdir(parents=True)
    out.save(path)
    (r,) = load_runs(cfg, "ds", "obj", 216, ["vggt"])
    assert r.registered_ratio == 1.0
    assert not judge([r])["vggt"].suspect


def test_quality_column_prefers_official_dtu_then_unit_free_chamfer():
    from rai.bench.ensemble import _outcome, quality_column

    ok = {"status": "ok", "bad_pose": "0", "chamfer_mm": "12.0", "chamfer_rel": "0.02"}
    assert quality_column([dict(ok, dtu_overall_mm="0.9"), {"status": "failed"}]) == \
        "dtu_overall_mm"
    assert quality_column([dict(ok, dtu_overall_mm="")], scale_known=False) == "chamfer_rel"
    assert quality_column([dict(ok, dtu_overall_mm="")]) == "chamfer_mm"
    assert _outcome(dict(ok), "chamfer_rel") == ("good", 2.0)  # percent
    assert _outcome(dict(ok, dtu_overall_mm="0.9"), "dtu_overall_mm") == ("good", 0.9)
