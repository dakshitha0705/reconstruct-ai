from __future__ import annotations

import json
import zipfile

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from rai.completion import retrieval
from rai.completion.router import detect, propose_learned
from rai.completion.symmetry import TOL_REL
from rai.data.dedup import d2_descriptor


def test_index_reads_mesh_in_metres_with_licence(cfg, fuel):
    n = retrieval.build_index(cfg, client=fuel,
                              open_zip=lambda name: zipfile.ZipFile(fuel.zips[name]))
    assert n == 2
    lib = retrieval.Library.load(retrieval.index_dir(cfg.data_root))
    assert lib.names == ["Fixture_Bean", "Fixture_Bean_mm"]
    # the _mm fixture stores millimetres with an SDF scale of 0.001: same shape in metres
    assert np.allclose(lib.extent[0], lib.extent[1], rtol=1e-3)
    assert lib.points("Fixture_Bean").shape == (retrieval.N_POINTS, 3)
    assert lib.info("Fixture_Bean")["license"] == "Test fixture licence"
    assert lib.same_shape("Fixture_Bean") == {"Fixture_Bean", "Fixture_Bean_mm"}
    assert retrieval.build_index(cfg, client=fuel, open_zip=None) == 0  # resumable: nothing left


def _write(root, name, mesh):
    pts = np.asarray(trimesh.sample.sample_surface(mesh, retrieval.N_POINTS, seed=1)[0], np.float32)
    np.savez_compressed(root / f"{name}.npz", points=pts, d2=d2_descriptor(pts[:retrieval.N_DESC]),
                        info=json.dumps({"name": name}))


def test_retrieve_registers_the_nearest_different_shape(tmp_path):
    shapes = {
        "boxA": trimesh.creation.box((0.20, 0.10, 0.06)),
        "boxB": trimesh.creation.box((0.21, 0.10, 0.06)),  # nearly the same shape
        "cyl": trimesh.creation.cylinder(0.05, 0.20),
        "ball": trimesh.creation.icosphere(3, 0.1),
        "flat": trimesh.creation.box((0.20, 0.20, 0.01)),
    }
    for name, m in shapes.items():
        _write(tmp_path, name, m)
    lib = retrieval.Library.load(tmp_path)

    truth = np.asarray(trimesh.sample.sample_surface(shapes["boxA"], 6000, seed=2)[0])
    scan = truth[truth[:, 0] < 0.07]  # one end broken off
    R = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    t = np.array([0.4, -0.2, 0.03])
    scan, truth = scan @ R.T + t, truth @ R.T + t
    tol = float(np.linalg.norm(np.ptp(scan, 0))) * TOL_REL

    m = retrieval.retrieve(scan, tol, lib, exclude={"boxA"})
    assert m is not None and m.name == "boxB"
    assert m.reg.fit > 0.9
    # the borrowed shape covers the broken-off end
    end = truth[(truth - t) @ R[:, 0] > 0.08]
    assert np.mean(cKDTree(m.points).query(end)[0] < 2 * tol) > 0.8
    assert "ball" not in retrieval.candidates(scan, lib)  # size filter: 0.2 m sphere vs flat box


def test_no_prediction_gives_an_empty_zero_confidence_proposal():
    pts = np.asarray(trimesh.sample.sample_surface(trimesh.creation.icosphere(3, 0.1), 3000,
                                                   seed=0)[0])
    cams = np.array([[0.5, 0, 0.2], [-0.5, 0, 0.2], [0, 0.5, 0.2], [0, -0.5, 0.2]])
    p = propose_learned(pts, cams, detect(pts, cams), np.empty((0, 3)), name="retrieval:gso")
    assert len(p.points) == 0 and p.confidence == 0.0
