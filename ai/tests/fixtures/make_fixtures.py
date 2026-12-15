"""Regenerate the tiny GSO-shaped test fixtures (synthetic shapes, no real dataset content).

    python tests/fixtures/make_fixtures.py

Writes tests/fixtures/gso/<name>/ (same layout as a Fuel model zip) and
tests/fixtures/gso/catalog.json (same fields as the Fuel API listing).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent / "gso"


def bean_mesh(n_lat: int = 10, n_lon: int = 14) -> tuple[np.ndarray, np.ndarray, list]:
    """Asymmetric bean-shaped UV sphere: vertices (m), uvs, faces as (v, vt) index triples."""
    verts, uvs = [], []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat
        for j in range(n_lon + 1):  # duplicate seam column for clean UVs
            phi = 2 * np.pi * j / n_lon
            x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
            verts.append([0.05 * x + 0.012 * z * z, 0.03 * y, 0.04 * z])
            uvs.append([j / n_lon, 1 - i / n_lat])
    v = np.array(verts)
    v[:, 2] -= v[:, 2].min()  # rests on z = 0 like GSO models
    faces = []
    w = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j, (i + 1) * w + j + 1
            if i != 0:
                faces.append((a, c, b))
            if i != n_lat - 1:
                faces.append((b, c, d))
    return v, np.array(uvs), faces


def write_model(name: str, unit_scale: float, sdf_scale: str | None) -> dict:
    root = HERE / name
    (root / "meshes").mkdir(parents=True, exist_ok=True)
    (root / "materials" / "textures").mkdir(parents=True, exist_ok=True)
    v, uv, faces = bean_mesh()
    v = v * unit_scale
    lines = ["# synthetic test fixture", "mtllib model.mtl", "usemtl material_0"]
    lines += [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v]
    lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    (root / "meshes" / "model.obj").write_text("\n".join(lines) + "\n")
    (root / "meshes" / "model.mtl").write_text("newmtl material_0\nmap_Kd texture.png\n")
    yy, xx = np.mgrid[0:16, 0:16]
    tex = np.stack([xx * 16, yy * 16, ((xx // 4 + yy // 4) % 2) * 255], -1).astype(np.uint8)
    Image.fromarray(tex).save(root / "materials" / "textures" / "texture.png")
    scale_xml = f"\n            <scale>{sdf_scale}</scale>" if sdf_scale else ""
    (root / "model.sdf").write_text(f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <link name="link_0">
      <visual name="visual">
        <geometry>
          <mesh>
            <uri>meshes/model.obj</uri>{scale_xml}
          </mesh>
        </geometry>
      </visual>
    </link>
  </model>
</sdf>
""")
    (root / "metadata.pbtxt").write_text(f"""name: "{name}"
legal {{
  copyright: "Synthetic test fixture"
  license: "Test fixture licence"
}}
categories {{
  first: "Fixture"
}}
""")
    return {"name": name, "owner": "GoogleResearch", "filesize": 0,
            "license_name": "Test fixture licence",
            "license_url": "https://example.invalid/test-fixture-licence"}


def main() -> None:
    entries = [
        write_model("Fixture_Bean", 1.0, None),
        write_model("Fixture_Bean_mm", 1000.0, "0.001 0.001 0.001"),
    ]
    # filesize is filled in by the fake client when it zips the folder.
    (HERE / "catalog.json").write_text(json.dumps(entries, indent=1) + "\n")


if __name__ == "__main__":
    main()
