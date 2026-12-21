"""Reconstruction methods behind one interface (:class:`rai.recon.base.Reconstructor`)."""

from __future__ import annotations

from rai.recon.base import ReconInput, ReconOutput, Reconstructor

__all__ = ["ReconInput", "ReconOutput", "Reconstructor", "get_reconstructor"]


def get_reconstructor(name: str, **kwargs: object) -> Reconstructor:
    if name == "colmap":
        from rai.recon.colmap import ColmapReconstructor

        return ColmapReconstructor(**kwargs)  # type: ignore[arg-type]
    if name == "vggt":
        from rai.recon.vggt import VggtReconstructor

        return VggtReconstructor(**kwargs)  # type: ignore[arg-type]
    if name == "vggt_chunked":  # T013d: up to 150 frames in VRAM-sized chunks
        from rai.recon.vggt import VggtReconstructor

        return VggtReconstructor(**{"total_frames": 150, **kwargs})  # type: ignore[arg-type]
    if name == "vggt_ba":
        from rai.recon.vggt_ba import VggtBaReconstructor

        return VggtBaReconstructor(**kwargs)  # type: ignore[arg-type]
    if name == "hybrid":
        from rai.recon.hybrid import HybridReconstructor

        return HybridReconstructor(**kwargs)  # type: ignore[arg-type]
    raise KeyError(f"unknown reconstruction method {name!r} "
                   "(available: colmap, vggt, vggt_chunked, vggt_ba, hybrid)")
