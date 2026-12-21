"""Reconstruction ensemble scorer (MASTER_PROMPT §7): pick one result per object and say why.

Uses no ground truth. Signals per run:
- ``registered_ratio``: fraction of input images the method placed.
- ``agreement``: camera-centre agreement with each other method on the same images (Sim(3) fit,
  RMSE / spread of the reference cameras). COLMAP (SIFT + RANSAC + BA) and VGGT (feed-forward) fail
  in different ways, so agreement between them is strong evidence that both are right.
- ``ba_pose_change_rel`` (vggt_ba): how far bundle adjustment on SIFT tracks moved VGGT's cameras.
- ``reproj_error_px`` (COLMAP sparse model / vggt_ba): mean reprojection error.

A run is *pose-suspect* if an independent method disagrees with it and nothing agrees with it,
or if its own consistency signals fail. If every run is suspect or failed, the result is "no
reliable reconstruction: ask for more captures" — never a silently chosen bad result (§5.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rai.eval.metrics import umeyama

# Methods that share no pose source. vggt_ba starts from VGGT's poses, so vggt/vggt_ba agreement
# is a consistency check, not independent confirmation.
# hybrid (T013e) also starts from VGGT's poses.
FAMILY = {"colmap": "sift", "vggt": "vggt", "vggt_ba": "vggt", "hybrid": "vggt"}


@dataclass(frozen=True)
class ScorerSettings:
    agree_rel: float = 0.10  # agreement RMSE / camera spread at or below this = agree
    min_registered_ratio: float = 0.5
    max_ba_change_rel: float = 0.25
    min_common_cameras: int = 4
    # preference among trustworthy runs (first wins); dense MVS is the most accurate when it works
    preference: tuple[str, ...] = ("colmap", "hybrid", "vggt", "vggt_ba")


@dataclass
class Run:
    method: str
    status: str
    n_input: int
    n_registered: int
    centers: dict[int, np.ndarray]
    notes: dict[str, object] = field(default_factory=dict)

    @property
    def registered_ratio(self) -> float:
        return self.n_registered / max(1, self.n_input)


@dataclass
class Verdict:
    method: str
    suspect: bool
    reasons: list[str]
    agreement: dict[str, float]


@dataclass
class Choice:
    method: str | None  # None = no reliable reconstruction
    reason: str
    verdicts: dict[str, Verdict]


def pose_agreement(a: Run, b: Run, min_common: int = 4) -> float | None:
    """RMSE of a's camera centres after a Sim(3) fit onto b's, divided by the mean distance of
    b's cameras from their centroid. None if fewer than ``min_common`` shared cameras."""
    common = sorted(set(a.centers) & set(b.centers))
    if len(common) < min_common:
        return None
    pa = np.array([a.centers[i] for i in common], dtype=np.float64)
    pb = np.array([b.centers[i] for i in common], dtype=np.float64)
    spread = float(np.linalg.norm(pb - pb.mean(0), axis=1).mean())
    if spread <= 0:
        return None
    try:
        sim = umeyama(pa, pb)
    except ValueError:
        return None
    return float(np.sqrt(((sim.apply(pa) - pb) ** 2).sum(1).mean())) / spread


def hard_reasons(r: Run, runs: list[Run], s: ScorerSettings) -> list[str]:
    """Problems visible from the run itself (and, for vggt, its own BA refinement)."""
    reasons = []
    if r.registered_ratio < s.min_registered_ratio:
        reasons.append(f"registered {r.registered_ratio:.2f} of images")
    change = r.notes.get("ba_pose_change_rel")
    if r.method == "vggt":  # judged by how far SIFT bundle adjustment had to move it
        ba = next((o for o in runs if o.method == "vggt_ba" and o.status == "ok"), None)
        change = ba.notes.get("ba_pose_change_rel") if ba else None
    if isinstance(change, int | float) and change > s.max_ba_change_rel:
        reasons.append(f"SIFT bundle adjustment moved the cameras by {change:.2f} x spread")
    return reasons


def judge(runs: list[Run], s: ScorerSettings | None = None) -> dict[str, Verdict]:
    s = s or ScorerSettings()
    ok = [r for r in runs if r.status == "ok" and len(r.centers) >= 3]
    hard = {r.method: hard_reasons(r, ok, s) for r in ok}
    out: dict[str, Verdict] = {}
    for r in ok:
        agr = {o.method: v for o in ok if o is not r
               and (v := pose_agreement(r, o, s.min_common_cameras)) is not None}
        indep = {m: v for m, v in agr.items() if FAMILY.get(m) != FAMILY.get(r.method)}
        agreeing = sorted(m for m, v in indep.items() if v <= s.agree_rel)
        clean_contra = sorted(m for m, v in indep.items() if v > s.agree_rel and not hard[m])
        reasons = list(hard[r.method])
        if not agreeing and clean_contra:
            reasons.append("contradicted by " + ", ".join(
                f"{m} ({indep[m]:.2f} x spread)" for m in clean_contra))
        if reasons:
            out[r.method] = Verdict(r.method, True, reasons, agr)
        else:
            if agreeing:
                why = f"confirmed by {', '.join(agreeing)}"
            elif indep:  # every disagreeing independent run is unreliable on its own evidence
                why = ("not confirmed; disagreeing " + ", ".join(sorted(indep))
                       + " are suspect themselves")
            else:
                why = "no independent method to compare with"
            out[r.method] = Verdict(r.method, False, [why], agr)
    return out


def choose(runs: list[Run], s: ScorerSettings | None = None) -> Choice:
    s = s or ScorerSettings()
    verdicts = judge(runs, s)
    trusted = [m for m in s.preference if m in verdicts and not verdicts[m].suspect]
    failed = [r.method for r in runs if r.status != "ok"]
    if not trusted:
        why = "; ".join(f"{m}: {', '.join(v.reasons)}" for m, v in verdicts.items())
        if failed:
            why += ("; " if why else "") + "failed: " + ", ".join(failed)
        return Choice(None, "no reliable reconstruction, ask for more captures (" + why + ")",
                      verdicts)
    m = trusted[0]
    return Choice(m, f"{m}: {'; '.join(verdicts[m].reasons)}", verdicts)
