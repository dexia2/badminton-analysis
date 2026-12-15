#!/usr/bin/env python3
"""GVHMR world-frame SMPL-X motion -> avatar viewer motion JSON (guide step 6 input).

    python pipelines/avatar/export_avatar_motion.py --player lin_dan            # all of the player's clips
    python pipelines/avatar/export_avatar_motion.py --clips LD_2012_OG_F_s1_r018_b06_jump_smash
    python pipelines/avatar/export_avatar_motion.py --self-test

Per frame it keeps GVHMR ``smpl_params_global`` (y-up, gravity-aligned): ``global_orient`` and
the 21 body joints' axis-angle, plus the pelvis position. Hands / jaw / eyes stay at zero.
The viewer poses the avatar by SMPL-X FK with the *avatar's* rest joints and puts the root joint
on ``pelvis`` - so no betas-dependent translation fix is needed (cf. the J_pelvis shift that the
LHM++ renderer needed in the trial).

Placement follows ``pipelines/cv/scripts/gvhmr_to_form_json.py`` (Form Studio), expressed in
Three.js coordinates (y-up, metres): the impact-frame pelvis is moved to x = z = 0, the floor
(5th percentile of the per-frame lowest ankle/foot joint) to y = 0, and frames whose feet would
go below the floor are lifted. So the avatar lands where Form Studio's stick figure is.

Output (work/, not committed): work/avatar_lhmpp/web/motions/<clip_id>.json and the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_avatar_bundle import SMPLX_CANDIDATES, WEB, WORK, aa_to_mat, write_manifest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
GVHMR_DIR = WORK / "gvhmr_final"
CLIPS_DIR = WORK / "form_clips"
FOOT_GROUND_JOINTS = (7, 8, 10, 11)  # same as gvhmr_to_form_json.py (SMPL-24 ankles + feet)
SMPL24_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def clip_entries() -> dict[str, dict]:
    out = {}
    for p in CLIPS_DIR.glob("*/form_clips_manifest.json"):
        m = json.loads(p.read_text())
        for c in m["clips"] if isinstance(m, dict) else m:
            out[c["clip_id"]] = c
    return out


def load_global(clip_id: str) -> dict[str, np.ndarray]:
    import torch

    r = torch.load(GVHMR_DIR / clip_id / "hmr4d_results.pt", map_location="cpu", weights_only=False)
    g = {k: v.numpy().astype(np.float64) for k, v in r["smpl_params_global"].items()}
    j = np.load(GVHMR_DIR / f"{clip_id}.npz")
    g["joints"] = j["joints_world"].astype(np.float64)  # [F,24,3] y-up world (Form Studio's source)
    g["fps"] = float(j["fps"]) if "fps" in j else 25.0
    g["impact_frame"] = int(j["impact_frame"]) if "impact_frame" in j else None
    return g


def impact_frame(entry: dict, g: dict) -> int:
    """Same precedence as gvhmr_to_form_json.py: NPZ impact_frame, then the image-matched
    impact_frame_in_clip, then the top-level impact_offset_sec, then gvhmr_ready.impact_offset_sec."""
    F = len(g["transl"])
    if g.get("impact_frame") is not None:
        f = g["impact_frame"]
    elif entry.get("impact_frame_in_clip") is not None:  # image-matched (verify_clip_impact_frames.py)
        f = int(entry["impact_frame_in_clip"])
    else:
        off = entry.get("impact_offset_sec")
        if off is None:
            off = (entry.get("gvhmr_ready") or {}).get("impact_offset_sec", 1.5)
        f = int(round(float(off) * g["fps"]))
    return max(0, min(F - 1, int(f)))


def normalise(joints: np.ndarray, impact: int) -> tuple[np.ndarray, np.ndarray]:
    """Form Studio placement: returns per-frame offset [F,3] to add to world positions."""
    cx, cz = joints[impact, 0, 0], joints[impact, 0, 2]
    fmin = joints[:, FOOT_GROUND_JOINTS, 1].min(1)
    floor = np.sort(fmin)[max(0, min(len(fmin) - 1, int(0.05 * (len(fmin) - 1))))]
    lift = np.maximum(0.0, -(fmin - floor))
    off = np.stack([np.full(len(joints), -cx), -floor + lift, np.full(len(joints), -cz)], 1)
    return off, np.array([cx, floor, cz])


def mat_to_aa(R: np.ndarray) -> np.ndarray:
    """[F,3,3] rotation matrices -> axis-angle (via quaternions, stable near 0 and pi)."""
    R = np.asarray(R, np.float64)
    w = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) / 2
    x = np.copysign(x, R[:, 2, 1] - R[:, 1, 2])
    y = np.copysign(y, R[:, 0, 2] - R[:, 2, 0])
    z = np.copysign(z, R[:, 1, 0] - R[:, 0, 1])
    v = np.stack([x, y, z], 1)
    s = np.linalg.norm(v, axis=1)
    ang = 2 * np.arctan2(s, w)
    return v / np.maximum(s, 1e-12)[:, None] * ang[:, None]


def load_smplx_model() -> dict:
    path = next((p for p in SMPLX_CANDIDATES if p.exists()), None)
    if path is None:
        raise SystemExit(f"SMPL-X neutral model not found: set SMPLX_NEUTRAL_NPZ (looked in {SMPLX_CANDIDATES})")
    m = np.load(path, allow_pickle=True)
    parents = m["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    return {"Jr": m["J_regressor"], "vt": m["v_template"], "sd": m["shapedirs"][:, :, :10], "parents": parents}


def smplx_fk(g: dict[str, np.ndarray], smx: dict) -> np.ndarray:
    """[F,22,3] SMPL-X body joints of the GVHMR global params (GVHMR's own world frame)."""
    from build_avatar_bundle import rel_transforms

    out = []
    for t in range(len(g["transl"])):
        J = smx["Jr"] @ (smx["vt"] + smx["sd"] @ g["betas"][t])
        pose = np.zeros((55, 3))
        pose[0], pose[1:22] = g["global_orient"][t], g["body_pose"][t].reshape(21, 3)
        A = rel_transforms(aa_to_mat(pose), J, smx["parents"])
        out.append((np.einsum("jab,jb->ja", A[:, :3, :3], J) + A[:, :3, 3] + g["transl"][t])[:22])
    return np.array(out)


def fit_yaw(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Best y-axis rotation R and translation t with Q ~ R P + t (least squares over all joints).

    ``joints_world`` in work/gvhmr_final is GVHMR's world frame turned about y and shifted so the
    first-frame pelvis is at x = z = 0 (done by the joints exporter), so the root orientation has
    to be turned by the same yaw for the avatar to face where the stick figure faces.
    """
    p, q = P.reshape(-1, 3), Q.reshape(-1, 3)
    pc, qc = p - p.mean(0), q - q.mean(0)
    a = np.sum(pc[:, 2] * qc[:, 0] - pc[:, 0] * qc[:, 2])
    b = np.sum(pc[:, 0] * qc[:, 0] + pc[:, 2] * qc[:, 2])
    th = np.arctan2(a, b)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    t = q.mean(0) - R @ p.mean(0)
    return R, t, float(np.degrees(th))


def export_clip(clip_id: str, entry: dict, out_dir: Path, smx: dict | None = None) -> dict:
    g = load_global(clip_id)
    F = len(g["transl"])
    fps = g["fps"]
    impact = impact_frame(entry, g)
    off, origin = normalise(g["joints"], impact)
    joints = g["joints"] + off[:, None, :]
    fk = smplx_fk(g, smx or load_smplx_model())
    R, t, yaw_deg = fit_yaw(fk, g["joints"][:, :22])
    fk_w = fk @ R.T + t                                   # SMPL-X joints in the joints_world frame
    e = np.linalg.norm(fk_w - g["joints"][:, :22], axis=2) * 1000
    root = mat_to_aa(R[None] @ aa_to_mat(g["global_orient"]))
    pelvis = fk_w[:, 0] + off                             # SMPL-X root joint, Form Studio placement
    r = lambda a: np.round(a, 5).tolist()  # noqa: E731
    out = {
        "format": "avatar-motion-v1",
        "clip_id": clip_id, "player_id": entry.get("player_id"), "category": entry.get("category"),
        "category_ja": entry.get("category_ja"), "fps": fps, "n_frames": F, "impact_frame": impact,
        "coords": "three.js y-up metres; impact pelvis at x=z=0, floor y=0 (as Form Studio)",
        "world_origin_removed": r(origin),
        "root_aa": r(root),                               # [F,3]  SMPL-X joint 0 (yaw-aligned)
        "body_aa": r(g["body_pose"]),                     # [F,63] SMPL-X joints 1..21
        "pelvis": r(pelvis),                              # [F,3]  where the root joint goes
        "joints24": r(joints),                            # [F,24,3] stick figure (GVHMR joints)
        "joints24_parents": SMPL24_PARENTS,
        "fk_check": {"yaw_deg": round(yaw_deg, 2), "mean_mm": round(float(e.mean()), 1),
                     "p95_mm": round(float(np.percentile(e, 95)), 1),
                     "pelvis_mm": round(float(e[:, 0].mean()), 1)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{clip_id}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return out


def self_test() -> None:
    from build_avatar_bundle import rel_transforms

    # FK of a 2-joint chain: rotating the root by 90 deg about y moves the child from +x to -z.
    J = np.array([[0.0, 1.0, 0.0], [0.5, 1.0, 0.0]])
    A = rel_transforms(aa_to_mat(np.array([[0, np.pi / 2, 0], [0, 0, 0]])), J, np.array([-1, 0]))
    child = A[1, :3, :3] @ J[1] + A[1, :3, 3]
    assert np.allclose(child, [0.0, 1.0, -0.5], atol=1e-9), child
    # fit_yaw() recovers a known turn about y.
    rng = np.random.default_rng(0)
    P = rng.normal(size=(4, 22, 3))
    Ry = aa_to_mat(np.array([[0, 0.9, 0]]))[0]
    _, _, deg = fit_yaw(P, P @ Ry.T + [1, 0, 2])
    assert abs(deg - np.degrees(0.9)) < 1e-6, deg
    assert np.allclose(aa_to_mat(mat_to_aa(aa_to_mat(np.array([[0.3, -2.0, 1.1]])))), aa_to_mat(np.array([[0.3, -2.0, 1.1]])))
    # normalise(): impact pelvis -> x=z=0, feet on y=0.
    jt = np.zeros((5, 24, 3))
    jt[:, :, 1] = 1.0
    jt[:, FOOT_GROUND_JOINTS, 1] = 0.3
    jt[:, 0] = [2.0, 1.0, -3.0]
    # impact_frame(): NPZ > top-level offset (0.0 is a valid value) > gvhmr_ready
    g = {"transl": np.zeros((50, 3)), "fps": 25.0, "impact_frame": None}
    assert impact_frame({"impact_offset_sec": 0.0, "gvhmr_ready": {"impact_offset_sec": 1.5}}, g) == 0
    assert impact_frame({"gvhmr_ready": {"impact_offset_sec": 1.2}}, g) == 30
    assert impact_frame({"impact_offset_sec": 1.0}, g | {"impact_frame": 7}) == 7
    assert impact_frame({"impact_offset_sec": 1.52, "impact_frame_in_clip": 37}, g) == 37
    off, _ = normalise(jt, 2)
    n = jt + off[:, None]
    assert np.allclose(n[2, 0, [0, 2]], 0) and np.isclose(n[:, FOOT_GROUND_JOINTS, 1].min(), 0)
    print("self-test PASS (FK chain, yaw fit, axis-angle round trip, impact precedence, Form Studio placement)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player")
    ap.add_argument("--clips")
    ap.add_argument("--out-dir", type=Path, default=WEB / "motions")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    out_dir = args.out_dir.resolve()
    if WORK not in out_dir.parents:
        raise SystemExit("--out-dir must be inside work/")
    entries = clip_entries()
    have = {c for c in entries if (GVHMR_DIR / c / "hmr4d_results.pt").exists() and (GVHMR_DIR / f"{c}.npz").exists()}
    if args.clips:
        ids = [c.strip() for c in args.clips.split(",")]
    elif args.player:
        ids = sorted(c for c in have if entries[c].get("player_id") == args.player)
    else:
        ap.error("--player or --clips")
    smx = load_smplx_model()  # once, not per clip
    for cid in ids:
        if cid not in have:
            print(f"skip {cid}: no GVHMR result")
            continue
        o = export_clip(cid, entries[cid], out_dir, smx)
        print(f"{cid}: {o['n_frames']} f, impact {o['impact_frame']}, FK vs GVHMR joints {o['fk_check']}")
    print("manifest:", write_manifest(out_dir.parent, out_dir))


if __name__ == "__main__":
    main()
