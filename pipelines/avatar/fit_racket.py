#!/usr/bin/env python3
"""3D racket shaft per frame from automatic 2D head observations (racket experiment, steps B + C).

Model (from the Astra consultations, work/avatar_lhmpp/astra_racket_*.md):

* grip  G_t = W_t + Q_t g0      W, Q = dominant wrist position / global rotation from SMPL-X FK
                                 of GVHMR ``smpl_params_incam`` (camera frame, OpenCV); g0 = palm point
* shaft d_t in S^2 (2 dof per frame); head centre C_t = G_t + 0.44 d_t; tip P_t = G_t + 0.585 d_t
* residuals: reprojection of C on grade A / B frames (sigma from the expected head width D);
  angular acceleration (12 deg/frame^2, 36 near the impact); optional grip prior on OBSERVED frames
  only (applying it to every frame pulled long gaps towards a fixed direction); optional body
  collision: shaft and head may not enter capsules around the SMPL-X bones (dominant forearm
  excluded) by more than 3 cm (sigma 2 cm)
* each observed frame has two depth roots (mirror images that project identically). Several starts
  (Viterbi best, all roots flipped, each run of observed frames flipped) are refined; a frame's
  depth counts as known only if every solution within ``--amb-cost`` of the best agrees with it
  within 20 deg there.

The face roll is NOT estimated (unobservable from points on the shaft axis).

``--eval``: (1) hold-out: every grade-A frame once as the centre of a hidden window of 3 / 5 / 11
frames, scored at the centre only, only when observations remain on both sides, and with the same
observation set for the fit and for the baseline (linear interpolation of the wrist-relative 2D
head); (2) perturbation: per-frame noise, angle change and branch-flip rate; (3) synthetic: a known
3D shaft path, projected with the clip's real observation pattern, recovered with / without the
collision term (wrong-and-confident rate); (4) the overlap of the two Wang Shixian r033 clips.

Outputs in ``work/avatar_lhmpp/racket/<clip>/``: fit.npz, overlay.jpg, fit_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_avatar_bundle import aa_to_mat, rel_transforms  # noqa: E402
from export_avatar_motion import load_smplx_model  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "work"
RK = WORK / "avatar_lhmpp/racket"
L_HEAD, L_TIP = 0.44, 0.585  # grip -> head centre / tip (m)
SMPLX_WRIST = {"left": 20, "right": 21}
SMPLX_MIDDLE1 = {"left": 28, "right": 43}
# body capsules (SMPL-X joint a, joint b, radius m); the dominant forearm (elbow-wrist) is skipped
CAPSULES = [(0, 3, 0.12), (3, 6, 0.13), (6, 9, 0.13), (9, 12, 0.10), (12, 15, 0.08), (15, 15, 0.10),
            (0, 1, 0.09), (0, 2, 0.09), (1, 4, 0.075), (4, 7, 0.05), (2, 5, 0.075), (5, 8, 0.05),
            (16, 18, 0.05), (17, 19, 0.05), (18, 20, 0.04), (19, 21, 0.04)]
SHAFT_S = np.array([0.10, 0.15, 0.20, 0.25, 0.295])  # points on the shaft (m from the grip)
HEAD_R = 0.06                                         # head-centre sphere radius used for collisions
COL_DELTA, COL_SIGMA = 0.03, 0.02


# ----------------------------------------------------------------------------- data

def load_clip(clip_id: str, smx: dict) -> dict:
    import torch

    r = torch.load(WORK / "gvhmr_final" / clip_id / "hmr4d_results.pt", map_location="cpu", weights_only=False)
    p = {k: v.numpy().astype(np.float64) for k, v in r["smpl_params_incam"].items()}
    K = r["K_fullimg"].numpy().astype(np.float64)
    obs = dict(np.load(RK / clip_id / "obs.npz"))
    hand = str(obs["handedness"])
    wj, mj = SMPLX_WRIST[hand], SMPLX_MIDDLE1[hand]
    rev = RK / clip_id / "review.json"
    reject = {int(k) for k in json.loads(rev.read_text())["reject"]} if rev.exists() else set()
    F = len(p["transl"])
    W, Q, full = np.zeros((F, 3)), np.zeros((F, 3, 3)), np.zeros((F, 55, 3))
    for t in range(F):
        J = smx["Jr"] @ (smx["vt"] + smx["sd"] @ p["betas"][t])
        pose = np.zeros((55, 3))
        pose[0], pose[1:22] = p["global_orient"][t], p["body_pose"][t].reshape(21, 3)
        A = rel_transforms(aa_to_mat(pose), J, smx["parents"])
        Jp = np.einsum("jab,jb->ja", A[:, :3, :3], J) + A[:, :3, 3] + p["transl"][t]
        W[t], Q[t], full[t] = Jp[wj], A[wj, :3, :3], Jp
        if t == 0:
            Jrest = J
    g0 = 0.55 * (Jrest[mj] - Jrest[wj]) + np.array([0.0, -0.02, 0.0])  # palm point, wrist frame
    G = W + np.einsum("tab,b->ta", Q, g0)
    out = 1.0 if hand == "left" else -1.0
    d0_local = np.array([0.45 * out, 0.0, 0.9])
    d0_local /= np.linalg.norm(d0_local)
    grade = obs["grade"].astype(int).copy()
    for f in reject:
        if 0 <= f < F:
            grade[f] = 0
    elbow = 18 if hand == "left" else 19
    caps = [(a, b, rr) for a, b, rr in CAPSULES if not ({a, b} == {elbow, wj})]
    return {"clip_id": clip_id, "hand": hand, "K": K, "W": W, "Q": Q, "G": G, "g0": g0, "d0_local": d0_local,
            "grade": grade, "uv": obs["head_uv"], "D": obs["D_px"], "impact": int(obs["impact_frame"]), "F": F,
            "wrist_uv": obs["wrist_uv"], "joints": full, "caps": caps}


# ----------------------------------------------------------------------------- geometry

def proj(K: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = np.einsum("tab,tb->ta", K, X)
    return p[:, :2] / p[:, 2:3]


def roots(K: np.ndarray, G: np.ndarray, uv: np.ndarray, slack: float = 0.06):
    r = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    r /= np.linalg.norm(r)
    b = r @ G
    disc = b * b - G @ G + L_HEAD ** 2
    if disc < -slack:
        return None
    s = np.sqrt(max(disc, 0.0))
    return [(lam * r - G) / np.linalg.norm(lam * r - G) for lam in (b - s, b + s)]


def ang(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip(np.sum(a * b, -1), -1, 1))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    w = ang(a, b)
    return a if w < 1e-6 else (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w)


def point_seg_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance of points P [...,3] to segments A-B [...,3] (broadcast)."""
    AB = B - A
    t = np.clip(np.sum((P - A) * AB, -1) / np.maximum(np.sum(AB * AB, -1), 1e-9), 0, 1)
    return np.linalg.norm(P - (A + t[..., None] * AB), axis=-1)


def collision_terms(c: dict, d: np.ndarray, frames=None) -> np.ndarray:
    """[n_frames, n_caps * 6] normalised penetration (0 when clear)."""
    fr = np.arange(c["F"]) if frames is None else np.asarray(frames)
    G = c["G"][fr]
    pts = np.concatenate([G[:, None] + SHAFT_S[None, :, None] * d[:, None], (G + L_HEAD * d)[:, None]], 1)  # [n,6,3]
    extra = np.array([0.012] * len(SHAFT_S) + [HEAD_R])
    out = []
    for a, b, rr in c["caps"]:
        A, B = c["joints"][fr, a][:, None], c["joints"][fr, b][:, None]
        dist = point_seg_dist(pts, A, B)
        out.append(np.maximum(0.0, rr + extra - COL_DELTA - dist) / COL_SIGMA)
    return np.concatenate(out, 1)


# ----------------------------------------------------------------------------- fit

def sigmas(c: dict) -> np.ndarray:
    fx, Z = c["K"][:, 0, 0], c["W"][:, 2]
    s = np.sqrt((0.08 * c["D"]) ** 2 + (0.03 * fx / Z) ** 2)
    return np.where(c["grade"] == 2, s, 2.5 * s)


def viterbi(c, frames, cand, opt, force=None):
    prior = np.einsum("tab,b->ta", c["Q"], c["d0_local"])
    sp = np.radians(50.0)
    states = {}  # frame -> {k: (cost, back)}
    prev = None
    for f in frames:
        opts = [force[f]] if force and f in force else range(len(cand[f]))
        cur = {}
        for k in opts:
            u = (ang(cand[f][k], prior[f]) / sp) ** 2 if opt["prior"] else 0.0
            if opt["collision"]:
                u += float(np.sum(collision_terms(c, cand[f][k][None], [f]) ** 2))
            if prev is None:
                cur[k] = (u, None)
            else:
                h = f - prev
                best = min(states[prev].items(),
                           key=lambda kv: kv[1][0] + ang(cand[f][k], cand[prev][kv[0]]) ** 2 / (h * np.radians(15) ** 2))
                j = best[0]
                cur[k] = (best[1][0] + ang(cand[f][k], cand[prev][j]) ** 2 / (h * np.radians(15) ** 2) + u, j)
        states[f] = cur
        prev = f
    if prev is None:
        return {}
    k = min(states[prev], key=lambda kk: states[prev][kk][0])
    choice = {}
    for f in reversed(frames):
        choice[f] = k
        k = states[f][k][1]
    return choice


def init_dirs(c, choice, cand):
    prior = np.einsum("tab,b->ta", c["Q"], c["d0_local"])
    if not choice:
        return prior.copy()
    fs = sorted(choice)
    d = np.zeros((c["F"], 3))
    for t in range(c["F"]):
        if t <= fs[0]:
            d[t] = cand[fs[0]][choice[fs[0]]]
        elif t >= fs[-1]:
            d[t] = cand[fs[-1]][choice[fs[-1]]]
        else:
            i = np.searchsorted(fs, t)
            a, b = fs[i - 1], fs[i]
            d[t] = slerp(cand[a][choice[a]], cand[b][choice[b]], (t - a) / (b - a))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def tangent_basis(d):
    a = np.where(np.abs(d[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return np.stack([e1, np.cross(d, e1)], 2)


def refine(c, d_init, obs_mask, opt, uv):
    F = c["F"]
    sig = sigmas(c)
    obs = np.flatnonzero(obs_mask)
    prior = np.einsum("tab,b->ta", c["Q"], c["d0_local"])
    acc = np.full(F, np.radians(12.0))
    acc[max(0, c["impact"] - 4):c["impact"] + 5] = np.radians(36.0)
    sp = np.radians(50.0)
    ncol = len(c["caps"]) * (len(SHAFT_S) + 1)
    d = d_init.copy()
    for _ in range(3):
        B = tangent_basis(d)

        def dirs(u, B=B, d=d):
            x = d + np.einsum("tab,tb->ta", B, u.reshape(F, 2))
            return x / np.linalg.norm(x, axis=1, keepdims=True)

        def resid(u):
            x = dirs(u)
            r = [((proj(c["K"][obs], c["G"][obs] + L_HEAD * x[obs]) - uv[obs]) / sig[obs, None]).ravel(),
                 ((x[2:] - 2 * x[1:-1] + x[:-2]) / acc[1:-1, None]).ravel()]
            if opt["prior"]:
                r.append(((x[obs] - prior[obs]) / sp).ravel())
            if opt["collision"]:
                r.append(collision_terms(c, x).ravel())
            return np.concatenate(r)

        rows = []
        rows += [[t] for t in obs for _ in range(2)]
        rows += [[t - 1, t, t + 1] for t in range(1, F - 1) for _ in range(3)]
        if opt["prior"]:
            rows += [[t] for t in obs for _ in range(3)]
        if opt["collision"]:
            rows += [[t] for t in range(F) for _ in range(ncol)]
        S = lil_matrix((len(rows), 2 * F), dtype=int)
        for i, ts in enumerate(rows):
            for t in ts:
                S[i, 2 * t:2 * t + 2] = 1
        sol = least_squares(resid, np.zeros(2 * F), jac_sparsity=S, loss="soft_l1", f_scale=1.0, max_nfev=200)
        d = dirs(sol.x)
    return d, float(2 * sol.cost)


def observations(c, keep=None, uv=None):
    uv = c["uv"] if uv is None else uv
    mask = (c["grade"] > 0) & ~np.isnan(uv[:, 0])
    if keep is not None:
        mask &= keep
    cand = {}
    for f in np.flatnonzero(mask):
        rr = roots(c["K"][f], c["G"][f], uv[f])
        if rr is None:
            mask[f] = False
        else:
            cand[int(f)] = rr
    return mask, cand


def runs_of(frames, gap=2):
    runs, cur = [], []
    for f in frames:
        if cur and f - cur[-1] > gap:
            runs.append(cur)
            cur = []
        cur.append(f)
    return runs + ([cur] if cur else [])


def fit(c, opt, keep=None, uv=None, multistart=True):
    """Best solution + all refined alternatives [(cost, d)]."""
    uv = c["uv"] if uv is None else uv
    mask, cand = observations(c, keep, uv)
    fs = sorted(cand)
    base = viterbi(c, fs, cand, opt)
    starts = [base]
    if multistart and fs:
        starts.append({f: 1 - base[f] for f in fs})  # every root flipped
        for run in runs_of(fs):
            starts.append(base | {f: 1 - base[f] for f in run})
    sols = []
    for s in starts:
        ch = viterbi(c, fs, cand, opt, force=s) if s is not base else s
        sols.append(refine(c, init_dirs(c, ch, cand), mask, opt, uv)[::-1])  # (cost, d)
    sols.sort(key=lambda x: x[0])
    return sols[0][1], sols[0][0], mask, sols


def depth_known(sols, amb_cost: float) -> np.ndarray:
    best_cost, best = sols[0]
    known = np.ones(len(best), bool)
    for cost, d in sols[1:]:
        if cost - best_cost < amb_cost:
            known &= np.degrees(ang(d, best)) < 20
    return known


# ----------------------------------------------------------------------------- evaluation

def holdout(c, opt) -> dict:
    mask_all, _ = observations(c)  # common observation set for both methods
    A = [f for f in np.flatnonzero(mask_all) if c["grade"][f] == 2]
    rel = c["uv"] - c["wrist_uv"]
    res = {}
    for n in (3, 5, 11):
        e_fit, e_lin, gaps = [], [], []
        for a in A:
            lo, hi = a - n // 2, a + n // 2 + 1
            keep = np.ones(c["F"], bool)
            keep[max(lo, 0):min(hi, c["F"])] = False
            known = np.flatnonzero(mask_all & keep)
            before, after = known[known < a], known[known > a]
            if not len(before) or not len(after):
                continue  # both methods are only scored when they interpolate
            d, *_ = fit(c, opt, keep=keep, multistart=False)
            pred = proj(c["K"][[a]], c["G"][[a]] + L_HEAD * d[[a]])[0]
            b0, b1 = before[-1], after[0]
            lin = rel[b0] + (rel[b1] - rel[b0]) * (a - b0) / (b1 - b0) + c["wrist_uv"][a]
            e_fit.append(np.linalg.norm(pred - c["uv"][a]) / c["D"][a])
            e_lin.append(np.linalg.norm(lin - c["uv"][a]) / c["D"][a])
            gaps.append(b1 - b0 - 1)
        q = lambda v, p: round(float(np.percentile(v, p)), 3) if v else None  # noqa: E731
        res[f"hold{n}"] = {"n": len(e_fit), "fit_med": q(e_fit, 50), "fit_p90": q(e_fit, 90), "lin_med": q(e_lin, 50),
                           "lin_p90": q(e_lin, 90), "gap_med": q(gaps, 50)}
    return res


def perturb(c, d_ref, opt, n=12, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    mask, _ = observations(c)
    diffs, flips = [], []
    for _ in range(n):
        cc = dict(c)
        cc["G"] = c["G"] + rng.normal(0, 0.015, c["G"].shape)
        ray = c["G"] / np.linalg.norm(c["G"], axis=1, keepdims=True)
        cc["G"] = cc["G"] + ray * rng.normal(0, 0.05, (c["F"], 1))  # per-frame depth noise
        d, *_ = fit(cc, opt, uv=c["uv"] + rng.normal(0, 2.5, c["uv"].shape), multistart=False)
        a = np.degrees(ang(d, d_ref))
        diffs.append(a[mask])
        flips.append(float(np.mean(a > 60)))
    diffs = np.concatenate(diffs)
    return {"obs_angle_med": round(float(np.median(diffs)), 1), "obs_angle_p90": round(float(np.percentile(diffs, 90)), 1),
            "all_frames_flip_rate": round(float(np.mean(flips)), 3)}


def synthetic(c, opt, amb_cost, seed=0) -> dict:
    """Known shaft path (wrist-frame direction swinging smoothly, kept clear of the body), projected
    with this clip's real observation pattern + 2.5 px noise; recovered with the same solver."""
    rng = np.random.default_rng(seed)
    F = c["F"]
    t = np.linspace(0, 1, F)
    base = c["d0_local"]
    ax = np.cross(base, [0, 1.0, 0])
    ax /= np.linalg.norm(ax)
    phase = rng.uniform()
    local = np.stack([aa_to_mat((np.pi * 0.6 * np.sin(2 * np.pi * (s + phase))) * ax[None])[0] @ base for s in t])
    d_true = np.einsum("tab,tb->ta", c["Q"], local)
    # push it out of the body where needed (so the truth satisfies the collision prior)
    for f in range(F):
        if np.any(collision_terms(c, d_true[[f]], [f]) > 0):
            for k in range(36):
                cand = aa_to_mat(np.radians(10 * k) * ax[None])[0] @ d_true[f]
                if not np.any(collision_terms(c, cand[None], [f]) > 0):
                    d_true[f] = cand
                    break
    mask, _ = observations(c)
    uv = np.full((F, 2), np.nan)
    uv[mask] = proj(c["K"][mask], c["G"][mask] + L_HEAD * d_true[mask]) + rng.normal(0, 2.5, (mask.sum(), 2))
    d, cost, m2, sols = fit(c, opt, uv=uv)
    known = depth_known(sols, amb_cost)
    err = np.degrees(ang(d, d_true))
    wrong = err > 30
    return {"obs_frames": int(m2.sum()), "correct_rate_obs": round(float(np.mean(~wrong[m2])), 3),
            "known_rate_obs": round(float(np.mean(known[m2])), 3),
            "wrong_but_known_rate_obs": round(float(np.mean((wrong & known)[m2])), 3),
            "err_med_deg_all": round(float(np.median(err)), 1)}


# ----------------------------------------------------------------------------- output

def overlay(c, d, known, path: Path) -> None:
    cid = c["clip_id"]
    match = "LD_2012_OG_F" if cid.startswith("LD") else "WSX-2014-AE-F"
    cap = cv2.VideoCapture(str(WORK / "form_clips" / match / f"{cid}.mp4"))
    g2, c2, p2 = proj(c["K"], c["G"]), proj(c["K"], c["G"] + L_HEAD * d), proj(c["K"], c["G"] + L_TIP * d)
    tiles = []
    for f in range(c["F"]):
        ok, fr = cap.read()
        if not ok:
            break
        col = (0, 255, 0) if known[f] else (0, 165, 255)
        cv2.line(fr, tuple(np.int32(g2[f])), tuple(np.int32(p2[f])), col, 2)
        cv2.circle(fr, tuple(np.int32(c2[f])), max(3, int(c["D"][f] / 2)), col, 2)
        if c["grade"][f] > 0 and not np.isnan(c["uv"][f, 0]):
            cv2.drawMarker(fr, tuple(np.int32(c["uv"][f])), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
        cx, cy = np.int32(c["wrist_uv"][f])
        half = int(1.4 * c["D"][f] / 0.23 * 0.75)
        crop = fr[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (200, 200))
        cv2.putText(crop, f"f{f}{'*' if f == c['impact'] else ''}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(crop)
    cols = 15
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--prior", action="store_true", help="grip prior on observed frames")
    ap.add_argument("--no-collision", action="store_true")
    ap.add_argument("--amb-cost", type=float, default=2.0)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for output files (fit<tag>.npz ...)")
    args = ap.parse_args()
    opt = {"prior": args.prior, "collision": not args.no_collision}
    smx = load_smplx_model()
    fits = {}
    for cid in args.clips.split(","):
        c = load_clip(cid.strip(), smx)
        d, cost, mask, sols = fit(c, opt)
        known = depth_known(sols, args.amb_cost)
        reproj = np.linalg.norm(proj(c["K"], c["G"] + L_HEAD * d) - np.nan_to_num(c["uv"]), axis=1) / c["D"]
        pen = collision_terms(c, d)
        rep = {"clip": c["clip_id"], "opt": opt, "used_obs": int(mask.sum()), "A_used": int((mask & (c["grade"] == 2)).sum()),
               "depth_known_obs": int((known & mask).sum()), "depth_known_all": int(known.sum()), "n_solutions": len(sols),
               "cost_gap_2nd": round(sols[1][0] - sols[0][0], 2) if len(sols) > 1 else None,
               "reproj_med_D": round(float(np.median(reproj[mask])), 3) if mask.any() else None,
               "penetrating_frames": int(np.sum(pen.max(1) > 0.5)),
               "impact_window_obs": int(mask[max(0, c["impact"] - 5):c["impact"] + 6].sum())}
        if args.eval:
            rep["holdout"] = holdout(c, opt)
            rep["perturb"] = perturb(c, d, opt)
            rep["synthetic"] = synthetic(c, opt, args.amb_cost)
        out = RK / c["clip_id"]
        np.savez(out / f"fit{args.tag}.npz", d_cam=d, G_cam=c["G"], W_cam=c["W"], Q_cam=c["Q"], g0=c["g0"],
                 depth_known=known, observed=mask, grade=c["grade"], d_local=np.einsum("tba,tb->ta", c["Q"], d))
        (out / f"fit_report{args.tag}.json").write_text(json.dumps(rep, indent=1))
        overlay(c, d, known, out / f"overlay{args.tag}.jpg")
        fits[c["clip_id"]] = (c, d, mask, known)
        print(json.dumps(rep), flush=True)
    a, b = "WSX-2014-AE-F_s1_r033_b08_net_play", "WSX-2014-AE-F_s1_r033_b10_jump_smash"
    if a in fits and b in fits:  # same footage: b08 frames 49-74 == b10 frames 0-25
        da, db = fits[a][1][49:75], fits[b][1][0:26]
        both = fits[a][2][49:75] & fits[b][2][0:26]
        x = np.degrees(ang(da, db))
        print(json.dumps({"wsx_overlap_deg": {"all_med": round(float(np.median(x)), 1), "all_p90": round(float(np.percentile(x, 90)), 1),
                                              "both_observed_n": int(both.sum()),
                                              "both_observed_med": round(float(np.median(x[both])), 1) if both.any() else None}}))


if __name__ == "__main__":
    main()
