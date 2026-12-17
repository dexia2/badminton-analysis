#!/usr/bin/env python3
"""Stage 4: real-data 2D -> 3D reconstruction from TrackNetV3 tracks (ShuttleSet-3D export).

Inputs (per match):
  * bundle (``build_colab_bundle.py``): ``bundle_manifest.json`` (clip -> source frame mapping)
  * TrackNetV3 CSVs from Colab: ``<tracknet-dir>/<rally_id>_ball.csv`` (Frame, Visibility, X, Y)
  * camera calibration (``court_calibration.py``): K, R, t of the static main camera
  * player detections (``detect_players_yolo.py``): per-frame near/far players + main-view score
  * match config (``pipelines/cv/calib/<match_id>.json``): player ids, jersey Lab refs, era tags

Per rally:
  1. Keep shuttle detections on main-view frames only; drop isolated / static false positives.
  2. Hit detection: 2D direction/speed discontinuities that fall inside a player's reach box,
     non-max suppressed and forced to alternate near/far.
  3. For every shot [hit_k, hit_k+1): fit hit position p0 and launch velocity v0 of the
     quadratic-drag ODE (``sim/physics/shuttle_aerodynamics.py``, v_T = 6.8 m/s) by minimising
     the 2D re-projection error of the predicted flight, with weak priors tying p0 to the
     hitter's court position and the flight end to the receiver's position
     (scipy least_squares, soft-L1 loss, 2 initialisations).
  4. Derived per-shot physics: init speed, launch angle, apex, landing / next-contact point,
     drag_residual_m (RMS point-to-ray distance), re-projection RMSE, heuristic stroke type.
  5. Player identity from torso colour, near/far side, set_id from side switches.

Outputs (``--out-dir``):
  * ``shuttleset_3d.jsonl``           ShuttleSet-3D v1.0.0 records (validate_shuttleset_3d.py)
  * ``rally_outputs/<rally_id>.json`` per-frame 3D for qa_anomaly_flagger.py
  * ``replay_<match_id>.json``        sim/viewer/index.html replay (measured frames)
  * ``stage4_diagnostics.json``       per-shot fit diagnostics (re-projection px, priors, flags)
  * ``qa_overlays/<rally_id>.jpg``    re-projected 3D trajectories on the clip (with --overlays)

Limitations (recorded in diagnostics / qa_flags): monocular depth along the camera ray is
constrained by physics + player-position priors only; hit detection is heuristic; stroke
types are rule-based (confidence <= 0.6); smpl_frame_ref is null unless GVHMR is attached.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import medfilt

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO))
from court_calibration import Camera  # noqa: E402
from pose_metrics import body_points_3d, ground_y_series, player_metrics  # noqa: E402
from sim.physics.shuttle_aerodynamics import (  # noqa: E402
    ShuttlePhysicsParams,
    simulate_trajectory,
    solve_initial_velocity_for_flight_time,
)

PHYS = ShuttlePhysicsParams(terminal_velocity=6.8)
K_DRAG = PHYS.drag_coeff
G = PHYS.gravity
MAIN_VIEW_MIN = 0.5
SIGMA_PX = 2.0


# ---------------------------------------------------------------------------
# Physics (vectorised RK4, same ODE as sim/physics/shuttle_aerodynamics.py)
# ---------------------------------------------------------------------------

def _acc(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    s = math.sqrt(vx * vx + vy * vy + vz * vz)
    return -K_DRAG * s * vx, -K_DRAG * s * vy, -G - K_DRAG * s * vz


def positions_at(p0: np.ndarray, v0: np.ndarray, times: np.ndarray, dt: float = 0.008) -> np.ndarray:
    """RK4-integrate dv/dt = g - k|v|v from t=0; positions at sorted ``times`` (s).

    Scalar float arithmetic (no small numpy arrays) because this runs thousands of times per
    rally inside least-squares; same ODE as ``sim/physics/shuttle_aerodynamics.py``.
    """
    out = np.zeros((len(times), 3))
    px, py, pz = (float(c) for c in p0)
    vx, vy, vz = (float(c) for c in v0)
    t = 0.0
    for i, target in enumerate(times):
        while t < target - 1e-9:
            h = min(dt, target - t)
            a1 = _acc(vx, vy, vz)
            b2 = (vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2])
            a2 = _acc(*b2)
            b3 = (vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2])
            a3 = _acc(*b3)
            b4 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
            a4 = _acc(*b4)
            px += h / 6.0 * (vx + 2 * b2[0] + 2 * b3[0] + b4[0])
            py += h / 6.0 * (vy + 2 * b2[1] + 2 * b3[1] + b4[1])
            pz += h / 6.0 * (vz + 2 * b2[2] + 2 * b3[2] + b4[2])
            vx += h / 6.0 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
            vy += h / 6.0 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
            vz += h / 6.0 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
            t += h
        out[i] = (px, py, pz)
    return out


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_tracknet_csv(path: Path) -> dict[int, tuple[float, float]]:
    obs: dict[int, tuple[float, float]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            r = {k.strip(): v for k, v in r.items()}
            if str(r.get("Visibility", "0")).strip() in {"1", "1.0", "True"}:
                obs[int(float(r["Frame"]))] = (float(r["X"]), float(r["Y"]))
    return obs


def clean_shuttle_obs(obs: dict[int, tuple[float, float]], main_view: np.ndarray) -> dict[int, np.ndarray]:
    """Main-view frames only; drop isolated points and long static runs (false positives)."""
    frames = sorted(f for f in obs if 0 <= f < len(main_view) and main_view[f] >= MAIN_VIEW_MIN)
    pts = {f: np.array(obs[f]) for f in frames}
    keep: dict[int, np.ndarray] = {}
    for f in frames:
        nb = [pts[g] for g in (f - 2, f - 1, f + 1, f + 2) if g in pts]
        if any(np.linalg.norm(pts[f] - q) < 90.0 for q in nb):
            keep[f] = pts[f]
    # static run removal (> 12 frames within 3 px): logos / shuttle lying on the floor
    fs = sorted(keep)
    run = [fs[0]] if fs else []
    static: set[int] = set()
    for a, b in zip(fs, fs[1:]):
        if b == a + 1 and np.linalg.norm(keep[b] - keep[run[0]]) < 3.0:
            run.append(b)
        else:
            if len(run) > 12:
                static.update(run)
            run = [b]
    if len(run) > 12:
        static.update(run)
    kept = {f: p for f, p in keep.items() if f not in static}
    # Trailing rest: once the shuttle has landed it bounces/rolls slowly (< 6 px/frame) or lies
    # still; those frames are not a flight and would corrupt the last shot's fit.
    fs = sorted(kept)
    cut = len(fs)
    while cut >= 2:
        a, b = fs[cut - 2], fs[cut - 1]
        if np.linalg.norm(kept[b] - kept[a]) / max(1, b - a) < 6.0:
            cut -= 1
        else:
            break
    if cut < len(fs) and len(fs) - cut >= 3:
        kept = {f: kept[f] for f in fs[:cut]}
    return kept


@dataclass
class PlayerTrack:
    xy: np.ndarray          # (N, 2) court xy, NaN where missing
    bbox: np.ndarray        # (N, 4)
    kp_conf: np.ndarray     # (N,)
    wrists: np.ndarray = None  # (N, 2, 3) COCO wrists (u, v, conf)
    kps: np.ndarray = None     # (N, 17, 3) COCO keypoints (NaN where missing / not main view)
    lab: list[list[float]] = field(default_factory=list)


def load_players(path: Path, n_frames: int) -> tuple[dict[str, PlayerTrack], np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    mv = np.zeros(n_frames)
    tracks: dict[str, PlayerTrack] = {}
    for side in ("near", "far"):
        xy = np.full((n_frames, 2), np.nan)
        bb = np.full((n_frames, 4), np.nan)
        kc = np.full(n_frames, np.nan)
        wr = np.full((n_frames, 2, 3), np.nan)
        kpa = np.full((n_frames, 17, 3), np.nan)
        labs: list[list[float]] = []
        for fr in data["frames"]:
            i = fr["clip_frame_idx"]
            if i >= n_frames:
                continue
            mv[i] = fr["main_view_score"]
            p = fr.get(side)
            if p and fr["main_view_score"] >= MAIN_VIEW_MIN:
                xy[i] = p["court_xy"]
                bb[i] = p["bbox"]
                kc[i] = p["kp_mean_conf"]
                wr[i] = np.array([p["keypoints"][9], p["keypoints"][10]])
                kpa[i] = np.array(p["keypoints"])
                if p.get("torso_lab"):
                    labs.append(p["torso_lab"])
        # median smoothing + linear gap fill on court positions
        for d in range(2):
            col = xy[:, d]
            good = ~np.isnan(col)
            if good.sum() >= 2:
                col[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), col[good])
                xy[:, d] = medfilt(col, 5)
        tracks[side] = PlayerTrack(xy=xy, bbox=bb, kp_conf=kc, wrists=wr, kps=kpa, lab=labs)
    return tracks, mv


# ---------------------------------------------------------------------------
# Hit detection
# ---------------------------------------------------------------------------

def candidate_events(obs: dict[int, np.ndarray], fps: float) -> list[dict[str, Any]]:
    """2D direction / speed discontinuities (hit candidates); the first observation is always one."""
    fs = sorted(obs)
    if len(fs) < 6:
        return []
    f0, f1 = fs[0], fs[-1]
    idx = np.arange(f0, f1 + 1)
    P = np.full((len(idx), 2), np.nan)
    for f in fs:
        P[f - f0] = obs[f]
    for d in range(2):
        good = ~np.isnan(P[:, d])
        P[~good, d] = np.interp(idx[~good], idx[good], P[good, d])
    observed = np.zeros(len(idx), bool)
    observed[[f - f0 for f in fs]] = True
    cands = [{"frame": f0, "score": 100.0, "angle_deg": None, "speed_ratio": None, "kind": "first_obs"}]
    w = 2
    for i in range(w, len(idx) - w):
        if not observed[i]:
            continue
        vin, vout = P[i] - P[i - w], P[i + w] - P[i]
        sin, sout = np.linalg.norm(vin), np.linalg.norm(vout)
        if max(sin, sout) < 5.0:
            continue
        cosang = float(np.dot(vin, vout) / (sin * sout + 1e-9))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) if sin > 1.5 and sout > 1.5 else 0.0
        ratio = (sout + 1e-3) / (sin + 1e-3)
        score = ang + (60.0 if ratio > 2.5 and sout > 10 else 0.0)
        if score >= 35.0:
            cands.append({"frame": int(idx[i]), "score": round(score, 1), "angle_deg": round(ang, 1),
                          "speed_ratio": round(ratio, 2), "kind": "turn"})
    nms_r = max(3, int(round(0.2 * fps)))
    first = cands[0]
    rest = sorted(cands[1:], key=lambda c: -c["score"])
    picked: list[dict[str, Any]] = []
    for c in rest:
        if all(abs(c["frame"] - p["frame"]) > nms_r for p in picked):
            picked.append(c)
    picked.sort(key=lambda c: c["frame"])
    # the first observation is a candidate (serve contact / rally already in flight) unless a
    # real turn candidate is right next to it
    if not picked or picked[0]["frame"] - first["frame"] > 3:
        picked.insert(0, first)
    return picked


def wrist_distance(track: PlayerTrack, f: int, uv: np.ndarray) -> float:
    """Shuttle-to-nearest-wrist distance normalised by the player's bbox height (1.5 if unknown)."""
    if f >= len(track.bbox) or np.isnan(track.bbox[f]).any():
        return 1.5
    h = max(1.0, track.bbox[f][3] - track.bbox[f][1])
    ds = [np.linalg.norm(uv - w[:2]) / h for w in track.wrists[f] if not np.isnan(w).any() and w[2] > 0.2]
    return float(min(ds)) if ds else 1.0


# ---------------------------------------------------------------------------
# 3D shot fitting
# ---------------------------------------------------------------------------

def max_speed_for_height(z: float) -> float:
    """Plausible launch-speed ceiling (m/s) vs contact height: low contacts (pushes, lifts,
    drives) <= 35 m/s; overhead (>= 2.5 m) up to 110 m/s (jump smash)."""
    return 35.0 + 75.0 * min(1.0, max(0.0, (z - 1.2) / 1.3))


def ray_plane_y(cam: Camera, uv: np.ndarray, y: float) -> np.ndarray:
    c, d = cam.ray(uv)
    d = d[0]
    if abs(d[1]) < 1e-6:
        return c + 10.0 * d
    return c + (y - c[1]) / d[1] * d


def fit_shot(cam: Camera, obs_t: np.ndarray, obs_uv: np.ndarray, hitter_xy: np.ndarray,
             recv_xy: np.ndarray | None, t_end: float | None, fast: bool = False,
             serve: bool = False) -> dict[str, Any] | None:
    """Fit p0, v0 so the projected drag trajectory matches the 2D observations.

    ``fast``: one initialisation and a short iteration budget (used while the hit-sequence DP
    explores hypotheses); the chosen segments are re-fitted with ``fast=False``.
    ``serve``: service constraints (SERVE_* below): contact 0.5-1.25 m high within 0.8 m of the
    server's feet and behind the short service line, |v0| <= 40 m/s.
    """
    if len(obs_t) < 4:
        return None
    origin, dirs = cam.ray(obs_uv)

    def residuals(x: np.ndarray) -> np.ndarray:
        p0, v0 = x[:3], x[3:]
        P = positions_at(p0, v0, obs_t)
        uv = cam.project(P)
        r = ((uv - obs_uv) / SIGMA_PX).ravel()
        pri = [(p0[0] - hitter_xy[0]) / 1.0, (p0[1] - hitter_xy[1]) / 0.8, (p0[2] - 1.9) / 1.3,
               max(0.0, 0.15 - p0[2]) / 0.02]
        if recv_xy is not None and t_end is not None:
            pe = positions_at(p0, v0, np.array([t_end]))[0]
            pri += [(pe[0] - recv_xy[0]) / 1.0, (pe[1] - recv_xy[1]) / 0.9, (pe[2] - 1.5) / 1.3]
        pri += list(np.maximum(0.0, -P[:, 2]) / 0.05)  # never below the floor while observed
        vmax = SERVE_MAX_SPEED if serve else max_speed_for_height(float(p0[2]))
        pri.append(max(0.0, float(np.linalg.norm(v0)) - vmax) / (0.5 if serve else 2.0))
        return np.concatenate([r, np.array(pri)])

    # Hard reach constraints on the contact point (a hit cannot happen at a lob apex): within
    # 2 m of the hitter's feet, on the hitter's half, 0.05-3.5 m high. |v0| components <= 110 m/s.
    hx, hy = float(hitter_xy[0]), float(hitter_xy[1])
    near_side = hy < 0
    lo = np.array([max(-3.8, hx - 2.0), (hy - 2.0) if near_side else max(-0.3, hy - 2.0), 0.05, -110, -110, -110])
    hi = np.array([min(3.8, hx + 2.0), min(0.3, hy + 2.0) if near_side else (hy + 2.0), 3.5, 110, 110, 110])
    if serve:
        r = SERVE_REACH_M
        lo[:3] = [max(lo[0], hx - r), max(lo[1], hy - r), SERVE_Z[0]]
        hi[:3] = [min(hi[0], hx + r), min(hi[1], hy + r), SERVE_Z[1]]
        if near_side:
            hi[1] = min(hi[1], -SERVE_MIN_ABS_Y)
        else:
            lo[1] = max(lo[1], SERVE_MIN_ABS_Y)
        lo[3:], hi[3:] = -SERVE_MAX_SPEED, SERVE_MAX_SPEED
    if lo[1] >= hi[1]:
        lo[1], hi[1] = hi[1] - 0.5, hi[1]
    if lo[0] >= hi[0]:
        lo[0], hi[0] = hi[0] - 0.5, hi[0]
    best = None
    for z_init in ((1.6,) if fast else (1.0, 2.4)):
        p0 = ray_plane_y(cam, obs_uv[:1], hy)
        p0[2] = float(np.clip(p0[2], 0.2, 3.3)) if 0.1 < p0[2] < 3.6 else z_init
        if recv_xy is not None and t_end is not None:
            pe = ray_plane_y(cam, obs_uv[-1:], float(recv_xy[1]))
            T = float(obs_t[-1])
        else:
            pe = cam.ground_point(obs_uv[-1:], z=0.3)[0]
            T = float(obs_t[-1])
        p0 = np.array([p0[0], p0[1], z_init if abs(p0[2] - z_init) > 1.2 else p0[2]])
        if serve:
            p0[2] = 1.0
        try:
            inv = solve_initial_velocity_for_flight_time(tuple(p0), tuple(pe), max(T, 0.08), params=PHYS)
            v0 = np.array(inv.initial_velocity)
        except Exception:  # noqa: BLE001
            v0 = (pe - p0) / max(T, 0.08)
        x0 = np.clip(np.concatenate([p0, v0]), lo + 1e-6, hi - 1e-6)
        try:
            sol = least_squares(residuals, x0, loss="soft_l1", f_scale=1.5, max_nfev=25 if fast else 60, x_scale="jac",
                                ftol=1e-6, xtol=1e-6, bounds=(lo, hi))
        except Exception:  # noqa: BLE001
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None
    p0, v0 = best.x[:3], best.x[3:]
    P = positions_at(p0, v0, obs_t)
    uv = cam.project(P)
    reproj = float(np.sqrt(np.mean(np.sum((uv - obs_uv) ** 2, axis=1))))
    # point-to-ray distance (m)
    rel = P - origin[None, :]
    dist = np.linalg.norm(np.cross(rel, dirs), axis=1)
    return {
        "p0": p0, "v0": v0, "reproj_rmse_px": reproj, "drag_residual_m": float(np.sqrt(np.mean(dist ** 2))),
        "n_obs": int(len(obs_t)), "cost": float(best.cost), "nfev": int(best.nfev),
    }


LAMBDA_HIT = 15.0      # per-hit penalty in chi^2/2 units (BIC-like guard against spurious splits)
SKIP_COST = 1.0        # per discarded candidate
PROX_W = 25.0          # weight of the wrist-proximity prior at a hit (anchors the near/far alternation)
SHORT_SEG_COST = 6.0   # segments with < 4 observations cannot be fitted; neutral cost
UNEXPLAINED_OBS = 6.0  # cost per shuttle observation before the first chosen hit (~5.5 px residual)
LANDED_COST = 300.0    # flight reaches the floor before the next "hit": that hit is impossible
POST_LANDING_OBS = 4.0 # cost per observation after the final landing (bounces; real ones are few)
MAX_WRIST = 1.1        # a detected hitter wrist farther than 1.1 body heights rules the side out
MIN_GAP_S, MAX_GAP_S = 0.16, 2.6   # time between consecutive hits
MAX_NEXT = 6           # consider at most this many next-hit candidates inside the window
MAX_START = 6          # the first hit is among the first MAX_START candidates
# --- service (pre-2018 "below the waist" rule era; 1.15 m fixed height afterwards) ---
SERVE_Z = (0.5, 1.25)          # contact height bounds (m)
SERVE_REACH_M = 0.8            # contact within this distance of the server's feet (x and y)
SERVE_MIN_ABS_Y = 1.7          # server stands behind the short service line (1.98 m)
SERVE_MAX_SPEED = 40.0         # m/s (144 km/h)
PRE_SERVE_OBS = 1.0            # cost per observation before a serve (shuttle in the hand / toss)
OPEN_START_COST = 25.0         # starting mid-rally without an observed incoming flight


def plan_hits(cam: Camera, cands: list[dict[str, Any]], obs: dict[int, np.ndarray],
              tracks: dict[str, PlayerTrack], fps: float) -> tuple[list[dict[str, Any]], dict]:
    """Choose which candidates are hits and who hit them (alternating near/far) by dynamic
    programming over physics-fit costs of the flights between consecutive hits."""
    obs_frames = sorted(obs)
    if not cands or not obs_frames:
        return [], {}
    m = len(cands)
    other = {"near": "far", "far": "near"}
    cache: dict[tuple, tuple[float, dict | None, list[int]]] = {}

    def prox(i: int, side: str) -> float:
        f = cands[i]["frame"]
        if f not in obs:
            return PROX_W
        # min over +-2 frames: wrist keypoints are noisy at the contact (motion blur)
        ds = [wrist_distance(tracks[side], g, obs[g]) for g in range(f - 2, f + 3) if g in obs]
        known = [x for x in ds if x != 1.5]
        d = min(known) if known else 1.5
        if d == 1.5:          # player / wrists not detected: neutral
            return PROX_W
        return PROX_W * d if d <= MAX_WRIST else 1e4

    def nexts(i: int) -> list[int]:
        fi = cands[i]["frame"]
        js = [j for j in range(i + 1, m) if MIN_GAP_S <= (cands[j]["frame"] - fi) / fps <= MAX_GAP_S]
        return js[:MAX_NEXT]

    def seg(i: int, j: int | None, side: str, full: bool = False,
            serve: bool = False) -> tuple[float, dict | None, list[int]]:
        key = (i, j, side, full, serve)
        if key in cache:
            return cache[key]
        f_a = cands[i]["frame"]
        f_b = cands[j]["frame"] if j is not None else obs_frames[-1] + 1
        frames = [f for f in obs_frames if f_a < f < f_b]
        hxy = tracks[side].xy[f_a]
        if np.isnan(hxy).any():
            hxy = np.array([0.0, -3.0 if side == "near" else 3.0])
        rxy = tracks[other[side]].xy[f_b] if j is not None else None
        if rxy is not None and np.isnan(rxy).any():
            rxy = None
        fit = None
        if len(frames) >= 4:
            # contact-frame refinement: the candidate may precede the real contact by 1-2 frames
            # (shuttle still in the hand / on the strings); keep the best start, small cost per drop.
            offsets = (0, 1, 2, 3) if full else (0, 2)
            if serve:  # the serve contact may precede the first detection (shuttle hidden by the body)
                offsets = tuple(sorted(set(offsets) | {-2, -4, -6}))
            for drop in offsets:
                if len(frames) - max(drop, 0) < 4 or f_a + drop < 0:
                    continue
                fa = f_a + drop
                fr = [f for f in frames if f > fa]
                t_obs = np.array([(f - fa) / fps for f in fr])
                uv = np.array([obs[f] for f in fr])
                cand_fit = fit_shot(cam, t_obs, uv, hxy, rxy, (f_b - fa) / fps if j is not None else None,
                                    fast=not full, serve=serve)
                if cand_fit is not None:
                    cand_fit["contact_offset"] = drop
                    cand_fit["cost"] += 0.5 * abs(drop)
                    if fit is None or cand_fit["cost"] < fit["cost"]:
                        fit = cand_fit
        if fit is None:
            cost = SHORT_SEG_COST if len(frames) < 4 else 1e4
        else:
            cost = fit["cost"]
            t_b = (f_b - f_a - fit.get("contact_offset", 0)) / fps
            if j is not None and positions_at(fit["p0"], fit["v0"], np.array([t_b]))[0][2] < 0.1:
                cost += LANDED_COST
        cache[key] = (cost, fit, frames)
        return cache[key]

    INF = float("inf")
    # state = (side, serve_start): serve_start=1 only for the first hit of a chain that is a serve
    states = [(sd, sv) for sd in ("near", "far") for sv in (0, 1)]
    dp: list[dict[tuple[str, int], tuple[float, Any]]] = [{st: (INF, None) for st in states} for _ in range(m)]

    def pre_obs(i: int) -> tuple[int, bool]:
        """(number of observations before candidate i, do they form a fast incoming flight?)"""
        pre = [f for f in obs_frames if f < cands[i]["frame"]]
        if len(pre) < 5:
            return len(pre), False
        steps = [np.linalg.norm(obs[b] - obs[a]) / max(1, b - a) for a, b in zip(pre, pre[1:])]
        return len(pre), float(np.median(steps)) >= 5.0

    def server_ok(i: int, side: str) -> bool:
        xy = tracks[side].xy[cands[i]["frame"]]
        return bool(np.isnan(xy).any() or 1.4 <= abs(float(xy[1])) <= 7.6)

    for i in range(min(m, MAX_START)):
        n_before, flight_before = pre_obs(i)
        for sd in ("near", "far"):
            base = LAMBDA_HIT + prox(i, sd) + SKIP_COST * i
            if not flight_before and server_ok(i, sd):          # serve start
                dp[i][(sd, 1)] = (base + PRE_SERVE_OBS * n_before, None)
            # mid-rally start (clip begins while the shuttle is already in play)
            dp[i][(sd, 0)] = (base + UNEXPLAINED_OBS * n_before + (0.0 if flight_before else OPEN_START_COST), None)
    for i in range(m):
        for (sd, sv) in states:
            if dp[i][(sd, sv)][0] == INF:
                continue
            for j in nexts(i):
                c, _, _ = seg(i, j, sd, serve=bool(sv))
                val = dp[i][(sd, sv)][0] + c + LAMBDA_HIT + prox(j, other[sd]) + SKIP_COST * (j - i - 1)
                if val < dp[j][(other[sd], 0)][0]:
                    dp[j][(other[sd], 0)] = (val, (i, (sd, sv)))
    best, best_end, landing_end = INF, None, None
    for i in range(m):
        for (sd, sv) in states:
            if dp[i][(sd, sv)][0] == INF:
                continue
            c, _, _ = seg(i, None, sd, serve=bool(sv))
            val = dp[i][(sd, sv)][0] + c + SKIP_COST * (m - 1 - i)
            if val < best:
                best, best_end, landing_end = val, (i, (sd, sv)), None
            # or: the last flight lands at candidate j; later observations are bounces / rolling
            for j in nexts(i):
                cj, fj, _ = seg(i, j, sd, serve=bool(sv))
                if fj is None or cj < LANDED_COST:
                    continue  # did not reach the floor -> j would have to be a hit
                n_after = sum(1 for f in obs_frames if f >= cands[j]["frame"])
                val = dp[i][(sd, sv)][0] + (cj - LANDED_COST) + SKIP_COST * (m - 1 - i) + POST_LANDING_OBS * n_after
                if val < best:
                    best, best_end, landing_end = val, (i, (sd, sv)), j
    chain: list[tuple[int, tuple[str, int]]] = []
    node = best_end
    while node is not None:
        chain.append(node)
        node = dp[node[0]][node[1]][1]
    chain.reverse()
    hits = []
    for k, (i, (sd, sv)) in enumerate(chain):
        j = chain[k + 1][0] if k + 1 < len(chain) else landing_end
        cost, fit, frames = seg(i, j, sd, full=True, serve=bool(sv))   # refit the chosen segment thoroughly
        is_landing = k + 1 == len(chain) and landing_end is not None
        hits.append({**cands[i], "side": sd, "is_serve": bool(sv), "fit": fit, "seg_frames": frames,
                     "seg_cost": round(cost, 2),
                     "next_frame": None if is_landing or j is None else cands[j]["frame"],
                     "landing_frame": cands[j]["frame"] if is_landing else None,
                     "wrist_dist": round(prox(i, sd) / PROX_W, 3),
                     "skipped_before_next": (j - i - 1) if j is not None else (m - 1 - i)})
    return hits, {"candidates": m, "fits_evaluated": len(cache), "total_cost": round(best, 2)}


def classify_stroke(is_serve: bool, p0: np.ndarray, v0: np.ndarray, land: np.ndarray, apex: float) -> tuple[str, float]:
    """Rule-based ShuttleSet stroke label from 3D kinematics (heuristic; confidence <= 0.6)."""
    speed = float(np.linalg.norm(v0))
    ang = math.degrees(math.atan2(v0[2], math.hypot(v0[0], v0[1])))
    hz, hy, ly = float(p0[2]), abs(float(p0[1])), abs(float(land[1]))
    if is_serve:
        return ("short_service", 0.6) if ly < 3.6 else ("long_service", 0.6)
    if hz >= 1.9 and ang < -5 and speed > 22:
        return "smash", 0.55
    if hz >= 1.9 and ly < 3.2:
        return "drop", 0.45
    if hz >= 1.9 and ly >= 4.3:
        return "clear", 0.5
    if hy < 3.2 and hz < 1.7 and ly < 3.2 and apex - hz < 1.0:
        return "net_shot", 0.5
    if hz < 1.7 and apex > 3.0 and ly >= 4.0:
        return "lob", 0.5
    if hz < 1.7 and apex > 2.6 and ly >= 3.2:
        return "lob", 0.4
    if apex - max(hz, float(land[2])) < 0.8 and speed > 8:
        return ("drive", 0.4) if hz > 1.0 else ("push", 0.35)
    return "unknown", 0.2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def identify(tracks: dict[str, PlayerTrack], players_cfg: list[dict[str, Any]]) -> tuple[str, str, float]:
    """Return (near_id, far_id, margin) by torso Lab distance to jersey references."""
    refs = [np.array(p["torso_lab_ref"], float) for p in players_cfg]
    ids = [p["player_id"] for p in players_cfg]

    def mean_lab(side: str) -> np.ndarray | None:
        labs = tracks[side].lab
        return np.median(np.array(labs), axis=0) if labs else None

    ln, lf = mean_lab("near"), mean_lab("far")
    if ln is None or lf is None:
        return ids[0], ids[1], 0.0
    c01 = np.linalg.norm(ln - refs[0]) + np.linalg.norm(lf - refs[1])
    c10 = np.linalg.norm(ln - refs[1]) + np.linalg.norm(lf - refs[0])
    return (ids[0], ids[1], float(c10 - c01)) if c01 <= c10 else (ids[1], ids[0], float(c01 - c10))


def draw_overlay(clip_path: Path, cam: Camera, shots: list[dict[str, Any]], obs: dict[int, np.ndarray],
                 out_path: Path, fps: float) -> None:
    cap = cv2.VideoCapture(str(clip_path))
    mid = shots[len(shots) // 2]["hit_frame"] if shots else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return
    for f, p in obs.items():
        cv2.circle(img, (int(p[0]), int(p[1])), 3, (0, 255, 255), -1)
    colors = [(0, 0, 255), (255, 128, 0)]
    for k, s in enumerate(shots):
        if s.get("fit") is None:
            continue
        T = max(0.05, s["flight_s"])
        ts = np.linspace(0, T, 40)
        P = positions_at(s["fit"]["p0"], s["fit"]["v0"], ts)
        uv = np.round(cam.project(P)).astype(int)
        cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, colors[k % 2], 2, cv2.LINE_AA)
        g = np.round(cam.project(np.column_stack([P[:, :2], np.zeros(len(P))]))).astype(int)
        cv2.polylines(img, [g.reshape(-1, 1, 2)], False, (200, 200, 200), 1, cv2.LINE_AA)
        h = uv[0]
        cv2.circle(img, (int(h[0]), int(h[1])), 7, colors[k % 2], 2)
        cv2.putText(img, f"{k + 1}:{s['stroke_type']} {np.linalg.norm(s['fit']['v0']) * 3.6:.0f}km/h",
                    (int(h[0]) + 8, int(h[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[k % 2], 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.resize(img, (img.shape[1] * 2 // 3, img.shape[0] * 2 // 3)))


def process_rally(job: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct one rally (top-level so it can run in a process pool)."""
    cam: Camera = job["cam"]
    cfg, manifest, match_id, fps = job["cfg"], job["manifest"], job["match_id"], job["fps"]
    out, bundle, overlays = job["out"], job["bundle"], job["overlays"]
    clip, tracks, mv, obs, near_id, far_id, margin = job["inputs"]
    set_id = job["set_id"]
    records: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    replay_rallies: list[dict[str, Any]] = []
    rid = clip["rally_id"]
    rally_num = int(clip["rally_index"])
    start = int(clip["source_start_frame"])
    cands = candidate_events(obs, fps)
    hits, plan_info = plan_hits(cam, cands, obs, tracks, fps)
    cut_mid = bool(np.any(mv[(len(mv) // 10):(len(mv) * 9 // 10)] < MAIN_VIEW_MIN))
    shots: list[dict[str, Any]] = []
    obs_frames = sorted(obs)
    for k, h in enumerate(hits):
        f_next, fit = h["next_frame"], h["fit"]
        f_hit = h["frame"] + (fit.get("contact_offset", 0) if fit else 0)
        f_stop = f_next if f_next is not None else (
            h["landing_frame"] if h.get("landing_frame") is not None
            else (obs_frames[-1] + 1 if obs_frames else f_hit))
        t_end = (f_next - f_hit) / fps if f_next is not None else None
        flight_s = (f_stop - f_hit) / fps
        shot = {"k": k, "hit_frame": f_hit, "next_frame": f_next, "side": h["side"], "hit": h, "fit": fit,
                "flight_s": flight_s, "seg_frames": h["seg_frames"]}
        if fit is not None:
            p0, v0 = fit["p0"], fit["v0"]
            if f_next is not None:
                land = positions_at(p0, v0, np.array([t_end]))[0]
                if land[2] < 0.0:
                    # the fit reaches the floor before the next event (a mis-timed next hit, or the
                    # fit dipping on a lift): stop at the first floor crossing, not below the court
                    ts = np.linspace(0.0, t_end, 400)
                    zs = positions_at(p0, v0, ts)[:, 2]
                    i = int(np.argmax(zs < 0.0))
                    if i > 0:
                        t0, t1 = ts[i - 1], ts[i]
                        tz = t0 + (t1 - t0) * zs[i - 1] / (zs[i - 1] - zs[i])
                        land = positions_at(p0, v0, np.array([tz]))[0]
                        land[2] = 0.0
            else:
                tr = simulate_trajectory(tuple(p0), tuple(v0), params=PHYS, stop_on_net=False, max_time=4.0)
                land = np.array(tr.landing_pos if tr.landing_pos else tr.points[-1].pos)
                flight_s = float(tr.landing_time or flight_s)
            ts = np.linspace(0, max(flight_s, 0.05), 60)
            apex = float(max(positions_at(p0, v0, ts)[:, 2].max(), p0[2]))
            stroke, sconf = classify_stroke(bool(h.get("is_serve")), p0, v0, land, apex)
            shot.update({"land": land, "apex": apex, "stroke_type": stroke, "stroke_conf": sconf,
                         "flight_s": flight_s})
        else:
            shot.update({"land": None, "apex": None, "stroke_type": "unknown", "stroke_conf": 0.0})
        shots.append(shot)

    # ---- ShuttleSet-3D records ----
    for s in shots:
        fit = s["fit"]
        flags: list[str] = []
        if fit is None or fit["drag_residual_m"] >= 0.35:
            flags.append("high_drag_residual")
        if s["hit"]["wrist_dist"] > 0.8 or (s["hit"]["score"] < 60 and s["k"] > 0):
            flags.append("hit_frame_uncertain")
        if cut_mid:
            flags.append("camera_cut_mid_rally")
        if abs(margin) < 25:
            flags.append("player_id_swap_suspected")
        if s["stroke_conf"] < 0.4:
            flags.append("stroke_type_high_entropy")
        if fit is not None and np.linalg.norm(fit["v0"]) > max_speed_for_height(float(fit["p0"][2])) + 3.0:
            flags.append("hit_frame_uncertain")
        # serve plausibility (pre-2018 rule: contact below the waist; serves are slow)
        if (fit is not None and s["stroke_type"] in ("short_service", "long_service")
                and (fit["p0"][2] > 1.3 or np.linalg.norm(fit["v0"]) > 40.0)
                and "hit_frame_uncertain" not in flags):
            flags.append("hit_frame_uncertain")
        if fit is not None:
            exp = max(1, s["next_frame"] - s["hit_frame"] - 1) if s["next_frame"] else max(1, len(s["seg_frames"]))
            if fit["n_obs"] / exp < 0.6:
                flags.append("shuttle_occluded")
        flags = list(dict.fromkeys(flags))  # schema: qa_flags.flags must be unique
        hitter_id = near_id if s["side"] == "near" else far_id
        opp_id = far_id if s["side"] == "near" else near_id
        f_hit = s["hit_frame"]
        hxy = tracks[s["side"]].xy[f_hit]
        opp_side = "far" if s["side"] == "near" else "near"
        oxy = tracks[opp_side].xy[f_hit]
        # footwork / posture of the hitter (pose_metrics.py); split step relative to the
        # opponent's previous impact (the shot this player is answering)
        prev_hit = shots[s["k"] - 1]["hit_frame"] if s["k"] > 0 else None
        pm = player_metrics(cam, tracks[s["side"]].kps, tracks[s["side"]].xy, f_hit, prev_hit, fps)
        opp_pts = None
        if not np.isnan(oxy).any() and not np.isnan(tracks[opp_side].kps[f_hit]).any():
            yg_o = ground_y_series(tracks[opp_side].xy)
            opp_pts = body_points_3d(cam, tracks[opp_side].kps[f_hit], float(yg_o[f_hit]))["hip"]
        resid = fit["drag_residual_m"] if fit else None
        anomaly = min(1.0, (resid / 0.5 if resid is not None else 1.0) * 0.6
                      + (0.2 if "hit_frame_uncertain" in flags else 0.0)
                      + (0.2 if "player_id_swap_suspected" in flags else 0.0))
        phys: dict[str, Any] = {"hit_pos_3d": None, "landing_pos_3d": None, "init_vel_3d": None,
                                "launch_angle_deg": None, "drag_residual_m": None}
        hit_2d = land_2d = None
        if fit is not None:
            p0, v0, land = fit["p0"], fit["v0"], s["land"]
            phys = {
                "hit_pos_3d": [round(float(v), 3) for v in p0],
                "landing_pos_3d": [round(float(v), 3) for v in land],
                "init_vel_3d": [round(float(v), 3) for v in v0],
                "init_speed_mps": round(float(np.linalg.norm(v0)), 2),
                "launch_angle_deg": round(math.degrees(math.atan2(v0[2], math.hypot(v0[0], v0[1]))), 2),
                "drag_residual_m": round(resid, 4),
                "apex_height_m": round(s["apex"], 3),
                "flight_duration_ms": round(s["flight_s"] * 1000.0, 1),
                "drag_length_m": round(PHYS.characteristic_length, 3),
            }
            uvh = cam.project(p0[None, :])[0]
            uvl = cam.project(np.asarray(land)[None, :])[0]
            if (uvh >= 0).all():
                hit_2d = [round(float(uvh[0]), 1), round(float(uvh[1]), 1)]
            if (uvl >= 0).all():
                land_2d = [round(float(uvl[0]), 1), round(float(uvl[1]), 1)]
        rec = {
            "schema_version": "1.0.0",
            "source_dataset": cfg.get("source_dataset", "custom_other"),
            "match_id": match_id,
            "video_id": manifest["source"].get("url"),
            "set_id": set_id,
            "rally_id": rally_num,
            "ball_round": s["k"] + 1,
            "frame_num": start + f_hit,
            "time_sec": round((start + f_hit) / fps, 3),
            "player_id": hitter_id,
            "opponent_id": opp_id,
            "player_side": s["side"],
            "roundscore_a": None,
            "roundscore_b": None,
            "stroke_type": s["stroke_type"],
            "stroke_type_confidence": s["stroke_conf"],
            "aroundhead": None,
            "backhand": None,
            "hit_height": (1 if fit is not None and fit["p0"][2] >= 1.9 else 2) if fit is not None else None,
            "hit_area": None,
            "landing_area": None,
            "hit_pos_2d_px": hit_2d,
            "landing_pos_2d_px": land_2d,
            "getpoint_player": None,
            "lose_reason": None,
            "shuttle_physics_3d": phys,
            "player_kinematics_3d": {
                "smpl_frame_ref": None,
                "com_pos_3d": pm["com_pos_3d"] or (None if np.isnan(hxy).any()
                                                   else [round(float(hxy[0]), 3), round(float(hxy[1]), 3), 0.95]),
                "opponent_com_pos_3d": ([round(float(v), 3) for v in opp_pts] if opp_pts is not None
                                        else (None if np.isnan(oxy).any()
                                              else [round(float(oxy[0]), 3), round(float(oxy[1]), 3), 0.95])),
                "split_step_offset_ms": pm["split_step_offset_ms"],
                "hold_duration_ms": None,
                "balance_score": pm["balance_score"],
                "is_jump_stroke": pm["is_jump_stroke"],
            },
            "era_tags": cfg.get("era_tags", ["bwf_standard_high_back_cam"]),
            "qa_flags": {
                "review_status": "needs_review" if flags else "auto_accepted",
                "anomaly_score": round(anomaly, 4),
                "flags": flags,
                "reviewer_note": None,
            },
        }
        records.append(rec)
        diagnostics.append({
            "rally_id": rid, "ball_round": s["k"] + 1, "hit_clip_frame": f_hit, "side": s["side"],
            "hit_detection": {k: v for k, v in s["hit"].items() if k not in ("fit", "seg_frames")},
            "n_obs": fit["n_obs"] if fit else 0,
            "reproj_rmse_px": round(fit["reproj_rmse_px"], 2) if fit else None,
            "drag_residual_m": round(resid, 4) if resid is not None else None,
            "stroke_type": s["stroke_type"], "flags": flags, "is_serve": bool(s["hit"].get("is_serve")),
            "hip_height_m": pm["hip_height_m"], "split_step_offset_ms": pm["split_step_offset_ms"],
            "balance_score": pm["balance_score"], "is_jump_stroke": pm["is_jump_stroke"],
        })

    # ---- per-rally QA input (qa_anomaly_flagger.py) ----
    frames_qa = []
    for f in range(len(mv)):
        if mv[f] < MAIN_VIEW_MIN:
            continue
        pos = None
        for s in shots:
            end = s["next_frame"] if s["next_frame"] is not None else s["hit_frame"] + int(s["flight_s"] * fps)
            if s["fit"] is not None and s["hit_frame"] <= f < end:
                pos = positions_at(s["fit"]["p0"], s["fit"]["v0"], np.array([(f - s["hit_frame"]) / fps]))[0]
                break
        vis = f in obs and pos is not None
        pc = tracks["near"].kp_conf[f]
        frames_qa.append({"frame_idx": start + f, "visible": bool(vis),
                          "pos_3d": [round(float(v), 3) for v in pos] if vis else None,
                          "pose_confidence": None if np.isnan(pc) else round(float(pc), 3)})
    fitted = [s["fit"]["drag_residual_m"] for s in shots if s["fit"] is not None]
    (out / "rally_outputs" / f"{rid}.json").write_text(json.dumps({
        "match_id": match_id, "rally_id": rid, "fps": fps,
        "physics_drag_residual_m": round(float(np.mean(fitted)), 4) if fitted else 1.0,
        "frames": frames_qa,
    }), encoding="utf-8")

    # ---- viewer replay (measured frames) ----
    fitted_shots = [s for s in shots if s["fit"] is not None]
    if fitted_shots:
        f_first = fitted_shots[0]["hit_frame"]
        last = fitted_shots[-1]
        f_last = min(len(mv) - 1, last["hit_frame"] + int(round(last["flight_s"] * fps)))
        vframes = []
        for f in range(f_first, f_last + 1):
            s = next((s for s in reversed(fitted_shots) if s["hit_frame"] <= f), fitted_shots[0])
            t_loc = (f - s["hit_frame"]) / fps
            pv = positions_at(s["fit"]["p0"], s["fit"]["v0"], np.array([t_loc, t_loc + 1.0 / fps]))
            p = pv[0]
            p[2] = max(p[2], 0.0)
            sp = float(np.linalg.norm(pv[1] - pv[0]) * fps)
            a, b = tracks["near"].xy[f], tracks["far"].xy[f]
            vframes.append({
                "t": round((f - f_first) / fps, 4), "shot_idx": shots.index(s) if s in shots else 0,
                "shuttle": [round(float(v), 3) for v in p], "speed_kmh": round(sp * 3.6, 1),
                "player_A": {"pos": [round(float(a[0]), 3), round(float(a[1]), 3), 0.0] if not np.isnan(a).any() else [0.0, -3.0, 0.0], "balance": 0.9},
                "player_B": {"pos": [round(float(b[0]), 3), round(float(b[1]), 3), 0.0] if not np.isnan(b).any() else [0.0, 3.0, 0.0], "balance": 0.9},
            })
        vshots = []
        for s in shots:
            if s["fit"] is None:
                continue
            p0, v0 = s["fit"]["p0"], s["fit"]["v0"]
            a, b = tracks["near"].xy[s["hit_frame"]], tracks["far"].xy[s["hit_frame"]]
            vshots.append({
                "round": s["k"] + 1, "player": "A" if s["side"] == "near" else "B",
                "player_id": near_id if s["side"] == "near" else far_id,
                "shot_type": s["stroke_type"], "hit_time": round((s["hit_frame"] - f_first) / fps, 4),
                "flight_duration_s": round(s["flight_s"], 4),
                "hit_pos": [round(float(v), 3) for v in p0], "init_vel": [round(float(v), 3) for v in v0],
                "init_speed_mps": round(float(np.linalg.norm(v0)), 2),
                "init_speed_kmh": round(float(np.linalg.norm(v0)) * 3.6, 1),
                "launch_angle_deg": round(math.degrees(math.atan2(v0[2], math.hypot(v0[0], v0[1]))), 2),
                "landing_pos": [round(float(v), 3) for v in s["land"]], "apex_height_m": round(s["apex"], 3),
                "balance_score": 0.9, "is_jump_stroke": False, "aroundhead": False, "backhand": False,
                "hit_height": 1 if p0[2] >= 1.9 else 2,
                "player_A_pos": [round(float(a[0]), 3), round(float(a[1]), 3), 0.0] if not np.isnan(a).any() else [0, -3, 0],
                "player_B_pos": [round(float(b[0]), 3), round(float(b[1]), 3), 0.0] if not np.isnan(b).any() else [0, 3, 0],
            })
        replay_rallies.append({
            "rally_id": rally_num, "source_rally_id": rid, "near_player_id": near_id, "far_player_id": far_id,
            "winner": None, "lose_reason": None, "score_before": [0, 0], "score_after": [0, 0],
            "clutch_index": 0.0, "duration_sec": vframes[-1]["t"] if vframes else 0.0,
            "num_shots": len(vshots), "shots": vshots, "frames": vframes,
        })

    if overlays:
        draw_overlay(bundle / clip["relative_path"], cam, shots, obs, out / "qa_overlays" / f"{rid}.jpg", fps)
    print(f"{rid}: near={near_id} far={far_id} (id margin {margin:.0f}) cands={plan_info.get('candidates')} "
          f"fits={plan_info.get('fits_evaluated')} hits={len(hits)} "
          f"fitted={len(fitted_shots)} " + " ".join(
              f"[{s['k'] + 1}:{s['stroke_type']}:{s['fit']['reproj_rmse_px']:.1f}px/{s['fit']['drag_residual_m']:.2f}m]"
              if s["fit"] else f"[{s['k'] + 1}:unfit]" for s in shots))

    return {"records": records, "diagnostics": diagnostics, "replay": replay_rallies}


def infer_set_ids(side_seq: list[str], min_run: int = 3) -> list[int]:
    """set_id from side switches of the near player (valid when the whole match is processed in order).

    A run of fewer than `min_run` rallies with the other near player is not a switch: it is a clip
    whose players were misidentified (e.g. an intro shot or a no-shuttle clip before the first rally),
    so it takes the set of the run before it (or after it, at the start of the match).
    """
    runs: list[list[Any]] = []  # [near_id, length]
    for nid in side_seq:
        if runs and runs[-1][0] == nid:
            runs[-1][1] += 1
        else:
            runs.append([nid, 1])
    long_ids = [r[0] for r in runs if r[1] >= min_run]
    if not long_ids:
        return [1] * len(side_seq)
    smoothed, prev = [], long_ids[0]  # leading short runs join the first long run
    for nid, length in runs:
        if length >= min_run:
            prev = nid
        smoothed += [prev] * length
    set_ids, switches = [], 0
    for i, nid in enumerate(smoothed):
        if i and nid != smoothed[i - 1]:
            switches += 1
        set_ids.append(min(3, 1 + switches))
    return set_ids


def self_test() -> int:
    """Synthetic round trip: known 3-shot rally -> projected 2D track (+1 px noise) -> plan_hits/fit."""
    rng = np.random.default_rng(7)
    f = 2486.5
    cam = Camera(np.array([[f, 0, 960.0], [0, f, 540.0], [0, 0, 1.0]]),
                 np.array([1.732135, -0.000635, 0.005828]), np.array([-0.02318, 1.135183, 18.313329]), (1920, 1080))
    fps = 25.0
    truth = [  # (side, p0, v0, frames until next hit)
        ("far", np.array([0.4, 3.2, 1.0]), np.array([-0.5, -9.0, 4.5]), 24),
        ("near", np.array([0.2, -2.6, 0.7]), np.array([-1.5, 14.0, 13.0]), 38),
        ("far", np.array([-0.8, 5.4, 2.8]), np.array([1.0, -38.0, -6.0]), 14),  # smash, met at ~0.6 m
    ]
    obs: dict[int, np.ndarray] = {}
    n = sum(t[3] for t in truth) + 5
    tracks = {s: PlayerTrack(xy=np.full((n, 2), np.nan), bbox=np.full((n, 4), np.nan),
                             kp_conf=np.full(n, 0.9), wrists=np.full((n, 2, 3), np.nan)) for s in ("near", "far")}
    f0 = 5
    hit_frames = []
    for side, p0, v0, dur in truth:
        hit_frames.append(f0)
        ts = np.arange(0, dur) / fps
        uv = cam.project(positions_at(p0, v0, ts)) + rng.normal(0, 1.0, (len(ts), 2))
        for k, q in enumerate(uv):
            obs[f0 + k] = q
        f0 += dur
    for (side, p0, v0, dur), hf in zip(truth, hit_frames):
        for s_ in ("near", "far"):
            xy = p0[:2] if s_ == side else np.array([0.0, -3.0 if s_ == "near" else 3.0])
            tracks[s_].xy[:] = np.where(np.isnan(tracks[s_].xy), xy, tracks[s_].xy)
        h = 220.0 if side == "near" else 140.0
        u, v = cam.project(p0[None, :])[0]
        tracks[side].bbox[hf - 3:hf + 4] = [u - 40, v - 0.2 * h, u + 40, v + 0.8 * h]
        tracks[side].wrists[hf - 3:hf + 4] = [[u, v, 0.9], [u + 30, v + 60, 0.9]]
        tracks[side].xy[hf - 3:hf + 4] = p0[:2]
    hits, info = plan_hits(cam, candidate_events(obs, fps), obs, tracks, fps)
    ok = len(hits) == len(truth)
    lines = [f"hits={len(hits)} (expected {len(truth)}) fits={info.get('fits_evaluated')}"]
    for h, (side, p0, v0, _), hf in zip(hits, truth, hit_frames):
        fit = h["fit"]
        if fit is None:
            ok = False
            lines.append(f"  {side}: no fit")
            continue
        dt = (h["frame"] + fit.get("contact_offset", 0) - hf) / fps
        p_true = positions_at(p0, v0, np.array([max(dt, 0.0)]))[0] if dt >= 0 else p0
        perr = float(np.linalg.norm(fit["p0"] - p_true))
        serr = abs(np.linalg.norm(fit["v0"]) - np.linalg.norm(v0)) / np.linalg.norm(v0)
        good = h["side"] == side and perr < 0.5 and serr < 0.25 and fit["reproj_rmse_px"] < 3.0
        ok &= good
        lines.append(f"  {side:4s} frame {h['frame']} (true {hf}) side_ok={h['side'] == side} pos_err={perr:.2f}m "
                     f"speed_err={serr:.1%} reproj={fit['reproj_rmse_px']:.2f}px {'OK' if good else 'FAIL'}")
    a, b = "a", "b"
    for seq, want in [([b] + [a] * 5 + [b] * 5 + [a] * 4 + [b] * 4, [1] * 6 + [2] * 5 + [3] * 8),  # intro blip
                      ([a] * 5 + [b] + [a] * 5 + [b] * 5, [1] * 11 + [2] * 5),  # mid-set misidentified rally
                      ([a] * 4 + [b] * 4 + [a] * 3 + [b] * 3, [1] * 4 + [2] * 4 + [3] * 6)]:
        got = infer_set_ids(seq)
        ok &= got == want
        lines.append(f"  infer_set_ids {'OK' if got == want else f'FAIL got {got}'}")
    print("\n".join(lines))
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="Synthetic round-trip test (no inputs needed).")
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--tracknet-dir", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--players-dir", type=Path, required=True)
    ap.add_argument("--match-config", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rally-ids", default="", help="Comma-separated subset (default: clips having both inputs).")
    ap.add_argument("--overlays", action="store_true", help="Write re-projection QA overlays per rally.")
    ap.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 2),
                    help="Parallel rally workers (default: CPUs - 2).")
    if argv is None and "--self-test" in sys.argv[1:]:
        return self_test()
    args = ap.parse_args(argv)

    cam = Camera.from_json(json.loads(args.calib.read_text(encoding="utf-8")))
    cfg = json.loads(args.match_config.read_text(encoding="utf-8"))
    manifest = json.loads((args.bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    match_id = manifest["match_id"]
    fps = float(manifest["source"]["fps"])
    wanted = {x.strip() for x in args.rally_ids.split(",") if x.strip()}
    clips = [c for c in manifest["clips"]
             if (not wanted or c["rally_id"] in wanted)
             and (args.tracknet_dir / f"{Path(c['file_name']).stem}_ball.csv").exists()
             and (args.players_dir / f"{c['rally_id']}.json").exists()]
    if not clips:
        print("no clips with both TrackNetV3 CSV and player detections", file=sys.stderr)
        return 2

    out = args.out_dir
    (out / "rally_outputs").mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    replay_rallies: list[dict[str, Any]] = []
    side_seq: list[str] = []
    rally_inputs = []

    for clip in clips:
        n = int(clip["n_frames"] or clip["n_frames_expected"])
        tracks, mv = load_players(args.players_dir / f"{clip['rally_id']}.json", n)
        obs = clean_shuttle_obs(load_tracknet_csv(args.tracknet_dir / f"{Path(clip['file_name']).stem}_ball.csv"), mv)
        near_id, far_id, margin = identify(tracks, cfg["players"])
        side_seq.append(near_id)
        rally_inputs.append((clip, tracks, mv, obs, near_id, far_id, margin))

    set_ids = infer_set_ids(side_seq)

    jobs = [{"cam": cam, "cfg": cfg, "manifest": manifest, "match_id": match_id, "fps": fps, "out": out,
             "bundle": args.bundle, "overlays": args.overlays, "inputs": inp, "set_id": sid}
            for inp, sid in zip(rally_inputs, set_ids)]
    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(process_rally, jobs))
    else:
        results = [process_rally(j) for j in jobs]
    for res in results:
        records.extend(res["records"])
        diagnostics.extend(res["diagnostics"])
        replay_rallies.extend(res["replay"])

    with (out / "shuttleset_3d.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    pl = {p["player_id"]: p for p in cfg["players"]}
    first = rally_inputs[0]
    replay = {
        "schema_version": "1.0.0", "stage": 1, "match_id": match_id, "source": "stage4_real_reconstruction",
        "physics": {"terminal_velocity": PHYS.terminal_velocity, "gravity": PHYS.gravity, "wind": [0.0, 0.0, 0.0]},
        "court": {"length": 13.4, "singles_width": 5.18, "doubles_width": 6.1, "net_height_center": 1.524, "net_height_post": 1.55},
        "players": {
            "A": {"player_id": first[4], "display_name": f"{first[4]} (near)", "side": "near",
                  "handedness": pl.get(first[4], {}).get("handedness", "right"), "height_m": pl.get(first[4], {}).get("height_m", 1.75)},
            "B": {"player_id": first[5], "display_name": f"{first[5]} (far)", "side": "far",
                  "handedness": pl.get(first[5], {}).get("handedness", "right"), "height_m": pl.get(first[5], {}).get("height_m", 1.75)},
        },
        "rallies": replay_rallies,
    }
    (out / f"replay_{match_id}.json").write_text(json.dumps(replay), encoding="utf-8")
    fitted = [d for d in diagnostics if d["reproj_rmse_px"] is not None]
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "match_id": match_id,
        "rallies": len(rally_inputs), "shots": len(diagnostics), "fitted_shots": len(fitted),
        "reproj_rmse_px_median": round(float(np.median([d["reproj_rmse_px"] for d in fitted])), 3) if fitted else None,
        "drag_residual_m_median": round(float(np.median([d["drag_residual_m"] for d in fitted])), 4) if fitted else None,
        "set_id_inference": "side switches of the near player (valid only for a full, ordered match)",
        "camera": {"focal_px": round(float(cam.K[0, 0]), 1), "center_m": cam.center.round(3).tolist()},
    }
    (out / "stage4_diagnostics.json").write_text(json.dumps({"summary": summary, "shots": diagnostics},
                                                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
