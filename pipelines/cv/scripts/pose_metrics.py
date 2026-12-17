#!/usr/bin/env python3
"""Footwork / posture metrics from YOLOv8-Pose keypoints + the static broadcast camera.

Used by ``reconstruct_3d_from_tracknet.py`` to fill ``player_kinematics_3d``:

* ``body_points_3d``: hips / shoulders / ankles lifted to 3D by intersecting each keypoint's
  camera ray with the vertical plane ``y = y_ground`` through the player's (smoothed) court
  position. The broadcast camera looks along +y, so the depth error of this plane
  assumption is the player's own depth extent (~0.3 m) and barely affects heights.
* ``split_step_offset_ms``: landing of the receiver's split step relative to the opponent's
  impact (0 ms; negative = before). Landing = deepest hip dip right after a small hop in
  [-450, +300] ms around the impact (first local minimum >= 3 cm below the preceding
  peak), sub-frame by parabolic interpolation; null if the hip
  oscillation is < 3 cm or keypoints are missing.
* ``balance_score`` (0-1) at impact: lateral distance of the hip centre from the support base
  (segment between the ankles, +-0.10 m) and trunk tilt from vertical:
  ``exp(-(d / 0.30)^2) * cos(tilt)^2``. Forward/backward lean along the camera axis is not
  observable from this view and is not included.
* ``is_jump_stroke``: lower ankle >= 0.12 m above its pre-take-off / post-landing image
  baseline at impact (+-1 frame), converted with the vertical pixels-per-metre at the player.
* ``com_pos_3d``: hip centre in 3D (proxy for the centre of mass).

``--self-test`` runs a synthetic hop / lunge / jump sequence through a calibrated camera.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
from scipy.signal import medfilt

L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16
KP_MIN_CONF = 0.3
# Keypoints that lift to a hip outside these bounds belong to someone else (line judge, coach)
# or are a bad detection: the hitter's body metrics are left unknown for that frame.
HIP_Z_RANGE_M = (0.2, 1.6)
MAX_HIP_TO_TRACK_X_M = 1.0   # hip vs the player's tracked court x


def plausible_hip(hip: np.ndarray | None, track_x: float | None = None) -> bool:
    if hip is None or not (HIP_Z_RANGE_M[0] <= float(hip[2]) <= HIP_Z_RANGE_M[1]):
        return False
    return track_x is None or np.isnan(track_x) or abs(float(hip[0]) - track_x) <= MAX_HIP_TO_TRACK_X_M


def ground_y_series(court_xy: np.ndarray, window: int = 11) -> np.ndarray:
    """Robust ground depth (court y) per frame; a long median ignores take-off spikes."""
    y = court_xy[:, 1].copy()
    good = ~np.isnan(y)
    if good.sum() < 2:
        return y
    y[~good] = np.interp(np.flatnonzero(~good), np.flatnonzero(good), y[good])
    w = window if window % 2 else window + 1
    return medfilt(y, min(w, len(y) - (1 - len(y) % 2)) if len(y) >= 3 else 1)


def lift_to_plane(cam: Any, uv: np.ndarray, y_plane: float) -> np.ndarray:
    c, d = cam.ray(np.asarray(uv, float).reshape(1, 2))
    d = d[0]
    if abs(d[1]) < 1e-6:
        return np.full(3, np.nan)
    return c + (y_plane - c[1]) / d[1] * d


def body_points_3d(cam: Any, kp: np.ndarray, y_plane: float) -> dict[str, np.ndarray | None]:
    """3D hip centre, shoulder centre and both ankles for one frame (None when not confident)."""
    def mid(a: int, b: int) -> np.ndarray | None:
        if kp[a, 2] < KP_MIN_CONF or kp[b, 2] < KP_MIN_CONF:
            return None
        return lift_to_plane(cam, (kp[a, :2] + kp[b, :2]) / 2.0, y_plane)

    def one(a: int) -> np.ndarray | None:
        return lift_to_plane(cam, kp[a, :2], y_plane) if kp[a, 2] >= KP_MIN_CONF else None

    return {"hip": mid(L_HIP, R_HIP), "shoulder": mid(L_SH, R_SH), "ankle_l": one(L_ANK), "ankle_r": one(R_ANK)}


def hip_height_series(cam: Any, kps: np.ndarray, y_ground: np.ndarray) -> np.ndarray:
    h = np.full(len(kps), np.nan)
    for f in range(len(kps)):
        if np.isnan(y_ground[f]) or np.isnan(kps[f]).any():
            continue
        p = body_points_3d(cam, kps[f], float(y_ground[f]))["hip"]
        if plausible_hip(p):
            h[f] = p[2]
    return h


def split_step_offset_ms(hip_h: np.ndarray, opp_hit_frame: int, fps: float,
                         before_s: float = 0.45, after_s: float = 0.30, min_amp_m: float = 0.03) -> float | None:
    a = max(1, opp_hit_frame - int(round(before_s * fps)))
    b = min(len(hip_h) - 2, opp_hit_frame + int(round(after_s * fps)))
    if b - a < 4:
        return None
    seg = hip_h[a:b + 1]
    if np.isnan(seg).sum() > len(seg) // 3:
        return None
    idx = np.arange(a, b + 1)
    good = ~np.isnan(seg)
    seg = np.interp(idx, idx[good], seg[good])
    seg = np.convolve(seg, np.ones(3) / 3.0, mode="same")
    # landing = FIRST local minimum that is >= min_amp below the preceding hop peak (later, deeper
    # dips are the push-off / lunge loading of the movement that follows the split step)
    k = None
    for c in range(1, len(seg) - 1):
        if seg[c] <= seg[c - 1] and seg[c] <= seg[c + 1] and seg[:c + 1].max() - seg[c] >= min_amp_m:
            k = c
            break
    if k is None:
        return None
    y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
    den = y0 - 2 * y1 + y2
    sub = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
    t_land = (idx[k] + float(np.clip(sub, -0.5, 0.5))) / fps
    off = (t_land - opp_hit_frame / fps) * 1000.0
    return round(float(off), 1) if -1000.0 <= off <= 1000.0 else None


def balance_score(pts: dict[str, np.ndarray | None]) -> float | None:
    hip, sh, al, ar = pts["hip"], pts["shoulder"], pts["ankle_l"], pts["ankle_r"]
    if hip is None or sh is None or (al is None and ar is None):
        return None
    xs = [p[0] for p in (al, ar) if p is not None]
    lo, hi = min(xs) - 0.10, max(xs) + 0.10
    d = max(0.0, lo - hip[0], hip[0] - hi)
    trunk = sh - hip
    tilt = math.atan2(abs(trunk[0]), max(1e-6, trunk[2]))  # lateral lean only (x-z plane)
    return round(float(np.clip(math.exp(-(d / 0.30) ** 2) * math.cos(tilt) ** 2, 0.0, 1.0)), 3)


def _lower_ankle_v(kp: np.ndarray) -> float | None:
    vs = [kp[a, 1] for a in (L_ANK, R_ANK) if kp[a, 2] >= KP_MIN_CONF]
    return float(max(vs)) if len(vs) == 2 else None


def is_jump(cam: Any, kps: np.ndarray, court_xy: np.ndarray, f: int, min_lift_m: float = 0.12,
            base_frames: tuple[int, int] = (4, 10)) -> bool | None:
    """Both feet off the floor at impact, measured in the image.

    A jump moves the ankle keypoints up in the image, but ankle-based ground positions then
    jump backwards too (the airborne foot projects farther away), so a 3D plane test is
    blind to it. Instead: baseline = the higher (smaller v) of the median lower-ankle v
    before take-off [f-10, f-4] and after landing [f+4, f+10]; lift = (baseline - v(f)) /
    (pixels per metre vertically at the player's position). Jump if lift >= 0.12 m (+-1 frame).
    """
    a, b = base_frames
    pre = [_lower_ankle_v(kps[g]) for g in range(f - b, f - a + 1) if 0 <= g < len(kps) and not np.isnan(kps[g]).any()]
    post = [_lower_ankle_v(kps[g]) for g in range(f + a, f + b + 1) if 0 <= g < len(kps) and not np.isnan(kps[g]).any()]
    pre, post = [v for v in pre if v is not None], [v for v in post if v is not None]
    if not pre and not post:
        return None
    baseline = min([float(np.median(x)) for x in (pre, post) if x])
    ref = [g for g in range(f - b, f - a + 1) if 0 <= g < len(court_xy) and not np.isnan(court_xy[g]).any()]
    if not ref:
        return None
    x, y = np.nanmedian(court_xy[ref], axis=0)
    uv = cam.project(np.array([[x, y, 0.0], [x, y, 1.0]]))
    px_per_m = float(np.linalg.norm(uv[1] - uv[0]))
    lifts = []
    for g in (f - 1, f, f + 1):
        if 0 <= g < len(kps) and not np.isnan(kps[g]).any():
            v = _lower_ankle_v(kps[g])
            if v is not None:
                lifts.append((baseline - v) / max(px_per_m, 1e-6))
    if not lifts:
        return None
    return bool(max(lifts) >= min_lift_m)


def player_metrics(cam: Any, kps: np.ndarray, court_xy: np.ndarray, hit_frame: int,
                   opp_hit_frame: int | None, fps: float) -> dict[str, Any]:
    """All player_kinematics_3d fields we can derive for the hitter of one shot."""
    yg = ground_y_series(court_xy)
    out: dict[str, Any] = {"com_pos_3d": None, "balance_score": None, "is_jump_stroke": None,
                           "split_step_offset_ms": None, "hip_height_m": None}
    if 0 <= hit_frame < len(kps) and not np.isnan(yg[hit_frame]) and not np.isnan(kps[hit_frame]).any():
        pts = body_points_3d(cam, kps[hit_frame], float(yg[hit_frame]))
        if plausible_hip(pts["hip"], float(court_xy[hit_frame][0])):
            out["com_pos_3d"] = [round(float(v), 3) for v in pts["hip"]]
            out["hip_height_m"] = round(float(pts["hip"][2]), 3)
            out["balance_score"] = balance_score(pts)
            out["is_jump_stroke"] = is_jump(cam, kps, court_xy, hit_frame)
    if opp_hit_frame is not None:
        out["split_step_offset_ms"] = split_step_offset_ms(hip_height_series(cam, kps, yg), opp_hit_frame, fps)
    return out


def self_test() -> int:
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from court_calibration import Camera

    f = 2486.5
    cam = Camera(np.array([[f, 0, 960.0], [0, f, 540.0], [0, 0, 1.0]]),
                 np.array([1.732135, -0.000635, 0.005828]), np.array([-0.02318, 1.135183, 18.313329]), (1920, 1080))
    fps, n = 25.0, 60
    x0, y0 = 0.3, -3.0

    def kp_frame(hip_z: float, ank_z: float, lean_x: float = 0.0, feet_dx: float = 0.15,
                 xc: float = x0) -> np.ndarray:
        kp = np.zeros((17, 3))
        pts = {L_HIP: (xc - 0.12, hip_z), R_HIP: (xc + 0.12, hip_z),
               L_SH: (xc - 0.2 + lean_x, hip_z + 0.5), R_SH: (xc + 0.2 + lean_x, hip_z + 0.5),
               L_ANK: (xc - feet_dx, ank_z), R_ANK: (xc + feet_dx, ank_z)}
        for k, (x, z) in pts.items():
            kp[k, :2] = cam.project(np.array([[x, y0, z]]))[0]
            kp[k, 2] = 0.9
        return kp

    hip = np.full(n, 0.95)
    hop = np.arange(18, 27)                    # hop up then land below standing height at frame 26
    hip[hop] = 0.95 + 0.06 * np.sin(np.linspace(0, np.pi, len(hop)))
    hip[26:30] = [0.90, 0.88, 0.91, 0.94]
    ank = np.full(n, 0.08)
    ank[45:50] = [0.2, 0.35, 0.40, 0.33, 0.18]  # jump smash around frame 47
    kps = np.stack([kp_frame(hip[i], ank[i]) for i in range(n)])
    kps[40] = kp_frame(0.80, 0.08, lean_x=0.0, feet_dx=0.6)      # wide stable lunge
    kps[41] = kp_frame(0.85, 0.08, lean_x=0.45, feet_dx=0.10)    # off-balance lean
    xy = np.tile([x0, y0], (n, 1)).astype(float)

    ok = True
    off = split_step_offset_ms(hip_height_series(cam, kps, ground_y_series(xy)), 25, fps)
    ok &= off is not None and 20.0 <= off <= 120.0
    b_stable = balance_score(body_points_3d(cam, kps[40], y0))
    b_lean = balance_score(body_points_3d(cam, kps[41], y0))
    ok &= b_stable is not None and b_lean is not None and b_stable > 0.9 and b_lean < b_stable - 0.2
    j_jump = is_jump(cam, kps, xy, 47)
    j_ground = is_jump(cam, kps, xy, 10)
    ok &= j_jump is True and j_ground is False
    hip_z = body_points_3d(cam, kps[5], y0)["hip"][2]
    ok &= abs(hip_z - 0.95) < 0.02
    # keypoints of someone sitting off court (hip lifts below the floor, 4.5 m to the side)
    other = kps.copy()
    other[30] = kp_frame(-0.8, -1.5, xc=4.8)
    pm_other = player_metrics(cam, other, xy, 30, None, fps)
    pm_self = player_metrics(cam, kps, xy, 30, None, fps)
    ok &= pm_other["com_pos_3d"] is None and pm_other["balance_score"] is None
    ok &= pm_self["com_pos_3d"] is not None
    print(f"off-court keypoints -> com={pm_other['com_pos_3d']} | own keypoints -> com={pm_self['com_pos_3d']}")
    print(f"split_step_offset_ms={off} (designed landing: frame 27 = +80 ms after the opponent hit at frame 25)")
    print(f"balance stable={b_stable} lean={b_lean} | jump@47={j_jump} ground@10={j_ground} | hip_z={hip_z:.3f}")
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        sys.exit(self_test())
    print(__doc__)
