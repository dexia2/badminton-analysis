"""Stage-2 SMPL-24 3D Skeleton Motion Library & Motion Matcher.

Stdlib-only Python 3 module that converts Stage-1 simulated badminton rallies
(`sim/engine/rally_simulator.py`) into continuous, articulated 3D SMPL-24
skeleton sequences compatible with GVHMR outputs and the Three.js 3D viewer
(`sim/viewer/index.html`).

Features:
  1. Canonical SMPL-24 joint topology (`JOINT_NAMES`, `BONE_EDGES`) matching
     SMPL / GVHMR joint ordering (indices 0..23).
  2. Procedural biomechanical seed motion library parameterized by:
       - `handedness` ("left" for Lin Dan, "right" for Wang Shixian)
       - `height_m` (anthropometric scaling of all 23 bone lengths)
       - `hit_pos_3d` (exact 3D shuttle contact target for analytic arm IK)
       - `balance_score` (0..1; modulates torso lean, counterbalance & crouch)
     Seed clips:
       - split_step
       - forehand_lunge
       - backhand_lunge
       - jump_smash
       - overhead_clear_drop
       - net_hairpin_lift
       - defensive_block
       - base_recovery
  3. `MotionMatcher`:
       - Selects stroke-appropriate seed clips for each rally shot
       - Time-warps clip phases to synchronize racket impact to exact `hit_time`
       - Smoothly blends clip transitions via cubic ease + damped inertialization
       - Enforces exact anatomical bone lengths and floor contact (feet z >= 0)
       - Attaches `skeleton_a` and `skeleton_b` (24x3 joints + racket grip/tip)
         to every replay frame
  4. CLI:
       - `--attach-to-replay <replay.json> --out <replay_with_skeleton.json>`
       - `--self-test` (verifies topology, bone lengths, feet z >= 0, and
         impact-frame racket reach)

Coordinate system (BWF right-handed Z-up, matching `sim/ARCHITECTURE.md`):
  - x: court width  [-2.59, +2.59] m (singles)
  - y: court length [-6.70, +6.70] m (near player A: y < 0, far player B: y > 0)
  - z: vertical height >= 0 m (floor at z = 0)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

# ---------------------------------------------------------------------------
# 1. Canonical SMPL-24 Joint Topology (GVHMR-compatible)
# ---------------------------------------------------------------------------

JOINT_NAMES: Tuple[str, ...] = (
    "pelvis",          # 0
    "left_hip",        # 1
    "right_hip",       # 2
    "spine1",          # 3
    "left_knee",       # 4
    "right_knee",      # 5
    "spine2",          # 6
    "left_ankle",      # 7
    "right_ankle",     # 8
    "spine3",          # 9
    "left_foot",       # 10
    "right_foot",      # 11
    "neck",            # 12
    "left_collar",     # 13
    "right_collar",    # 14
    "head",            # 15
    "left_shoulder",   # 16
    "right_shoulder",  # 17
    "left_elbow",      # 18
    "right_elbow",     # 19
    "left_wrist",      # 20
    "right_wrist",     # 21
    "left_hand",       # 22
    "right_hand",      # 23
)

JOINT_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(JOINT_NAMES)}

BONE_EDGES: Tuple[Tuple[int, int], ...] = (
    # Pelvis hub
    (0, 1),   # pelvis -> left_hip
    (0, 2),   # pelvis -> right_hip
    (0, 3),   # pelvis -> spine1
    # Left leg
    (1, 4),   # left_hip -> left_knee
    (4, 7),   # left_knee -> left_ankle
    (7, 10),  # left_ankle -> left_foot
    # Right leg
    (2, 5),   # right_hip -> right_knee
    (5, 8),   # right_knee -> right_ankle
    (8, 11),  # right_ankle -> right_foot
    # Spine & head
    (3, 6),   # spine1 -> spine2
    (6, 9),   # spine2 -> spine3
    (9, 12),  # spine3 -> neck
    (12, 15), # neck -> head
    # Left arm
    (9, 13),  # spine3 -> left_collar
    (13, 16), # left_collar -> left_shoulder
    (16, 18), # left_shoulder -> left_elbow
    (18, 20), # left_elbow -> left_wrist
    (20, 22), # left_wrist -> left_hand
    # Right arm
    (9, 14),  # spine3 -> right_collar
    (14, 17), # right_collar -> right_shoulder
    (17, 19), # right_shoulder -> right_elbow
    (19, 21), # right_elbow -> right_wrist
    (21, 23), # right_wrist -> right_hand
)

# Canonical BWF racket dimensions (meters)
RACKET_LENGTH_M: float = 0.675
RACKET_SWEETSPOT_M: float = 0.530

# Canonical anthropometric segment ratios (fraction of total body height_m)
# Based on standard Winter / Drillis-Contini proportions for elite athletes.
_SEG_RATIOS: Dict[str, float] = {
    "hip_lat": 0.056,
    "hip_down": 0.036,
    "thigh": 0.245,
    "shin": 0.246,
    "foot": 0.095,
    "spine1": 0.072,
    "spine2": 0.078,
    "spine3": 0.082,
    "neck": 0.068,
    "head": 0.088,
    "collar_lat": 0.042,
    "collar_up": 0.022,
    "shoulder_lat": 0.074,
    "shoulder_down": 0.012,
    "upper_arm": 0.172,
    "forearm": 0.148,
    "hand": 0.055,
}

# Seed motion catalog names
SEED_MOTION_TYPES: Tuple[str, ...] = (
    "split_step",
    "forehand_lunge",
    "backhand_lunge",
    "jump_smash",
    "overhead_clear_drop",
    "net_hairpin_lift",
    "defensive_block",
    "base_recovery",
)

# Default anthropometric profiles matching sim/engine/rally_simulator.py
DEFAULT_PLAYER_HEIGHTS: Dict[str, float] = {
    "lin_dan": 1.78,
    "wang_shixian": 1.68,
    "an_seyoung": 1.70,
}
DEFAULT_PLAYER_HANDEDNESS: Dict[str, str] = {
    "lin_dan": "left",
    "wang_shixian": "right",
    "an_seyoung": "right",
}


# ---------------------------------------------------------------------------
# 2. 3D Vector Math & Analytic 2-Bone IK Helpers (Zero External Dependencies)
# ---------------------------------------------------------------------------

def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_unit(a: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    n = _v_norm(a)
    if n < 1e-9:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def _v_lerp(a: Vec3, b: Vec3, u: float) -> Vec3:
    return (
        a[0] + u * (b[0] - a[0]),
        a[1] + u * (b[1] - a[1]),
        a[2] + u * (b[2] - a[2]),
    )


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(u: float) -> float:
    c = _clamp(u, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _rot_axis_angle(v: Vec3, axis: Vec3, angle_rad: float) -> Vec3:
    """Rodrigues rotation of vector `v` around unit `axis` by `angle_rad`."""
    if abs(angle_rad) < 1e-9:
        return v
    k = _v_unit(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kxv = _v_cross(k, v)
    kdv = _v_dot(k, v)
    return (
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    )


def solve_two_bone_ik(
    root: Vec3,
    target: Vec3,
    l1: float,
    l2: float,
    pole_hint: Vec3,
) -> Tuple[Vec3, Vec3]:
    """Analytic 2-bone IK returning (mid_joint, end_joint) with exact bone lengths.

    Guarantees |mid - root| == l1 and |end - mid| == l2.
    """
    diff = _v_sub(target, root)
    dist = _v_norm(diff)
    min_d = abs(l1 - l2) + 1e-4
    max_d = (l1 + l2) - 1e-4
    d = _clamp(dist, min_d, max_d)

    u = _v_unit(diff, fallback=(0.0, 0.0, -1.0))

    # Project pole_hint orthogonal to u
    proj = _v_dot(pole_hint, u)
    p_raw = _v_sub(pole_hint, _v_scale(u, proj))
    if _v_norm(p_raw) < 1e-6:
        ref = (1.0, 0.0, 0.0) if abs(u[0]) < 0.85 else (0.0, 1.0, 0.0)
        p_raw = _v_cross(u, ref)
    p = _v_unit(p_raw)

    x = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    y = math.sqrt(max(0.0, l1 * l1 - x * x))

    mid = _v_add(root, _v_add(_v_scale(u, x), _v_scale(p, y)))
    end = _v_add(root, _v_scale(u, d))
    return mid, end


def canonical_bone_lengths(height_m: float) -> Dict[Tuple[int, int], float]:
    """Return exact expected Euclidean length for every edge in `BONE_EDGES`."""
    h = float(height_m)
    hip_len = math.hypot(_SEG_RATIOS["hip_lat"] * h, _SEG_RATIOS["hip_down"] * h)
    collar_len = math.hypot(_SEG_RATIOS["collar_lat"] * h, _SEG_RATIOS["collar_up"] * h)
    shoulder_len = math.hypot(_SEG_RATIOS["shoulder_lat"] * h, _SEG_RATIOS["shoulder_down"] * h)
    return {
        (0, 1): hip_len,
        (0, 2): hip_len,
        (0, 3): _SEG_RATIOS["spine1"] * h,
        (1, 4): _SEG_RATIOS["thigh"] * h,
        (4, 7): _SEG_RATIOS["shin"] * h,
        (7, 10): _SEG_RATIOS["foot"] * h,
        (2, 5): _SEG_RATIOS["thigh"] * h,
        (5, 8): _SEG_RATIOS["shin"] * h,
        (8, 11): _SEG_RATIOS["foot"] * h,
        (3, 6): _SEG_RATIOS["spine2"] * h,
        (6, 9): _SEG_RATIOS["spine3"] * h,
        (9, 12): _SEG_RATIOS["neck"] * h,
        (12, 15): _SEG_RATIOS["head"] * h,
        (9, 13): collar_len,
        (13, 16): shoulder_len,
        (16, 18): _SEG_RATIOS["upper_arm"] * h,
        (18, 20): _SEG_RATIOS["forearm"] * h,
        (20, 22): _SEG_RATIOS["hand"] * h,
        (9, 14): collar_len,
        (14, 17): shoulder_len,
        (17, 19): _SEG_RATIOS["upper_arm"] * h,
        (19, 21): _SEG_RATIOS["forearm"] * h,
        (21, 23): _SEG_RATIOS["hand"] * h,
    }


def enforce_skeleton_constraints(
    joints: List[Vec3],
    height_m: float,
    min_foot_z: float = 0.015,
) -> List[Vec3]:
    """Project blended joints back onto exact canonical bone lengths and floor z >= 0.

    Walks the SMPL-24 tree top-down from pelvis (0) preserving exact segment lengths
    and shifts the entire skeleton upward if any foot/ankle dips below `min_foot_z`.
    """
    expected = canonical_bone_lengths(height_m)
    out = list(joints)

    for parent, child in BONE_EDGES:
        target_len = expected[(parent, child)]
        diff = _v_sub(out[child], out[parent])
        d = _v_norm(diff)
        if d < 1e-8:
            out[child] = _v_add(out[parent], (0.0, 0.0, target_len))
        else:
            out[child] = _v_add(out[parent], _v_scale(diff, target_len / d))

    lowest_z = min(out[7][2], out[8][2], out[10][2], out[11][2])
    if lowest_z < min_foot_z:
        lift = min_foot_z - lowest_z
        out = [(p[0], p[1], p[2] + lift) for p in out]

    return out


# ---------------------------------------------------------------------------
# 3. Procedural Biomechanical Seed Motion Library
# ---------------------------------------------------------------------------

@dataclass
class SkeletonPose:
    """Single-frame SMPL-24 world-space skeleton + racket state."""

    joints: List[Vec3]       # 24 x 3 world coordinates (Z-up)
    racket_grip: Vec3        # world coord of dominant hand grip
    racket_tip: Vec3         # world coord of racket tip (0.675 m from grip)
    motion_clip: str         # active seed clip name
    handedness: str          # "left" or "right"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "joints": [[round(c, 4) for c in pt] for pt in self.joints],
            "racket_grip": [round(c, 4) for c in self.racket_grip],
            "racket_tip": [round(c, 4) for c in self.racket_tip],
            "motion_clip": self.motion_clip,
            "handedness": self.handedness,
        }


def _build_smpl24_from_targets(
    pelvis: Vec3,
    yaw_rad: float,
    torso_pitch: float,
    torso_roll: float,
    torso_twist: float,
    left_foot_target: Vec3,
    right_foot_target: Vec3,
    dom_hand_target: Vec3,
    off_hand_target: Vec3,
    racket_dir_world: Vec3,
    height_m: float,
    handedness: str,
    motion_clip: str,
    dom_elbow_pole: Optional[Vec3] = None,
    off_elbow_pole: Optional[Vec3] = None,
    foot_fwd_bias: float = 1.0,
) -> SkeletonPose:
    """Synthesize a biomechanically valid SMPL-24 pose with exact bone lengths."""
    h = float(height_m)
    is_left = handedness == "left"

    fwd: Vec3 = (math.sin(yaw_rad), math.cos(yaw_rad), 0.0)
    right: Vec3 = (math.cos(yaw_rad), -math.sin(yaw_rad), 0.0)
    up: Vec3 = (0.0, 0.0, 1.0)

    t_up = _rot_axis_angle(up, right, torso_pitch)
    t_fwd = _rot_axis_angle(fwd, right, torso_pitch)
    t_up = _rot_axis_angle(t_up, t_fwd, torso_roll)
    t_right = _v_unit(_v_cross(t_fwd, t_up), fallback=right)
    u_fwd = _rot_axis_angle(t_fwd, t_up, torso_twist)
    u_right = _v_unit(_v_cross(u_fwd, t_up), fallback=t_right)

    joints: List[Vec3] = [(0.0, 0.0, 0.0)] * 24
    joints[0] = pelvis

    hip_lat = _SEG_RATIOS["hip_lat"] * h
    hip_down = _SEG_RATIOS["hip_down"] * h
    joints[1] = _v_add(pelvis, _v_add(_v_scale(right, -hip_lat), _v_scale(up, -hip_down)))
    joints[2] = _v_add(pelvis, _v_add(_v_scale(right, hip_lat), _v_scale(up, -hip_down)))

    s1_dir = _v_unit(_v_lerp(up, t_up, 0.45))
    s2_dir = _v_unit(_v_lerp(up, t_up, 0.80))
    s3_dir = _v_unit(t_up)
    joints[3] = _v_add(joints[0], _v_scale(s1_dir, _SEG_RATIOS["spine1"] * h))
    joints[6] = _v_add(joints[3], _v_scale(s2_dir, _SEG_RATIOS["spine2"] * h))
    joints[9] = _v_add(joints[6], _v_scale(s3_dir, _SEG_RATIOS["spine3"] * h))

    neck_dir = _v_unit(_v_lerp(t_up, up, 0.35))
    head_dir = _v_unit(_v_lerp(t_up, up, 0.55))
    joints[12] = _v_add(joints[9], _v_scale(neck_dir, _SEG_RATIOS["neck"] * h))
    joints[15] = _v_add(joints[12], _v_scale(head_dir, _SEG_RATIOS["head"] * h))

    c_lat = _SEG_RATIOS["collar_lat"] * h
    c_up = _SEG_RATIOS["collar_up"] * h
    s_lat = _SEG_RATIOS["shoulder_lat"] * h
    s_dn = _SEG_RATIOS["shoulder_down"] * h

    joints[13] = _v_add(joints[9], _v_add(_v_scale(u_right, -c_lat), _v_scale(t_up, c_up)))
    joints[14] = _v_add(joints[9], _v_add(_v_scale(u_right, c_lat), _v_scale(t_up, c_up)))
    joints[16] = _v_add(joints[13], _v_add(_v_scale(u_right, -s_lat), _v_scale(t_up, -s_dn)))
    joints[17] = _v_add(joints[14], _v_add(_v_scale(u_right, s_lat), _v_scale(t_up, -s_dn)))

    l_thigh = _SEG_RATIOS["thigh"] * h
    l_shin = _SEG_RATIOS["shin"] * h
    l_foot = _SEG_RATIOS["foot"] * h

    ankle_z_min = 0.045
    l_ankle_t = (
        left_foot_target[0] - fwd[0] * l_foot * 0.72 * foot_fwd_bias,
        left_foot_target[1] - fwd[1] * l_foot * 0.72 * foot_fwd_bias,
        max(ankle_z_min, left_foot_target[2] + 0.032),
    )
    r_ankle_t = (
        right_foot_target[0] - fwd[0] * l_foot * 0.72 * foot_fwd_bias,
        right_foot_target[1] - fwd[1] * l_foot * 0.72 * foot_fwd_bias,
        max(ankle_z_min, right_foot_target[2] + 0.032),
    )

    l_knee_pole = _v_unit(_v_add(_v_scale(fwd, 0.92), _v_scale(right, -0.35)))
    r_knee_pole = _v_unit(_v_add(_v_scale(fwd, 0.92), _v_scale(right, 0.35)))

    l_knee, l_ankle = solve_two_bone_ik(joints[1], l_ankle_t, l_thigh, l_shin, l_knee_pole)
    r_knee, r_ankle = solve_two_bone_ik(joints[2], r_ankle_t, l_thigh, l_shin, r_knee_pole)
    joints[4], joints[7] = l_knee, l_ankle
    joints[5], joints[8] = r_knee, r_ankle

    l_toe_dir = _v_unit(_v_add(_v_scale(fwd, 0.94), _v_add(_v_scale(right, -0.18), (0.0, 0.0, -0.22))))
    r_toe_dir = _v_unit(_v_add(_v_scale(fwd, 0.94), _v_add(_v_scale(right, 0.18), (0.0, 0.0, -0.22))))
    joints[10] = _v_add(joints[7], _v_scale(l_toe_dir, l_foot))
    joints[11] = _v_add(joints[8], _v_scale(r_toe_dir, l_foot))

    l_ua = _SEG_RATIOS["upper_arm"] * h
    l_fa = _SEG_RATIOS["forearm"] * h
    l_hand = _SEG_RATIOS["hand"] * h

    dom_sh_idx, dom_el_idx, dom_wr_idx, dom_ha_idx = (16, 18, 20, 22) if is_left else (17, 19, 21, 23)
    off_sh_idx, off_el_idx, off_wr_idx, off_ha_idx = (17, 19, 21, 23) if is_left else (16, 18, 20, 22)

    dom_side_vec = _v_scale(u_right, -1.0 if is_left else 1.0)
    off_side_vec = _v_scale(dom_side_vec, -1.0)

    r_dir = _v_unit(racket_dir_world, fallback=_v_unit(_v_add(fwd, up)))
    dom_wrist_target = _v_sub(dom_hand_target, _v_scale(r_dir, l_hand))
    off_wrist_target = _v_sub(
        off_hand_target,
        _v_scale(_v_unit(_v_sub(off_hand_target, joints[off_sh_idx]), off_side_vec), l_hand),
    )

    if dom_elbow_pole is None:
        dom_elbow_pole = _v_unit(_v_add(_v_scale(dom_side_vec, 0.65), _v_add(_v_scale(u_fwd, -0.25), (0.0, 0.0, -0.60))))
    if off_elbow_pole is None:
        off_elbow_pole = _v_unit(_v_add(_v_scale(off_side_vec, 0.70), _v_add(_v_scale(u_fwd, -0.35), (0.0, 0.0, -0.55))))

    dom_el, dom_wr = solve_two_bone_ik(joints[dom_sh_idx], dom_wrist_target, l_ua, l_fa, dom_elbow_pole)
    off_el, off_wr = solve_two_bone_ik(joints[off_sh_idx], off_wrist_target, l_ua, l_fa, off_elbow_pole)

    joints[dom_el_idx], joints[dom_wr_idx] = dom_el, dom_wr
    joints[off_el_idx], joints[off_wr_idx] = off_el, off_wr

    joints[dom_ha_idx] = _v_add(dom_wr, _v_scale(r_dir, l_hand))
    off_fa_dir = _v_unit(_v_sub(off_wr, off_el), fallback=off_side_vec)
    joints[off_ha_idx] = _v_add(off_wr, _v_scale(off_fa_dir, l_hand))

    lowest_z = min(joints[7][2], joints[8][2], joints[10][2], joints[11][2])
    if lowest_z < 0.015:
        lift = 0.015 - lowest_z
        joints = [(p[0], p[1], p[2] + lift) for p in joints]

    racket_grip = joints[dom_ha_idx]
    racket_tip = _v_add(racket_grip, _v_scale(r_dir, RACKET_LENGTH_M))

    return SkeletonPose(
        joints=joints,
        racket_grip=racket_grip,
        racket_tip=racket_tip,
        motion_clip=motion_clip,
        handedness=handedness,
    )


def synthesize_seed_pose(
    motion_clip: str,
    phase: float,
    root_xy: Tuple[float, float],
    side: str = "near",
    handedness: str = "right",
    height_m: float = 1.75,
    hit_pos_3d: Optional[Vec3] = None,
    balance_score: float = 0.90,
    velocity_xy: Tuple[float, float] = (0.0, 0.0),
    stride_phase: float = 0.0,
) -> SkeletonPose:
    """Evaluate a procedural biomechanical seed motion clip at normalized `phase` in [0, 1].

    For stroke clips (`forehand_lunge`, `backhand_lunge`, `jump_smash`,
    `overhead_clear_drop`, `net_hairpin_lift`, `defensive_block`), `phase == 0.5`
    is the exact racket-shuttle impact instant.
    """
    u = _clamp(phase, 0.0, 1.0)
    h = float(height_m)
    bal = _clamp(balance_score, 0.10, 1.0)
    off_bal = 1.0 - bal
    is_left = handedness == "left"
    dom_sign = -1.0 if is_left else 1.0

    base_yaw = 0.0 if side == "near" else math.pi
    fwd0: Vec3 = (math.sin(base_yaw), math.cos(base_yaw), 0.0)
    right0: Vec3 = (math.cos(base_yaw), -math.sin(base_yaw), 0.0)
    stand_pelvis_z = 0.525 * h

    rx, ry = root_xy
    if hit_pos_3d is not None:
        dx_w = hit_pos_3d[0] - rx
        dy_w = hit_pos_3d[1] - ry
        hit_z = hit_pos_3d[2]
        hit_fwd = dx_w * fwd0[0] + dy_w * fwd0[1]
        hit_right = dx_w * right0[0] + dy_w * right0[1]
    else:
        hit_fwd = 0.45
        hit_right = dom_sign * 0.35
        hit_z = 2.15 if motion_clip in ("jump_smash", "overhead_clear_drop") else 1.15

    def loc_to_world(r_off: float, f_off: float, z_val: float, yaw_val: float = base_yaw) -> Vec3:
        fw = (math.sin(yaw_val), math.cos(yaw_val), 0.0)
        rt = (math.cos(yaw_val), -math.sin(yaw_val), 0.0)
        return (
            rx + rt[0] * r_off + fw[0] * f_off,
            ry + rt[1] * r_off + fw[1] * f_off,
            z_val,
        )

    impact_w = math.exp(-((u - 0.50) / 0.16) ** 2)
    prep_w = math.exp(-((u - 0.22) / 0.18) ** 2)
    follow_w = math.exp(-((u - 0.80) / 0.18) ** 2)

    yaw = base_yaw
    pelvis_z = stand_pelvis_z - 0.07 * h
    torso_pitch = 0.18 + 0.15 * off_bal
    torso_roll = 0.0
    torso_twist = 0.0
    l_foot = loc_to_world(-0.18 * h, 0.04, 0.02)
    r_foot = loc_to_world(0.18 * h, -0.04, 0.02)
    dom_hand = loc_to_world(dom_sign * 0.18 * h, 0.26 * h, 0.60 * h)
    off_hand = loc_to_world(-dom_sign * 0.22 * h, 0.20 * h, 0.62 * h)
    racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.72), _v_add(_v_scale(right0, -dom_sign * 0.15), (0.0, 0.0, 0.68))))
    dom_pole: Optional[Vec3] = None
    off_pole: Optional[Vec3] = None

    if motion_clip == "split_step":
        hop = math.sin(math.pi * _clamp(u * 1.35, 0.0, 1.0)) if u < 0.74 else 0.0
        crouch = math.sin(math.pi * _clamp((u - 0.35) / 0.65, 0.0, 1.0)) if u > 0.35 else 0.0
        pelvis_z = stand_pelvis_z - 0.06 * h + 0.075 * hop - 0.085 * h * crouch
        stance_w = (0.20 + 0.07 * crouch) * h
        foot_z = 0.02 + 0.055 * hop
        l_foot = loc_to_world(-stance_w, 0.03, foot_z)
        r_foot = loc_to_world(stance_w, -0.03, foot_z)
        torso_pitch = 0.22 + 0.14 * crouch
        dom_hand = loc_to_world(dom_sign * 0.17 * h, 0.28 * h, pelvis_z + 0.16 * h)
        off_hand = loc_to_world(-dom_sign * 0.22 * h, 0.24 * h, pelvis_z + 0.17 * h)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.75), (0.0, 0.0, 0.66)))

    elif motion_clip == "base_recovery":
        speed = math.hypot(velocity_xy[0], velocity_xy[1])
        stride_amp = _clamp(speed / 4.2, 0.0, 1.0)
        cyc = math.sin(stride_phase)
        cyc_cos = math.cos(stride_phase)
        if speed > 0.35:
            vx_loc = velocity_xy[0] * right0[0] + velocity_xy[1] * right0[1]
            vy_loc = velocity_xy[0] * fwd0[0] + velocity_xy[1] * fwd0[1]
            yaw = base_yaw + _clamp(math.atan2(vx_loc, abs(vy_loc) + 1.2) * 0.35, -0.45, 0.45)

        pelvis_z = stand_pelvis_z - (0.055 + 0.035 * stride_amp) * h + 0.022 * abs(cyc_cos) * stride_amp
        torso_pitch = 0.16 + 0.12 * stride_amp + 0.10 * off_bal
        torso_twist = 0.12 * cyc * stride_amp
        step_f = 0.19 * h * stride_amp
        step_z = 0.075 * stride_amp
        l_foot = loc_to_world(-0.15 * h, step_f * cyc, 0.02 + max(0.0, step_z * cyc_cos), yaw)
        r_foot = loc_to_world(0.15 * h, -step_f * cyc, 0.02 + max(0.0, -step_z * cyc_cos), yaw)
        dom_hand = loc_to_world(dom_sign * 0.18 * h, (0.26 - 0.04 * cyc) * h, pelvis_z + 0.16 * h, yaw)
        off_hand = loc_to_world(-dom_sign * 0.22 * h, (0.18 + 0.05 * cyc) * h, pelvis_z + 0.14 * h, yaw)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.72), (0.0, 0.0, 0.69)))

    elif motion_clip == "jump_smash":
        air_u = _clamp((u - 0.14) / 0.72, 0.0, 1.0)
        air_sin = math.sin(math.pi * air_u)
        standing_overhead_reach = h * 1.18 + RACKET_SWEETSPOT_M
        needed_jump = _clamp(hit_z - standing_overhead_reach + 0.14, 0.26, 0.56)
        jump_lift = needed_jump * (air_sin ** 0.85)
        pre_crouch = 0.12 * h * math.exp(-((u - 0.10) / 0.08) ** 2)
        land_crouch = 0.11 * h * math.exp(-((u - 0.90) / 0.08) ** 2)
        pelvis_z = stand_pelvis_z + jump_lift - pre_crouch - land_crouch

        yaw = base_yaw + dom_sign * (0.58 * prep_w + 0.22 * impact_w - 0.18 * follow_w)
        torso_pitch = -0.26 * prep_w + 0.18 * impact_w + 0.28 * follow_w
        torso_roll = -dom_sign * (0.14 * impact_w + 0.10 * off_bal)
        torso_twist = dom_sign * (0.55 * prep_w - 0.45 * follow_w)

        l_swing = dom_sign * (0.22 * prep_w - 0.24 * follow_w) * h
        r_swing = -l_swing
        l_foot = loc_to_world(-0.16 * h, l_swing, 0.02 + max(0.0, jump_lift * 0.82 - 0.05), yaw)
        r_foot = loc_to_world(0.16 * h, r_swing, 0.02 + max(0.0, jump_lift * 0.75 - 0.02), yaw)

        off_hand = loc_to_world(
            -dom_sign * (0.24 * prep_w + 0.16 * impact_w + 0.22 * follow_w) * h,
            (0.24 * prep_w + 0.18 * impact_w + 0.05 * follow_w) * h,
            pelvis_z + (0.48 * prep_w + 0.22 * impact_w + 0.10 * follow_w) * h,
            yaw,
        )

        prep_hand = loc_to_world(dom_sign * 0.28 * h, -0.14 * h, pelvis_z + 0.42 * h, yaw)
        follow_hand = loc_to_world(-dom_sign * 0.18 * h, 0.34 * h, pelvis_z + 0.06 * h, yaw)
        imp_r_dir = _v_unit(_v_add(_v_scale(fwd0, 0.48), _v_add(_v_scale(right0, dom_sign * 0.08), (0.0, 0.0, 0.87))))
        prep_r_dir = _v_unit(_v_add(_v_scale(fwd0, -0.45), (0.0, 0.0, 0.89)))
        follow_r_dir = _v_unit(_v_add(_v_scale(fwd0, 0.55), _v_add(_v_scale(right0, -dom_sign * 0.45), (0.0, 0.0, -0.70))))

        if u < 0.50:
            w = _smoothstep(u / 0.50)
            racket_dir = _v_unit(_v_lerp(prep_r_dir, imp_r_dir, w))
            base_dom_hand = _v_lerp(prep_hand, loc_to_world(dom_sign * 0.12 * h, 0.18 * h, pelvis_z + 0.58 * h, yaw), w)
        else:
            w = _smoothstep((u - 0.50) / 0.50)
            racket_dir = _v_unit(_v_lerp(imp_r_dir, follow_r_dir, w))
            base_dom_hand = _v_lerp(loc_to_world(dom_sign * 0.12 * h, 0.18 * h, pelvis_z + 0.58 * h, yaw), follow_hand, w)

        dom_hand = base_dom_hand
        dom_pole = _v_unit(_v_add(_v_scale(right0, dom_sign * 0.65), _v_add(_v_scale(fwd0, 0.25), (0.0, 0.0, 0.70))))

    elif motion_clip == "overhead_clear_drop":
        standing_reach = h * 1.16 + RACKET_SWEETSPOT_M
        small_hop = _clamp(hit_z - standing_reach + 0.05, 0.0, 0.24) * math.sin(math.pi * _clamp((u - 0.20) / 0.60, 0.0, 1.0))
        pelvis_z = stand_pelvis_z - 0.045 * h + small_hop

        yaw = base_yaw + dom_sign * (0.42 * prep_w + 0.15 * impact_w - 0.12 * follow_w)
        torso_pitch = -0.15 * prep_w + 0.10 * impact_w + 0.18 * follow_w
        around_lean = _clamp(-dom_sign * hit_right * 0.35, -0.25, 0.35)
        torso_roll = -dom_sign * around_lean * (0.5 + 0.5 * impact_w)
        torso_twist = dom_sign * (0.42 * prep_w - 0.30 * follow_w)

        foot_lift = max(0.0, small_hop * 0.70)
        l_foot = loc_to_world(-0.18 * h, 0.12 * h * (1.0 - u), 0.02 + foot_lift, yaw)
        r_foot = loc_to_world(0.18 * h, -0.12 * h * (1.0 - u), 0.02 + foot_lift, yaw)

        off_hand = loc_to_world(
            -dom_sign * 0.24 * h,
            0.22 * h,
            pelvis_z + (0.36 * prep_w + 0.22 * impact_w + 0.14 * follow_w) * h,
            yaw,
        )

        prep_hand = loc_to_world(dom_sign * 0.26 * h, -0.10 * h, pelvis_z + 0.38 * h, yaw)
        imp_hand = loc_to_world(dom_sign * 0.10 * h, 0.20 * h, pelvis_z + 0.55 * h, yaw)
        follow_hand = loc_to_world(-dom_sign * 0.12 * h, 0.30 * h, pelvis_z + 0.16 * h, yaw)
        prep_r_dir = _v_unit(_v_add(_v_scale(fwd0, -0.35), (0.0, 0.0, 0.93)))
        imp_r_dir = _v_unit(_v_add(_v_scale(fwd0, 0.38), (0.0, 0.0, 0.92)))
        follow_r_dir = _v_unit(_v_add(_v_scale(fwd0, 0.72), _v_add(_v_scale(right0, -dom_sign * 0.30), (0.0, 0.0, -0.40))))

        if u < 0.50:
            w = _smoothstep(u / 0.50)
            dom_hand = _v_lerp(prep_hand, imp_hand, w)
            racket_dir = _v_unit(_v_lerp(prep_r_dir, imp_r_dir, w))
        else:
            w = _smoothstep((u - 0.50) / 0.50)
            dom_hand = _v_lerp(imp_hand, follow_hand, w)
            racket_dir = _v_unit(_v_lerp(imp_r_dir, follow_r_dir, w))
        dom_pole = _v_unit(_v_add(_v_scale(right0, dom_sign * 0.70), (0.0, 0.0, 0.65)))

    elif motion_clip == "net_hairpin_lift":
        lunge = math.sin(math.pi * _clamp((u - 0.08) / 0.84, 0.0, 1.0))
        low_factor = _clamp((1.45 - hit_z) / 1.15, 0.15, 1.0)
        pelvis_z = stand_pelvis_z - (0.14 + 0.14 * low_factor + 0.04 * off_bal) * h * lunge - 0.05 * h

        yaw = base_yaw + _clamp(math.atan2(hit_right, max(0.35, hit_fwd)) * 0.55, -0.55, 0.55)
        torso_pitch = (0.28 + 0.22 * low_factor) * lunge + 0.12
        torso_roll = -dom_sign * 0.12 * off_bal * lunge
        torso_twist = -dom_sign * 0.18 * lunge

        lead_f = (0.34 + 0.10 * low_factor) * h * lunge
        trail_f = -(0.28 + 0.08 * low_factor) * h * lunge
        if is_left:
            l_foot = loc_to_world(-0.14 * h, lead_f, 0.02, yaw)
            r_foot = loc_to_world(0.18 * h, trail_f, 0.02, yaw)
        else:
            r_foot = loc_to_world(0.14 * h, lead_f, 0.02, yaw)
            l_foot = loc_to_world(-0.18 * h, trail_f, 0.02, yaw)

        off_hand = loc_to_world(
            -dom_sign * (0.28 + 0.16 * lunge) * h,
            -(0.16 + 0.18 * lunge) * h,
            pelvis_z + 0.24 * h,
            yaw,
        )
        dom_hand = loc_to_world(dom_sign * 0.16 * h, (0.34 + 0.16 * lunge) * h, max(0.38, hit_z - 0.12), yaw)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.86), (0.0, 0.0, 0.50 if u >= 0.48 else 0.18)))

    elif motion_clip == "forehand_lunge":
        lunge = math.sin(math.pi * _clamp((u - 0.10) / 0.82, 0.0, 1.0))
        pelvis_z = stand_pelvis_z - (0.11 + 0.08 * off_bal) * h * lunge - 0.05 * h
        yaw = base_yaw + dom_sign * (0.25 * prep_w + 0.18 * lunge)
        torso_pitch = 0.24 * lunge + 0.14
        torso_roll = dom_sign * 0.10 * lunge
        torso_twist = dom_sign * (0.35 * prep_w - 0.30 * follow_w)

        lead_lat = dom_sign * 0.28 * h * lunge
        lead_f = 0.24 * h * lunge
        trail_lat = -dom_sign * 0.20 * h
        trail_f = -0.18 * h * lunge
        if is_left:
            l_foot = loc_to_world(lead_lat, lead_f, 0.02, yaw)
            r_foot = loc_to_world(trail_lat, trail_f, 0.02, yaw)
        else:
            r_foot = loc_to_world(lead_lat, lead_f, 0.02, yaw)
            l_foot = loc_to_world(trail_lat, trail_f, 0.02, yaw)

        off_hand = loc_to_world(-dom_sign * (0.26 + 0.14 * lunge) * h, -0.12 * h * lunge, pelvis_z + 0.22 * h, yaw)
        dom_hand = loc_to_world(dom_sign * (0.28 + 0.12 * lunge) * h, (0.20 + 0.18 * impact_w) * h, _clamp(hit_z - 0.15, 0.45, 1.85), yaw)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.72), _v_add(_v_scale(right0, dom_sign * 0.48), (0.0, 0.0, 0.45))))

    elif motion_clip == "backhand_lunge":
        lunge = math.sin(math.pi * _clamp((u - 0.10) / 0.82, 0.0, 1.0))
        pelvis_z = stand_pelvis_z - (0.12 + 0.09 * off_bal) * h * lunge - 0.05 * h
        yaw = base_yaw - dom_sign * (0.55 * lunge)
        torso_pitch = 0.24 * lunge + 0.14
        torso_roll = -dom_sign * 0.12 * lunge
        torso_twist = -dom_sign * (0.48 * prep_w - 0.28 * follow_w)

        lead_lat = -dom_sign * 0.24 * h * lunge
        lead_f = 0.24 * h * lunge
        trail_lat = dom_sign * 0.18 * h
        trail_f = -0.20 * h * lunge
        if is_left:
            l_foot = loc_to_world(lead_lat, lead_f, 0.02, base_yaw)
            r_foot = loc_to_world(trail_lat, trail_f, 0.02, base_yaw)
        else:
            r_foot = loc_to_world(lead_lat, lead_f, 0.02, base_yaw)
            l_foot = loc_to_world(trail_lat, trail_f, 0.02, base_yaw)

        off_hand = loc_to_world(dom_sign * 0.22 * h, -0.18 * h * lunge, pelvis_z + 0.24 * h, base_yaw)
        dom_hand = loc_to_world(-dom_sign * (0.18 + 0.18 * lunge) * h, (0.22 + 0.16 * impact_w) * h, _clamp(hit_z - 0.15, 0.45, 1.85), base_yaw)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.68), _v_add(_v_scale(right0, -dom_sign * 0.56), (0.0, 0.0, 0.46))))

    elif motion_clip == "defensive_block":
        squat = 0.55 + 0.45 * math.sin(math.pi * _clamp((u - 0.10) / 0.80, 0.0, 1.0))
        pelvis_z = stand_pelvis_z - (0.15 + 0.08 * off_bal) * h * squat
        torso_pitch = 0.30 * squat + 0.12
        torso_twist = -dom_sign * 0.18 * impact_w

        stance_w = 0.27 * h
        l_foot = loc_to_world(-stance_w, 0.06 * h, 0.02)
        r_foot = loc_to_world(stance_w, -0.04 * h, 0.02)

        off_hand = loc_to_world(-dom_sign * 0.25 * h, 0.18 * h, pelvis_z + 0.15 * h)
        dom_hand = loc_to_world(dom_sign * 0.08 * h, (0.28 + 0.14 * impact_w) * h, pelvis_z + 0.16 * h)
        racket_dir = _v_unit(_v_add(_v_scale(fwd0, 0.82), _v_add(_v_scale(right0, -dom_sign * 0.28), (0.0, 0.0, 0.50))))

    pelvis_x, pelvis_y = rx, ry
    if hit_pos_3d is not None and motion_clip not in ("split_step", "base_recovery"):
        sh_approx = loc_to_world(dom_sign * 0.11 * h, 0.04 * h, pelvis_z + 0.25 * h, yaw)
        to_hit = _v_sub(hit_pos_3d, sh_approx)
        dist_sh_hit = _v_norm(to_hit)
        arm_len = (_SEG_RATIOS["upper_arm"] + _SEG_RATIOS["forearm"] + _SEG_RATIOS["hand"]) * h
        max_reach = arm_len + RACKET_LENGTH_M - 0.05

        if dist_sh_hit > max_reach and dist_sh_hit > 1e-6:
            excess = min(dist_sh_hit - max_reach + 0.04, 0.45) * impact_w
            h_dx = hit_pos_3d[0] - sh_approx[0]
            h_dy = hit_pos_3d[1] - sh_approx[1]
            h_dist = math.hypot(h_dx, h_dy)
            if h_dist > 1e-5:
                pelvis_x += (h_dx / h_dist) * min(excess, h_dist * 0.65)
                pelvis_y += (h_dy / h_dist) * min(excess, h_dist * 0.65)
            dz_need = hit_pos_3d[2] - (sh_approx[2] + max_reach * 0.82)
            if dz_need > 0.0:
                pelvis_z += min(dz_need, 0.30) * impact_w
            sh_approx = (
                sh_approx[0] + (pelvis_x - rx),
                sh_approx[1] + (pelvis_y - ry),
                pelvis_z + 0.25 * h,
            )
            to_hit = _v_sub(hit_pos_3d, sh_approx)
            dist_sh_hit = _v_norm(to_hit)

        aim_dir = _v_unit(to_hit, fallback=racket_dir)
        desired_racket_offset = _clamp(dist_sh_hit - arm_len * 0.94, 0.42, RACKET_LENGTH_M - 0.02)
        desired_racket_offset = (
            max(RACKET_SWEETSPOT_M, desired_racket_offset)
            if dist_sh_hit > arm_len + RACKET_SWEETSPOT_M
            else RACKET_SWEETSPOT_M
        )

        ik_hand_target = _v_sub(hit_pos_3d, _v_scale(aim_dir, desired_racket_offset))
        dom_hand = _v_lerp(dom_hand, ik_hand_target, impact_w)
        racket_dir = _v_unit(_v_lerp(racket_dir, aim_dir, impact_w))

    return _build_smpl24_from_targets(
        pelvis=(pelvis_x, pelvis_y, pelvis_z),
        yaw_rad=yaw,
        torso_pitch=torso_pitch,
        torso_roll=torso_roll,
        torso_twist=torso_twist,
        left_foot_target=l_foot,
        right_foot_target=r_foot,
        dom_hand_target=dom_hand,
        off_hand_target=off_hand,
        racket_dir_world=racket_dir,
        height_m=h,
        handedness=handedness,
        motion_clip=motion_clip,
        dom_elbow_pole=dom_pole,
        off_elbow_pole=off_pole,
    )


# ---------------------------------------------------------------------------
# 4. MotionMatcher: Rally-Level Selection, Time-Warping & Inertialization
# ---------------------------------------------------------------------------

def select_seed_motion_for_shot(shot: Dict[str, Any]) -> str:
    """Map a simulated shot dict to the most biomechanically appropriate seed clip."""
    st = str(shot.get("shot_type", "clear"))
    hit_pos = shot.get("hit_pos") or [0.0, 0.0, 1.5]
    hit_z = float(hit_pos[2]) if len(hit_pos) >= 3 else 1.5
    is_jump = bool(shot.get("is_jump_stroke", False))
    backhand = bool(shot.get("backhand", False))

    if is_jump and st in ("smash", "wrist_smash", "clear", "drop"):
        return "jump_smash"
    if st in ("net_shot", "cross_court_net_shot", "return_net"):
        return "net_hairpin_lift"
    if st in ("lob", "defensive_return_lob") and hit_z < 1.60:
        return "net_hairpin_lift"
    if st in ("block", "defensive_return_drive"):
        return "defensive_block"
    if backhand and hit_z < 2.15:
        return "backhand_lunge"
    if st in ("smash", "wrist_smash", "clear", "drop", "passive_drop", "rush") and hit_z >= 1.75:
        return "overhead_clear_drop"
    return "forehand_lunge"


@dataclass
class _MotionWindow:
    t_start: float
    t_end: float
    t_impact: float
    clip: str
    hit_pos_3d: Optional[Vec3]
    balance_score: float


class MotionMatcher:
    """Selects, time-warps, and inertialization-blends SMPL-24 sequences for a rally."""

    def __init__(
        self,
        inertial_half_life_s: float = 0.085,
        prep_window_s: float = 0.28,
        follow_window_s: float = 0.26,
    ) -> None:
        self.inertial_half_life_s = max(0.02, float(inertial_half_life_s))
        self.prep_window_s = max(0.12, float(prep_window_s))
        self.follow_window_s = max(0.12, float(follow_window_s))

    def _build_player_timeline(
        self,
        shots: Sequence[Dict[str, Any]],
        player_key: str,
    ) -> List[_MotionWindow]:
        """Build non-overlapping time-warped motion windows for `player_key`."""
        windows: List[_MotionWindow] = []
        for idx, shot in enumerate(shots):
            t_hit = float(shot.get("hit_time", 0.0))
            bal = float(shot.get("balance_score", 0.90))
            if shot.get("player") == player_key:
                clip = select_seed_motion_for_shot(shot)
                hp_raw = shot.get("hit_pos")
                hp: Optional[Vec3] = (
                    (float(hp_raw[0]), float(hp_raw[1]), float(hp_raw[2]))
                    if hp_raw and len(hp_raw) >= 3
                    else None
                )
                prep = self.prep_window_s * (1.25 if clip == "jump_smash" else 1.0)
                follow = self.follow_window_s * (1.20 if clip == "jump_smash" else 1.0)
                windows.append(
                    _MotionWindow(
                        t_start=max(0.0, t_hit - prep),
                        t_end=t_hit + follow,
                        t_impact=t_hit,
                        clip=clip,
                        hit_pos_3d=hp,
                        balance_score=bal,
                    )
                )
            else:
                if idx > 0 or t_hit > 0.05:
                    windows.append(
                        _MotionWindow(
                            t_start=max(0.0, t_hit - 0.04),
                            t_end=t_hit + 0.22,
                            t_impact=t_hit + 0.09,
                            clip="split_step",
                            hit_pos_3d=None,
                            balance_score=0.92,
                        )
                    )

        windows.sort(key=lambda w: w.t_impact)
        for i in range(len(windows) - 1):
            w0, w1 = windows[i], windows[i + 1]
            if w0.t_end > w1.t_start:
                mid = 0.5 * (w0.t_impact + w1.t_impact)
                w0.t_end = min(w0.t_end, mid)
                w1.t_start = max(w1.t_start, mid)
        return windows

    def _eval_window_phase(self, win: _MotionWindow, t: float) -> float:
        """Time-warp `t` so `t == win.t_impact` maps to exact canonical phase 0.50."""
        if t <= win.t_impact:
            span = max(win.t_impact - win.t_start, 1e-4)
            return _clamp(0.50 * (t - win.t_start) / span, 0.0, 0.50)
        span = max(win.t_end - win.t_impact, 1e-4)
        return _clamp(0.50 + 0.50 * (t - win.t_impact) / span, 0.50, 1.0)

    def synthesize_player_sequence(
        self,
        rally: Dict[str, Any],
        player_key: str,
        side: str,
        handedness: str,
        height_m: float,
    ) -> List[SkeletonPose]:
        """Generate a continuous, inertialization-blended SMPL-24 sequence for one player."""
        frames = rally.get("frames") or []
        shots = rally.get("shots") or []
        if not frames:
            return []

        p_field = "player_A" if player_key == "A" else "player_B"
        windows = self._build_player_timeline(shots, player_key)

        omega = math.log(2.0) / self.inertial_half_life_s * 1.68
        j_off: List[Vec3] = [(0.0, 0.0, 0.0)] * 24
        rdir_off: Vec3 = (0.0, 0.0, 0.0)
        prev_clip: Optional[str] = None
        prev_pose: Optional[SkeletonPose] = None
        prev_t: float = float(frames[0].get("t", 0.0))
        stride_acc: float = 0.0

        poses: List[SkeletonPose] = []
        win_idx = 0

        for fi, fr in enumerate(frames):
            t = float(fr.get("t", 0.0))
            dt = max(1e-4, t - prev_t) if fi > 0 else (1.0 / 30.0)

            p_state = fr.get(p_field) or {}
            pos = p_state.get("pos") or [0.0, -3.0 if side == "near" else 3.0, 0.0]
            rx, ry = float(pos[0]), float(pos[1])
            bal = float(p_state.get("balance", 0.90))

            if fi + 1 < len(frames):
                n_pos = (frames[fi + 1].get(p_field) or {}).get("pos") or pos
                n_dt = max(1e-4, float(frames[fi + 1].get("t", t + dt)) - t)
                vx = (float(n_pos[0]) - rx) / n_dt
                vy = (float(n_pos[1]) - ry) / n_dt
            elif fi > 0:
                p_pos = (frames[fi - 1].get(p_field) or {}).get("pos") or pos
                vx = (rx - float(p_pos[0])) / dt
                vy = (ry - float(p_pos[1])) / dt
            else:
                vx, vy = 0.0, 0.0

            speed = math.hypot(vx, vy)
            stride_acc += speed * dt * 3.8

            while win_idx < len(windows) and t > windows[win_idx].t_end:
                win_idx += 1
            active_win = (
                windows[win_idx]
                if (win_idx < len(windows) and windows[win_idx].t_start <= t <= windows[win_idx].t_end)
                else None
            )

            if active_win is not None:
                clip = active_win.clip
                phase = self._eval_window_phase(active_win, t)
                raw_pose = synthesize_seed_pose(
                    motion_clip=clip,
                    phase=phase,
                    root_xy=(rx, ry),
                    side=side,
                    handedness=handedness,
                    height_m=height_m,
                    hit_pos_3d=active_win.hit_pos_3d,
                    balance_score=min(bal, active_win.balance_score),
                    velocity_xy=(vx, vy),
                    stride_phase=stride_acc,
                )
            else:
                clip = "base_recovery"
                raw_pose = synthesize_seed_pose(
                    motion_clip="base_recovery",
                    phase=0.5,
                    root_xy=(rx, ry),
                    side=side,
                    handedness=handedness,
                    height_m=height_m,
                    hit_pos_3d=None,
                    balance_score=bal,
                    velocity_xy=(vx, vy),
                    stride_phase=stride_acc,
                )

            if prev_pose is not None and clip != prev_clip:
                j_off = [_v_sub(prev_pose.joints[j], raw_pose.joints[j]) for j in range(24)]
                prev_rdir = _v_unit(_v_sub(prev_pose.racket_tip, prev_pose.racket_grip))
                raw_rdir = _v_unit(_v_sub(raw_pose.racket_tip, raw_pose.racket_grip))
                rdir_off = _v_sub(prev_rdir, raw_rdir)

            decay = math.exp(-omega * dt) * (1.0 + omega * dt)
            if active_win is not None and active_win.hit_pos_3d is not None:
                dist_to_imp = abs(t - active_win.t_impact)
                if dist_to_imp < 0.08:
                    decay *= _smoothstep(dist_to_imp / 0.08)

            j_off = [_v_scale(o, decay) for o in j_off]
            rdir_off = _v_scale(rdir_off, decay)

            blended_joints = [_v_add(raw_pose.joints[j], j_off[j]) for j in range(24)]
            blended_joints = enforce_skeleton_constraints(blended_joints, height_m, min_foot_z=0.015)

            dom_ha_idx = 22 if handedness == "left" else 23
            raw_rdir = _v_unit(_v_sub(raw_pose.racket_tip, raw_pose.racket_grip))
            blended_rdir = _v_unit(_v_add(raw_rdir, rdir_off), fallback=raw_rdir)
            r_grip = blended_joints[dom_ha_idx]
            r_tip = _v_add(r_grip, _v_scale(blended_rdir, RACKET_LENGTH_M))

            pose = SkeletonPose(
                joints=blended_joints,
                racket_grip=r_grip,
                racket_tip=r_tip,
                motion_clip=clip,
                handedness=handedness,
            )
            poses.append(pose)
            prev_pose = pose
            prev_clip = clip
            prev_t = t

        return poses

    def _synthesize_missing_frames(
        self,
        rally: Dict[str, Any],
        physics: Dict[str, Any],
        fps: int = 30,
    ) -> List[Dict[str, Any]]:
        """Fallback RK4 frame synthesizer if a compact replay JSON omits `frames`."""
        shots = rally.get("shots") or []
        if not shots:
            return []
        v_t = float(physics.get("terminal_velocity", 6.8))
        g = float(physics.get("gravity", 9.80665))
        k = g / (v_t * v_t)

        def rk4_pts(pos0: Sequence[float], vel0: Sequence[float], dur: float) -> List[Tuple[float, Vec3, float]]:
            x, y, z = float(pos0[0]), float(pos0[1]), float(pos0[2])
            vx, vy, vz = float(vel0[0]), float(vel0[1]), float(vel0[2])
            t = 0.0
            h_step = 0.004
            out = [(0.0, (x, y, z), math.sqrt(vx * vx + vy * vy + vz * vz))]
            max_t = max(dur, 0.05)
            while t < max_t - 1e-6:
                h = min(h_step, max_t - t)
                def acc(ax: float, ay: float, az: float) -> Vec3:
                    sp = math.sqrt(ax * ax + ay * ay + az * az)
                    return (-k * sp * ax, -k * sp * ay, -g - k * sp * az)
                a1 = acc(vx, vy, vz)
                v2 = (vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2])
                a2 = acc(*v2)
                v3 = (vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2])
                a3 = acc(*v3)
                v4 = (vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
                a4 = acc(*v4)
                x += (h / 6.0) * (vx + 2 * v2[0] + 2 * v3[0] + v4[0])
                y += (h / 6.0) * (vy + 2 * v2[1] + 2 * v3[1] + v4[1])
                z += (h / 6.0) * (vz + 2 * v2[2] + 2 * v3[2] + v4[2])
                vx += (h / 6.0) * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
                vy += (h / 6.0) * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
                vz += (h / 6.0) * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
                t += h
                if z < 0.0:
                    z = 0.0
                    out.append((t, (x, y, z), math.sqrt(vx * vx + vy * vy + vz * vz)))
                    break
                out.append((t, (x, y, z), math.sqrt(vx * vx + vy * vy + vz * vz)))
            return out

        segs = []
        for idx, s in enumerate(shots):
            nxt = shots[idx + 1] if idx + 1 < len(shots) else None
            t_start = float(s.get("hit_time", 0.0))
            dur = float(s.get("flight_duration_s", (float(nxt["hit_time"]) - t_start) if nxt else 0.85))
            a_start = s.get("player_A_pos") or [0.0, -3.1, 0.0]
            b_start = s.get("player_B_pos") or [0.0, 3.1, 0.0]
            a_end = (nxt.get("player_A_pos") if nxt else None) or rally.get("end_player_A_pos") or a_start
            b_end = (nxt.get("player_B_pos") if nxt else None) or rally.get("end_player_B_pos") or b_start
            segs.append({
                "t_start": t_start,
                "t_end": t_start + dur,
                "dur": max(dur, 1e-4),
                "shot_idx": idx,
                "pts": rk4_pts(s["hit_pos"], s["init_vel"], dur),
                "a_start": a_start,
                "a_end": a_end,
                "b_start": b_start,
                "b_end": b_end,
                "a_bal": float(s.get("player_A_balance", s.get("balance_score", 0.90))),
                "b_bal": float(s.get("player_B_balance", s.get("balance_score", 0.90))),
            })

        total_dur = float(rally.get("duration_sec") or segs[-1]["t_end"])
        n = max(2, int(math.ceil(total_dur * fps)) + 1)
        frames: List[Dict[str, Any]] = []
        si = 0
        for fi in range(n):
            t = min(fi / float(fps), total_dur)
            while si + 1 < len(segs) and t > segs[si]["t_end"]:
                si += 1
            seg = segs[si]
            t_loc = max(0.0, t - seg["t_start"])
            pts = seg["pts"]
            lo, hi = 0, len(pts) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if pts[mid][0] <= t_loc:
                    lo = mid
                else:
                    hi = mid
            p0, p1 = pts[lo], pts[hi]
            alpha = (t_loc - p0[0]) / max(p1[0] - p0[0], 1e-6)
            s_pos = _v_lerp(p0[1], p1[1], _clamp(alpha, 0.0, 1.0))
            s_spd = p0[2] + _clamp(alpha, 0.0, 1.0) * (p1[2] - p0[2])
            u = _smoothstep(t_loc / seg["dur"])
            ax = seg["a_start"][0] + u * (seg["a_end"][0] - seg["a_start"][0])
            ay = seg["a_start"][1] + u * (seg["a_end"][1] - seg["a_start"][1])
            bx = seg["b_start"][0] + u * (seg["b_end"][0] - seg["b_start"][0])
            by = seg["b_start"][1] + u * (seg["b_end"][1] - seg["b_start"][1])
            frames.append({
                "t": round(t, 4),
                "shot_idx": seg["shot_idx"],
                "shuttle": [round(c, 4) for c in s_pos],
                "speed_kmh": round(s_spd * 3.6, 1),
                "player_A": {"pos": [round(ax, 4), round(ay, 4), 0.0], "balance": round(seg["a_bal"], 3), "fatigue": 0.0},
                "player_B": {"pos": [round(bx, 4), round(by, 4), 0.0], "balance": round(seg["b_bal"], 3), "fatigue": 0.0},
            })
        return frames

    def attach_to_replay(self, replay: Dict[str, Any]) -> Dict[str, Any]:
        """Attach `skeleton_a` and `skeleton_b` to every frame of every rally in `replay`."""
        players = replay.get("players") or {}
        p_a = players.get("A") or {}
        p_b = players.get("B") or {}

        pid_a = str(p_a.get("player_id") or "lin_dan")
        pid_b = str(p_b.get("player_id") or "wang_shixian")

        hand_a = str(p_a.get("handedness") or DEFAULT_PLAYER_HANDEDNESS.get(pid_a, "left"))
        hand_b = str(p_b.get("handedness") or DEFAULT_PLAYER_HANDEDNESS.get(pid_b, "right"))

        height_a = float(p_a.get("height_m") or DEFAULT_PLAYER_HEIGHTS.get(pid_a, 1.78))
        height_b = float(p_b.get("height_m") or DEFAULT_PLAYER_HEIGHTS.get(pid_b, 1.68))

        physics = replay.get("physics") or {"terminal_velocity": 6.8, "gravity": 9.80665}
        fps = int(replay.get("fps") or 30)

        out = json.loads(json.dumps(replay))
        out["stage"] = 2
        out["skeleton_topology"] = {
            "format": "SMPL-24",
            "joint_names": list(JOINT_NAMES),
            "bone_edges": [list(edge) for edge in BONE_EDGES],
            "racket_length_m": RACKET_LENGTH_M,
        }
        if "players" in out:
            out["players"].setdefault("A", {})["height_m"] = height_a
            out["players"]["A"]["handedness"] = hand_a
            out["players"].setdefault("B", {})["height_m"] = height_b
            out["players"]["B"]["handedness"] = hand_b

        for rally in out.get("rallies") or []:
            if not rally.get("frames"):
                rally["frames"] = self._synthesize_missing_frames(rally, physics, fps=fps)

            seq_a = self.synthesize_player_sequence(rally, "A", "near", hand_a, height_a)
            seq_b = self.synthesize_player_sequence(rally, "B", "far", hand_b, height_b)

            for fr, pose_a, pose_b in zip(rally["frames"], seq_a, seq_b):
                fr["skeleton_a"] = pose_a.to_dict()
                fr["skeleton_b"] = pose_b.to_dict()

        return out


# ---------------------------------------------------------------------------
# 5. Verification & Self-Test Suite
# ---------------------------------------------------------------------------

def _point_to_segment_dist(pt: Vec3, seg_a: Vec3, seg_b: Vec3) -> float:
    ab = _v_sub(seg_b, seg_a)
    ab_len2 = _v_dot(ab, ab)
    if ab_len2 < 1e-12:
        return _v_norm(_v_sub(pt, seg_a))
    u = _clamp(_v_dot(_v_sub(pt, seg_a), ab) / ab_len2, 0.0, 1.0)
    closest = _v_add(seg_a, _v_scale(ab, u))
    return _v_norm(_v_sub(pt, closest))


def run_self_test() -> int:
    """Verify SMPL-24 topology, bone lengths, floor contact (feet z >= 0), and impact reach."""
    print("=== Stage-2 SMPL-24 Motion Library Self-Test ===")
    errors: List[str] = []

    if len(JOINT_NAMES) != 24:
        errors.append(f"Expected 24 JOINT_NAMES, got {len(JOINT_NAMES)}")
    if len(BONE_EDGES) != 23:
        errors.append(f"Expected 23 BONE_EDGES, got {len(BONE_EDGES)}")
    visited = {0}
    for p, c in BONE_EDGES:
        if p not in visited:
            errors.append(f"Edge ({p}, {c}) is not topologically ordered from root 0")
        visited.add(c)
    if len(visited) != 24:
        errors.append(f"Skeleton tree covers {len(visited)}/24 joints")

    max_bone_err_pct = 0.0
    min_foot_z_all = 1e9
    for hand, height, side in (("left", 1.78, "near"), ("right", 1.68, "far")):
        expected = canonical_bone_lengths(height)
        for clip in SEED_MOTION_TYPES:
            for phase in (0.0, 0.25, 0.5, 0.75, 1.0):
                hit_p = (0.35, -2.5 if side == "near" else 2.5, 2.75 if clip == "jump_smash" else 1.25)
                pose = synthesize_seed_pose(
                    motion_clip=clip,
                    phase=phase,
                    root_xy=(0.0, -2.8 if side == "near" else 2.8),
                    side=side,
                    handedness=hand,
                    height_m=height,
                    hit_pos_3d=hit_p,
                    balance_score=0.72,
                    velocity_xy=(1.5, 2.0),
                    stride_phase=phase * 6.28,
                )
                for edge in BONE_EDGES:
                    actual = _v_norm(_v_sub(pose.joints[edge[1]], pose.joints[edge[0]]))
                    rel_err = abs(actual - expected[edge]) / expected[edge] * 100.0
                    max_bone_err_pct = max(max_bone_err_pct, rel_err)
                for idx in (7, 8, 10, 11):
                    min_foot_z_all = min(min_foot_z_all, pose.joints[idx][2])

    try:
        try:
            from sim.engine.rally_simulator import RallySimulator
        except ImportError:
            root_dir = Path(__file__).resolve().parents[2]
            if str(root_dir) not in sys.path:
                sys.path.insert(0, str(root_dir))
            from sim.engine.rally_simulator import RallySimulator

        sim = RallySimulator(player_a="lin_dan_2012", player_b="wang_shixian_2014", seed=42, fps=30)
        replay = sim.simulate_match(target_points=3, max_rallies=2)
    except Exception:
        replay = {
            "schema_version": "1.0.0",
            "stage": 1,
            "fps": 30,
            "physics": {"terminal_velocity": 6.8, "gravity": 9.80665},
            "players": {
                "A": {"player_id": "lin_dan", "handedness": "left", "height_m": 1.78, "side": "near"},
                "B": {"player_id": "wang_shixian", "handedness": "right", "height_m": 1.68, "side": "far"},
            },
            "rallies": [{
                "rally_id": 1,
                "duration_sec": 2.4,
                "shots": [
                    {
                        "round": 1, "player": "A", "shot_type": "long_service",
                        "hit_time": 0.0, "flight_duration_s": 1.2,
                        "hit_pos": [0.3, -2.0, 1.1], "init_vel": [-1.0, 16.0, 18.0],
                        "balance_score": 0.95, "is_jump_stroke": False, "backhand": False,
                        "player_A_pos": [0.4, -2.2, 0.0], "player_B_pos": [-0.3, 2.8, 0.0],
                    },
                    {
                        "round": 2, "player": "B", "shot_type": "smash",
                        "hit_time": 1.2, "flight_duration_s": 0.7,
                        "hit_pos": [-0.6, 4.5, 2.68], "init_vel": [4.0, -35.0, -5.0],
                        "balance_score": 0.92, "is_jump_stroke": True, "backhand": False,
                        "player_A_pos": [0.0, -3.2, 0.0], "player_B_pos": [-0.45, 4.25, 0.0],
                    },
                ],
                "frames": [],
            }],
        }

    matcher = MotionMatcher()
    enriched = matcher.attach_to_replay(replay)

    exp_a = canonical_bone_lengths(enriched["players"]["A"]["height_m"])
    exp_b = canonical_bone_lengths(enriched["players"]["B"]["height_m"])

    total_frames = 0
    total_shots = 0
    reach_errors_m: List[float] = []
    clips_seen = set()

    for rally in enriched["rallies"]:
        frames = rally["frames"]
        total_frames += len(frames)
        for fr in frames:
            for sk_key, exp_map in (("skeleton_a", exp_a), ("skeleton_b", exp_b)):
                sk = fr[sk_key]
                clips_seen.add(sk["motion_clip"])
                pts = [tuple(p) for p in sk["joints"]]
                if len(pts) != 24:
                    errors.append(f"Frame t={fr['t']} {sk_key} has {len(pts)} joints != 24")
                for edge in BONE_EDGES:
                    actual = _v_norm(_v_sub(pts[edge[1]], pts[edge[0]]))
                    rel_err = abs(actual - exp_map[edge]) / exp_map[edge] * 100.0
                    max_bone_err_pct = max(max_bone_err_pct, rel_err)
                for idx in (7, 8, 10, 11):
                    min_foot_z_all = min(min_foot_z_all, pts[idx][2])

        for shot in rally["shots"]:
            total_shots += 1
            t_hit = float(shot["hit_time"])
            hp = tuple(float(c) for c in shot["hit_pos"])
            best_fr = min(frames, key=lambda f: abs(float(f["t"]) - t_hit))
            sk_key = "skeleton_a" if shot["player"] == "A" else "skeleton_b"
            sk = best_fr[sk_key]
            grip = tuple(float(c) for c in sk["racket_grip"])
            tip = tuple(float(c) for c in sk["racket_tip"])
            dist_m = _point_to_segment_dist(hp, grip, tip)
            reach_errors_m.append(dist_m)

    mean_reach_m = sum(reach_errors_m) / max(len(reach_errors_m), 1)
    max_reach_m = max(reach_errors_m, default=0.0)

    if max_bone_err_pct > 1.0:
        errors.append(f"Bone length error {max_bone_err_pct:.3f}% exceeds 1.0% threshold")
    if min_foot_z_all < 0.0:
        errors.append(f"Ground contact violation: min foot z = {min_foot_z_all:.4f} m < 0")
    if mean_reach_m > 0.25:
        errors.append(f"Mean impact reach error {mean_reach_m:.3f} m exceeds 0.25 m")

    print(f"Topology:          24 joints, 23 bone edges (SMPL-24 / GVHMR-compatible)")
    print(f"Seed motions:      {len(SEED_MOTION_TYPES)} clips ({', '.join(SEED_MOTION_TYPES)})")
    print(f"Rally frames:      {total_frames} frames across {len(enriched['rallies'])} rallies ({total_shots} shots)")
    print(f"Clips triggered:   {', '.join(sorted(clips_seen))}")
    print(f"Max bone error:    {max_bone_err_pct:.4f}% (limit <= 1.0%)")
    print(f"Min foot/ankle z:  {min_foot_z_all:.4f} m (limit >= 0.0 m)")
    print(f"Impact reach err:  mean={mean_reach_m:.3f} m, max={max_reach_m:.3f} m")

    if errors:
        print("SELF-TEST FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("SELF-TEST PASSED!")
    return 0


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-2 SMPL-24 3D Skeleton Motion Matching & Replay Enricher"
    )
    parser.add_argument(
        "--attach-to-replay",
        type=str,
        default=None,
        help="Input Stage-1 replay JSON path (from rally_simulator.py).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output Stage-2 replay JSON path with skeleton_a / skeleton_b frames.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run topology, bone-length, ground-contact, and impact-reach verification.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.attach_to_replay:
        in_path = Path(args.attach_to_replay)
        if not in_path.exists():
            print(f"Error: input replay not found: {in_path}", file=sys.stderr)
            return 1
        with in_path.open("r", encoding="utf-8") as fh:
            replay = json.load(fh)

        matcher = MotionMatcher()
        enriched = matcher.attach_to_replay(replay)

        out_path = Path(args.out) if args.out else in_path.with_name(f"{in_path.stem}_skeleton.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(enriched, indent=2) + "\n", encoding="utf-8")

        n_rallies = len(enriched.get("rallies") or [])
        n_frames = sum(len(r.get("frames") or []) for r in enriched.get("rallies") or [])
        print(f"Attached SMPL-24 skeletons to {n_rallies} rallies ({n_frames} frames) -> {out_path}")
        return 0

    build_arg_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
