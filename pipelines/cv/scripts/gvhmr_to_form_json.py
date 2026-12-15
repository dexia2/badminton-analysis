#!/usr/bin/env python3
"""3D Form Studio — GVHMR SMPL-24 to Studio-Normalized `form_studio.json` Converter.

Stdlib-only Python 3 CLI that converts GVHMR SMPL-24 3D joint sequences
(exported JSON or NPZ containing `(T, 24, 3)` world joints + FPS + impact frame)
into a studio-normalized `form_studio.json` bundle for `sim/viewer/form_studio.html`:
  - Centers root (pelvis, joint 0) horizontally at `(0, 0)` on the impact frame
  - Grounds feet at `z = 0` while preserving footwork displacement & jump height
  - Optionally aligns impact facing direction to `+Y` (`--align-facing`)
  - Computes dominant-hand badminton racket grip & tip if not supplied
  - Computes per-frame biomechanical telemetry:
      * `t_ms` (relative time from impact in ms)
      * `com_height_m` (weighted SMPL-24 Center of Mass height, m)
      * `torso_twist_deg` (horizontal shoulder-vs-hip axial twist, deg)
      * `dominant_elbow_deg` (racket-arm elbow interior angle, deg)
      * `lead_knee_deg` (lead/racket-side knee interior angle, deg)
  - Includes `--synthetic-test` using `sim/motion/smpl_motion_library.py` to
    generate and verify a multi-clip sample bundle (Lin Dan & Wang Shixian).

Usage:
  python3 pipelines/cv/scripts/gvhmr_to_form_json.py \\
      --input gvhmr_clip.npz --fps 30 --impact-frame 45 \\
      --player-id lin_dan --handedness left --category clear \\
      --out form_studio.json

  python3 pipelines/cv/scripts/gvhmr_to_form_json.py \\
      --manifest form_clips_manifest.json --gvhmr-dir gvhmr_outputs/ \\
      --out form_studio.json

  python3 pipelines/cv/scripts/gvhmr_to_form_json.py --synthetic-test
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

SCHEMA_VERSION = "1.0.0"

# Canonical SMPL-24 joint names (matching sim/motion/smpl_motion_library.py)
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

RACKET_LENGTH_M = 0.675

# Anthropometric CoM weights across SMPL-24 joints (sum = 1.0)
_COM_WEIGHTS: Tuple[Tuple[int, float], ...] = (
    (0, 0.26),   # pelvis
    (3, 0.14),   # spine1
    (6, 0.14),   # spine2
    (9, 0.10),   # spine3
    (12, 0.03),  # neck
    (15, 0.05),  # head
    (1, 0.04),   # left_hip
    (2, 0.04),   # right_hip
    (4, 0.04),   # left_knee
    (5, 0.04),   # right_knee
    (7, 0.02),   # left_ankle
    (8, 0.02),   # right_ankle
    (16, 0.02),  # left_shoulder
    (17, 0.02),  # right_shoulder
    (18, 0.01),  # left_elbow
    (19, 0.01),  # right_elbow
    (20, 0.01),  # left_wrist
    (21, 0.01),  # right_wrist
)

FOOT_GROUND_JOINTS: Tuple[int, ...] = (7, 8, 10, 11)

PLAYER_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "lin_dan": {
        "display_name": "林丹 (Lin Dan)",
        "short_name": "Lin Dan",
        "handedness": "left",
        "height_m": 1.78,
        "color": "#e63946",
        "era_label": "2012 London Peak",
    },
    "wang_shixian": {
        "display_name": "王適嫻 (Wang Shixian)",
        "short_name": "Wang Shixian",
        "handedness": "right",
        "height_m": 1.68,
        "color": "#00b4d8",
        "era_label": "2014 All England",
    },
    "an_seyoung": {
        "display_name": "安洗瑩 (An Se-young)",
        "short_name": "An Se-young",
        "handedness": "right",
        "height_m": 1.70,
        "color": "#2a9d8f",
        "era_label": "2024 Paris Olympics",
    },
}

CATEGORY_LABELS: Dict[str, str] = {
    "clear": "クリア (Clear)",
    "under_pressure": "追い込まれ (Under Pressure)",
    "smash_receive": "スマッシュレシーブ (Smash Receive)",
    "net_play": "ネットプレー (Net Play)",
    "jump_smash": "ジャンピングスマッシュ (Jump Smash)",
}

Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Pure-stdlib .npy / .npz reader (supports float32/float64 C-contiguous arrays)
# ---------------------------------------------------------------------------

def _read_npy_bytes(data: bytes) -> Tuple[Tuple[int, ...], List[float]]:
    bio = io.BytesIO(data)
    magic = bio.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError("Invalid NPY magic header")
    major, _minor = struct.unpack("<BB", bio.read(2))
    if major == 1:
        header_len = struct.unpack("<H", bio.read(2))[0]
    elif major in (2, 3):
        header_len = struct.unpack("<I", bio.read(4))[0]
    else:
        raise ValueError(f"Unsupported NPY version: {major}")
    header_str = bio.read(header_len).decode("latin1").strip()
    header = ast.literal_eval(header_str)
    descr = str(header["descr"])
    shape = tuple(int(d) for d in header["shape"])
    fortran_order = bool(header.get("fortran_order", False))
    if fortran_order:
        raise ValueError("Fortran-order NPY arrays are not supported; export C-contiguous.")

    endian = "<" if descr[0] in ("<", "|", "=") else ">"
    dtype_code = descr[1:]
    if dtype_code == "f4":
        fmt_char, itemsize = "f", 4
    elif dtype_code == "f8":
        fmt_char, itemsize = "d", 8
    elif dtype_code == "i4":
        fmt_char, itemsize = "i", 4
    elif dtype_code == "i8":
        fmt_char, itemsize = "q", 8
    else:
        raise ValueError(f"Unsupported NPY dtype: {descr}")

    total = 1
    for dim in shape:
        total *= dim
    raw_buf = bio.read(total * itemsize)
    if len(raw_buf) < total * itemsize:
        raise ValueError("Truncated NPY payload")
    values = list(struct.unpack(f"{endian}{total}{fmt_char}", raw_buf))
    return shape, values


def _reshape_joints_t243(shape: Tuple[int, ...], flat: Sequence[float]) -> List[List[Vec3]]:
    if len(shape) != 3 or shape[1] < 24 or shape[2] != 3:
        raise ValueError(f"Expected joint array shape (T, >=24, 3), got {shape}")
    t_len, j_len, _ = shape
    frames: List[List[Vec3]] = []
    stride_t = j_len * 3
    for t in range(t_len):
        base_t = t * stride_t
        joints: List[Vec3] = []
        for j in range(24):
            off = base_t + j * 3
            joints.append((float(flat[off]), float(flat[off + 1]), float(flat[off + 2])))
        frames.append(joints)
    return frames


def load_gvhmr_sequence(path: Path) -> Dict[str, Any]:
    """Load GVHMR SMPL-24 joints from `.json` or `.npz` without external dependencies."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        raw_joints = (
            obj.get("joints_3d")
            or obj.get("joints")
            or obj.get("smpl_joints_3d")
            or obj.get("world_joints")
        )
        if not isinstance(raw_joints, list) or not raw_joints:
            raise ValueError(f"No (T, 24, 3) joints array found in {path}")
        frames: List[List[Vec3]] = []
        for frame in raw_joints:
            if len(frame) < 24:
                raise ValueError(f"Frame has {len(frame)} joints; expected >= 24")
            frames.append([(float(p[0]), float(p[1]), float(p[2])) for p in frame[:24]])
        return {
            "joints": frames,
            "fps": float(obj.get("fps", 30.0)),
            "impact_frame": obj.get("impact_frame"),
            "coord_system": obj.get("coord_system"),
            "racket_grips": obj.get("racket_grips"),
            "racket_tips": obj.get("racket_tips"),
            "meta": obj.get("meta") or {},
        }

    if suffix == ".npz":
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            joint_key = None
            for cand in (
                "joints_world.npy",  # Dachengquan gvhmr_to_joints.py common format (y-up)
                "joints_3d.npy",
                "joints.npy",
                "smpl_joints_3d.npy",
                "world_joints.npy",
                "pred_joints_global.npy",
            ):
                if cand in names:
                    joint_key = cand
                    break
            if joint_key is None:
                raise ValueError(f"No recognized joints .npy found in {path}: {sorted(names)}")
            shape, vals = _read_npy_bytes(zf.read(joint_key))
            frames = _reshape_joints_t243(shape, vals)

            fps = 30.0
            if "fps.npy" in names:
                _, fps_vals = _read_npy_bytes(zf.read("fps.npy"))
                if fps_vals:
                    fps = float(fps_vals[0])

            impact_frame = None
            if "impact_frame.npy" in names:
                _, imp_vals = _read_npy_bytes(zf.read("impact_frame.npy"))
                if imp_vals:
                    impact_frame = int(round(imp_vals[0]))

            return {
                "joints": frames,
                "fps": fps,
                "impact_frame": impact_frame,
                "coord_system": None,
                "racket_grips": None,
                "racket_tips": None,
                "meta": {},
            }

    raise ValueError(f"Unsupported input format '{suffix}'; expected .json or .npz")


# ---------------------------------------------------------------------------
# 3D Math, Studio Normalization & Biomechanical Telemetry
# ---------------------------------------------------------------------------

def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_unit(a: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    n = _v_norm(a)
    if n < 1e-9:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def _angle_deg_3pt(a: Vec3, b: Vec3, c: Vec3) -> float:
    """Interior angle in degrees at vertex `b` formed by segments b->a and b->c."""
    u = _v_unit(_v_sub(a, b), fallback=(1.0, 0.0, 0.0))
    v = _v_unit(_v_sub(c, b), fallback=(-1.0, 0.0, 0.0))
    cos_a = max(-1.0, min(1.0, _v_dot(u, v)))
    return math.degrees(math.acos(cos_a))


def _convert_y_up_to_z_up(p: Vec3) -> Vec3:
    """Convert GVHMR Y-up world coordinates (x, y_up, z_fwd) to BWF Z-up (x, -z, y)."""
    return (p[0], -p[2], p[1])


def _rot_z(p: Vec3, yaw_rad: float) -> Vec3:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def _compute_com_height(joints: Sequence[Vec3]) -> float:
    z_sum = 0.0
    w_sum = 0.0
    for idx, w in _COM_WEIGHTS:
        z_sum += joints[idx][2] * w
        w_sum += w
    return max(0.0, z_sum / w_sum) if w_sum > 0 else 0.0


def _compute_torso_twist_deg(joints: Sequence[Vec3]) -> float:
    """Signed axial twist (deg) of shoulder axis relative to hip axis in XY plane."""
    hx = joints[2][0] - joints[1][0]
    hy = joints[2][1] - joints[1][1]
    sx = joints[17][0] - joints[16][0]
    sy = joints[17][1] - joints[16][1]

    if (hx * hx + hy * hy) < 1e-8 or (sx * sx + sy * sy) < 1e-8:
        return 0.0
    hip_ang = math.atan2(hy, hx)
    sh_ang = math.atan2(sy, sx)
    diff = sh_ang - hip_ang
    while diff > math.pi:
        diff -= 2.0 * math.pi
    while diff < -math.pi:
        diff += 2.0 * math.pi
    return math.degrees(diff)


def _compute_racket_segment(joints: Sequence[Vec3], handedness: str) -> Tuple[Vec3, Vec3]:
    """Derive badminton racket grip and tip from dominant wrist -> hand vector."""
    if handedness == "left":
        wrist_idx, hand_idx, elbow_idx = 20, 22, 18
    else:
        wrist_idx, hand_idx, elbow_idx = 21, 23, 19
    grip = joints[hand_idx]
    hand_vec = _v_sub(joints[hand_idx], joints[wrist_idx])
    if _v_norm(hand_vec) < 0.02:
        hand_vec = _v_sub(joints[hand_idx], joints[elbow_idx])
    direction = _v_unit(hand_vec, fallback=(0.0, 0.3, 0.95))
    tip = _v_add(grip, _v_scale(direction, RACKET_LENGTH_M))
    return grip, tip


def normalize_sequence_to_studio_clip(
    joints_seq: Sequence[Sequence[Vec3]],
    fps: float,
    impact_frame: int,
    clip_id: str,
    player_id: str = "lin_dan",
    category: str = "clear",
    handedness: Optional[str] = None,
    source_type: str = "gvhmr_real",
    coord_system: str = "z_up",
    align_facing: bool = False,
    racket_grips: Optional[Sequence[Vec3]] = None,
    racket_tips: Optional[Sequence[Vec3]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    round_digits: int = 4,
) -> Dict[str, Any]:
    """Normalize a `(T, 24, 3)` SMPL-24 sequence into a Form Studio clip dict."""
    num_frames = len(joints_seq)
    if num_frames == 0:
        raise ValueError("Empty joint sequence")

    imp_idx = max(0, min(num_frames - 1, int(impact_frame)))
    p_info = PLAYER_DEFAULTS.get(player_id, {})
    hand = (handedness or p_info.get("handedness") or "right").lower()

    work_frames: List[List[Vec3]] = []
    work_grips: Optional[List[Vec3]] = None
    work_tips: Optional[List[Vec3]] = None

    if coord_system == "y_up":
        for fr in joints_seq:
            work_frames.append([_convert_y_up_to_z_up(p) for p in fr])
        if racket_grips and racket_tips:
            work_grips = [_convert_y_up_to_z_up(p) for p in racket_grips]
            work_tips = [_convert_y_up_to_z_up(p) for p in racket_tips]
    else:
        for fr in joints_seq:
            work_frames.append([(float(p[0]), float(p[1]), float(p[2])) for p in fr])
        if racket_grips and racket_tips:
            work_grips = [(float(p[0]), float(p[1]), float(p[2])) for p in racket_grips]
            work_tips = [(float(p[0]), float(p[1]), float(p[2])) for p in racket_tips]

    # Center root (pelvis, joint 0) horizontally at (0, 0) on the impact frame
    imp_pelvis = work_frames[imp_idx][0]
    cx, cy = imp_pelvis[0], imp_pelvis[1]

    yaw_corr = 0.0
    if align_facing:
        l_hip = work_frames[imp_idx][1]
        r_hip = work_frames[imp_idx][2]
        rx = r_hip[0] - l_hip[0]
        ry = r_hip[1] - l_hip[1]
        if rx * rx + ry * ry > 1e-6:
            yaw_corr = -math.atan2(ry, rx)

    # Ground plane estimation: 5th percentile of per-frame minimum foot/ankle Z
    frame_min_z = [min(fr[j][2] for j in FOOT_GROUND_JOINTS) for fr in work_frames]
    sorted_z = sorted(frame_min_z)
    p05_idx = max(0, min(len(sorted_z) - 1, int(0.05 * (len(sorted_z) - 1))))
    z_floor = sorted_z[p05_idx]

    frames_out: List[Dict[str, Any]] = []
    com_heights: List[float] = []
    twist_vals: List[float] = []
    elbow_vals: List[float] = []
    knee_vals: List[float] = []
    max_xy_disp = 0.0

    for f_idx, fr in enumerate(work_frames):
        norm_joints: List[Vec3] = []
        for p in fr:
            shifted = (p[0] - cx, p[1] - cy, p[2] - z_floor)
            if abs(yaw_corr) > 1e-6:
                shifted = _rot_z(shifted, yaw_corr)
            norm_joints.append(shifted)

        min_foot_z = min(norm_joints[j][2] for j in FOOT_GROUND_JOINTS)
        if min_foot_z < 0.0:
            lift = -min_foot_z
            norm_joints = [(p[0], p[1], p[2] + lift) for p in norm_joints]
        else:
            lift = 0.0

        if work_grips is not None and work_tips is not None and f_idx < len(work_grips):
            g0 = (work_grips[f_idx][0] - cx, work_grips[f_idx][1] - cy, work_grips[f_idx][2] - z_floor + lift)
            t0 = (work_tips[f_idx][0] - cx, work_tips[f_idx][1] - cy, work_tips[f_idx][2] - z_floor + lift)
            if abs(yaw_corr) > 1e-6:
                g0 = _rot_z(g0, yaw_corr)
                t0 = _rot_z(t0, yaw_corr)
            grip, tip = g0, t0
        else:
            grip, tip = _compute_racket_segment(norm_joints, hand)

        t_ms = round((f_idx - imp_idx) / fps * 1000.0, 1)
        com_h = _compute_com_height(norm_joints)
        twist_deg = _compute_torso_twist_deg(norm_joints)
        if hand == "left":
            dom_elbow_deg = _angle_deg_3pt(norm_joints[16], norm_joints[18], norm_joints[20])
            lead_knee_deg = _angle_deg_3pt(norm_joints[1], norm_joints[4], norm_joints[7])
        else:
            dom_elbow_deg = _angle_deg_3pt(norm_joints[17], norm_joints[19], norm_joints[21])
            lead_knee_deg = _angle_deg_3pt(norm_joints[2], norm_joints[5], norm_joints[8])

        pel = norm_joints[0]
        disp = math.hypot(pel[0], pel[1])
        if disp > max_xy_disp:
            max_xy_disp = disp

        com_heights.append(com_h)
        twist_vals.append(twist_deg)
        elbow_vals.append(dom_elbow_deg)
        knee_vals.append(lead_knee_deg)

        def _r3(v: Vec3) -> List[float]:
            return [round(v[0], round_digits), round(v[1], round_digits), round(v[2], round_digits)]

        frames_out.append({
            "frame": f_idx,
            "t_ms": t_ms,
            "joints": [_r3(p) for p in norm_joints],
            "racket_grip": _r3(grip),
            "racket_tip": _r3(tip),
            "telemetry": {
                "com_height_m": round(com_h, 3),
                "torso_twist_deg": round(twist_deg, 1),
                "dominant_elbow_deg": round(dom_elbow_deg, 1),
                "lead_knee_deg": round(lead_knee_deg, 1),
                "left_foot_grounded": norm_joints[10][2] <= 0.065 or norm_joints[7][2] <= 0.11,
                "right_foot_grounded": norm_joints[11][2] <= 0.065 or norm_joints[8][2] <= 0.11,
            },
        })

    impact_tel = frames_out[imp_idx]["telemetry"]
    clip_dict: Dict[str, Any] = {
        "clip_id": clip_id,
        "player_id": player_id,
        "display_name": p_info.get("display_name", player_id),
        "short_name": p_info.get("short_name", player_id),
        "handedness": hand,
        "color": p_info.get("color", "#38bdf8"),
        "era_label": p_info.get("era_label", ""),
        "category": category,
        "category_label": CATEGORY_LABELS.get(category, category),
        "source_type": source_type,
        "fps": round(fps, 3),
        "num_frames": num_frames,
        "impact_frame": imp_idx,
        "duration_sec": round((num_frames - 1) / fps, 3) if num_frames > 1 else 0.0,
        "summary": {
            "impact_com_height_m": impact_tel["com_height_m"],
            "peak_com_height_m": round(max(com_heights), 3),
            "min_com_height_m": round(min(com_heights), 3),
            "max_abs_torso_twist_deg": round(max(abs(v) for v in twist_vals), 1),
            "impact_torso_twist_deg": impact_tel["torso_twist_deg"],
            "impact_dominant_elbow_deg": impact_tel["dominant_elbow_deg"],
            "impact_lead_knee_deg": impact_tel["lead_knee_deg"],
            "max_footwork_radius_m": round(max_xy_disp, 3),
        },
        "frames": frames_out,
    }
    if extra_meta:
        clip_dict["meta"] = extra_meta
    return clip_dict


def build_studio_bundle(clips: Sequence[Dict[str, Any]], title: str = "3D Form Studio Bundle") -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "format": "badminton_form_studio_v1",
        "title": title,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "joint_names": list(JOINT_NAMES),
        "coordinate_system": "bwf_z_up_studio_centered",
        "clips": list(clips),
    }


def _import_smpl_motion_library() -> Any:
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from sim.motion import smpl_motion_library  # type: ignore
    return smpl_motion_library


def generate_seed_sample_bundle(fps: float = 30.0, num_frames: int = 61, round_digits: int = 3) -> Dict[str, Any]:
    """Generate a verified 6-clip sample bundle (Lin Dan & Wang Shixian x 3 categories)."""
    lib = _import_smpl_motion_library()
    impact_frame = num_frames // 2

    specs = [
        (
            "lin_dan_clear_seed", "lin_dan", "clear", "overhead_clear_drop",
            0.94, (-0.32, 0.28, 2.68), (0.35, 0.65), (0.12, 0.48),
        ),
        (
            "lin_dan_under_pressure_seed", "lin_dan", "under_pressure", "backhand_lunge",
            0.34, (0.68, -0.35, 1.02), (-0.58, 0.52), (-0.30, 0.45),
        ),
        (
            "lin_dan_smash_receive_seed", "lin_dan", "smash_receive", "defensive_block",
            0.68, (-0.42, 0.44, 0.92), (0.18, 0.25), (0.05, 0.20),
        ),
        (
            "wang_shixian_clear_seed", "wang_shixian", "clear", "overhead_clear_drop",
            0.96, (0.28, 0.30, 2.48), (-0.32, 0.60), (-0.10, 0.44),
        ),
        (
            "wang_shixian_under_pressure_seed", "wang_shixian", "under_pressure", "backhand_lunge",
            0.38, (-0.62, -0.30, 0.96), (0.55, 0.48), (0.26, 0.40),
        ),
        (
            "wang_shixian_smash_receive_seed", "wang_shixian", "smash_receive", "defensive_block",
            0.74, (0.38, 0.42, 0.88), (-0.16, 0.22), (-0.04, 0.18),
        ),
    ]

    clips: List[Dict[str, Any]] = []
    for clip_id, player_id, category, motion_clip, bal, hit_rel, app_xy, rec_xy in specs:
        p_info = PLAYER_DEFAULTS[player_id]
        handedness = p_info["handedness"]
        height_m = p_info["height_m"]

        joints_seq: List[List[Vec3]] = []
        grips_seq: List[Vec3] = []
        tips_seq: List[Vec3] = []

        for f in range(num_frames):
            phase = f / float(num_frames - 1)
            base_x, base_y = 0.0, -3.5
            if phase <= 0.5:
                u = phase / 0.5
                s = u * u * (3.0 - 2.0 * u)
                rx = base_x + app_xy[0] * (1.0 - s)
                ry = base_y + app_xy[1] * (1.0 - s)
            else:
                u = (phase - 0.5) / 0.5
                s = u * u * (3.0 - 2.0 * u)
                rx = base_x + rec_xy[0] * s
                ry = base_y + rec_xy[1] * s

            hit_world = (base_x + hit_rel[0], base_y + hit_rel[1], hit_rel[2])
            pose = lib.synthesize_seed_pose(
                motion_clip=motion_clip,
                phase=phase,
                root_xy=(rx, ry),
                side="near",
                handedness=handedness,
                height_m=height_m,
                hit_pos_3d=hit_world,
                balance_score=bal,
            )
            joints_seq.append(list(pose.joints))
            grips_seq.append(pose.racket_grip)
            tips_seq.append(pose.racket_tip)

        clip = normalize_sequence_to_studio_clip(
            joints_seq=joints_seq,
            fps=fps,
            impact_frame=impact_frame,
            clip_id=clip_id,
            player_id=player_id,
            category=category,
            handedness=handedness,
            source_type="seed_sample",
            coord_system="z_up",
            align_facing=False,
            racket_grips=grips_seq,
            racket_tips=tips_seq,
            extra_meta={
                "seed_motion_clip": motion_clip,
                "balance_score": bal,
            },
            round_digits=round_digits,
        )
        clips.append(clip)

    return build_studio_bundle(
        clips,
        title="Lin Dan vs Wang Shixian — 3D Form Studio Seed Bundle",
    )


def run_synthetic_test(out_path: Optional[Path] = None) -> int:
    """Generate and validate a multi-clip form_studio.json bundle using smpl_motion_library."""
    bundle = generate_seed_sample_bundle(fps=30.0, num_frames=61, round_digits=3)
    assert len(bundle["clips"]) == 6, f"Expected 6 clips, got {len(bundle['clips'])}"

    for clip in bundle["clips"]:
        imp_idx = clip["impact_frame"]
        imp_frame = clip["frames"][imp_idx]
        pelvis = imp_frame["joints"][0]
        assert abs(pelvis[0]) < 1e-3 and abs(pelvis[1]) < 1e-3, (
            f"{clip['clip_id']}: impact pelvis not centered at (0,0): {pelvis}"
        )
        assert imp_frame["t_ms"] == 0.0, f"{clip['clip_id']}: impact t_ms != 0.0"

        min_foot_z = min(
            min(fr["joints"][j][2] for j in FOOT_GROUND_JOINTS)
            for fr in clip["frames"]
        )
        assert -1e-3 <= min_foot_z <= 0.03, (
            f"{clip['clip_id']}: feet not grounded at z=0 (min_foot_z={min_foot_z})"
        )

        for fr in clip["frames"]:
            tel = fr["telemetry"]
            assert 0.35 <= tel["com_height_m"] <= 1.65, f"Out-of-range CoM: {tel['com_height_m']}"
            assert -180.0 <= tel["torso_twist_deg"] <= 180.0
            assert 10.0 <= tel["dominant_elbow_deg"] <= 180.0
            assert 15.0 <= tel["lead_knee_deg"] <= 180.0

    with tempfile.TemporaryDirectory(prefix="gvhmr_npz_test_") as tmp_dir:
        tmp = Path(tmp_dir)
        test_npz = tmp / "sample.npz"
        sample_clip = bundle["clips"][0]
        t_len = len(sample_clip["frames"])
        flat_vals: List[float] = []
        for fr in sample_clip["frames"]:
            for pt in fr["joints"]:
                flat_vals.extend(pt)
        header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({t_len}, 24, 3), }}"
        header_bytes = header_dict.encode("latin1")
        pad = (16 - ((10 + len(header_bytes) + 1) % 16)) % 16
        header_padded = header_bytes + (b" " * pad) + b"\n"
        npy_joints = (
            b"\x93NUMPY\x01\x00"
            + struct.pack("<H", len(header_padded))
            + header_padded
            + struct.pack(f"<{len(flat_vals)}f", *flat_vals)
        )
        with zipfile.ZipFile(test_npz, "w") as zf:
            zf.writestr("joints_3d.npy", npy_joints)
        loaded = load_gvhmr_sequence(test_npz)
        assert len(loaded["joints"]) == t_len and len(loaded["joints"][0]) == 24

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    print(
        f"[PASS] gvhmr_to_form_json synthetic test: {len(bundle['clips'])} clips verified "
        f"(root centered at impact, feet grounded at z=0, biomechanics + NPZ loader OK)."
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert GVHMR SMPL-24 3D joint sequences (JSON/NPZ) into studio-normalized form_studio.json."
    )
    p.add_argument("--input", type=Path, help="Single GVHMR JSON or NPZ file with (T, 24, 3) world joints")
    p.add_argument("--manifest", type=Path, help="Batch mode: form_clips_manifest.json")
    p.add_argument("--gvhmr-dir", type=Path, help="Batch mode: directory containing <clip_id>.npz or <clip_id>.json")
    p.add_argument("--out", type=Path, default=Path("form_studio.json"), help="Output form_studio.json path")
    p.add_argument("--fps", type=float, default=None, help="Override FPS (default: read from file or 30.0)")
    p.add_argument("--impact-frame", type=int, default=None, help="Override impact frame index")
    p.add_argument("--clip-id", type=str, default=None, help="Clip identifier for single-file mode")
    p.add_argument("--player-id", type=str, default="lin_dan", help="Player ID (e.g., lin_dan, wang_shixian)")
    p.add_argument("--handedness", type=str, default=None, choices=("left", "right"), help="Player handedness")
    p.add_argument("--category", type=str, default="clear", help="Movement category")
    p.add_argument("--source-type", type=str, default="gvhmr_real", choices=("gvhmr_real", "seed_sample"))
    p.add_argument("--coord-system", type=str, default="z_up", choices=("z_up", "y_up"), help="Input coordinate system")
    p.add_argument("--align-facing", action="store_true", help="Rotate clip yaw so player faces +Y at impact")
    p.add_argument("--synthetic-test", action="store_true", help="Run built-in synthetic test using smpl_motion_library")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.synthetic_test:
        out_p = args.out if "--out" in (argv or sys.argv[1:]) else None
        return run_synthetic_test(out_path=out_p)

    clips: List[Dict[str, Any]] = []

    if args.manifest and args.gvhmr_dir:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        for entry in manifest.get("clips") or []:
            cid = entry["clip_id"]
            src = None
            for ext in (".npz", ".json"):
                cand = args.gvhmr_dir / f"{cid}{ext}"
                if cand.exists():
                    src = cand
                    break
            if src is None:
                continue
            seq = load_gvhmr_sequence(src)
            fps = float(args.fps or seq["fps"] or 30.0)
            # top-level impact_offset_sec is rewritten by form_clips_main_view.py when a clip is trimmed
            imp_offset = float(
                entry.get("impact_offset_sec")
                or (entry.get("gvhmr_ready") or {}).get("impact_offset_sec", 1.5)
            )
            imp_frame = (
                seq["impact_frame"]
                if seq["impact_frame"] is not None
                else int(entry["impact_frame_in_clip"])  # image-matched (verify_clip_impact_frames.py)
                if entry.get("impact_frame_in_clip") is not None
                else int(round(imp_offset * fps))
            )
            clips.append(
                normalize_sequence_to_studio_clip(
                    joints_seq=seq["joints"],
                    fps=fps,
                    impact_frame=imp_frame,
                    clip_id=cid,
                    player_id=str(entry.get("player_id") or args.player_id),
                    category=str(entry.get("category") or args.category),
                    handedness=entry.get("handedness"),
                    source_type=args.source_type,
                    coord_system=seq["coord_system"] or args.coord_system,
                    align_facing=args.align_facing,
                    racket_grips=seq["racket_grips"],
                    racket_tips=seq["racket_tips"],
                    extra_meta={
                        "match_id": entry.get("match_id"),
                        "rally_id": entry.get("rally_id"),
                        "era_tags": entry.get("era_tags"),
                    },
                )
            )
    elif args.input:
        seq = load_gvhmr_sequence(args.input)
        fps = float(args.fps or seq["fps"] or 30.0)
        imp_frame = (
            args.impact_frame
            if args.impact_frame is not None
            else (seq["impact_frame"] if seq["impact_frame"] is not None else len(seq["joints"]) // 2)
        )
        clips.append(
            normalize_sequence_to_studio_clip(
                joints_seq=seq["joints"],
                fps=fps,
                impact_frame=imp_frame,
                clip_id=args.clip_id or args.input.stem,
                player_id=args.player_id,
                category=args.category,
                handedness=args.handedness,
                source_type=args.source_type,
                coord_system=seq["coord_system"] or args.coord_system,
                align_facing=args.align_facing,
                racket_grips=seq["racket_grips"],
                racket_tips=seq["racket_tips"],
                extra_meta=seq["meta"],
            )
        )
    else:
        print("error: provide --input or (--manifest and --gvhmr-dir), or --synthetic-test", file=sys.stderr)
        return 2

    bundle = build_studio_bundle(clips)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.out} ({len(clips)} studio-normalized clip(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
