#!/usr/bin/env python3
"""3D Form Studio — Shadow-Swing ("素振り") Clip Candidate Extractor.

Stdlib-only Python 3 CLI that reads `shuttleset_3d.jsonl` (conforming to
`docs/schema/shuttleset_3d_schema.json`) and an optional `rallies.json`,
categorizes strokes into 5 biomechanical movement categories:
  - clear
  - under_pressure
  - smash_receive
  - net_play
  - jump_smash

Ranks candidates prioritizing:
  1. Near-court visibility (`y < 0` or `player_side == "near"`, closest to
     the broadcast camera for highest-resolution GVHMR 3D pose recovery)
  2. High tracking, physics, and pose quality (QA status, low anomaly_score,
     high pose_confidence / stroke_type_confidence, low drag_residual_m,
     absence of severe occlusion/blur/camera-cut flags)

Selects top-N per category (default 10), writes `form_clips_manifest.json`
with `impact_sec`, `start_sec = max(0, impact_sec - 1.5)`,
`end_sec = impact_sec + 1.5`, and player/era/category metadata ready for
targeted Colab GVHMR runs. Optionally trims short MP4 clips via `ffmpeg`
(`--cut-clips`).

Usage:
  python3 pipelines/cv/scripts/extract_form_clips.py \\
      --jsonl data/shuttleset_3d.jsonl \\
      --rallies data/rallies.json \\
      --out form_clips_manifest.json \\
      --top-n 10

  python3 pipelines/cv/scripts/extract_form_clips.py --synthetic-test
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"

MOVEMENT_CATEGORIES: Tuple[str, ...] = (
    "clear",
    "under_pressure",
    "smash_receive",
    "net_play",
    "jump_smash",
)

CATEGORY_LABELS_JA: Dict[str, str] = {
    "clear": "クリア",
    "under_pressure": "追い込まれ",
    "smash_receive": "スマッシュレシーブ",
    "net_play": "ネットプレー",
    "jump_smash": "ジャンピングスマッシュ",
}

# schema source_dataset for the players studied in this repo (others: custom_other)
CUSTOM_DATASET: Dict[str, str] = {
    "lin_dan": "custom_lin_dan",
    "wang_shixian": "custom_wang_shixian",
    "an_seyoung": "custom_an_seyoung",
}

DEFAULT_HANDEDNESS: Dict[str, str] = {
    "lin_dan": "left",
    "wang_shixian": "right",
    "an_seyoung": "right",
    "lee_chong_wei": "right",
    "chen_long": "right",
    "viktor_axelsen": "right",
    "kento_momota": "left",
}

PENALTY_QA_FLAGS: Dict[str, float] = {
    "camera_cut_mid_rally": 0.45,
    "motion_blur_severe": 0.30,
    "player_id_swap_suspected": 0.35,
    "low_smpl_confidence": 0.25,
    "homography_drift": 0.15,
    "hit_frame_uncertain": 0.15,
    "shuttle_occluded": 0.10,
    "high_drag_residual": 0.08,
    "stroke_type_high_entropy": 0.08,
}

NET_STROKE_TYPES = frozenset({
    "net_shot",
    "cross_court_net_shot",
    "return_net",
    "push",
    "rush",
})

SMASH_RECEIVE_STROKE_TYPES = frozenset({
    "block",
    "defensive_return_drive",
    "defensive_return_lob",
})

SMASH_STROKE_TYPES = frozenset({
    "smash",
    "wrist_smash",
})


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _extract_player_pos(record: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    kin = record.get("player_kinematics_3d") or {}
    com = kin.get("com_pos_3d")
    if isinstance(com, (list, tuple)) and len(com) >= 3:
        x, y, z = _safe_float(com[0]), _safe_float(com[1]), _safe_float(com[2])
        if x is not None and y is not None and z is not None:
            return (x, y, z)
    phys = record.get("shuttle_physics_3d") or {}
    hit = phys.get("hit_pos_3d")
    if isinstance(hit, (list, tuple)) and len(hit) >= 3:
        x, y, z = _safe_float(hit[0]), _safe_float(hit[1]), _safe_float(hit[2])
        if x is not None and y is not None and z is not None:
            return (x, y, z)
    return None


def _extract_hit_pos(record: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    phys = record.get("shuttle_physics_3d") or {}
    hit = phys.get("hit_pos_3d")
    if isinstance(hit, (list, tuple)) and len(hit) >= 3:
        x, y, z = _safe_float(hit[0]), _safe_float(hit[1]), _safe_float(hit[2])
        if x is not None and y is not None and z is not None:
            return (x, y, z)
    return None


def _is_near_court(record: Dict[str, Any], pos: Optional[Tuple[float, float, float]]) -> Tuple[bool, float]:
    """Return (is_near, y_coord). Near court is y < 0 (closest to broadcast camera)."""
    if pos is not None:
        return (pos[1] < 0.0, pos[1])
    side = record.get("player_side")
    if side == "near":
        return (True, -3.3)
    if side == "far":
        return (False, 3.3)
    return (False, 0.0)


def classify_movement_category(
    record: Dict[str, Any],
    prev_record: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Map a ShuttleSet-3D stroke record into one of the 5 Form Studio categories.

    Priority order ensures each stroke goes to its most biomechanically
    distinct movement class:
      1. jump_smash
      2. smash_receive
      3. under_pressure
      4. clear
      5. net_play
    """
    stroke_type = str(record.get("stroke_type") or "unknown").strip().lower()
    if stroke_type in ("short_service", "long_service", "unknown"):
        return None

    kin = record.get("player_kinematics_3d") or {}
    balance = _safe_float(kin.get("balance_score"))
    is_jump = kin.get("is_jump_stroke")
    backhand = bool(record.get("backhand"))
    hit_pos = _extract_hit_pos(record)
    player_pos = _extract_player_pos(record)
    hit_z = hit_pos[2] if hit_pos is not None else None
    abs_y = abs(player_pos[1]) if player_pos is not None else None

    prev_stroke = (
        str(prev_record.get("stroke_type") or "").strip().lower()
        if prev_record is not None
        else ""
    )
    prev_same_rally = (
        prev_record is not None
        and prev_record.get("match_id") == record.get("match_id")
        and prev_record.get("set_id") == record.get("set_id")
        and prev_record.get("rally_id") == record.get("rally_id")
    )

    # 1. Jump Smash
    if stroke_type in SMASH_STROKE_TYPES:
        if is_jump is True or (hit_z is not None and hit_z >= 2.50):
            return "jump_smash"

    # 2. Smash Receive (explicit defensive return or direct response to opponent smash)
    if stroke_type in SMASH_RECEIVE_STROKE_TYPES:
        if prev_same_rally and prev_stroke in SMASH_STROKE_TYPES:
            return "smash_receive"
        if stroke_type in ("block", "defensive_return_drive"):
            return "smash_receive"
        if balance is None or balance > 0.42:
            return "smash_receive"
        return "under_pressure"

    if prev_same_rally and prev_stroke in SMASH_STROKE_TYPES and stroke_type in ("lob", "drive", "passive_drop"):
        return "smash_receive"

    # 3. Under Pressure (low balance, passive drop, or deep backhand scramble)
    if stroke_type == "passive_drop":
        return "under_pressure"
    if balance is not None and balance <= 0.48:
        return "under_pressure"
    if backhand and abs_y is not None and abs_y >= 3.6 and (balance is None or balance <= 0.65):
        return "under_pressure"

    # 4. Clear
    if stroke_type == "clear":
        return "clear"

    # 5. Net Play
    if stroke_type in NET_STROKE_TYPES:
        if abs_y is None or abs_y <= 3.2:
            return "net_play"

    return None


def compute_candidate_score(record: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """Score a stroke candidate in [0, 100], prioritizing near-court & pose quality."""
    qa = record.get("qa_flags") or {}
    review_status = str(qa.get("review_status") or "auto_accepted")
    flags = list(qa.get("flags") or [])
    if review_status == "rejected" or "excluded_from_training" in flags:
        return (-1.0, {"excluded": True})

    pos = _extract_player_pos(record)
    is_near, y_coord = _is_near_court(record, pos)

    # 1. Camera proximity score (max 45 pts): near-court (y < 0) strongly favored
    if is_near:
        closeness = min(1.0, max(0.0, (-y_coord) / 6.7))
        near_score = 35.0 + 10.0 * closeness
    else:
        closeness = min(1.0, max(0.0, (6.7 - max(0.0, y_coord)) / 6.7))
        near_score = 10.0 + 6.0 * closeness

    # 2. Pose & tracking quality score (max 35 pts)
    kin = record.get("player_kinematics_3d") or {}
    smpl_ref = kin.get("smpl_frame_ref") or {}
    pose_conf = _safe_float(smpl_ref.get("pose_confidence"), 0.75)
    stroke_conf = _safe_float(record.get("stroke_type_confidence"), 0.80)
    anomaly = _safe_float(qa.get("anomaly_score"), 0.20)

    phys = record.get("shuttle_physics_3d") or {}
    drag_res = _safe_float(phys.get("drag_residual_m"), 0.15)
    drag_quality = max(0.0, 1.0 - min(drag_res, 1.0))

    quality_raw = (
        0.40 * pose_conf
        + 0.20 * stroke_conf
        + 0.25 * (1.0 - min(1.0, max(0.0, anomaly)))
        + 0.15 * drag_quality
    )
    quality_score = 35.0 * quality_raw

    # 3. Review status & broadcast resolution bonus (max 20 pts)
    status_bonus = {
        "human_verified": 12.0,
        "auto_accepted": 8.0,
        "needs_review": 2.0,
    }.get(review_status, 4.0)

    era_tags = set(record.get("era_tags") or [])
    video_bonus = 0.0
    if "fhd_1080p_broadcast" in era_tags:
        video_bonus += 5.0
    elif "hd_720p_broadcast" in era_tags:
        video_bonus += 3.0
    elif "sd_480p_broadcast" in era_tags:
        video_bonus += 1.0
    if "fps_50_or_60" in era_tags:
        video_bonus += 3.0
    elif "fps_25_or_30" in era_tags:
        video_bonus += 1.0

    # 4. QA flag penalties
    penalty = 0.0
    for fl in flags:
        penalty += 30.0 * PENALTY_QA_FLAGS.get(str(fl), 0.0)

    total = max(0.0, min(100.0, near_score + quality_score + status_bonus + video_bonus - penalty))
    breakdown = {
        "is_near_court": is_near,
        "y_coord_m": round(y_coord, 3),
        "near_score": round(near_score, 2),
        "quality_score": round(quality_score, 2),
        "status_video_bonus": round(status_bonus + video_bonus, 2),
        "qa_penalty": round(penalty, 2),
        "pose_confidence": round(pose_conf, 3),
        "anomaly_score": round(anomaly, 3),
    }
    return (round(total, 2), breakdown)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)
    return records


def load_rallies_index(path: Optional[Path]) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
    """Index optional rallies.json by (match_id, set_id, rally_id) or (default, set_id, rally_id)."""
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    rallies_list: List[Dict[str, Any]]
    default_match_id = ""
    if isinstance(raw, list):
        rallies_list = raw
    elif isinstance(raw, dict):
        default_match_id = str(raw.get("match_id") or "")
        rallies_list = list(raw.get("rallies") or [])
    else:
        return {}

    index: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for r in rallies_list:
        if not isinstance(r, dict):
            continue
        m_id = str(r.get("match_id") or default_match_id)
        s_id = int(r.get("set_id", 1))
        # rally_segmenter.py writes rally_id as "rally_0001" (+ numeric rally_index)
        raw_id = r.get("rally_index", r.get("rally_id", 0))
        digits = "".join(ch for ch in str(raw_id) if ch.isdigit())
        r_id = int(digits) if digits else 0
        if r_id > 0:
            index[(m_id, s_id, r_id)] = r
            if m_id:
                index[("", s_id, r_id)] = r
    return index


def _resolve_impact_sec(record: Dict[str, Any], default_fps: float) -> float:
    t_sec = _safe_float(record.get("time_sec"))
    if t_sec is not None and t_sec >= 0.0:
        return t_sec
    frame_num = _safe_float(record.get("frame_num"), 0.0) or 0.0
    fps = default_fps if default_fps > 0 else 30.0
    return max(0.0, frame_num / fps)


def extract_form_clips(
    records: Sequence[Dict[str, Any]],
    rallies_index: Optional[Dict[Tuple[str, int, int], Dict[str, Any]]] = None,
    top_n: int = 10,
    pre_sec: float = 1.5,
    post_sec: float = 1.5,
    default_fps: float = 30.0,
    player_filter: Optional[str] = None,
    near_only: bool = False,
) -> Dict[str, Any]:
    """Filter, rank, and select top-N shadow-swing clip candidates per category."""
    rallies_map = rallies_index or {}

    ordered = sorted(
        records,
        key=lambda r: (
            str(r.get("match_id") or ""),
            int(r.get("set_id", 1)),
            int(r.get("rally_id", 0)),
            int(r.get("ball_round", 0)),
            int(r.get("frame_num", 0)),
        ),
    )

    candidates_by_cat: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in MOVEMENT_CATEGORIES}
    prev_record: Optional[Dict[str, Any]] = None

    for rec in ordered:
        player_id = str(rec.get("player_id") or "unknown").strip().lower()
        if player_filter and player_id != player_filter.strip().lower():
            prev_record = rec
            continue

        category = classify_movement_category(rec, prev_record=prev_record)
        prev_record = rec
        if category is None:
            continue

        score, breakdown = compute_candidate_score(rec)
        if score < 0.0:
            continue
        if near_only and not breakdown.get("is_near_court", False):
            continue

        impact_sec = _resolve_impact_sec(rec, default_fps=default_fps)
        start_sec = max(0.0, round(impact_sec - pre_sec, 3))
        end_sec = round(impact_sec + post_sec, 3)
        duration_sec = round(end_sec - start_sec, 3)
        impact_offset_sec = round(impact_sec - start_sec, 3)

        match_id = str(rec.get("match_id") or "unknown_match")
        set_id = int(rec.get("set_id", 1))
        rally_id = int(rec.get("rally_id", 1))
        ball_round = int(rec.get("ball_round", 1))
        frame_num = int(rec.get("frame_num", 0))

        rally_meta = (
            rallies_map.get((match_id, set_id, rally_id))
            or rallies_map.get(("", set_id, rally_id))
            or {}
        )

        kin = rec.get("player_kinematics_3d") or {}
        phys = rec.get("shuttle_physics_3d") or {}
        qa = rec.get("qa_flags") or {}

        clip_id = f"{match_id}_s{set_id}_r{rally_id:03d}_b{ball_round:02d}_{category}"
        handedness = DEFAULT_HANDEDNESS.get(player_id, "right")

        entry: Dict[str, Any] = {
            "clip_id": clip_id,
            "category": category,
            "category_ja": CATEGORY_LABELS_JA.get(category, category),
            "quality_score": score,
            "score_breakdown": breakdown,
            "match_id": match_id,
            "video_id": rec.get("video_id"),
            "set_id": set_id,
            "rally_id": rally_id,
            "ball_round": ball_round,
            "frame_num": frame_num,
            "impact_sec": round(impact_sec, 3),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "duration_sec": duration_sec,
            "player_id": player_id,
            "opponent_id": rec.get("opponent_id"),
            "player_side": "near" if breakdown["is_near_court"] else "far",
            "handedness": handedness,
            "era_tags": list(rec.get("era_tags") or []),
            "stroke_type": rec.get("stroke_type"),
            "balance_score": _safe_float(kin.get("balance_score")),
            "is_jump_stroke": kin.get("is_jump_stroke"),
            "aroundhead": rec.get("aroundhead"),
            "backhand": rec.get("backhand"),
            "com_pos_3d": kin.get("com_pos_3d"),
            "hit_pos_3d": phys.get("hit_pos_3d"),
            "qa_review_status": qa.get("review_status"),
            "anomaly_score": _safe_float(qa.get("anomaly_score")),
            "pose_confidence": breakdown["pose_confidence"],
            "gvhmr_ready": {
                "impact_offset_sec": impact_offset_sec,
                "expected_fps": default_fps,
                "target_side": "near" if breakdown["is_near_court"] else "far",
                "handedness": handedness,
            },
            "clip_path": None,
        }
        if rally_meta:
            entry["rally_context"] = {
                "rally_start_sec": rally_meta.get("start_sec"),
                "rally_end_sec": rally_meta.get("end_sec"),
                "score_before": rally_meta.get("score_before"),
                "clutch_index": rally_meta.get("clutch_index"),
            }

        candidates_by_cat[category].append(entry)

    selected_by_cat: Dict[str, List[Dict[str, Any]]] = {}
    all_selected: List[Dict[str, Any]] = []
    category_counts: Dict[str, Dict[str, int]] = {}

    for cat in MOVEMENT_CATEGORIES:
        ranked = sorted(
            candidates_by_cat[cat],
            key=lambda c: (
                -c["quality_score"],
                0 if c["player_side"] == "near" else 1,
                c["match_id"],
                c["rally_id"],
                c["ball_round"],
            ),
        )
        chosen = ranked[: max(0, top_n)]
        for idx, item in enumerate(chosen, start=1):
            item["rank"] = idx
        selected_by_cat[cat] = chosen
        all_selected.extend(chosen)
        category_counts[cat] = {
            "total_candidates": len(ranked),
            "selected": len(chosen),
            "near_court_selected": sum(1 for c in chosen if c["player_side"] == "near"),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_config": {
            "pre_sec": pre_sec,
            "post_sec": post_sec,
            "top_n_per_category": top_n,
            "near_only": near_only,
            "player_filter": player_filter,
        },
        "summary": {
            "total_records_read": len(records),
            "total_selected_clips": len(all_selected),
            "near_court_selected": sum(1 for c in all_selected if c["player_side"] == "near"),
            "categories": category_counts,
        },
        "categories": selected_by_cat,
        "clips": all_selected,
    }


def cut_clips_with_ffmpeg(
    manifest: Dict[str, Any],
    video_path: Optional[Path],
    video_dir: Optional[Path],
    clips_out_dir: Path,
    stream_copy: bool = False,
) -> Tuple[int, int]:
    """Trim selected manifest clips into short MP4 files using ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("[warn] ffmpeg not found in PATH; skipping --cut-clips.", file=sys.stderr)
        return (0, len(manifest.get("clips") or []))

    clips_out_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    skip_count = 0

    for clip in manifest.get("clips") or []:
        src: Optional[Path] = None
        if video_path and video_path.exists():
            src = video_path
        elif video_dir and video_dir.exists():
            vid_id = clip.get("video_id") or clip.get("match_id")
            for ext in (".mp4", ".mkv", ".mov", ".webm"):
                cand = video_dir / f"{vid_id}{ext}"
                if cand.exists():
                    src = cand
                    break

        if src is None:
            skip_count += 1
            continue

        out_mp4 = clips_out_dir / f"{clip['clip_id']}.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss", f"{clip['start_sec']:.3f}",
            "-to", f"{clip['end_sec']:.3f}",
            "-i", str(src),
        ]
        if stream_copy:
            cmd.extend(["-c", "copy", "-an", str(out_mp4)])
        else:
            cmd.extend([
                "-c:v", "libx264",
                "-crf", "18",
                "-preset", "fast",
                "-an",
                str(out_mp4),
            ])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode == 0 and out_mp4.exists():
            clip["clip_path"] = str(out_mp4)
            ok_count += 1
        else:
            skip_count += 1
    return (ok_count, skip_count)


def _make_synthetic_record(
    match_id: str,
    rally_id: int,
    ball_round: int,
    time_sec: float,
    player_id: str,
    opponent_id: str,
    stroke_type: str,
    y_pos: float,
    hit_z: float,
    balance_score: float,
    is_jump: bool,
    backhand: bool,
    pose_conf: float,
    anomaly: float,
    review_status: str = "auto_accepted",
    flags: Optional[List[str]] = None,
    era_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "source_dataset": CUSTOM_DATASET.get(player_id, "custom_other"),
        "match_id": match_id,
        "video_id": f"yt_{match_id}",
        "set_id": 1,
        "rally_id": rally_id,
        "ball_round": ball_round,
        "frame_num": int(round(time_sec * 30.0)),
        "time_sec": time_sec,
        "player_id": player_id,
        "opponent_id": opponent_id,
        "player_side": "near" if y_pos < 0 else "far",
        "stroke_type": stroke_type,
        "stroke_type_confidence": 0.94,
        "aroundhead": False,
        "backhand": backhand,
        "hit_height": 1 if hit_z >= 1.55 else 2,
        "shuttle_physics_3d": {
            "hit_pos_3d": [0.4, y_pos, hit_z],
            "landing_pos_3d": [-0.6, -y_pos * 0.9, 0.5],
            "init_vel_3d": [-4.0, 28.0 if y_pos < 0 else -28.0, 8.0],
            "launch_angle_deg": 18.0,
            "drag_residual_m": 0.08,
        },
        "player_kinematics_3d": {
            "smpl_frame_ref": {
                "archive_uri": f"smpl/{match_id}/rally_{rally_id:03d}.npz",
                "frame_idx": int(round(time_sec * 30.0)),
                "person_track_id": 1 if y_pos < 0 else 2,
                "model_family": "SMPL",
                "estimator": "GVHMR-v1",
                "pose_confidence": pose_conf,
            },
            "com_pos_3d": [0.35, y_pos, 0.92 if not is_jump else 1.28],
            "split_step_offset_ms": -20.0,
            "hold_duration_ms": 180.0,
            "balance_score": balance_score,
            "is_jump_stroke": is_jump,
        },
        "era_tags": era_tags or ["lin_dan_prime_2008_2013", "fhd_1080p_broadcast", "fps_50_or_60"],
        "qa_flags": {
            "review_status": review_status,
            "anomaly_score": anomaly,
            "flags": list(flags or []),
        },
    }


def run_synthetic_test() -> int:
    """Self-test extraction, near-court ranking, windowing, and manifest output."""
    synthetic_records = [
        _make_synthetic_record(
            "2012_london_ms_f", 1, 1, 1.0, "lin_dan", "lee_chong_wei",
            "clear", -4.8, 2.55, 0.92, False, False, 0.95, 0.05, "human_verified",
        ),
        _make_synthetic_record(
            "2012_london_ms_f", 1, 2, 2.8, "lee_chong_wei", "lin_dan",
            "clear", 4.9, 2.50, 0.94, False, False, 0.98, 0.03, "human_verified",
        ),
        _make_synthetic_record(
            "2012_london_ms_f", 1, 3, 4.5, "lin_dan", "lee_chong_wei",
            "clear", -4.2, 2.45, 0.85, False, False, 0.60, 0.45, "needs_review",
            flags=["motion_blur_severe"],
        ),
        _make_synthetic_record(
            "2012_london_ms_f", 2, 1, 12.4, "lin_dan", "lee_chong_wei",
            "smash", -4.6, 2.95, 0.96, True, False, 0.96, 0.04, "human_verified",
        ),
        _make_synthetic_record(
            "2012_london_ms_f", 2, 2, 13.0, "lee_chong_wei", "lin_dan",
            "block", 3.1, 1.05, 0.72, False, False, 0.91, 0.10,
        ),
        _make_synthetic_record(
            "2012_london_ms_f", 2, 3, 13.8, "lin_dan", "lee_chong_wei",
            "net_shot", -1.4, 1.15, 0.88, False, False, 0.94, 0.07,
        ),
        _make_synthetic_record(
            "2014_all_england_ws_f", 3, 1, 25.0, "li_xuerui", "wang_shixian",
            "smash", 4.5, 2.75, 0.91, True, False, 0.90, 0.08,
            era_tags=["wang_shixian_career_2010_2016", "hd_720p_broadcast", "fps_25_or_30"],
        ),
        _make_synthetic_record(
            "2014_all_england_ws_f", 3, 2, 25.6, "wang_shixian", "li_xuerui",
            "defensive_return_drive", -3.4, 0.95, 0.66, False, True, 0.93, 0.09, "human_verified",
            era_tags=["wang_shixian_career_2010_2016", "hd_720p_broadcast", "fps_25_or_30"],
        ),
        _make_synthetic_record(
            "2014_all_england_ws_f", 3, 3, 27.2, "wang_shixian", "li_xuerui",
            "passive_drop", -5.2, 0.85, 0.34, False, True, 0.90, 0.12, "auto_accepted",
            era_tags=["wang_shixian_career_2010_2016", "hd_720p_broadcast", "fps_25_or_30"],
        ),
        _make_synthetic_record(
            "2014_all_england_ws_f", 3, 4, 29.0, "wang_shixian", "li_xuerui",
            "clear", -5.5, 2.30, 0.90, False, False, 0.99, 0.01, "rejected",
            era_tags=["wang_shixian_career_2010_2016", "fhd_1080p_broadcast"],
        ),
    ]

    synthetic_rallies = {
        "match_id": "2012_london_ms_f",
        "rallies": [
            {"set_id": 1, "rally_id": 1, "start_sec": 0.0, "end_sec": 8.0, "score_before": [18, 18], "clutch_index": 0.82},
            {"set_id": 1, "rally_id": 2, "start_sec": 11.0, "end_sec": 16.0, "score_before": [19, 18], "clutch_index": 0.91},
        ],
    }

    with tempfile.TemporaryDirectory(prefix="form_clips_test_") as tmp_dir:
        tmp = Path(tmp_dir)
        jsonl_path = tmp / "shuttleset_3d.jsonl"
        rallies_path = tmp / "rallies.json"
        out_path = tmp / "form_clips_manifest.json"

        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in synthetic_records:
                fh.write(json.dumps(rec) + "\n")
        rallies_path.write_text(json.dumps(synthetic_rallies, indent=2), encoding="utf-8")

        loaded = load_jsonl(jsonl_path)
        rallies_idx = load_rallies_index(rallies_path)
        manifest = extract_form_clips(loaded, rallies_index=rallies_idx, top_n=10)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for cat in MOVEMENT_CATEGORIES:
            cat_clips = manifest["categories"][cat]
            assert len(cat_clips) >= 1, f"Expected >= 1 clip in category '{cat}'"

        clears = manifest["categories"]["clear"]
        assert clears[0]["player_side"] == "near", "Near-court clear must rank #1"
        assert clears[0]["player_id"] == "lin_dan", "Top clear should be near-court Lin Dan"
        assert clears[0]["start_sec"] == 0.0, f"Expected start_sec=0.0, got {clears[0]['start_sec']}"
        assert clears[0]["end_sec"] == 2.5, f"Expected end_sec=2.5, got {clears[0]['end_sec']}"
        assert "rally_context" in clears[0], "Expected rally_context attached from rallies.json"

        assert all(c["qa_review_status"] != "rejected" for c in manifest["clips"])

        sr = manifest["categories"]["smash_receive"]
        assert sr[0]["player_id"] == "wang_shixian" and sr[0]["player_side"] == "near"

        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert reloaded["summary"]["total_selected_clips"] == len(manifest["clips"])

    print(
        f"[PASS] extract_form_clips synthetic test: "
        f"{manifest['summary']['total_selected_clips']} clips selected across "
        f"{len(MOVEMENT_CATEGORIES)} categories "
        f"({manifest['summary']['near_court_selected']} near-court)."
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract top-N 3D Form Studio ('素振り') clip candidates from shuttleset_3d.jsonl."
    )
    p.add_argument("--jsonl", type=Path, help="Path to shuttleset_3d.jsonl")
    p.add_argument("--rallies", type=Path, default=None, help="Optional path to rallies.json")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("form_clips_manifest.json"),
        help="Output manifest JSON path (default: form_clips_manifest.json)",
    )
    p.add_argument("--top-n", type=int, default=10, help="Top-N clips per movement category (default: 10)")
    p.add_argument("--pre-sec", type=float, default=1.5, help="Seconds before impact (default: 1.5)")
    p.add_argument("--post-sec", type=float, default=1.5, help="Seconds after impact (default: 1.5)")
    p.add_argument("--fps", type=float, default=30.0, help="Fallback FPS when time_sec is null (default: 30.0)")
    p.add_argument("--player-id", type=str, default=None, help="Optional player_id filter (e.g., lin_dan)")
    p.add_argument("--near-only", action="store_true", help="Keep only near-court (y < 0) strokes")
    p.add_argument("--cut-clips", action="store_true", help="Trim selected clips with ffmpeg")
    p.add_argument("--video-path", type=Path, default=None, help="Source match video path for --cut-clips")
    p.add_argument("--video-dir", type=Path, default=None, help="Directory of <video_id>.mp4 files for --cut-clips")
    p.add_argument("--clips-out-dir", type=Path, default=Path("form_clips"), help="Output directory for trimmed clips")
    p.add_argument("--stream-copy", action="store_true", help="Use ffmpeg -c copy instead of re-encoding")
    p.add_argument("--synthetic-test", action="store_true", help="Run built-in synthetic self-test")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.synthetic_test:
        return run_synthetic_test()

    if not args.jsonl:
        print("error: --jsonl is required (or pass --synthetic-test)", file=sys.stderr)
        return 2

    records = load_jsonl(args.jsonl)
    rallies_idx = load_rallies_index(args.rallies)
    manifest = extract_form_clips(
        records=records,
        rallies_index=rallies_idx,
        top_n=args.top_n,
        pre_sec=args.pre_sec,
        post_sec=args.post_sec,
        default_fps=args.fps,
        player_filter=args.player_id,
        near_only=args.near_only,
    )

    if args.cut_clips:
        ok, skipped = cut_clips_with_ffmpeg(
            manifest=manifest,
            video_path=args.video_path,
            video_dir=args.video_dir,
            clips_out_dir=args.clips_out_dir,
            stream_copy=args.stream_copy,
        )
        manifest["summary"]["ffmpeg_cut_ok"] = ok
        manifest["summary"]["ffmpeg_cut_skipped"] = skipped

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Wrote {args.out} ({manifest['summary']['total_selected_clips']} clips; "
        f"{manifest['summary']['near_court_selected']} near-court)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
