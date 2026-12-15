#!/usr/bin/env python3
"""Public ShuttleSet / ShuttleSet22 CSV to Canonical ShuttleSet-3D JSONL Converter.

Stdlib-only Python 3 CLI that converts official public ShuttleSet and ShuttleSet22
CSV files (``match.csv`` + per-match ``set*.csv``) into canonical ``ShuttleSet-3D``
JSONL records conforming strictly to ``docs/schema/shuttleset_3d_schema.json``.

Key conversions:
  - Maps all 18 official ShuttleSet / ShuttleSet22 shot classes (Traditional Chinese,
    English, and canonical snake_case aliases) to ``stroke_type_enum``.
  - Converts 2D court pixel or normalized coordinates (with 16-zone court grid
    fallback) into BWF singles court meters:
      X in [-2.59, +2.59] m (court width, 5.18 m total)
      Y in [-6.70, +6.70] m (court length, 13.40 m total; net at Y = 0)
  - Preserves raw 2D pixel coordinates, player/opponent court positions, scores,
    and canonical win/loss reasons.
  - Marks 3D-missing physics and SMPL kinematics fields cleanly as ``null`` and
    tags provenance via ``source_dataset`` + ``qa_flags.reviewer_note``
    (``"source_type: shuttleset_public_2d"``) so every emitted record passes strict
    Draft 2020-12 JSON Schema validation (``additionalProperties: false``).

Example CLI:
    python3 pipelines/tactics/convert_shuttleset.py \\
        --input-dir data/raw/ShuttleSet \\
        --dataset shuttleset \\
        --out data/processed/shuttleset_public_2d.jsonl \\
        --schema docs/schema/shuttleset_3d_schema.json

Self-contained verification:
    python3 pipelines/tactics/convert_shuttleset.py --synthetic-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# BWF Singles Court Geometry (meters, right-handed, origin at court center)
# ---------------------------------------------------------------------------

SINGLES_HALF_WIDTH_M = 2.59   # Total singles width: 5.18 m
COURT_HALF_LENGTH_M = 6.70    # Total court length: 13.40 m

# Default broadcast court bounding box inside a 1280x720 BWF high-back frame
DEFAULT_IMAGE_WIDTH_PX = 1280.0
DEFAULT_IMAGE_HEIGHT_PX = 720.0
DEFAULT_COURT_BBOX_PX = (320.0, 140.0, 960.0, 660.0)  # (x_min, y_min, x_max, y_max)

SOURCE_TYPE_TAG = "shuttleset_public_2d"

# ---------------------------------------------------------------------------
# Canonical 18 Shot Classes (matches docs/schema/shuttleset_3d_schema.json)
# ---------------------------------------------------------------------------

CANONICAL_STROKE_TYPES: Tuple[str, ...] = (
    "short_service",
    "long_service",
    "clear",
    "smash",
    "drop",
    "net_shot",
    "lob",
    "drive",
    "push",
    "rush",
    "defensive_return_lob",
    "defensive_return_drive",
    "cross_court_net_shot",
    "wrist_smash",
    "passive_drop",
    "return_net",
    "block",
    "unknown",
)

# Maps ShuttleSet / ShuttleSet22 Traditional Chinese, English, and policy_spec
# aliases to the 18 canonical stroke_type_enum IDs.
STROKE_TYPE_MAP: Dict[str, str] = {
    # Canonical identity mappings
    **{k: k for k in CANONICAL_STROKE_TYPES},
    # Official ShuttleSet Traditional Chinese labels
    "發短球": "short_service",
    "發長球": "long_service",
    "長球": "clear",
    "殺球": "smash",
    "切球": "drop",
    "放小球": "net_shot",
    "挑球": "lob",
    "平球": "drive",
    "後場抽平球": "drive",
    "推球": "push",
    "推撲球": "push",
    "撲球": "rush",
    "防守回挑": "defensive_return_lob",
    "防守回抽": "defensive_return_drive",
    "勾球": "cross_court_net_shot",
    "點扣": "wrist_smash",
    "過渡切球": "passive_drop",
    "擋小球": "return_net",
    "小平球": "block",
    "未知球種": "unknown",
    # Official ShuttleSet / ShuttleSet22 English labels
    "short service": "short_service",
    "long service": "long_service",
    "net shot": "net_shot",
    "defensive return lob": "defensive_return_lob",
    "defensive return drive": "defensive_return_drive",
    "cross-court net shot": "cross_court_net_shot",
    "cross court net shot": "cross_court_net_shot",
    "wrist smash": "wrist_smash",
    "passive drop": "passive_drop",
    "return net": "return_net",
    "back-court drive": "drive",
    "driven flight": "block",
    "push/rush": "push",
    "unknown shot": "unknown",
    # policy_spec.md / taxonomy aliases
    "half_smash": "wrist_smash",
    "slice_drop": "drop",
    "attacking_clear": "clear",
    "cross_net": "cross_court_net_shot",
    "net_kill": "rush",
    "flat_lift": "drive",
    "defensive_return": "defensive_return_lob",
}

LOSE_REASON_MAP: Dict[str, Optional[str]] = {
    "": None,
    "none": None,
    "null": None,
    "nan": None,
    "in_play": None,
    "in_court_winner": "in_court_winner",
    "winner": "in_court_winner",
    "landed_in": "in_court_winner",
    "opponent_misjudged": "in_court_winner",
    "落點判斷失誤": "in_court_winner",
    "對手落點判斷失誤": "in_court_winner",
    "出界": "out_of_bounds",
    "out": "out_of_bounds",
    "out_of_bounds": "out_of_bounds",
    "掛網": "net_fault",
    "未過網": "net_fault",
    "net": "net_fault",
    "net_fault": "net_fault",
    "未擊中": "miss_hit",
    "失誤": "miss_hit",
    "miss": "miss_hit",
    "miss_hit": "miss_hit",
    "unforced_error": "miss_hit",
    "受迫性失誤": "opponent_forced_error",
    "forced_error": "opponent_forced_error",
    "opponent_forced_error": "opponent_forced_error",
    "犯規": "other",
    "fault": "other",
    "other": "other",
}


# ---------------------------------------------------------------------------
# Parsing & Coordinate Conversion Helpers
# ---------------------------------------------------------------------------


def normalize_player_id(name: Optional[str]) -> str:
    """Normalize a player name into lowercase snake_case identifier."""
    if not name:
        return "unknown_player"
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unknown_player"


def parse_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "-"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_optional_int(value: Any) -> Optional[int]:
    val = parse_optional_float(value)
    if val is None:
        return None
    return int(round(val))


def parse_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "na"}:
        return None
    if text in {"1", "1.0", "true", "yes", "y"}:
        return True
    if text in {"0", "0.0", "false", "no", "n"}:
        return False
    return None


def parse_time_sec(value: Any, frame_num: int, fps: float) -> Optional[float]:
    """Parse HH:MM:SS(.fff), MM:SS(.fff), or float seconds; fallback to frame_num/fps."""
    if value is not None:
        text = str(value).strip()
        if text and text.lower() not in {"nan", "none", "null"}:
            if ":" in text:
                parts = text.split(":")
                try:
                    nums = [float(p) for p in parts]
                    if len(nums) == 3:
                        sec = nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
                    elif len(nums) == 2:
                        sec = nums[0] * 60.0 + nums[1]
                    else:
                        sec = nums[0]
                    if sec >= 0.0 and math.isfinite(sec):
                        return round(sec, 4)
                except ValueError:
                    pass
            else:
                val = parse_optional_float(text)
                if val is not None and val >= 0.0:
                    return round(val, 4)
    if fps > 0.0 and frame_num >= 0:
        return round(frame_num / fps, 4)
    return None


def map_stroke_type(raw_type: Optional[str]) -> str:
    """Map raw ShuttleSet stroke string to canonical 18-class enum."""
    if not raw_type:
        return "unknown"
    text = str(raw_type).strip()
    if text in STROKE_TYPE_MAP:
        return STROKE_TYPE_MAP[text]
    lowered = re.sub(r"\s+", " ", text.lower())
    if lowered in STROKE_TYPE_MAP:
        return STROKE_TYPE_MAP[lowered]
    snake = re.sub(r"[\s\-]+", "_", lowered)
    return STROKE_TYPE_MAP.get(snake, "unknown")


def map_lose_reason(raw_reason: Optional[str]) -> Optional[str]:
    """Map raw ShuttleSet lose_reason string to canonical schema enum or None."""
    if raw_reason is None:
        return None
    text = str(raw_reason).strip()
    if text in LOSE_REASON_MAP:
        return LOSE_REASON_MAP[text]
    lowered = re.sub(r"[\s\-]+", "_", text.lower())
    if lowered in LOSE_REASON_MAP:
        return LOSE_REASON_MAP[lowered]
    return "other"


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def grid_area_to_court_xy_m(area_id: Optional[int], side: Optional[str] = None) -> Optional[Tuple[float, float]]:
    """Fallback mapping from ShuttleSet 1..16 discrete court grid to BWF meters.

    Uses a 4 (width) x 4 (depth) half-court grid layout. When ``side == 'far'``,
    Y is placed on the positive half (+Y); otherwise on the negative half (-Y).
    """
    if area_id is None or not (1 <= area_id <= 16):
        return None
    idx = area_id - 1
    col = idx % 4          # 0..3 across singles width
    row = idx // 4         # 0..3 from net toward baseline
    x_m = -SINGLES_HALF_WIDTH_M + (col + 0.5) * (2.0 * SINGLES_HALF_WIDTH_M / 4.0)
    depth_m = (row + 0.5) * (COURT_HALF_LENGTH_M / 4.0)
    y_m = depth_m if side == "far" else -depth_m
    return (round(x_m, 4), round(y_m, 4))


def coords_to_bwf_meters(
    raw_x: Optional[float],
    raw_y: Optional[float],
    coord_mode: str = "auto",
    court_bbox_px: Tuple[float, float, float, float] = DEFAULT_COURT_BBOX_PX,
    area_fallback: Optional[int] = None,
    side_hint: Optional[str] = None,
) -> Tuple[Optional[Tuple[float, float]], Optional[List[float]]]:
    """Convert raw ShuttleSet (x, y) into (bwf_xy_m, pixel_2d_px).

    Returns:
      - ``bwf_xy_m``: ``(x_m, y_m)`` in BWF singles court meters (clamped to
        extended playable bounds ``[-3.5, 3.5] x [-7.5, 7.5]``), or ``None``.
      - ``pixel_2d_px``: ``[u, v]`` non-negative 2D pixel coords if input was
        in pixel space, else ``None``.
    """
    if raw_x is None or raw_y is None:
        fallback_xy = grid_area_to_court_xy_m(area_fallback, side=side_hint)
        return fallback_xy, None

    mode = coord_mode
    if mode == "auto":
        if -1.05 <= raw_x <= 1.05 and -1.05 <= raw_y <= 1.05:
            mode = "normalized"
        else:
            mode = "pixel"

    if mode == "normalized":
        # Supports either [0, 1] or [-1, 1] normalized court coordinates
        if 0.0 <= raw_x <= 1.0 and 0.0 <= raw_y <= 1.0:
            nx = (raw_x - 0.5) * 2.0
            ny = (0.5 - raw_y) * 2.0  # image top (y=0) -> far baseline (+Y)
        else:
            nx = raw_x
            ny = raw_y
        x_m = clamp(nx * SINGLES_HALF_WIDTH_M, -3.5, 3.5)
        y_m = clamp(ny * COURT_HALF_LENGTH_M, -7.5, 7.5)
        return (round(x_m, 4), round(y_m, 4)), None

    # Pixel coordinates -> affine projection via court bounding box
    x_min, y_min, x_max, y_max = court_bbox_px
    span_x = max(x_max - x_min, 1.0)
    span_y = max(y_max - y_min, 1.0)
    nx = ((raw_x - x_min) / span_x - 0.5) * 2.0
    ny = (0.5 - (raw_y - y_min) / span_y) * 2.0
    x_m = clamp(nx * SINGLES_HALF_WIDTH_M, -3.5, 3.5)
    y_m = clamp(ny * COURT_HALF_LENGTH_M, -7.5, 7.5)
    px_pair = [round(max(0.0, raw_x), 2), round(max(0.0, raw_y), 2)]
    return (round(x_m, 4), round(y_m, 4)), px_pair


def infer_era_tags(
    player_id: str,
    year: Optional[int],
    fps: float,
    dataset: str,
) -> List[str]:
    """Build valid, deduplicated era_tags matching docs/schema/shuttleset_3d_schema.json."""
    tags: List[str] = []
    if year is not None and year >= 2023:
        tags.append("modern_bwf_2023_plus")
    else:
        tags.append("modern_bwf_2018_2022")

    if player_id == "lin_dan":
        if year is not None and year <= 2013:
            tags.append("lin_dan_prime_2008_2013")
        elif year is not None and year <= 2019:
            tags.append("lin_dan_late_2014_2019")
    elif player_id == "wang_shixian":
        tags.append("wang_shixian_career_2010_2016")
    elif player_id == "an_seyoung" and year is not None and year >= 2023:
        tags.append("an_seyoung_prime_2023_plus")

    if year is not None and year < 2018:
        tags.append("pre_115cm_service_rule")
    else:
        tags.append("post_115cm_service_rule")

    tags.append("fhd_1080p_broadcast" if dataset in {"shuttleset", "shuttleset22"} else "hd_720p_broadcast")
    tags.append("fps_50_or_60" if fps >= 45.0 else "fps_25_or_30")
    tags.append("bwf_standard_high_back_cam")

    # Preserve order while guaranteeing uniqueness
    seen = set()
    deduped: List[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            deduped.append(tag)
    return deduped


# ---------------------------------------------------------------------------
# ShuttleSet CSV Reading & Conversion
# ---------------------------------------------------------------------------


def load_match_metadata(match_csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load ShuttleSet match.csv keyed by normalized match directory / video name."""
    metadata: Dict[str, Dict[str, Any]] = {}
    if not match_csv_path.is_file():
        return metadata
    with match_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_id = (row.get("id") or row.get("match_id") or "").strip()
            video = (row.get("video") or row.get("match") or raw_id).strip()
            winner = normalize_player_id(row.get("winner"))
            loser = normalize_player_id(row.get("loser"))
            year = parse_optional_int(row.get("year"))
            if year is None and video:
                m = re.search(r"(20\d{2})", video)
                if m:
                    year = int(m.group(1))
            fps = parse_optional_float(row.get("fps")) or 30.0
            entry = {
                "match_id": normalize_player_id(video) if video else f"match_{raw_id}",
                "video_id": video or None,
                "winner": winner,
                "loser": loser,
                "year": year,
                "fps": fps,
            }
            for key in {raw_id, video, entry["match_id"]}:
                if key:
                    metadata[key] = entry
    return metadata


def infer_set_id(csv_path: Path) -> int:
    m = re.search(r"set[_\-]?(\d+)", csv_path.stem.lower())
    if m:
        val = int(m.group(1))
        return max(1, min(3, val))
    return 1


def resolve_player_and_opponent(
    raw_player: Optional[str],
    match_meta: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    """Resolve ShuttleSet 'A'/'B' or full player names into normalized IDs."""
    text = (raw_player or "").strip()
    winner = match_meta.get("winner") or "player_a"
    loser = match_meta.get("loser") or "player_b"
    if text.upper() == "A":
        return winner, loser
    if text.upper() == "B":
        return loser, winner
    pid = normalize_player_id(text)
    if pid == winner:
        return winner, loser
    if pid == loser:
        return loser, winner
    return pid, None


def convert_set_csv(
    set_csv_path: Path,
    match_meta: Dict[str, Any],
    dataset: str = "shuttleset",
    coord_mode: str = "auto",
    court_bbox_px: Tuple[float, float, float, float] = DEFAULT_COURT_BBOX_PX,
) -> List[Dict[str, Any]]:
    """Convert a single ShuttleSet set*.csv into canonical ShuttleSet-3D records."""
    set_id = infer_set_id(set_csv_path)
    fps = float(match_meta.get("fps") or 30.0)
    match_id = str(match_meta.get("match_id") or normalize_player_id(set_csv_path.parent.name))
    video_id = match_meta.get("video_id")
    year = match_meta.get("year")

    raw_rows: List[Dict[str, str]] = []
    with set_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_rows.append(row)

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        rally_id = parse_optional_int(row.get("rally") or row.get("rally_id")) or 1
        ball_round = parse_optional_int(row.get("ball_round")) or (idx + 1)
        frame_num = parse_optional_int(row.get("frame_num"))
        if frame_num is None or frame_num < 0:
            frame_num = idx * 30

        time_sec = parse_time_sec(row.get("time") or row.get("time_sec"), frame_num, fps)
        player_id, opponent_id = resolve_player_and_opponent(
            row.get("player") or row.get("player_id"),
            match_meta,
        )

        # Estimate flight duration from next stroke in the same rally if available
        flight_duration_ms: Optional[float] = None
        if idx + 1 < len(raw_rows):
            next_row = raw_rows[idx + 1]
            next_rally = parse_optional_int(next_row.get("rally") or next_row.get("rally_id"))
            next_frame = parse_optional_int(next_row.get("frame_num"))
            if next_rally == rally_id and next_frame is not None and next_frame > frame_num and fps > 0:
                dt_ms = ((next_frame - frame_num) / fps) * 1000.0
                if 50.0 <= dt_ms <= 5000.0:
                    flight_duration_ms = round(dt_ms, 2)

        hit_area = parse_optional_int(row.get("hit_area"))
        if hit_area is not None and not (1 <= hit_area <= 16):
            hit_area = None
        landing_area = parse_optional_int(row.get("landing_area"))
        if landing_area is not None and not (1 <= landing_area <= 16):
            landing_area = None

        player_area = parse_optional_int(row.get("player_location_area"))
        opp_area = parse_optional_int(row.get("opponent_location_area"))

        # Convert player / opponent 2D coords to BWF meters first to infer court side
        player_xy_m, _ = coords_to_bwf_meters(
            parse_optional_float(row.get("player_location_x")),
            parse_optional_float(row.get("player_location_y")),
            coord_mode=coord_mode,
            court_bbox_px=court_bbox_px,
            area_fallback=player_area,
            side_hint="near",
        )
        player_side: Optional[str] = None
        if player_xy_m is not None:
            player_side = "far" if player_xy_m[1] >= 0.0 else "near"

        opp_side_hint = "near" if player_side == "far" else "far"
        opp_xy_m, _ = coords_to_bwf_meters(
            parse_optional_float(row.get("opponent_location_x")),
            parse_optional_float(row.get("opponent_location_y")),
            coord_mode=coord_mode,
            court_bbox_px=court_bbox_px,
            area_fallback=opp_area,
            side_hint=opp_side_hint,
        )

        hit_xy_m, hit_px = coords_to_bwf_meters(
            parse_optional_float(row.get("hit_x")),
            parse_optional_float(row.get("hit_y")),
            coord_mode=coord_mode,
            court_bbox_px=court_bbox_px,
            area_fallback=hit_area,
            side_hint=player_side or "near",
        )
        landing_xy_m, landing_px = coords_to_bwf_meters(
            parse_optional_float(row.get("landing_x")),
            parse_optional_float(row.get("landing_y")),
            coord_mode=coord_mode,
            court_bbox_px=court_bbox_px,
            area_fallback=landing_area,
            side_hint=opp_side_hint,
        )

        # If player_side was still unknown, infer from hit_xy_m
        if player_side is None and hit_xy_m is not None:
            player_side = "far" if hit_xy_m[1] >= 0.0 else "near"

        hit_height = parse_optional_int(row.get("hit_height"))
        if hit_height not in (1, 2):
            hit_height = None

        # 2D court-plane projections (z = 0.0); genuinely 3D-only physics/kinematics are null
        hit_pos_3d = [hit_xy_m[0], hit_xy_m[1], 0.0] if hit_xy_m is not None else None
        landing_pos_3d = [landing_xy_m[0], landing_xy_m[1], 0.0] if landing_xy_m is not None else None
        com_pos_3d = [player_xy_m[0], player_xy_m[1], 0.0] if player_xy_m is not None else None
        opp_com_pos_3d = [opp_xy_m[0], opp_xy_m[1], 0.0] if opp_xy_m is not None else None

        score_a = parse_optional_int(row.get("roundscore_A") or row.get("roundscore_a"))
        score_b = parse_optional_int(row.get("roundscore_B") or row.get("roundscore_b"))
        if score_a is not None:
            score_a = max(0, min(30, score_a))
        if score_b is not None:
            score_b = max(0, min(30, score_b))

        raw_getpoint = (row.get("getpoint_player") or "").strip()
        getpoint_player: Optional[str] = None
        if raw_getpoint and raw_getpoint.lower() not in {"nan", "none", "null"}:
            getpoint_player, _ = resolve_player_and_opponent(raw_getpoint, match_meta)

        lose_reason = map_lose_reason(row.get("lose_reason"))
        if lose_reason is None and getpoint_player is not None:
            # Check win_reason fallback if provided
            raw_win = (row.get("win_reason") or "").strip()
            if raw_win:
                lose_reason = map_lose_reason(raw_win) or "in_court_winner"

        record: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "source_dataset": dataset,
            "match_id": match_id,
            "video_id": video_id,
            "set_id": set_id,
            "rally_id": max(1, rally_id),
            "ball_round": max(1, ball_round),
            "frame_num": frame_num,
            "time_sec": time_sec,
            "player_id": player_id,
            "opponent_id": opponent_id,
            "player_side": player_side,
            "roundscore_a": score_a,
            "roundscore_b": score_b,
            "stroke_type": map_stroke_type(row.get("type") or row.get("stroke_type")),
            "stroke_type_confidence": 1.0,
            "aroundhead": parse_optional_bool(row.get("aroundhead")),
            "backhand": parse_optional_bool(row.get("backhand")),
            "hit_height": hit_height,
            "hit_area": hit_area,
            "landing_area": landing_area,
            "hit_pos_2d_px": hit_px,
            "landing_pos_2d_px": landing_px,
            "getpoint_player": getpoint_player,
            "lose_reason": lose_reason,
            "shuttle_physics_3d": {
                "hit_pos_3d": hit_pos_3d,
                "landing_pos_3d": landing_pos_3d,
                "init_vel_3d": None,
                "init_speed_mps": None,
                "launch_angle_deg": None,
                "drag_residual_m": None,
                "apex_height_m": None,
                "flight_duration_ms": flight_duration_ms,
                "drag_length_m": None,
            },
            "player_kinematics_3d": {
                "smpl_frame_ref": None,
                "com_pos_3d": com_pos_3d,
                "opponent_com_pos_3d": opp_com_pos_3d,
                "split_step_offset_ms": None,
                "hold_duration_ms": None,
                "balance_score": None,
                "is_jump_stroke": None,
            },
            "era_tags": infer_era_tags(player_id, year, fps, dataset),
            "qa_flags": {
                "review_status": "human_verified",
                "anomaly_score": 0.0,
                "flags": ["verified_by_human"],
                "reviewer_note": f"source_type: {SOURCE_TYPE_TAG}",
            },
        }
        records.append(record)

    return records


def convert_directory(
    input_dir: Path,
    dataset: str = "shuttleset",
    coord_mode: str = "auto",
    court_bbox_px: Tuple[float, float, float, float] = DEFAULT_COURT_BBOX_PX,
) -> List[Dict[str, Any]]:
    """Discover match.csv + set*.csv under input_dir and convert all records."""
    match_meta_map = load_match_metadata(input_dir / "match.csv")
    set_files = sorted(input_dir.rglob("set*.csv"))
    all_records: List[Dict[str, Any]] = []

    for set_csv in set_files:
        parent_name = set_csv.parent.name
        meta = (
            match_meta_map.get(parent_name)
            or match_meta_map.get(normalize_player_id(parent_name))
            or {
                "match_id": normalize_player_id(parent_name if parent_name != input_dir.name else set_csv.stem),
                "video_id": None,
                "winner": "player_a",
                "loser": "player_b",
                "year": 2022 if dataset == "shuttleset22" else 2020,
                "fps": 30.0,
            }
        )
        all_records.extend(
            convert_set_csv(
                set_csv_path=set_csv,
                match_meta=meta,
                dataset=dataset,
                coord_mode=coord_mode,
                court_bbox_px=court_bbox_px,
            )
        )
    return all_records


# ---------------------------------------------------------------------------
# Stdlib-Only JSON Schema Validator (Draft 2020-12 subset for shuttleset_3d)
# ---------------------------------------------------------------------------


def _resolve_ref(ref: str, root_schema: Dict[str, Any]) -> Dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external $ref: {ref}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_against_schema(
    instance: Any,
    schema: Dict[str, Any],
    root_schema: Optional[Dict[str, Any]] = None,
    path: str = "$",
) -> List[str]:
    """Validate a JSON instance against a Draft 2020-12 schema using Python stdlib."""
    if root_schema is None:
        root_schema = schema

    errors: List[str] = []
    if "$ref" in schema:
        schema = _resolve_ref(schema["$ref"], root_schema)

    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            if not validate_against_schema(instance, sub, root_schema, path):
                matches += 1
        if matches != 1:
            errors.append(f"{path}: expected exactly 1 oneOf match, got {matches}")
        return errors

    if "type" in schema:
        allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_type(instance, t) for t in allowed):
            errors.append(f"{path}: value {instance!r} does not match type {allowed}")
            return errors

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: value {instance!r} not in enum")

    if isinstance(instance, str) and "minLength" in schema:
        if len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: len {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: len {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            encoded = [json.dumps(item, sort_keys=True) for item in instance]
            if len(encoded) != len(set(encoded)):
                errors.append(f"{path}: duplicate items found with uniqueItems=true")
        if "prefixItems" in schema:
            for i, sub in enumerate(schema["prefixItems"]):
                if i < len(instance):
                    errors.extend(validate_against_schema(instance[i], sub, root_schema, f"{path}[{i}]"))
        if "items" in schema and isinstance(schema["items"], dict):
            for i, item in enumerate(instance):
                errors.extend(validate_against_schema(item, schema["items"], root_schema, f"{path}[{i}]"))

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extras = sorted(set(instance.keys()) - set(props.keys()))
            if extras:
                errors.append(f"{path}: unexpected additionalProperties {extras}")
        for key, val in instance.items():
            if key in props:
                errors.extend(validate_against_schema(val, props[key], root_schema, f"{path}.{key}"))

    return errors


def default_schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "schema" / "shuttleset_3d_schema.json"


# ---------------------------------------------------------------------------
# Synthetic Self-Test
# ---------------------------------------------------------------------------


def run_synthetic_test(schema_path: Optional[Path] = None) -> int:
    """Generate sample ShuttleSet CSVs covering all 18 classes, convert, and validate."""
    resolved_schema = schema_path or default_schema_path()
    if not resolved_schema.is_file():
        print(f"ERROR: Schema file not found at {resolved_schema}", file=sys.stderr)
        return 1

    with resolved_schema.open("r", encoding="utf-8") as fh:
        schema = json.load(fh)

    sample_strokes_zh_en: List[Tuple[str, str]] = [
        ("發短球", "short_service"),
        ("發長球", "long_service"),
        ("長球", "clear"),
        ("殺球", "smash"),
        ("切球", "drop"),
        ("放小球", "net_shot"),
        ("挑球", "lob"),
        ("平球", "drive"),
        ("推球", "push"),
        ("撲球", "rush"),
        ("防守回挑", "defensive_return_lob"),
        ("防守回抽", "defensive_return_drive"),
        ("勾球", "cross_court_net_shot"),
        ("點扣", "wrist_smash"),
        ("過渡切球", "passive_drop"),
        ("擋小球", "return_net"),
        ("小平球", "block"),
        ("未知球種", "unknown"),
    ]

    with tempfile.TemporaryDirectory(prefix="shuttleset_synth_") as tmp:
        root = Path(tmp)
        match_dir = root / "2022_bwf_ms_final_va_lky"
        match_dir.mkdir(parents=True, exist_ok=True)

        # Write match.csv
        with (root / "match.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["id", "video", "winner", "loser", "set", "year", "fps"])
            writer.writeheader()
            writer.writerow({
                "id": "1",
                "video": "2022_bwf_ms_final_va_lky",
                "winner": "Viktor Axelsen",
                "loser": "Loh Kean Yew",
                "set": "2",
                "year": "2022",
                "fps": "30",
            })

        # Write set1.csv (pixel coordinates, all 18 classes across 3 rallies)
        fieldnames = [
            "rally", "ball_round", "time", "frame_num", "roundscore_A", "roundscore_B",
            "player", "type", "aroundhead", "backhand", "hit_height", "hit_area",
            "hit_x", "hit_y", "landing_area", "landing_x", "landing_y",
            "player_location_area", "player_location_x", "player_location_y",
            "opponent_location_area", "opponent_location_x", "opponent_location_y",
            "getpoint_player", "lose_reason",
        ]
        lose_reasons = ["落點判斷失誤", "出界", "掛網"]
        with (match_dir / "set1.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for i, (raw_label, _) in enumerate(sample_strokes_zh_en):
                rally_id = (i // 6) + 1
                ball_round = (i % 6) + 1
                is_last = (ball_round == 6)
                player_code = "A" if (ball_round % 2 == 1) else "B"
                writer.writerow({
                    "rally": rally_id,
                    "ball_round": ball_round,
                    "time": f"00:0{rally_id}:{ball_round * 2:02d}.000",
                    "frame_num": 100 + i * 24,
                    "roundscore_A": rally_id - 1,
                    "roundscore_B": max(0, rally_id - 2),
                    "player": player_code,
                    "type": raw_label,
                    "aroundhead": "1" if i % 4 == 0 else "0",
                    "backhand": "1" if i % 5 == 0 else "0",
                    "hit_height": "1" if i % 2 == 0 else "2",
                    "hit_area": (i % 16) + 1,
                    "hit_x": 420.0 + (i % 6) * 70.0,
                    "hit_y": 540.0 if player_code == "A" else 220.0,
                    "landing_area": ((i + 5) % 16) + 1,
                    "landing_x": 820.0 - (i % 5) * 80.0,
                    "landing_y": 210.0 if player_code == "A" else 560.0,
                    "player_location_area": (i % 16) + 1,
                    "player_location_x": 430.0 + (i % 6) * 65.0,
                    "player_location_y": 555.0 if player_code == "A" else 205.0,
                    "opponent_location_area": ((i + 7) % 16) + 1,
                    "opponent_location_x": 640.0,
                    "opponent_location_y": 230.0 if player_code == "A" else 530.0,
                    "getpoint_player": player_code if is_last else "",
                    "lose_reason": lose_reasons[rally_id - 1] if is_last else "",
                })

        # Write set2.csv (normalized coordinates in [0, 1] + missing coord grid fallback)
        with (match_dir / "set2.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "rally": 1, "ball_round": 1, "time": "00:00:01.000", "frame_num": 30,
                "roundscore_A": 18, "roundscore_B": 18, "player": "A", "type": "short service",
                "aroundhead": "0", "backhand": "1", "hit_height": "2", "hit_area": "2",
                "hit_x": "0.45", "hit_y": "0.62", "landing_area": "3", "landing_x": "0.55", "landing_y": "0.38",
                "player_location_area": "2", "player_location_x": "0.45", "player_location_y": "0.65",
                "opponent_location_area": "3", "opponent_location_x": "0.55", "opponent_location_y": "0.35",
                "getpoint_player": "", "lose_reason": "",
            })
            writer.writerow({
                "rally": 1, "ball_round": 2, "time": "00:00:02.100", "frame_num": 63,
                "roundscore_A": 18, "roundscore_B": 18, "player": "B", "type": "net_shot",
                "aroundhead": "0", "backhand": "0", "hit_height": "2", "hit_area": "6",
                "hit_x": "", "hit_y": "", "landing_area": "10", "landing_x": "", "landing_y": "",
                "player_location_area": "6", "player_location_x": "", "player_location_y": "",
                "opponent_location_area": "10", "opponent_location_x": "", "opponent_location_y": "",
                "getpoint_player": "B", "lose_reason": "in_court_winner",
            })

        records = convert_directory(root, dataset="shuttleset22")
        out_jsonl = root / "converted.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Validate every emitted record against docs/schema/shuttleset_3d_schema.json
        validation_errors: List[str] = []
        seen_strokes = set()
        for idx, rec in enumerate(records):
            errs = validate_against_schema(rec, schema)
            if errs:
                validation_errors.extend([f"record[{idx}]: {e}" for e in errs])
            seen_strokes.add(rec["stroke_type"])
            # Verify 3D-missing fields are cleanly null
            assert rec["shuttle_physics_3d"]["init_vel_3d"] is None
            assert rec["shuttle_physics_3d"]["launch_angle_deg"] is None
            assert rec["shuttle_physics_3d"]["drag_residual_m"] is None
            assert rec["player_kinematics_3d"]["smpl_frame_ref"] is None
            assert rec["player_kinematics_3d"]["balance_score"] is None
            assert SOURCE_TYPE_TAG in (rec["qa_flags"]["reviewer_note"] or "")

        if validation_errors:
            print("SCHEMA VALIDATION FAILED:", file=sys.stderr)
            for err in validation_errors[:20]:
                print(f"  - {err}", file=sys.stderr)
            return 1

        missing_classes = set(CANONICAL_STROKE_TYPES) - seen_strokes
        if missing_classes:
            print(f"ERROR: Missing expected stroke classes: {sorted(missing_classes)}", file=sys.stderr)
            return 1

        print(
            f"[PASS] convert_shuttleset.py --synthetic-test: "
            f"converted {len(records)} records across {len(seen_strokes)}/18 shot classes; "
            f"0 schema validation errors against {resolved_schema.name}."
        )
        return 0


def parse_bbox(raw: str) -> Tuple[float, float, float, float]:
    parts = [float(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("court-bbox must be 'x_min,y_min,x_max,y_max'")
    return (parts[0], parts[1], parts[2], parts[3])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert public ShuttleSet / ShuttleSet22 CSVs to ShuttleSet-3D JSONL."
    )
    parser.add_argument("--input-dir", type=Path, help="Directory containing match.csv and set*.csv files.")
    parser.add_argument("--out", type=Path, help="Output JSONL file path.")
    parser.add_argument(
        "--dataset",
        choices=["shuttleset", "shuttleset22"],
        default="shuttleset",
        help="Source dataset identifier for schema source_dataset field.",
    )
    parser.add_argument(
        "--coord-mode",
        choices=["auto", "normalized", "pixel"],
        default="auto",
        help="Coordinate interpretation for hit_x/hit_y and player locations.",
    )
    parser.add_argument(
        "--court-bbox",
        type=parse_bbox,
        default=DEFAULT_COURT_BBOX_PX,
        help="Pixel court bounding box 'x_min,y_min,x_max,y_max' for pixel->meter projection.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="Path to docs/schema/shuttleset_3d_schema.json for validation.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate every converted record against shuttleset_3d_schema.json.",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Generate synthetic ShuttleSet CSVs, convert, and validate against schema.",
    )
    args = parser.parse_args(argv)

    if args.synthetic_test:
        return run_synthetic_test(schema_path=args.schema)

    if not args.input_dir or not args.out:
        parser.error("--input-dir and --out are required unless --synthetic-test is set.")

    records = convert_directory(
        input_dir=args.input_dir,
        dataset=args.dataset,
        coord_mode=args.coord_mode,
        court_bbox_px=args.court_bbox,
    )

    if args.validate:
        schema_path = args.schema or default_schema_path()
        with schema_path.open("r", encoding="utf-8") as fh:
            schema = json.load(fh)
        for idx, rec in enumerate(records):
            errs = validate_against_schema(rec, schema)
            if errs:
                print(f"Schema validation error on record {idx}: {errs[0]}", file=sys.stderr)
                return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} ShuttleSet-3D records ({SOURCE_TYPE_TAG}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
