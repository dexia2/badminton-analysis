#!/usr/bin/env python3
"""Minimal-human-effort QA anomaly flagger for badminton 3D CV rally outputs.

Reads per-rally tracking/physics JSON files (from a directory or a single
aggregated JSON list), computes four normalized anomaly indicators:

1. Physics aerodynamic drag residual (``physics_drag_residual``)
2. Shuttlecock missing-frame ratio (``missing_frame_ratio``)
3. Impossible shuttlecock velocity jumps (``impossible_velocity_jump_ratio``)
4. Low player 3D/2D pose confidence (``low_pose_confidence_ratio``)

Combines them into a ranked composite anomaly score and exports the top N%
(default: top 5%) as a prioritized QA review queue (JSON and optional CSV) so
human reviewers only inspect flagged rallies.

Example usage:
    python3 qa_anomaly_flagger.py \
        --input data/rally_outputs/ \
        --output-json data/qa_review_queue.json \
        --output-csv data/qa_review_queue.csv \
        --top-percent 5.0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("qa_anomaly_flagger")

# Physical ceiling for badminton shuttlecock speed (~157 m/s = 565 km/h Guinness record).
# Default threshold flags frame-to-frame jumps above 145 m/s as likely tracking glitches.
DEFAULT_MAX_VALID_SPEED_MPS = 145.0
DEFAULT_POSE_CONF_THRESHOLD = 0.50


@dataclass
class RallyMetrics:
    """Raw and normalized QA indicators computed for a single rally."""

    rally_id: str
    match_id: str
    source_file: str
    frame_count: int
    physics_drag_residual_m: float
    missing_frame_ratio: float
    impossible_velocity_jumps: int
    impossible_velocity_jump_ratio: float
    low_pose_confidence_ratio: float
    mean_pose_confidence: float | None
    composite_anomaly_score: float = 0.0
    rank: int = 0
    percentile: float = 0.0
    flagged: bool = False
    flag_reasons: list[str] | None = None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _compute_missing_ratio(rally: dict[str, Any]) -> tuple[int, float]:
    """Extract or compute shuttlecock missing-frame ratio."""
    frames = rally.get("frames") or rally.get("shuttle_trajectory") or []
    frame_count = int(rally.get("frame_count") or len(frames) or 0)

    if "missing_frame_ratio" in rally and rally["missing_frame_ratio"] is not None:
        return frame_count, max(0.0, min(1.0, _safe_float(rally["missing_frame_ratio"])))

    if not frames:
        return 0, 1.0

    missing = 0
    for f in frames:
        visible = f.get("visible", f.get("shuttle_visible"))
        pos = f.get("pos_3d") or f.get("xyz")
        if visible is False or visible == 0:
            missing += 1
        elif visible is None and pos is None and f.get("x") is None:
            missing += 1

    return len(frames), round(missing / len(frames), 6)


def _compute_velocity_jumps(
    rally: dict[str, Any],
    default_fps: float,
    max_valid_speed_mps: float,
) -> tuple[int, float]:
    """Extract or compute count and ratio of impossible shuttle velocity jumps."""
    frames = rally.get("frames") or rally.get("shuttle_trajectory") or []
    frame_count = max(1, int(rally.get("frame_count") or len(frames) or 1))

    if "impossible_velocity_jumps" in rally and rally["impossible_velocity_jumps"] is not None:
        jumps = max(0, int(rally["impossible_velocity_jumps"]))
        return jumps, round(jumps / frame_count, 6)

    fps = _safe_float(rally.get("fps"), default_fps)
    if fps <= 0:
        fps = default_fps

    jumps = 0
    prev_pos: tuple[float, float, float] | None = None
    prev_idx: int | None = None

    for i, f in enumerate(frames):
        pos = f.get("pos_3d") or f.get("xyz")
        visible = f.get("visible", f.get("shuttle_visible", True))
        if not visible or not isinstance(pos, (list, tuple)) or len(pos) < 3:
            continue
        curr_pos = (_safe_float(pos[0]), _safe_float(pos[1]), _safe_float(pos[2]))
        curr_idx = int(f.get("frame_idx", i))

        if prev_pos is not None and prev_idx is not None and curr_idx > prev_idx:
            dt = (curr_idx - prev_idx) / fps
            if dt > 0:
                dist = math.dist(prev_pos, curr_pos)
                speed_mps = dist / dt
                if speed_mps > max_valid_speed_mps:
                    jumps += 1

        prev_pos = curr_pos
        prev_idx = curr_idx

    return jumps, round(jumps / frame_count, 6)


def _compute_pose_confidence(
    rally: dict[str, Any],
    pose_conf_threshold: float,
) -> tuple[float, float | None]:
    """Extract or compute low-pose-confidence frame ratio and mean confidence."""
    if (
        "low_pose_confidence_ratio" in rally
        and rally["low_pose_confidence_ratio"] is not None
    ):
        low_ratio = max(0.0, min(1.0, _safe_float(rally["low_pose_confidence_ratio"])))
        mean_conf = (
            _safe_float(rally["mean_pose_confidence"])
            if rally.get("mean_pose_confidence") is not None
            else None
        )
        return round(low_ratio, 6), (round(mean_conf, 4) if mean_conf is not None else None)

    pose_scores: list[float] = []
    if isinstance(rally.get("pose_confidences"), list):
        pose_scores = [_safe_float(v) for v in rally["pose_confidences"] if v is not None]
    else:
        frames = rally.get("frames") or rally.get("pose_frames") or []
        for f in frames:
            if "pose_confidence" in f and f["pose_confidence"] is not None:
                pose_scores.append(_safe_float(f["pose_confidence"]))
            elif isinstance(f.get("players"), list):
                p_confs = [
                    _safe_float(p.get("confidence"))
                    for p in f["players"]
                    if isinstance(p, dict) and p.get("confidence") is not None
                ]
                if p_confs:
                    pose_scores.append(min(p_confs))

    if not pose_scores:
        if rally.get("mean_pose_confidence") is not None:
            mean_c = max(0.0, min(1.0, _safe_float(rally["mean_pose_confidence"])))
            # Smooth penalty when only aggregate mean confidence is provided.
            deficit = max(0.0, (pose_conf_threshold - mean_c) / max(pose_conf_threshold, 1e-6))
            return round(deficit, 6), round(mean_c, 4)
        return 0.0, None

    low_count = sum(1 for c in pose_scores if c < pose_conf_threshold)
    return round(low_count / len(pose_scores), 6), round(statistics.fmean(pose_scores), 4)


def extract_rally_metrics(
    rally: dict[str, Any],
    source_file: str,
    default_fps: float,
    max_valid_speed_mps: float,
    pose_conf_threshold: float,
) -> RallyMetrics:
    """Parse a single rally JSON object into structured QA metrics."""
    rally_id = str(rally.get("rally_id") or Path(source_file).stem)
    match_id = str(rally.get("match_id") or "unknown_match")

    physics_residual = max(
        0.0,
        _safe_float(
            rally.get("physics_drag_residual_m", rally.get("physics_drag_residual", 0.0))
        ),
    )
    frame_count, missing_ratio = _compute_missing_ratio(rally)
    jumps, jump_ratio = _compute_velocity_jumps(rally, default_fps, max_valid_speed_mps)
    low_pose_ratio, mean_pose_conf = _compute_pose_confidence(rally, pose_conf_threshold)

    return RallyMetrics(
        rally_id=rally_id,
        match_id=match_id,
        source_file=source_file,
        frame_count=frame_count,
        physics_drag_residual_m=round(physics_residual, 6),
        missing_frame_ratio=missing_ratio,
        impossible_velocity_jumps=jumps,
        impossible_velocity_jump_ratio=jump_ratio,
        low_pose_confidence_ratio=low_pose_ratio,
        mean_pose_confidence=mean_pose_conf,
    )


def robust_normalize(values: list[float]) -> list[float]:
    """Normalize a non-negative metric vector to [0, +inf) using median/MAD scaling.

    Falls back to max-scaling if MAD is zero (common when most rallies are clean).
    """
    if not values:
        return []
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)

    if mad > 1e-9:
        scale = 1.4826 * mad
        return [max(0.0, (v - med) / scale) for v in values]

    max_v = max(values)
    if max_v > 1e-9:
        return [v / max_v for v in values]
    return [0.0 for _ in values]


def score_and_flag_rallies(
    metrics_list: list[RallyMetrics],
    top_percent: float,
    weights: dict[str, float],
    hard_residual_m: float,
    hard_missing_ratio: float,
    hard_pose_low_ratio: float,
) -> list[RallyMetrics]:
    """Compute composite anomaly scores, rank rallies, and mark top N% for QA review."""
    if not metrics_list:
        return []

    norm_res = robust_normalize([m.physics_drag_residual_m for m in metrics_list])
    norm_miss = robust_normalize([m.missing_frame_ratio for m in metrics_list])
    norm_jump = robust_normalize([m.impossible_velocity_jump_ratio for m in metrics_list])
    norm_pose = robust_normalize([m.low_pose_confidence_ratio for m in metrics_list])

    weight_sum = sum(weights.values()) or 1.0

    for idx, m in enumerate(metrics_list):
        score = (
            weights["physics_drag_residual"] * norm_res[idx]
            + weights["missing_frame_ratio"] * norm_miss[idx]
            + weights["impossible_velocity_jumps"] * norm_jump[idx]
            + weights["low_pose_confidence"] * norm_pose[idx]
        ) / weight_sum
        m.composite_anomaly_score = round(score, 4)

        reasons: list[str] = []
        if m.physics_drag_residual_m >= hard_residual_m or norm_res[idx] >= 2.5:
            reasons.append(f"high_drag_residual({m.physics_drag_residual_m:.3f}m)")
        if m.missing_frame_ratio >= hard_missing_ratio or norm_miss[idx] >= 2.5:
            reasons.append(f"high_missing_frames({m.missing_frame_ratio:.1%})")
        if m.impossible_velocity_jumps > 0:
            reasons.append(f"velocity_jumps({m.impossible_velocity_jumps})")
        if m.low_pose_confidence_ratio >= hard_pose_low_ratio or norm_pose[idx] >= 2.5:
            reasons.append(f"low_pose_conf({m.low_pose_confidence_ratio:.1%})")
        m.flag_reasons = reasons

    ranked = sorted(
        metrics_list,
        key=lambda m: (
            m.composite_anomaly_score,
            m.impossible_velocity_jumps,
            m.physics_drag_residual_m,
            m.missing_frame_ratio,
        ),
        reverse=True,
    )

    total = len(ranked)
    flag_count = max(1, math.ceil(total * (top_percent / 100.0)))

    for rank_idx, m in enumerate(ranked, start=1):
        m.rank = rank_idx
        m.percentile = round(100.0 * (1.0 - (rank_idx - 1) / total), 2)
        m.flagged = rank_idx <= flag_count
        if m.flagged and not m.flag_reasons:
            m.flag_reasons = ["top_percentile_composite_score"]

    return ranked


def load_rallies(input_path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Load rally JSON objects from a file or directory."""
    records: list[tuple[str, dict[str, Any]]] = []

    if input_path.is_file():
        with input_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    records.append((str(input_path), item))
        elif isinstance(data, dict):
            if isinstance(data.get("rallies"), list):
                for item in data["rallies"]:
                    if isinstance(item, dict):
                        records.append((str(input_path), item))
            else:
                records.append((str(input_path), data))
        return records

    if input_path.is_dir():
        for json_file in sorted(input_path.rglob("*.json")):
            with json_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        records.append((str(json_file), item))
            elif isinstance(data, dict):
                if isinstance(data.get("rallies"), list):
                    for item in data["rallies"]:
                        if isinstance(item, dict):
                            records.append((str(json_file), item))
                else:
                    records.append((str(json_file), data))
        return records

    raise FileNotFoundError(f"Input path not found: {input_path}")


def write_csv_queue(flagged: list[RallyMetrics], csv_path: Path) -> None:
    """Export flagged QA review queue to CSV for spreadsheet inspection."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "match_id",
        "rally_id",
        "composite_anomaly_score",
        "percentile",
        "physics_drag_residual_m",
        "missing_frame_ratio",
        "impossible_velocity_jumps",
        "low_pose_confidence_ratio",
        "mean_pose_confidence",
        "flag_reasons",
        "source_file",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in flagged:
            writer.writerow(
                {
                    "rank": m.rank,
                    "match_id": m.match_id,
                    "rally_id": m.rally_id,
                    "composite_anomaly_score": m.composite_anomaly_score,
                    "percentile": m.percentile,
                    "physics_drag_residual_m": m.physics_drag_residual_m,
                    "missing_frame_ratio": m.missing_frame_ratio,
                    "impossible_velocity_jumps": m.impossible_velocity_jumps,
                    "low_pose_confidence_ratio": m.low_pose_confidence_ratio,
                    "mean_pose_confidence": m.mean_pose_confidence,
                    "flag_reasons": "; ".join(m.flag_reasons or []),
                    "source_file": m.source_file,
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute anomaly scores over per-rally CV JSONs and export top-N% QA queue."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a directory of per-rally JSON files or a single aggregated JSON file.",
    )
    parser.add_argument(
        "--output-json",
        default="data/qa_review_queue.json",
        help="Output path for ranked QA review queue JSON.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional output path for ranked QA review queue CSV.",
    )
    parser.add_argument(
        "--top-percent",
        type=float,
        default=5.0,
        help="Percentage of highest-anomaly rallies to flag for human QA (default: 5.0).",
    )
    parser.add_argument(
        "--default-fps",
        type=float,
        default=30.0,
        help="Fallback FPS when rally JSON omits 'fps' (default: 30.0).",
    )
    parser.add_argument(
        "--max-valid-speed-mps",
        type=float,
        default=DEFAULT_MAX_VALID_SPEED_MPS,
        help=f"Shuttlecock speed threshold (m/s) for impossible jumps (default: {DEFAULT_MAX_VALID_SPEED_MPS}).",
    )
    parser.add_argument(
        "--pose-conf-threshold",
        type=float,
        default=DEFAULT_POSE_CONF_THRESHOLD,
        help=f"Per-frame pose confidence threshold below which a frame is flagged (default: {DEFAULT_POSE_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--w-residual",
        type=float,
        default=0.35,
        help="Weight for physics drag residual (default: 0.35).",
    )
    parser.add_argument(
        "--w-missing",
        type=float,
        default=0.25,
        help="Weight for missing-frame ratio (default: 0.25).",
    )
    parser.add_argument(
        "--w-velocity",
        type=float,
        default=0.25,
        help="Weight for impossible shuttle velocity jumps (default: 0.25).",
    )
    parser.add_argument(
        "--w-pose",
        type=float,
        default=0.15,
        help="Weight for low pose confidence ratio (default: 0.15).",
    )
    parser.add_argument(
        "--hard-residual-m",
        type=float,
        default=0.35,
        help="Explicit reason threshold for physics drag residual in meters (default: 0.35).",
    )
    parser.add_argument(
        "--hard-missing-ratio",
        type=float,
        default=0.20,
        help="Explicit reason threshold for missing-frame ratio (default: 0.20).",
    )
    parser.add_argument(
        "--hard-pose-low-ratio",
        type=float,
        default=0.25,
        help="Explicit reason threshold for low-pose-confidence ratio (default: 0.25).",
    )
    parser.add_argument(
        "--include-all-in-json",
        action="store_true",
        help="Include all scored rallies in JSON output (in addition to flagged review_queue).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not (0.0 < args.top_percent <= 100.0):
        LOGGER.error("--top-percent must be in (0, 100], got %s", args.top_percent)
        return 2

    raw_records = load_rallies(Path(args.input))
    if not raw_records:
        LOGGER.warning("No rally JSON records found under %s", args.input)

    metrics = [
        extract_rally_metrics(
            rally=rec,
            source_file=src,
            default_fps=args.default_fps,
            max_valid_speed_mps=args.max_valid_speed_mps,
            pose_conf_threshold=args.pose_conf_threshold,
        )
        for src, rec in raw_records
    ]

    weights = {
        "physics_drag_residual": args.w_residual,
        "missing_frame_ratio": args.w_missing,
        "impossible_velocity_jumps": args.w_velocity,
        "low_pose_confidence": args.w_pose,
    }

    ranked = score_and_flag_rallies(
        metrics_list=metrics,
        top_percent=args.top_percent,
        weights=weights,
        hard_residual_m=args.hard_residual_m,
        hard_missing_ratio=args.hard_missing_ratio,
        hard_pose_low_ratio=args.hard_pose_low_ratio,
    )
    flagged = [m for m in ranked if m.flagged]

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(args.input),
        "config": {
            "top_percent": args.top_percent,
            "default_fps": args.default_fps,
            "max_valid_speed_mps": args.max_valid_speed_mps,
            "pose_conf_threshold": args.pose_conf_threshold,
            "weights": weights,
        },
        "summary": {
            "total_rallies": len(ranked),
            "flagged_rallies": len(flagged),
            "flagged_ratio": round(len(flagged) / len(ranked), 4) if ranked else 0.0,
        },
        "review_queue": [asdict(m) for m in flagged],
    }
    if args.include_all_in_json:
        payload["all_rallies"] = [asdict(m) for m in ranked]

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    if args.output_csv:
        write_csv_queue(flagged, Path(args.output_csv))

    LOGGER.info(
        "Scored %d rallies -> flagged %d (top %.1f%%) to %s",
        len(ranked),
        len(flagged),
        args.top_percent,
        out_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
