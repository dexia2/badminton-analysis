#!/usr/bin/env python3
"""Fixed broadcast camera filter and active rally interval segmenter.

Detects stationary high-back broadcast camera segments and active in-play
rally intervals from a badminton match video, exporting ``rallies.json`` for
downstream CV stages (homography, TrackNetV3, MonoTrack/HitNet, GVHMR).

Supports three execution modes:
1. Video mode (``--video``): Uses OpenCV (``cv2``) to sample frames, detect
   shot boundaries, filter for stationary broadcast court views, and segment
   active rally intervals via court-ROI motion energy.
2. Metadata-only mode (``--metadata-json`` or ``--duration-sec``): Generates
   deterministic coarse segments from video probe metadata without requiring
   OpenCV or local media files.
3. Synthetic test mode (``--synthetic-test``): Runs the full segmentation
   algorithm over a deterministic synthetic match timeline (broadcast shots,
   replays, close-ups, and active rallies) so the CLI can be unit-tested
   without video files or OpenCV.

Example usage:
    python3 rally_segmenter.py \\
        --video data/raw_videos/LD_2012_OG_F.mp4 \\
        --match-id LD_2012_OG_F \\
        --output data/rallies/LD_2012_OG_F_rallies.json

    python3 rally_segmenter.py --synthetic-test --output /tmp/rallies.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("rally_segmenter")


@dataclass
class FrameSignal:
    """Per-sample diagnostic signals extracted from a video or synthetic timeline."""

    frame_idx: int
    time_sec: float
    scene_diff: float
    camera_motion: float
    court_visibility: float
    rally_activity: float
    # Optional 32x18 grayscale thumbnail (0..1) used to identify the main broadcast view.
    view_sig: list[float] | None = None


@dataclass
class CameraSegment:
    """Contiguous shot evaluated for fixed broadcast camera suitability."""

    segment_id: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    is_fixed_camera: bool
    camera_motion_score: float
    court_visibility_score: float
    rejection_reasons: list[str]


@dataclass
class RallyInterval:
    """Detected active in-play rally interval inside a fixed-camera segment."""

    rally_id: str
    rally_index: int
    segment_id: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    activity_score: float
    camera_motion_score: float
    court_visibility_score: float


def _import_cv2() -> tuple[Any, Any]:
    """Lazily import cv2 and numpy; return (None, None) if unavailable."""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        return cv2, np
    except ImportError:
        return None, None


def _estimate_court_visibility(frame_bgr: Any, cv2: Any, np: Any) -> float:
    """Estimate fraction of central broadcast ROI matching court mat & white lines.

    BWF broadcast courts typically feature a green or blue synthetic mat with
    crisp white boundary lines occupying the central lower-to-mid region.
    """
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.22) : int(h * 0.90), int(w * 0.12) : int(w * 0.88)]
    if roi.size == 0:
        return 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Green court mat (H in 35..95) or Blue court mat (H in 95..135) with moderate saturation.
    green_mask = cv2.inRange(hsv, (35, 35, 35), (95, 255, 235))
    blue_mask = cv2.inRange(hsv, (95, 35, 35), (135, 255, 235))
    mat_mask = cv2.bitwise_or(green_mask, blue_mask)
    mat_ratio = float(np.count_nonzero(mat_mask)) / float(mat_mask.size)

    # White court lines (low saturation, high value).
    white_mask = cv2.inRange(hsv, (0, 0, 185), (180, 55, 255))
    white_ratio = float(np.count_nonzero(white_mask)) / float(white_mask.size)

    # Ideal broadcast court has substantial mat area (0.25-0.75) + some white lines (0.01-0.12).
    mat_score = min(1.0, mat_ratio / 0.45)
    line_score = min(1.0, white_ratio / 0.03) if white_ratio <= 0.20 else max(0.0, 1.0 - white_ratio)
    return round(0.75 * mat_score + 0.25 * line_score, 4)


def extract_video_signals(
    video_path: Path,
    sample_fps: float,
    max_duration_sec: float | None,
) -> tuple[dict[str, Any], list[FrameSignal]]:
    """Scan a match video with OpenCV and extract per-sample camera/rally signals."""
    cv2, np = _import_cv2()
    if cv2 is None or np is None:
        raise RuntimeError(
            "OpenCV (cv2) and numpy are required for --video mode. "
            "Install opencv-python-headless or use --synthetic-test / --metadata-json."
        )
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0

        step = max(1, int(round(fps / max(sample_fps, 0.25))))
        max_frames = (
            min(total_frames, int(max_duration_sec * fps))
            if (max_duration_sec is not None and total_frames > 0)
            else total_frames
        )

        signals: list[FrameSignal] = []
        prev_gray: Any = None
        prev_hist: Any = None
        frame_idx = 0

        while True:
            if max_frames > 0 and frame_idx >= max_frames:
                break
            # grab() for every frame keeps decoder state; retrieve() (BGR conversion) only on samples.
            if not cap.grab():
                break

            if frame_idx % step == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)

                if prev_gray is None or prev_hist is None:
                    scene_diff = 0.0
                    camera_motion = 0.0
                    rally_activity = 0.0
                else:
                    # Histogram Bhattacharyya distance in [0, 1] for hard cut detection.
                    scene_diff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))

                    # Background border strip (top 18% where crowd/venue stays static on fixed cam).
                    bg_diff = cv2.absdiff(gray[:32, :], prev_gray[:32, :])
                    camera_motion = float(np.mean(bg_diff)) / 255.0

                    # Central court ROI motion energy for active rally detection.
                    roi_curr = gray[40:162, 40:280]
                    roi_prev = prev_gray[40:162, 40:280]
                    roi_diff = cv2.absdiff(roi_curr, roi_prev)
                    # Subtract background jitter to isolate foreground player/shuttle motion.
                    rally_activity = max(0.0, float(np.mean(roi_diff)) / 255.0 - 0.5 * camera_motion)

                court_vis = _estimate_court_visibility(small, cv2, np)
                thumb = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
                view_sig = [round(float(v) / 255.0, 3) for v in thumb.flatten()]
                signals.append(
                    FrameSignal(
                        frame_idx=frame_idx,
                        time_sec=round(frame_idx / fps, 3),
                        scene_diff=round(scene_diff, 4),
                        camera_motion=round(camera_motion, 4),
                        court_visibility=court_vis,
                        rally_activity=round(rally_activity, 4),
                        view_sig=view_sig,
                    )
                )
                prev_gray = gray
                prev_hist = hist

            frame_idx += 1

        if total_frames == 0:
            total_frames = frame_idx
            duration_sec = round(total_frames / fps, 2)

        video_meta = {
            "fps": round(fps, 4),
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "width": width,
            "height": height,
            "sampled_frames": len(signals),
            "sample_fps": round(fps / step, 3),
        }
        return video_meta, signals
    finally:
        cap.release()


def generate_synthetic_signals(
    fps: float = 30.0,
    duration_sec: float = 180.0,
    sample_fps: float = 2.0,
) -> tuple[dict[str, Any], list[FrameSignal]]:
    """Build a deterministic synthetic broadcast match timeline for offline testing.

    Timeline layout (default 180s):
      - 0..8s:    Intro / scoreboard pan (non-fixed camera)
      - 8..58s:   Fixed broadcast camera with Rally 1 (11..26s) & Rally 2 (34..54s)
      - 58..70s:  Slow-motion replay / player close-up (non-fixed camera)
      - 70..130s: Fixed broadcast camera with Rally 3 (74..98s) & Rally 4 (107..126s)
      - 130..142s: Crowd & coach shot (non-fixed camera)
      - 142..180s: Fixed broadcast camera with Rally 5 (146..174s)
    """
    total_frames = int(round(duration_sec * fps))
    step = max(1, int(round(fps / max(sample_fps, 0.5))))
    cut_times = {8.0, 58.0, 70.0, 130.0, 142.0}
    fixed_windows = [(8.0, 58.0), (70.0, 130.0), (142.0, duration_sec)]
    rally_windows = [
        (11.0, 26.0),
        (34.0, 54.0),
        (74.0, 98.0),
        (107.0, 126.0),
        (146.0, 174.0),
    ]

    signals: list[FrameSignal] = []
    dt = step / fps
    for frame_idx in range(0, total_frames, step):
        t = frame_idx / fps
        is_cut = any(abs(t - ct) < dt * 0.6 for ct in cut_times)
        in_fixed = any(a <= t < b for a, b in fixed_windows)
        in_rally = any(a <= t < b for a, b in rally_windows)

        # Deterministic slight oscillation to exercise smoothing & median calculations.
        wobble = 0.004 * math.sin(t * 0.7)
        scene_diff = 0.72 if is_cut else (0.04 + abs(wobble))
        if in_fixed:
            camera_motion = max(0.0, 0.014 + wobble)
            court_vis = min(1.0, 0.78 + 0.03 * math.cos(t * 0.3))
            rally_activity = (0.095 + 0.015 * math.sin(t * 1.5)) if in_rally else (0.012 + abs(wobble))
        else:
            camera_motion = 0.14 + abs(wobble)
            court_vis = 0.18 + abs(wobble)
            rally_activity = 0.08

        signals.append(
            FrameSignal(
                frame_idx=frame_idx,
                time_sec=round(t, 3),
                scene_diff=round(scene_diff, 4),
                camera_motion=round(camera_motion, 4),
                court_visibility=round(court_vis, 4),
                rally_activity=round(rally_activity, 4),
            )
        )

    video_meta = {
        "fps": round(fps, 4),
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
        "width": 1920,
        "height": 1080,
        "sampled_frames": len(signals),
        "sample_fps": round(fps / step, 3),
    }
    return video_meta, signals


def generate_metadata_only_rallies(
    match_id: str,
    duration_sec: float,
    fps: float,
    width: int | None,
    height: int | None,
    chunk_rally_sec: float = 18.0,
    chunk_gap_sec: float = 12.0,
) -> tuple[dict[str, Any], list[CameraSegment], list[RallyInterval]]:
    """Build coarse placeholder fixed-camera and rally intervals from probe metadata only."""
    total_frames = int(round(duration_sec * fps))
    video_meta = {
        "fps": round(fps, 4),
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
        "width": width,
        "height": height,
        "sampled_frames": 0,
        "sample_fps": 0.0,
    }
    segment = CameraSegment(
        segment_id="seg_0001",
        start_frame=0,
        end_frame=max(0, total_frames - 1),
        start_sec=0.0,
        end_sec=round(duration_sec, 2),
        duration_sec=round(duration_sec, 2),
        is_fixed_camera=True,
        camera_motion_score=0.0,
        court_visibility_score=1.0,
        rejection_reasons=[],
    )

    rallies: list[RallyInterval] = []
    cursor = 5.0
    idx = 1
    while cursor + 4.0 < duration_sec:
        end_t = min(duration_sec, cursor + chunk_rally_sec)
        rallies.append(
            RallyInterval(
                rally_id=f"rally_{idx:04d}",
                rally_index=idx,
                segment_id=segment.segment_id,
                start_frame=int(round(cursor * fps)),
                end_frame=int(round(end_t * fps)),
                start_sec=round(cursor, 2),
                end_sec=round(end_t, 2),
                duration_sec=round(end_t - cursor, 2),
                activity_score=0.0,
                camera_motion_score=0.0,
                court_visibility_score=1.0,
            )
        )
        cursor = end_t + chunk_gap_sec
        idx += 1

    LOGGER.info(
        "[metadata-only] Generated %d coarse rally windows for %s (%.1fs @ %.2ffps)",
        len(rallies),
        match_id,
        duration_sec,
        fps,
    )
    return video_meta, [segment], rallies


def _sig_dist(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / max(1, len(a))


def _median_sig(shot: list[FrameSignal]) -> list[float] | None:
    sigs = [s.view_sig for s in shot[1:] if s.view_sig] or [s.view_sig for s in shot if s.view_sig]
    if not sigs:
        return None
    return [statistics.median(col) for col in zip(*sigs)]


def _apply_main_view_filter(
    shots_raw: list[list[FrameSignal]],
    shot_reasons: list[list[str]],
    max_dist: float,
    diag: dict[str, Any],
    ref_radius: float = 0.02,
) -> list[float] | None:
    """Reject candidate shots that are not the dominant (main broadcast) camera view.

    The reference is the shot whose *tight* neighbourhood (``ref_radius``) covers the most
    shot-seconds: the static main camera produces near-identical thumbnails (dist < 0.02),
    whereas a wide radius lets a "central" blend of several views win (seen on dark arenas).
    Shots within ``max_dist`` of that reference are kept.
    """
    cand = [i for i, r in enumerate(shot_reasons) if not r]
    sigs = {i: _median_sig(shots_raw[i]) for i in cand}
    cand = [i for i in cand if sigs[i] is not None]
    if not cand:
        diag["main_view"] = {"reference_shot": None, "candidates": 0}
        return None
    dur = {i: max(0.0, shots_raw[i][-1].time_sec - shots_raw[i][0].time_sec) for i in cand}
    best_i, best_cover = cand[0], -1.0
    for i in cand:
        cover = sum(dur[j] for j in cand if _sig_dist(sigs[i], sigs[j]) <= ref_radius)
        if cover > best_cover:
            best_i, best_cover = i, cover
    ref = sigs[best_i]
    kept = 0
    for i in cand:
        d = _sig_dist(ref, sigs[i])
        if d > max_dist:
            shot_reasons[i].append(f"not_main_view(dist={d:.3f}>{max_dist})")
        else:
            kept += 1
    diag["main_view"] = {
        "reference_shot_index": best_i + 1,
        "reference_start_sec": shots_raw[best_i][0].time_sec,
        "candidates": len(cand),
        "kept": kept,
        "reference_cover_sec": round(best_cover, 2),
        "kept_duration_sec": round(sum(dur[i] for i in cand if not any(r.startswith("not_main_view") for r in shot_reasons[i])), 2),
        "max_dist": max_dist,
        "ref_radius": ref_radius,
    }
    return ref


def segment_fixed_camera_and_rallies(
    signals: list[FrameSignal],
    fps: float,
    scene_cut_threshold: float,
    max_camera_motion: float,
    min_court_visibility: float,
    min_shot_sec: float,
    rally_activity_threshold: float,
    merge_gap_sec: float,
    min_rally_sec: float,
    max_rally_sec: float,
    pad_sec: float,
    main_view_only: bool = False,
    main_view_max_dist: float = 0.06,
    adaptive_activity_factor: float = 0.0,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[list[CameraSegment], list[RallyInterval]]:
    """Split sampled frame signals into shots, filter fixed camera, and extract rallies.

    ``main_view_only``: among shots passing the basic filters, keep only those whose
    median 32x18 thumbnail is within ``main_view_max_dist`` (mean abs diff) of the
    dominant view (the signature covering the most shot-seconds). Broadcasts mix the
    high-back main camera with side / low / overhead angles that also show the court;
    only the main view is usable for homography + TrackNetV3 + 3D reconstruction.

    ``adaptive_activity_factor`` > 0: replace the absolute rally-activity threshold with
    ``factor * median(activity)`` over the accepted shots (players are small in the
    wide main view, so absolute motion energy is ~5-10x lower than in close views).
    """
    diag = diagnostics if diagnostics is not None else {}
    if not signals:
        return [], []

    # 1. Shot boundary partitioning.
    shots_raw: list[list[FrameSignal]] = [[signals[0]]]
    for sig in signals[1:]:
        if sig.scene_diff >= scene_cut_threshold:
            shots_raw.append([sig])
        else:
            shots_raw[-1].append(sig)

    segments: list[CameraSegment] = []
    rallies: list[RallyInterval] = []
    rally_counter = 0

    shot_reasons: list[list[str]] = []
    for shot in shots_raw:
        duration_sec = max(0.0, shot[-1].time_sec - shot[0].time_sec)
        med_cam = round(statistics.median(s.camera_motion for s in shot), 4)
        med_court = round(statistics.median(s.court_visibility for s in shot), 4)
        reasons: list[str] = []
        if duration_sec < min_shot_sec:
            reasons.append(f"shot_too_short({duration_sec:.1f}s<{min_shot_sec}s)")
        if med_cam > max_camera_motion:
            reasons.append(f"camera_motion_high({med_cam:.4f}>{max_camera_motion})")
        if med_court < min_court_visibility:
            reasons.append(f"court_visibility_low({med_court:.4f}<{min_court_visibility})")
        shot_reasons.append(reasons)

    main_ref: list[float] | None = None
    if main_view_only:
        main_ref = _apply_main_view_filter(shots_raw, shot_reasons, main_view_max_dist, diag)

    def _in_main_view(sample: FrameSignal) -> bool:
        # Per-sample check: undetected dissolves/cuts to replays inside an accepted shot break the rally.
        if main_ref is None or not sample.view_sig:
            return True
        return _sig_dist(sample.view_sig, main_ref) <= main_view_max_dist

    threshold = rally_activity_threshold
    if adaptive_activity_factor > 0.0:
        pool = [s.rally_activity for shot, rs_ in zip(shots_raw, shot_reasons) if not rs_ for s in shot[1:]]
        if pool:
            threshold = round(adaptive_activity_factor * statistics.median(pool), 5)
    diag["rally_activity_threshold_used"] = threshold

    for seg_idx, shot in enumerate(shots_raw, start=1):
        start_sig = shot[0]
        end_sig = shot[-1]
        duration_sec = max(0.0, end_sig.time_sec - start_sig.time_sec)
        med_cam = round(statistics.median(s.camera_motion for s in shot), 4)
        med_court = round(statistics.median(s.court_visibility for s in shot), 4)
        reasons = shot_reasons[seg_idx - 1]

        is_fixed = len(reasons) == 0
        seg_id = f"seg_{seg_idx:04d}"
        segments.append(
            CameraSegment(
                segment_id=seg_id,
                start_frame=start_sig.frame_idx,
                end_frame=end_sig.frame_idx,
                start_sec=round(start_sig.time_sec, 2),
                end_sec=round(end_sig.time_sec, 2),
                duration_sec=round(duration_sec, 2),
                is_fixed_camera=is_fixed,
                camera_motion_score=med_cam,
                court_visibility_score=med_court,
                rejection_reasons=reasons,
            )
        )

        if not is_fixed:
            continue

        # 2. Extract active in-play runs inside this fixed-camera shot.
        active_runs: list[list[FrameSignal]] = []
        current_run: list[FrameSignal] = []
        # The first sample after a cut diffs against the previous shot: ignore it.
        for s in (shot[1:] if len(shot) > 1 else shot):
            if s.rally_activity >= threshold and _in_main_view(s):
                current_run.append(s)
            elif current_run:
                active_runs.append(current_run)
                current_run = []
        if current_run:
            active_runs.append(current_run)

        # Merge brief pauses (e.g., high clear apex / brief occlusion).
        merged_runs: list[list[FrameSignal]] = []
        for run in active_runs:
            if merged_runs and (run[0].time_sec - merged_runs[-1][-1].time_sec) <= merge_gap_sec:
                merged_runs[-1].extend(run)
            else:
                merged_runs.append(list(run))

        for run in merged_runs:
            raw_start = max(start_sig.time_sec, run[0].time_sec - pad_sec)
            raw_end = min(end_sig.time_sec, run[-1].time_sec + pad_sec)
            r_dur = raw_end - raw_start
            if r_dur < min_rally_sec or r_dur > max_rally_sec:
                continue

            rally_counter += 1
            mean_act = round(statistics.fmean(s.rally_activity for s in run), 4)
            rallies.append(
                RallyInterval(
                    rally_id=f"rally_{rally_counter:04d}",
                    rally_index=rally_counter,
                    segment_id=seg_id,
                    start_frame=int(round(raw_start * fps)),
                    end_frame=int(round(raw_end * fps)),
                    start_sec=round(raw_start, 2),
                    end_sec=round(raw_end, 2),
                    duration_sec=round(r_dur, 2),
                    activity_score=mean_act,
                    camera_motion_score=med_cam,
                    court_visibility_score=med_court,
                )
            )

    return segments, rallies


def _load_metadata_from_manifest(manifest_path: Path, match_id: str | None) -> tuple[str, float, float, int | None, int | None]:
    """Read duration/FPS/resolution from an ingest_and_filter.py manifest.json."""
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    entry: dict[str, Any] | None = None
    if isinstance(data, dict) and isinstance(data.get("entries"), list):
        entries = data["entries"]
        if match_id:
            entry = next((e for e in entries if e.get("match_id") == match_id), None)
        if entry is None and entries:
            entry = entries[0]
    elif isinstance(data, dict):
        entry = data

    if not entry:
        raise ValueError(f"No usable entry found in metadata file: {manifest_path}")

    resolved_id = match_id or str(entry.get("match_id") or manifest_path.stem)
    probe = entry.get("probe") if isinstance(entry.get("probe"), dict) else entry
    duration_sec = float(probe.get("duration_sec") or 180.0)
    fps = float(probe.get("fps") or 30.0)
    width = int(probe["width"]) if probe.get("width") else None
    height = int(probe["height"]) if probe.get("height") else None
    return resolved_id, duration_sec, fps, width, height


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect fixed broadcast camera segments and active rally intervals."
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Path to input match video (MP4/MKV). Requires OpenCV (cv2).",
    )
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="Optional manifest.json / probe JSON for metadata-only mode without video files.",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run deterministic synthetic match timeline test without video files.",
    )
    parser.add_argument(
        "--match-id",
        default="synthetic_match_001",
        help="Match identifier stored in rallies.json.",
    )
    parser.add_argument(
        "--output",
        default="data/rallies.json",
        help="Output path for rallies.json (default: data/rallies.json).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Sampling frequency in FPS for video scanning (default: 2.0).",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=180.0,
        help="Duration in seconds for --synthetic-test or metadata fallback (default: 180.0).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="FPS for --synthetic-test or metadata fallback (default: 30.0).",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=None,
        help="Optional cap on video seconds to scan (useful for quick pilot runs).",
    )
    parser.add_argument(
        "--scene-cut-threshold",
        type=float,
        default=0.35,
        help="Histogram Bhattacharyya distance threshold for shot cuts (default: 0.35).",
    )
    parser.add_argument(
        "--max-camera-motion",
        type=float,
        default=0.045,
        help="Max median background motion score for fixed camera shots (default: 0.045).",
    )
    parser.add_argument(
        "--min-court-visibility",
        type=float,
        default=0.45,
        help="Min median court visibility score for fixed camera shots (default: 0.45).",
    )
    parser.add_argument(
        "--min-shot-sec",
        type=float,
        default=4.0,
        help="Minimum shot duration in seconds to consider as fixed camera (default: 4.0).",
    )
    parser.add_argument(
        "--rally-activity-threshold",
        type=float,
        default=0.035,
        help="Court ROI motion threshold for active rally frames (default: 0.035).",
    )
    parser.add_argument(
        "--merge-gap-sec",
        type=float,
        default=2.0,
        help="Merge adjacent active intervals separated by <= this gap in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--min-rally-sec",
        type=float,
        default=3.0,
        help="Minimum rally duration in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--max-rally-sec",
        type=float,
        default=180.0,
        help="Maximum rally duration in seconds (default: 180.0).",
    )
    parser.add_argument(
        "--pad-sec",
        type=float,
        default=0.5,
        help="Pre/post padding in seconds added around each detected rally (default: 0.5).",
    )
    parser.add_argument(
        "--main-view-only",
        action="store_true",
        help="Keep only shots matching the dominant broadcast view (rejects side/low/overhead angles).",
    )
    parser.add_argument(
        "--main-view-max-dist",
        type=float,
        default=0.06,
        help="Max mean-abs thumbnail distance to the dominant view (default: 0.06).",
    )
    parser.add_argument(
        "--adaptive-activity-factor",
        type=float,
        default=0.0,
        help="If >0, rally threshold = factor * median activity of accepted shots (e.g. 0.6 for wide main views).",
    )
    parser.add_argument(
        "--signals-cache",
        default=None,
        help="Optional JSON path: reuse extracted video signals if present, else save them (for fast re-tuning).",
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

    match_id = args.match_id
    mode: str
    diagnostics: dict[str, Any] = {}

    if args.synthetic_test:
        mode = "synthetic"
        video_meta, signals = generate_synthetic_signals(
            fps=args.fps,
            duration_sec=args.duration_sec,
            sample_fps=args.sample_fps,
        )
        segments, rallies = segment_fixed_camera_and_rallies(
            signals=signals,
            fps=video_meta["fps"],
            scene_cut_threshold=args.scene_cut_threshold,
            max_camera_motion=args.max_camera_motion,
            min_court_visibility=args.min_court_visibility,
            min_shot_sec=args.min_shot_sec,
            rally_activity_threshold=args.rally_activity_threshold,
            merge_gap_sec=args.merge_gap_sec,
            min_rally_sec=args.min_rally_sec,
            max_rally_sec=args.max_rally_sec,
            pad_sec=args.pad_sec,
            main_view_only=args.main_view_only,
            main_view_max_dist=args.main_view_max_dist,
            adaptive_activity_factor=args.adaptive_activity_factor,
            diagnostics=diagnostics,
        )
    elif args.video:
        mode = "video"
        video_path = Path(args.video)
        if match_id == "synthetic_match_001":
            match_id = video_path.stem
        cache = Path(args.signals_cache) if args.signals_cache else None
        if cache and cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8"))
            video_meta = cached["meta"]
            signals = [FrameSignal(**d) for d in cached["signals"]]
            LOGGER.info("Loaded %d cached signals from %s", len(signals), cache)
        else:
            video_meta, signals = extract_video_signals(
                video_path=video_path,
                sample_fps=args.sample_fps,
                max_duration_sec=args.max_duration_sec,
            )
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(
                    json.dumps({"meta": video_meta, "signals": [asdict(x) for x in signals]}),
                    encoding="utf-8",
                )
        segments, rallies = segment_fixed_camera_and_rallies(
            signals=signals,
            fps=video_meta["fps"],
            scene_cut_threshold=args.scene_cut_threshold,
            max_camera_motion=args.max_camera_motion,
            min_court_visibility=args.min_court_visibility,
            min_shot_sec=args.min_shot_sec,
            rally_activity_threshold=args.rally_activity_threshold,
            merge_gap_sec=args.merge_gap_sec,
            min_rally_sec=args.min_rally_sec,
            max_rally_sec=args.max_rally_sec,
            pad_sec=args.pad_sec,
            main_view_only=args.main_view_only,
            main_view_max_dist=args.main_view_max_dist,
            adaptive_activity_factor=args.adaptive_activity_factor,
            diagnostics=diagnostics,
        )
    elif args.metadata_json:
        mode = "metadata"
        resolved_id, dur, fps, width, height = _load_metadata_from_manifest(
            Path(args.metadata_json),
            None if match_id == "synthetic_match_001" else match_id,
        )
        match_id = resolved_id
        video_meta, segments, rallies = generate_metadata_only_rallies(
            match_id=match_id,
            duration_sec=dur,
            fps=fps,
            width=width,
            height=height,
        )
    else:
        LOGGER.error("Specify one of --video, --metadata-json, or --synthetic-test.")
        return 2

    fixed_segs = [s for s in segments if s.is_fixed_camera]
    total_dur = max(float(video_meta.get("duration_sec") or 0.0), 1e-6)
    fixed_dur = sum(s.duration_sec for s in fixed_segs)
    rally_durs = [r.duration_sec for r in rallies]

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "match_id": match_id,
        "video_path": str(args.video) if args.video else None,
        "video_meta": video_meta,
        "config": {
            "sample_fps": args.sample_fps,
            "scene_cut_threshold": args.scene_cut_threshold,
            "max_camera_motion": args.max_camera_motion,
            "min_court_visibility": args.min_court_visibility,
            "min_shot_sec": args.min_shot_sec,
            "rally_activity_threshold": args.rally_activity_threshold,
            "merge_gap_sec": args.merge_gap_sec,
            "min_rally_sec": args.min_rally_sec,
            "max_rally_sec": args.max_rally_sec,
            "pad_sec": args.pad_sec,
            "main_view_only": args.main_view_only,
            "main_view_max_dist": args.main_view_max_dist,
            "adaptive_activity_factor": args.adaptive_activity_factor,
        },
        "diagnostics": diagnostics,
        "summary": {
            "total_shots": len(segments),
            "fixed_camera_shots": len(fixed_segs),
            "fixed_camera_duration_sec": round(fixed_dur, 2),
            "fixed_camera_ratio": round(min(1.0, fixed_dur / total_dur), 4),
            "total_rallies": len(rallies),
            "total_rally_duration_sec": round(sum(rally_durs), 2),
            "mean_rally_duration_sec": round(statistics.fmean(rally_durs), 2) if rally_durs else 0.0,
        },
        "fixed_camera_segments": [asdict(s) for s in segments],
        "rallies": [asdict(r) for r in rallies],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    LOGGER.info(
        "[%s] match=%s | shots=%d (fixed=%d, %.1f%%) | rallies=%d (total=%.1fs) -> %s",
        mode,
        match_id,
        len(segments),
        len(fixed_segs),
        payload["summary"]["fixed_camera_ratio"] * 100.0,
        len(rallies),
        payload["summary"]["total_rally_duration_sec"],
        out_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
