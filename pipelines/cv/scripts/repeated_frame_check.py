#!/usr/bin/env python3
"""Detect broadcast videos whose frame rate was padded with repeated frames (e.g. 25p -> 30p).

Some uploads are 30 fps files made from a 25 fps broadcast by repeating one frame in every 6.
Stage 4 fits the shuttle's flight assuming every frame step is the same time, so in such a
video the fits fail and roughly half the shots are lost. This check finds the pattern before
any processing, so the video can be de-duplicated back to its real frame rate first.

How it works: a few short windows spread over the match are decoded small and grey; a step
whose picture change is far below its neighbours' (while the picture is otherwise moving) is a
repeated frame. A padded video shows repeated frames at a steady spacing (6 for 25 -> 30) in
most windows; a genuine one shows almost none, apart from slow-motion replays, which affect
only a window or two.

Usage:
    python3 repeated_frame_check.py VIDEO.mp4 [VIDEO2.mp4 ...]   # prints a JSON result per video
    python3 repeated_frame_check.py --self-test

``ingest_and_filter.py`` runs this on every probed video and fails the filter when it fires.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_W, SAMPLE_H = 384, 216
N_WINDOWS = 6
WINDOW_SEC = 30.0
MOVING_DIFF = 0.5          # local median grey-level change per step: the picture is moving
REPEAT_RATIO = 0.2         # a step changing < 20 % of its neighbours' median is a repeated frame
MIN_MOVING_STEPS = 150     # a window needs this much motion to count
WINDOW_REPEAT_RATE = 0.08  # 1/6 = 0.167 for 25 -> 30; genuine videos stay below 0.01
WINDOW_PERIOD_SHARE = 0.6  # share of gaps between repeats equal to the window's usual gap


def analyze_window(diffs: np.ndarray) -> dict[str, Any]:
    """Classify one window of frame-to-frame mean absolute differences."""
    d = np.asarray(diffs, float)
    if d.size < 13:
        return {"moving_steps": 0, "repeats": 0, "period": None, "period_share": 0.0, "padded": False}
    local = np.array([np.median(d[max(0, i - 6):i + 7]) for i in range(d.size)])
    moving = local > MOVING_DIFF
    repeats = np.flatnonzero(moving & (d < REPEAT_RATIO * local))
    gaps = np.diff(repeats)
    period, share = None, 0.0
    if gaps.size:
        period = int(np.bincount(gaps).argmax())
        share = float(np.mean(gaps == period))
    n_moving = int(moving.sum())
    rate = repeats.size / n_moving if n_moving else 0.0
    padded = (n_moving >= MIN_MOVING_STEPS and rate >= WINDOW_REPEAT_RATE
              and period is not None and period >= 2 and share >= WINDOW_PERIOD_SHARE)
    return {"moving_steps": n_moving, "repeats": int(repeats.size), "repeat_rate": round(rate, 4),
            "period": period, "period_share": round(share, 3), "padded": bool(padded)}


def summarize(windows: list[dict[str, Any]], fps: float | None) -> dict[str, Any]:
    """Video verdict: padded when at least half the usable windows show the same repeat period."""
    usable = [w for w in windows if w["moving_steps"] >= MIN_MOVING_STEPS]
    padded = [w for w in usable if w["padded"]]
    period = None
    if padded:
        period = int(np.bincount([w["period"] for w in padded]).argmax())
        padded = [w for w in padded if w["period"] == period]
    detected = bool(usable) and len(padded) * 2 >= len(usable)
    result: dict[str, Any] = {
        "detected": detected,
        "windows_checked": len(windows),
        "windows_usable": len(usable),
        "windows_padded": len(padded),
        "period": period if detected else None,
        "source_fps_estimate": None,
        "windows": windows,
    }
    if detected and fps:
        result["source_fps_estimate"] = round(fps * (period - 1) / period, 3)
    return result


def window_diffs(video: Path, start_sec: float, dur_sec: float, ffmpeg_bin: str = "ffmpeg") -> np.ndarray:
    """Decode a small grey window and return per-step mean absolute differences (every source frame)."""
    proc = subprocess.run(
        [ffmpeg_bin, "-v", "error", "-ss", f"{start_sec:.3f}", "-i", str(video), "-t", f"{dur_sec:.3f}", "-an",
         "-vf", f"scale={SAMPLE_W}:{SAMPLE_H},format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
        capture_output=True, check=False)
    n = len(proc.stdout) // (SAMPLE_W * SAMPLE_H)
    if n < 2:
        return np.zeros(0)
    frames = np.frombuffer(proc.stdout, np.uint8)[: n * SAMPLE_W * SAMPLE_H].reshape(n, SAMPLE_H, SAMPLE_W)
    return np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))


def check_video(video: Path, fps: float | None, duration_sec: float | None,
                ffmpeg_bin: str = "ffmpeg", n_windows: int = N_WINDOWS, window_sec: float = WINDOW_SEC) -> dict[str, Any]:
    """Sample `n_windows` windows between 10 % and 90 % of the video and summarize them."""
    if not shutil.which(ffmpeg_bin):
        return {"detected": False, "error": f"Binary not found in PATH: {ffmpeg_bin}"}
    if not duration_sec or duration_sec <= 0:
        return {"detected": False, "error": "unknown duration"}
    span = max(duration_sec - window_sec, 0.0)
    starts = [span * (0.1 + 0.8 * k / max(n_windows - 1, 1)) for k in range(n_windows)]
    windows = []
    for s in starts:
        w = analyze_window(window_diffs(video, s, window_sec, ffmpeg_bin))
        w["start_sec"] = round(s, 1)
        windows.append(w)
    return summarize(windows, fps)


def probe_fps_duration(video: Path) -> tuple[float | None, float | None]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate:format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=False)
    try:
        info = json.loads(out.stdout)
        num, den = info["streams"][0]["avg_frame_rate"].split("/")
        return float(num) / float(den), float(info["format"]["duration"])
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        return None, None


def self_test() -> int:
    rng = np.random.default_rng(3)
    ok = True
    lines = []

    def motion(n: int) -> np.ndarray:
        return rng.uniform(2.0, 6.0, n)

    # 25 -> 30 padding: one zero-change step in every 6
    padded = motion(900)
    padded[4::6] = rng.uniform(0.0, 0.1, padded[4::6].size)
    # genuine: no repeats, apart from a slow-motion replay (every 3rd step repeated) in one window
    replay = motion(900)
    replay[::3] = 0.05
    # still picture (break between games): too little motion to judge
    still = rng.uniform(0.0, 0.2, 900)
    cases = [
        ("25->30 padded", [analyze_window(padded) for _ in range(6)], 30.0, True, 6, 25.0),
        ("genuine + one replay window", [analyze_window(motion(900)) for _ in range(5)] + [analyze_window(replay)],
         25.0, False, None, None),
        ("mostly still", [analyze_window(still) for _ in range(6)], 30.0, False, None, None),
    ]
    for name, windows, fps, want, want_period, want_fps in cases:
        r = summarize(windows, fps)
        good = r["detected"] == want and r["period"] == want_period and r["source_fps_estimate"] == want_fps
        ok &= good
        lines.append(f"  {name}: detected={r['detected']} period={r['period']} "
                     f"source_fps={r['source_fps_estimate']} {'OK' if good else 'FAIL'}")
    print("\n".join(lines))
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--self-test", action="store_true", help="Synthetic test (no inputs needed).")
    ap.add_argument("--verbose", action="store_true", help="Include the per-window numbers.")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.videos:
        ap.error("give at least one video, or --self-test")
    found = 0
    for v in args.videos:
        fps, dur = probe_fps_duration(v)
        r = check_video(v, fps, dur)
        if not args.verbose:
            r.pop("windows", None)
        found += bool(r.get("detected"))
        print(json.dumps({"video": str(v), "fps": fps, **r}, ensure_ascii=False))
    return 3 if found else 0


if __name__ == "__main__":
    sys.exit(main())
