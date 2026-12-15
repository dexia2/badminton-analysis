#!/usr/bin/env python3
"""Trim Form Studio clips to the main broadcast view around the impact (GVHMR-safe).

``extract_form_clips.py`` cuts fixed +-1.5 s windows around each impact from the full match
video. Broadcasts switch cameras right after many points (replays, close-ups), and GVHMR's
static-camera mode (``-s``) breaks on a cut. This step scores every frame of each window with
the match calibration (``court_calibration.line_alignment_score``), keeps the contiguous
main-view run that contains the impact, re-cuts the clip to that run if it is at least
``--min-sec`` long, and drops it otherwise. The manifest is rewritten with the new
``start_sec`` / ``end_sec``, ``impact_offset_sec`` and a ``main_view`` record per clip.

Example::

    python3 pipelines/cv/scripts/form_clips_main_view.py --manifest work/form_clips/LD_2012_OG_F/form_clips_manifest.json \\
        --video work/raw_videos/LD_2012_OG_F.mp4 --calib work/calib/LD_2012_OG_F_calib.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_calibration import Camera, line_alignment_score  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True, help="Full source match video.")
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=0.5, help="main_view_score threshold (default 0.5).")
    args = ap.parse_args(argv)

    cam = Camera.from_json(json.loads(args.calib.read_text(encoding="utf-8")))
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    clip_dir = args.manifest.parent
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    kept, dropped = [], []
    for c in man["clips"]:
        f0, f1 = int(round(c["start_sec"] * fps)), int(round(c["end_sec"] * fps))
        fi = int(round(c["impact_sec"] * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ok_frames = []
        for f in range(f0, f1 + 1):
            ok, frame = cap.read()
            ok_frames.append(bool(ok) and line_alignment_score(cam, frame) >= args.threshold)
        ok_arr = np.array(ok_frames)
        k = fi - f0
        if not (0 <= k < len(ok_arr)) or not ok_arr[k]:
            dropped.append({**c, "drop_reason": "impact_not_in_main_view"})
            continue
        a = k
        while a > 0 and ok_arr[a - 1]:
            a -= 1
        b = k
        while b < len(ok_arr) - 1 and ok_arr[b + 1]:
            b += 1
        start, end = (f0 + a) / fps, (f0 + b + 1) / fps
        if end - start < args.min_sec:
            dropped.append({**c, "drop_reason": f"main_view_run_too_short({end - start:.2f}s)"})
            (clip_dir / f"{c['clip_id']}.mp4").unlink(missing_ok=True)
            continue
        trimmed = a > 0 or b < len(ok_arr) - 1
        if trimmed:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(args.video),
                            "-t", f"{end - start:.3f}", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", str(clip_dir / f"{c['clip_id']}.mp4")], check=True)
        if trimmed:
            # the new clip starts exactly at source frame f0 + a, so the impact is k - a frames in
            c.update({"start_sec": round(start, 3), "end_sec": round(end, 3),
                      "impact_offset_sec": round((k - a) / fps, 4), "impact_frame_in_clip": k - a})
        # untrimmed clips keep their own start / impact offset: re-deriving them from the rounded
        # frame index shifted the impact by one frame in 12 of 35 clips (fix with
        # verify_clip_impact_frames.py, which image-matches the Stage-4 impact frame)
        c["main_view"] = {"fraction_in_original_window": round(float(ok_arr.mean()), 3),
                          "trimmed": trimmed, "duration_sec": round(end - start, 3)}
        kept.append(c)
    cap.release()
    man["clips"] = kept
    man["dropped_by_main_view"] = [{"clip_id": d["clip_id"], "reason": d["drop_reason"]} for d in dropped]
    man.setdefault("summary", {})["main_view_filter"] = {"kept": len(kept), "dropped": len(dropped),
                                                         "trimmed": sum(c["main_view"]["trimmed"] for c in kept)}
    args.manifest.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(man["summary"]["main_view_filter"]), [d["clip_id"] for d in dropped])
    return 0


if __name__ == "__main__":
    sys.exit(main())
