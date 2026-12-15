#!/usr/bin/env python3
"""Pin each Form Studio clip's impact to the right clip frame by image matching.

``impact_offset_sec`` in ``form_clips_manifest.json`` is derived from second values that were
rounded more than once (clip cut, main-view trim), so ``round(impact_offset_sec * fps)`` can land
one frame away from the frame that Stage 4 called the impact (12 of 35 GVHMR clips in Dec 2026).
This script looks the Stage-4 impact frame (``frame_num`` of the source match video) up inside
the clip by comparing small grey thumbnails within +-6 frames of the expected index, and writes

    impact_frame_in_clip   the matched clip frame index (int)
    impact_offset_sec      impact_frame_in_clip / fps  (so every consumer's round() agrees)
    impact_match           {"expected", "matched", "mse_best", "mse_second"}

A match is accepted only when it is clearly unique (best MSE <= --max-mse and the runner-up at
least --min-ratio times worse); otherwise the entry is left unchanged and reported.

    python pipelines/cv/scripts/verify_clip_impact_frames.py --match LD_2012_OG_F [--write]

It does not judge whether Stage 4's impact itself is right (that is a separate check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
WORK = REPO / "work"


def thumb(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (192, 108), interpolation=cv2.INTER_AREA).astype(np.float32)


def read_clip(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(thumb(fr))
    cap.release()
    return out


def match_impact(clip: list[np.ndarray], ref: np.ndarray, expected: int, radius: int = 6):
    lo, hi = max(0, expected - radius), min(len(clip), expected + radius + 1)
    if lo >= hi:
        return None
    err = np.array([float(np.mean((clip[k] - ref) ** 2)) for k in range(lo, hi)])
    order = np.argsort(err)
    second = float(err[order[1]]) if len(err) > 1 else float("inf")
    return lo + int(order[0]), float(err[order[0]]), second


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True)
    ap.add_argument("--clips-dir", type=Path, help="default: work/form_clips/<match>")
    ap.add_argument("--video", type=Path, help="default: work/raw_videos/<match>.mp4")
    ap.add_argument("--max-mse", type=float, default=2.0)
    ap.add_argument("--min-ratio", type=float, default=5.0)
    ap.add_argument("--write", action="store_true", help="update the manifest (otherwise dry run)")
    args = ap.parse_args()

    clips_dir = args.clips_dir or WORK / "form_clips" / args.match
    man_path = clips_dir / "form_clips_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    clips = man["clips"] if isinstance(man, dict) else man
    src = cv2.VideoCapture(str(args.video or WORK / "raw_videos" / f"{args.match}.mp4"))
    fps = src.get(cv2.CAP_PROP_FPS) or 25.0
    changed, unclear = 0, []
    for c in clips:
        path = clips_dir / f"{c['clip_id']}.mp4"
        if not path.exists() or c.get("frame_num") is None:
            continue
        src.set(cv2.CAP_PROP_POS_FRAMES, int(c["frame_num"]))
        ok, ref = src.read()
        if not ok:
            continue
        off = c.get("impact_offset_sec")
        if off is None:
            off = (c.get("gvhmr_ready") or {}).get("impact_offset_sec", 1.5)
        expected = int(round(float(off) * fps))
        m = match_impact(read_clip(path), thumb(ref), expected)
        if m is None:
            continue
        k, best, second = m
        if best > args.max_mse or second < args.min_ratio * max(best, 1e-3):
            unclear.append((c["clip_id"], expected, k, round(best, 2), round(second, 2)))
            continue
        if k != expected:
            changed += 1
            print(f"{c['clip_id']}: impact frame {expected} -> {k} (mse {best:.2f}, next {second:.2f})")
        c["impact_frame_in_clip"] = k
        c["impact_offset_sec"] = round(k / fps, 4)
        c["impact_match"] = {"expected": expected, "matched": k, "mse_best": round(best, 3),
                             "mse_second": round(second, 3)}
    src.release()
    print(f"{args.match}: {changed} clip(s) corrected, {len(unclear)} unclear {unclear or ''}")
    if args.write:
        man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", man_path)


if __name__ == "__main__":
    main()
