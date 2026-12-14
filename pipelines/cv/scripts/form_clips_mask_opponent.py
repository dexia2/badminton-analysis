#!/usr/bin/env python3
"""Mask far-court Form Studio clips so GVHMR tracks the intended player.

GVHMR's demo tracks the single most prominent person.  In a broadcast main view that is
almost always the near-court player, so for clips whose target is the *far* player everything
outside the target's padded box is painted out frame by frame using the Stage-4 YOLO-pose boxes
(``work/stage4/<match>/players/rally_XXXX.json``, key ``far.bbox``).  Hiding only the opponent
is not enough: GVHMR then latches onto a seated line judge (seen on LD_2012_OG_F).

Writes ``<clip_id>.mp4`` (same name, same fps) into ``--out-dir``; the original clip in the
manifest folder is left untouched.

    python pipelines/cv/scripts/form_clips_mask_opponent.py \
        --manifest work/form_clips/LD_2012_OG_F/form_clips_manifest.json \
        --players-dir work/stage4/LD_2012_OG_F/players --out-dir work/form_clips_masked
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _boxes_for_rally(players_json: Path, side: str) -> tuple[int, dict[int, list[float]]]:
    d = json.loads(players_json.read_text(encoding="utf-8"))
    start = int(d.get("source_start_frame", 0))
    boxes: dict[int, list[float]] = {}
    for fr in d.get("frames", []):
        det = fr.get(side)
        if isinstance(det, dict) and det.get("bbox"):
            boxes[start + int(fr["clip_frame_idx"])] = det["bbox"]
    return start, boxes


def mask_clip(src: Path, dst: Path, start_frame_abs: int, boxes: dict[int, list[float]],
              pad: float = 0.15, keep: bool = False) -> dict:
    """Paint the box green (keep=False), or paint everything *outside* the box green (keep=True)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = dst.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    known = sorted(boxes)
    i = masked = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f = start_frame_abs + i
        if known:
            # nearest detection in time (detections can drop for a few frames)
            j = int(np.searchsorted(known, f))
            cand = [k for k in (known[j - 1] if j > 0 else None, known[j] if j < len(known) else None) if k is not None]
            k = min(cand, key=lambda k: abs(k - f))
            if abs(k - f) <= 12:
                x0, y0, x1, y1 = boxes[k]
                bw, bh = x1 - x0, y1 - y0
                x0, x1 = int(max(0, x0 - pad * bw)), int(min(w, x1 + pad * bw))
                # keep-target: small margin above the head (line judges sit behind the far player)
                up = min(pad, 0.12) if keep else pad
                y0, y1 = int(max(0, y0 - up * bh)), int(min(h, y1 + pad * bh))
                if keep:
                    out = np.empty_like(img)
                    out[:] = (80, 140, 60)
                    out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
                    img = out
                else:
                    img[y0:y1, x0:x1] = (80, 140, 60)  # court-ish green, no person-like structure
                masked += 1
        vw.write(img)
        i += 1
    cap.release()
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)
    tmp.unlink(missing_ok=True)
    return {"frames": i, "masked_frames": masked, "fps": fps}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--players-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--all", action="store_true", help="Mask every clip, not only player_side == far.")
    ap.add_argument("--mode", choices=("keep-target", "hide-opponent"), default="keep-target",
                    help="keep-target (default): blank everything outside the target player's padded box "
                         "(also hides line judges / umpire); hide-opponent: blank only the opponent's box.")
    ap.add_argument("--pad", type=float, default=None,
                    help="Box padding as a fraction of box size (default 0.6 keep-target, 0.15 hide-opponent).")
    args = ap.parse_args(argv)

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for c in man["clips"]:
        if not args.all and c.get("player_side") != "far":
            continue
        tgt_side = "far" if c.get("player_side") == "far" else "near"
        opp_side = "near" if tgt_side == "far" else "far"
        keep = args.mode == "keep-target"
        pad = args.pad if args.pad is not None else (0.6 if keep else 0.15)
        pj = args.players_dir / f"rally_{int(c['rally_id']):04d}.json"
        if not pj.exists():
            print(f"skip {c['clip_id']}: no {pj.name}")
            continue
        _, boxes = _boxes_for_rally(pj, tgt_side if keep else opp_side)
        fps = float(c.get("gvhmr_ready", {}).get("expected_fps", 25.0))
        start_abs = int(round(float(c["start_sec"]) * fps))
        src = Path(c["clip_path"])
        res = mask_clip(src, args.out_dir / src.name, start_abs, boxes, pad=pad, keep=keep)
        what = f"kept only {tgt_side} player" if keep else f"hid {opp_side} player"
        print(f"{c['clip_id']}: {what} in {res['masked_frames']}/{res['frames']} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
