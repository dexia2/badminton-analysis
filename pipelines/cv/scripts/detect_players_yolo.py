#!/usr/bin/env python3
"""Per-frame player detection (YOLOv8-Pose) + court-plane positions for bundle clips (Stage 4, step 2).

For every frame of every requested clip in a ``build_colab_bundle.py`` bundle:

* ``main_view_score``: fraction of court-line samples that sit on white line ridges
  under the match calibration (``court_calibration.line_alignment_score``). Clips are
  padded, so their first/last frames may belong to the previous/next camera shot; this
  score lets Stage 4 ignore those frames (main view ~0.8-0.9, other shots ~0).
* the two players: COCO-17 keypoints, bbox, foot point (ankle midpoint, bbox bottom
  fallback) projected to the floor (Z = 0) with the calibration homography, and a
  torso colour (Lab) for identity. The near player is the in-court person with y < 0,
  the far player the one with y > 0 (umpire / line judges / coaches fall outside the
  court-plus-margin box).

Runs on CUDA, Apple MPS or CPU (ultralytics). Output: ``<out-dir>/<rally_id>.json``.

Example::

    python3 pipelines/cv/scripts/detect_players_yolo.py \\
        --bundle work/colab_bundle/LD_2012_OG_F --calib work/calib/LD_2012_OG_F_calib.json \\
        --out-dir work/stage4/LD_2012_OG_F/players --rally-ids rally_0001,rally_0002
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_calibration import Camera, line_alignment_score  # noqa: E402

# COCO-17 keypoint indices
L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16
COURT_X_MARGIN = 1.2   # m beyond doubles sidelines still counted as "on court"
COURT_Y_MARGIN = 2.0   # m beyond baselines


def pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def torso_lab(frame: np.ndarray, kp: np.ndarray, bbox: np.ndarray) -> list[float] | None:
    pts = kp[[L_SH, R_SH, R_HIP, L_HIP], :2]
    conf = kp[[L_SH, R_SH, R_HIP, L_HIP], 2]
    if (conf < 0.3).any():
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        pts = np.array([[x1, y1 + 0.2 * h], [x2, y1 + 0.2 * h], [x2, y1 + 0.5 * h], [x1, y1 + 0.5 * h]])
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)
    if mask.sum() == 0:
        return None
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    return [round(float(v), 2) for v in cv2.mean(lab, mask=mask)[:3]]


def foot_point(kp: np.ndarray, bbox: np.ndarray) -> tuple[list[float], str]:
    ank = kp[[L_ANK, R_ANK]]
    good = ank[ank[:, 2] >= 0.35]
    if len(good):
        return [float(good[:, 0].mean()), float(good[:, 1].max())], "ankles"
    x1, _, x2, y2 = bbox
    return [float((x1 + x2) / 2), float(y2)], "bbox_bottom"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rally-ids", default="", help="Comma-separated rally ids (default: all clips).")
    ap.add_argument("--model", default="yolov8m-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="auto", help="auto | cuda:0 | mps | cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    from ultralytics import YOLO  # lazy: heavy import

    cam = Camera.from_json(json.loads(args.calib.read_text(encoding="utf-8")))
    H_img2ground = np.linalg.inv(cam.homography_ground_to_image())
    manifest = json.loads((args.bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    wanted = {x.strip() for x in args.rally_ids.split(",") if x.strip()}
    clips = [c for c in manifest["clips"] if not wanted or c["rally_id"] in wanted]
    device = pick_device(args.device)
    model = YOLO(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for ci, clip in enumerate(clips, start=1):
        out_path = args.out_dir / f"{clip['rally_id']}.json"
        if out_path.exists() and not args.overwrite:
            print(f"[{ci}/{len(clips)}] {clip['rally_id']}: exists, skip")
            continue
        t0 = time.time()
        cap = cv2.VideoCapture(str(args.bundle / clip["relative_path"]))
        frames_out: list[dict[str, Any]] = []
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            mv = line_alignment_score(cam, frame)
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False, classes=[0])[0]
            people = []
            if res.keypoints is not None and len(res.boxes):
                kps = res.keypoints.data.cpu().numpy()
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for kp, bb, cf in zip(kps, boxes, confs):
                    fuv, fsrc = foot_point(kp, bb)
                    g = H_img2ground @ np.array([fuv[0], fuv[1], 1.0])
                    gx, gy = float(g[0] / g[2]), float(g[1] / g[2])
                    if abs(gx) > 3.05 + COURT_X_MARGIN or abs(gy) > 6.70 + COURT_Y_MARGIN:
                        continue
                    people.append({
                        "bbox": [round(float(v), 1) for v in bb],
                        "det_conf": round(float(cf), 3),
                        "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in kp],
                        "foot_uv": [round(v, 1) for v in fuv],
                        "foot_source": fsrc,
                        "court_xy": [round(gx, 3), round(gy, 3)],
                        "torso_lab": torso_lab(frame, kp, bb),
                        "kp_mean_conf": round(float(kp[:, 2].mean()), 3),
                    })
            # one player per half: the most confident in-court person on each side of the net
            near = max((p for p in people if p["court_xy"][1] < 0), key=lambda p: p["det_conf"], default=None)
            far = max((p for p in people if p["court_xy"][1] >= 0), key=lambda p: p["det_conf"], default=None)
            frames_out.append({"clip_frame_idx": fi, "main_view_score": round(mv, 3),
                               "near": near, "far": far, "n_people_in_court": len(people)})
            fi += 1
        cap.release()
        payload = {
            "schema_version": "1.0.0",
            "match_id": manifest["match_id"],
            "rally_id": clip["rally_id"],
            "source_start_frame": clip["source_start_frame"],
            "fps": clip["fps"],
            "model": args.model,
            "imgsz": args.imgsz,
            "device": device,
            "frames": frames_out,
        }
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        nn = sum(1 for f in frames_out if f["near"]) / max(1, len(frames_out))
        nf = sum(1 for f in frames_out if f["far"]) / max(1, len(frames_out))
        print(f"[{ci}/{len(clips)}] {clip['rally_id']}: {len(frames_out)} frames, near {nn:.0%} far {nf:.0%}, "
              f"{time.time() - t0:.1f}s on {device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
