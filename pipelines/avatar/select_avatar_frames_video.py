#!/usr/bin/env python3
"""Pick LHM++ reference frames of one player straight from a video (no Stage-4 tracking needed).

``select_avatar_frames.py`` needs the Stage-4 detections and colour calibration of a match that
went through the CV pipeline. For an extra, appearance-only source (e.g. a sharper 1080p video
of another match from a side camera) this script

1. samples every ``--stride``-th frame and runs YOLOv8-Pose,
2. keeps people whose torso colour matches the target kit (``--kit``: mean Lab of the
   shoulder-hip quadrilateral within ``--kit-tol``) and who are at least ``--min-height`` px tall
   with confident shoulders / hips / wrists / ankles,
3. measures stillness on the short list by re-running the pose at f-2 / f+2,
4. reuses ``select_avatar_frames.pick`` / ``make_sets`` / ``contact_sheet``: views from the
   shoulder order, sharpness, diversity across 30-second segments.

    python pipelines/avatar/select_avatar_frames_video.py --video work/raw_videos/WSX-2015-JO-SF.mp4 \
        --match WSX-2015-JO-SF --kit orange --out-dir work/avatar_lhmpp/wang_shixian_2015

Outputs are the same as ``select_avatar_frames.py`` (inside ``work/`` only, never committed).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from select_avatar_frames import (BODY_KPS, LHIP, LSHO, REPO, RHIP, RSHO, Cand, classify_view, contact_sheet,
                                  crop_box, cut, make_sets, pick, sharpness, spread_score)

# OpenCV 8-bit Lab (L, a, b; 128 = neutral). Measured on the kit, not on skin.
KITS = {"orange": (135.0, 192.0, 158.0)}  # Wang Shixian, Yonex Open Japan 2015
SEGMENT_S = 30.0  # diversity unit, plays the role of a rally


def torso_lab(frame: np.ndarray, kp: np.ndarray) -> np.ndarray | None:
    quad = kp[[LSHO, RSHO, RHIP, LHIP], :2]
    c = quad.mean(0)
    quad = c + 0.6 * (quad - c)  # inner part only: avoid arms and background
    x0, y0 = np.maximum(np.floor(quad.min(0)).astype(int), 0)
    x1, y1 = np.ceil(quad.max(0)).astype(int) + 1
    roi = frame[y0:y1, x0:x1]  # convert only the torso box, not the whole 1080p frame
    if roi.size == 0:
        return None
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, (quad - [x0, y0]).astype(np.int32), 1)
    if mask.sum() < 30:
        return None
    return np.median(cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[mask > 0], axis=0)


def detect(model, frame: np.ndarray):
    r = model.predict(frame, verbose=False, conf=0.35, classes=[0])[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return []
    boxes = r.boxes.xyxy.cpu().numpy()
    kps = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
    return list(zip(boxes, kps))


def match_target(dets, frame, kit, tol, min_h, min_conf):
    best = None
    for box, kp in dets:
        h = box[3] - box[1]
        if h < min_h or kp[BODY_KPS, 2].min() < min_conf:
            continue
        lab = torso_lab(frame, kp)
        if lab is None:
            continue
        d = float(np.linalg.norm(lab - kit))
        if d <= tol and (best is None or d < best[2]):
            best = (box, kp, d)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--match", required=True, help="id used in file names")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--kit", default="orange", help=f"one of {list(KITS)} or 'L,a,b' (OpenCV 8-bit Lab)")
    ap.add_argument("--kit-tol", type=float, default=28.0)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--min-height", type=float, default=260.0)
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=0.0)
    ap.add_argument("--model", default=str(REPO / "work/stage4/models/yolov8m-pose.pt"))
    ap.add_argument("--per-view", type=int, default=3)
    ap.add_argument("--n-spread", type=int, default=3)
    ap.add_argument("--probe", type=int, default=0, help="only print torso Lab of big people in N frames")
    ap.add_argument("--no-cache", action="store_true", help="rescan even if a scan cache exists")
    args = ap.parse_args()

    out = args.out_dir.resolve()
    if REPO / "work" not in out.parents:
        raise SystemExit("--out-dir must be inside work/ (player images must never be committed)")
    from ultralytics import YOLO

    model = YOLO(args.model)
    kit = np.array(KITS[args.kit] if args.kit in KITS else [float(v) for v in args.kit.split(",")])
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(args.start_s * fps)
    f1 = int(args.end_s * fps) if args.end_s else n

    if args.probe:
        for f in np.linspace(f0, f1 - 1, args.probe).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, fr = cap.read()
            if not ok:
                continue
            for box, kp in detect(model, fr):
                h = box[3] - box[1]
                lab = torso_lab(fr, kp) if kp[[LSHO, RSHO, LHIP, RHIP], 2].min() > 0.5 else None
                if h > 150 and lab is not None:
                    print(f"f{f} h{h:.0f} x{(box[0] + box[2]) / 2:.0f} lab {np.round(lab).astype(int).tolist()}")
        return

    # 1) sampled scan (sequential read is much faster than seeking); cached for re-runs
    out.mkdir(parents=True, exist_ok=True)
    import hashlib

    key = json.dumps([args.video.resolve().name, args.video.stat().st_size, kit.tolist(), args.kit_tol, args.stride,
                      args.min_height, args.min_conf, f0, f1, Path(args.model).name])
    cache = out / f"scan_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"  # every scan parameter is in the key
    hits = []
    if cache.exists() and not args.no_cache:
        z = np.load(cache)
        hits = [(int(f), b, k, float(d)) for f, b, k, d in zip(z["f"], z["box"], z["kp"], z["d"])]
        print(f"scan cache: {cache.name}")
        f1 = f0  # skip the loop
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1):
        if not cap.grab():
            break
        if (f - f0) % args.stride:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            continue
        m = match_target(detect(model, fr), fr, kit, args.kit_tol, args.min_height, args.min_conf)
        if m:
            hits.append((f, m[0], m[1], m[2]))
        if (f - f0) % (args.stride * 1000) == 0:
            print(f"  scanned {f - f0}/{f1 - f0} frames, {len(hits)} hits", flush=True)
    if hits and (args.no_cache or not cache.exists()):
        np.savez(cache, f=[h[0] for h in hits], box=[h[1] for h in hits], kp=[h[2] for h in hits], d=[h[3] for h in hits])
    print(f"{len(hits)} target detections (h>={args.min_height:.0f}px, kit dLab<={args.kit_tol})")
    if not hits:
        raise SystemExit("no target detections: check --kit with --probe")

    # 2) stillness for a shortlist: the biggest 100 per view, so rare side / front views survive
    by_view: dict[str, list] = {}
    for hit in hits:
        by_view.setdefault(classify_view(hit[2], hit[1][3] - hit[1][1]), []).append(hit)
    short = [h for v in by_view.values() for h in sorted(v, key=lambda h: -(h[1][3] - h[1][1]))[:100]]
    print("views in scan:", {v: len(x) for v, x in by_view.items()})
    cands: list[Cand] = []
    frames: dict[int, np.ndarray] = {}
    for f, box, kp, d in short:
        h = box[3] - box[1]
        disp = []
        for g in (f - 2, f + 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, g)
            ok, fr2 = cap.read()
            m2 = match_target(detect(model, fr2), fr2, kit, args.kit_tol * 1.3, 0.7 * args.min_height, 0.3) if ok else None
            if m2:
                disp.append(np.linalg.norm(m2[1][BODY_KPS, :2] - kp[BODY_KPS, :2], axis=1).max() / h)
        if len(disp) < 2:
            continue
        cands.append(Cand(match=args.match, rally=f"seg_{int(f / fps // SEGMENT_S):04d}", abs_frame=int(f),
                          bbox=[round(float(v), 1) for v in box], height_px=round(float(h), 1),
                          kp_min_conf=round(float(kp[BODY_KPS, 2].min()), 3), motion=round(float(np.mean(disp)), 4),
                          lab_margin=round(-d, 1), view=classify_view(kp, h), spread=round(spread_score(kp, h), 3)))
    views = {v: sum(c.view == v for c in cands) for v in ("front", "back", "left", "right")}
    print(f"{len(cands)} with stillness; views {views}")
    if not cands:
        raise SystemExit("no candidate kept its pose over +-2 frames: lower --min-height / --min-conf")
    mo = np.array([c.motion for c in cands])
    still_max, spread_still_max = float(np.percentile(mo, 30)), float(np.percentile(mo, 60))

    # 3) same selection as select_avatar_frames.py
    gap = int(2 * fps)
    pre = pick(cands, args.per_view * 3, args.n_spread * 3, gap, still_max, spread_still_max)
    for c in sorted(pre, key=lambda c: c.abs_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, c.abs_frame)
        ok, fr = cap.read()
        if ok:
            frames[c.abs_frame] = fr
            c.sharpness = round(sharpness(fr, c.bbox), 1)
    cap.release()
    pre = [c for c in pre if c.abs_frame in frames]
    if not pre:
        raise SystemExit("no candidate frame could be decoded")
    sh = np.array([c.sharpness for c in pre])
    for c in pre:
        c.score += float((c.sharpness - sh.mean()) / (sh.std() + 1e-6))
        c.tags = []
    chosen = pick(pre, args.per_view, args.n_spread, gap, still_max, spread_still_max)
    cand_dir = out / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for c in chosen:
        c.file = f"{c.match}_f{c.abs_frame:06d}.png"
        cv2.imwrite(str(cand_dir / c.file), cut(frames[c.abs_frame], crop_box(c.bbox, W, H)))
    sets = make_sets(chosen)
    (out / "candidates.json").write_text(json.dumps(
        {"match": args.match, "video": args.video.name, "video_wh": [W, H], "kit_lab": kit.tolist(),
         "min_height_px": args.min_height, "n_detections": len(hits), "n_after_height": len(cands), "views": views,
         "candidates": [asdict(c) for c in chosen]}, indent=1, ensure_ascii=False))
    (out / "sets.json").write_text(json.dumps(sets, indent=1))
    contact_sheet(chosen, cand_dir, sets, out / "contact_sheet.jpg")
    print(f"{len(chosen)} candidates -> {cand_dir}")
    print("sets:", json.dumps(sets))


if __name__ == "__main__":
    main()
