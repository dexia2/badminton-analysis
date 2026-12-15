#!/usr/bin/env python3
"""2D racket observations per clip frame (racket experiment, step A — automatic labels).

For each frame of a Form Studio clip:

1. crop a square ROI around the dominant wrist (GVHMR ``joints_cam`` projected with ``K_fullimg``;
   half size ``0.9 * fx / Z + 40`` px, about one arm + racket) and upscale it to 640 px,
2. run YOLOv8x-seg (COCO class 38 "tennis racket", official Ultralytics weights) on the ROI,
3. score every racket mask (and "none"): distance to the hand, overlap with the forearm band,
   reach (|G x r_C| <= 0.52 m with G at the GVHMR hand), and keep the best plausible one,
4. read the head from the mask (recipe from the Astra consultation): provisional shaft axis from
   the hand to the far 20 % of the pixels, width profile along that axis, head = where the mask
   widens distally; RANSAC ellipse on the head boundary, checked against Canny edges of the frame,
5. grade it: A (conf >= 0.25, ellipse residual <= max(2 px, 0.08 D), edge support >= 6/8 directions),
   B (conf >= 0.10, support >= 4/8), C (not used). D = 0.23 fx / Z_wrist = expected head width in px.

Output (``work/avatar_lhmpp/racket/<clip_id>/``, never committed):

    obs.npz      per frame: grade (0 none / 1 B / 2 A), conf, head_uv (ellipse centre), tip_uv,
                 ellipse (cx,cy,w,h,deg), ell_resid_px, edge_support, D_px, wrist_uv, hand_uv,
                 elbow_uv, roi (x0,y0,size), mask_area_px
    review.jpg   zoomed crops of every graded frame (for the visual check before any 3D fit)
    sheet.jpg    every frame's ROI with the observation drawn (for visual QA)

    python pipelines/avatar/racket_observations.py --clips LD_2012_OG_F_s1_r008_b04_net_play,...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "work"
OUT = WORK / "avatar_lhmpp/racket"
HAND = {"left": (20, 22), "right": (21, 23)}  # SMPL-24 wrist, hand
HANDEDNESS = {"lin_dan": "left", "wang_shixian": "right"}
ROI_PX = 640


def clip_entry(clip_id: str) -> dict:
    for p in (WORK / "form_clips").glob("*/form_clips_manifest.json"):
        m = json.loads(p.read_text())
        for c in m["clips"] if isinstance(m, dict) else m:
            if c["clip_id"] == clip_id:
                return c | {"_dir": p.parent}
    raise SystemExit(f"{clip_id} not in any form_clips manifest")


def project(K: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = K @ X
    return p[:2] / p[2]


def mask_points(mask_roi: np.ndarray, x0: int, y0: int, scale: float) -> np.ndarray:
    ys, xs = np.nonzero(mask_roi > 0.5)
    return np.stack([x0 + (xs + 0.5) / scale, y0 + (ys + 0.5) / scale], 1)


def _ellipse_resid(pts: np.ndarray, ell) -> np.ndarray:
    """Approximate geometric distance (px) of points to an OpenCV ellipse."""
    (cx, cy), (w, h), ang = ell
    a, b = max(w, 1e-3) / 2, max(h, 1e-3) / 2
    t = np.radians(ang)
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    xr, yr = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    rho = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    return np.abs(rho - 1) * np.sqrt(a * b)


def ransac_ellipse(boundary: np.ndarray, tol: float, iters: int = 200, seed: int = 0):
    if len(boundary) < 8:
        return None
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(iters):
        sel = boundary[rng.choice(len(boundary), 6, replace=False)].astype(np.float32)
        try:
            ell = cv2.fitEllipse(sel)
        except cv2.error:
            continue
        if not np.all(np.isfinite(ell[1])) or min(ell[1]) < 2:
            continue
        inl = _ellipse_resid(boundary, ell) <= tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = ell, inl
    if best is None or best_in.sum() < 8:
        return None
    ell = cv2.fitEllipse(boundary[best_in].astype(np.float32))
    return ell, float(np.median(_ellipse_resid(boundary[best_in], ell))), float(best_in.mean())


def edge_support(edges: np.ndarray, ell, x0: int, y0: int, scale: float, tol_px: float = 2.0) -> int:
    """How many of 8 directions around the ellipse have an image edge within tol (ROI pixels)."""
    (cx, cy), (w, h), ang = ell
    t = np.radians(ang)
    n = 0
    for k in range(8):
        phi = 2 * np.pi * k / 8
        ex, ey = w / 2 * np.cos(phi), h / 2 * np.sin(phi)
        px = cx + ex * np.cos(t) - ey * np.sin(t)
        py = cy + ex * np.sin(t) + ey * np.cos(t)
        u, v = int(round((px - x0) * scale)), int(round((py - y0) * scale))
        r = int(np.ceil(tol_px * scale))
        win = edges[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
        n += int(win.size > 0 and win.any())
    return n


def read_racket(pts: np.ndarray, hand: np.ndarray, D: float, edges, x0, y0, scale) -> dict | None:
    """Head ellipse from a racket mask (image px). None if no head-like widening is found."""
    if len(pts) < 30:
        return None
    rel = pts - hand
    dist = np.linalg.norm(rel, axis=1)
    far = rel[dist >= np.percentile(dist, 80)]
    axis = np.median(far, axis=0)
    if np.linalg.norm(axis) < 1e-6:
        return None
    axis /= np.linalg.norm(axis)
    s = rel @ axis
    t = rel @ np.array([-axis[1], axis[0]])
    bins = np.linspace(s.min(), s.max() + 1e-6, 21)
    idx = np.clip(np.digitize(s, bins) - 1, 0, 19)
    width = np.array([np.ptp(t[idx == b]) if np.any(idx == b) else 0.0 for b in range(20)])
    if width.max() <= 0:
        return None
    head_bins = [b for b in range(20) if width[b] >= 0.5 * width.max() and bins[b] >= s.min() + 0.3 * np.ptp(s)]
    head = pts[np.isin(idx, head_bins)] if head_bins else pts[s >= np.percentile(s, 55)]
    if len(head) < 15:
        return None
    hull = cv2.convexHull(head.astype(np.float32)).reshape(-1, 2)
    # dense boundary: hull edges resampled, so RANSAC has enough points
    bd = np.concatenate([np.linspace(hull[i], hull[(i + 1) % len(hull)], 6, endpoint=False) for i in range(len(hull))])
    fit = ransac_ellipse(bd, tol=max(2.0, 0.08 * D))
    if fit is None:
        return None
    ell, resid, inl = fit
    (cx, cy), (w, h), ang = ell
    c = np.array([cx, cy])
    v = c - hand
    tip = c + v / max(np.linalg.norm(v), 1e-6) * max(w, h) / 2
    return {"head_uv": c, "tip_uv": tip, "ellipse": np.array([cx, cy, w, h, ang]), "resid": resid,
            "support": edge_support(edges, ell, x0, y0, scale), "inlier_frac": inl}


def observe_clip(model, clip_id: str, conf_min: float, device: str) -> dict:
    e = clip_entry(clip_id)
    hand = HANDEDNESS[e["player_id"]]
    wi, hi = HAND[hand]
    j = np.load(WORK / "gvhmr_final" / clip_id / "joints.npz")
    jc, K = j["joints_cam"].astype(np.float64), j["K_fullimg"].astype(np.float64)
    cap = cv2.VideoCapture(str(e["_dir"] / f"{clip_id}.mp4"))
    F = len(jc)
    ei = wi - 2  # SMPL-24 elbow (18 left / 19 right)
    rec = {k: np.full((F, n), np.nan) for k, n in
           (("head_uv", 2), ("tip_uv", 2), ("ellipse", 5), ("wrist_uv", 2), ("hand_uv", 2), ("elbow_uv", 2),
            ("roi", 3))}
    for k in ("conf", "mask_area_px", "ell_resid_px", "edge_support", "D_px"):
        rec[k] = np.zeros(F)
    rec["grade"] = np.zeros(F, np.int8)
    thumbs, review = [], []
    for f in range(F):
        ok, fr = cap.read()
        if not ok:
            break
        w, h, el = project(K[f], jc[f, wi]), project(K[f], jc[f, hi]), project(K[f], jc[f, ei])
        rec["wrist_uv"][f], rec["hand_uv"][f], rec["elbow_uv"][f] = w, h, el
        D = 0.23 * K[f, 0, 0] / jc[f, wi, 2]
        rec["D_px"][f] = D
        r = int(0.9 * K[f, 0, 0] / jc[f, wi, 2] + 40)
        x0, y0 = int(round(w[0])) - r, int(round(w[1])) - r
        pad = cv2.copyMakeBorder(fr, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
        roi = cv2.resize(pad[y0 + r:y0 + 3 * r, x0 + r:x0 + 3 * r], (ROI_PX, ROI_PX), interpolation=cv2.INTER_CUBIC)
        scale = ROI_PX / (2 * r)
        rec["roi"][f] = (x0, y0, 2 * r)
        res = model.predict(roi, verbose=False, conf=conf_min, classes=[38], imgsz=ROI_PX, device=device, retina_masks=True)[0]
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 40, 120)
        # forearm band (elbow -> wrist) in image px, to reject masks that are really the arm
        arm_dir = w - el
        arm_len = max(np.linalg.norm(arm_dir), 1e-6)
        arm_dir /= arm_len
        Kinv, G = np.linalg.inv(K[f]), jc[f, hi]
        best = None
        if res.masks is not None:
            for k in range(len(res.boxes)):
                pts = mask_points(res.masks.data[k].cpu().numpy(), x0, y0, scale)
                if len(pts) < 30:
                    continue
                dmin = float(np.min(np.linalg.norm(pts - h, axis=1)))
                if dmin > 0.6 * r:
                    continue
                rel = pts - el
                along = rel @ arm_dir
                across = np.abs(rel @ np.array([-arm_dir[1], arm_dir[0]]))
                arm_frac = float(np.mean((along > 0) & (along < arm_len) & (across < 0.35 * D)))
                if arm_frac > 0.6:
                    continue  # mostly the forearm
                obs = read_racket(pts, h, D, edges, x0, y0, scale)
                if obs is None:
                    continue
                rC = Kinv @ np.array([*obs["head_uv"], 1.0])
                rC /= np.linalg.norm(rC)
                if np.linalg.norm(np.cross(G, rC)) > 0.52:
                    continue  # head farther from the hand than the racket reaches
                score = float(res.boxes.conf[k]) - dmin / r
                if best is None or score > best[0]:
                    best = (score, float(res.boxes.conf[k]), pts, obs)
        vis = roi.copy()
        to = lambda p: (int((p[0] - x0) * scale), int((p[1] - y0) * scale))  # noqa: E731
        if best:
            _, conf, pts, obs = best
            tol = max(2.0, 0.08 * D)
            grade = 2 if (conf >= 0.25 and obs["resid"] <= tol and obs["support"] >= 6) else \
                1 if (conf >= 0.10 and obs["support"] >= 4) else 0
            rec["grade"][f], rec["conf"][f], rec["mask_area_px"][f] = grade, conf, len(pts)
            rec["ell_resid_px"][f], rec["edge_support"][f] = obs["resid"], obs["support"]
            for k in ("head_uv", "tip_uv", "ellipse"):
                rec[k][f] = obs[k]
            col = {2: (0, 255, 0), 1: (0, 200, 255), 0: (0, 0, 255)}[grade]
            cx, cy, ew, eh, ang = obs["ellipse"]
            cv2.ellipse(vis, (to((cx, cy)), (ew * scale, eh * scale), ang), col, 2)
            cv2.line(vis, to(h), to(obs["head_uv"]), col, 1)
            # zoomed review crop around the head (3 D wide), with and without the overlay
            c = to(obs["head_uv"])
            half = int(max(1.6 * D * scale, 40))
            raw_c = roi[max(c[1] - half, 0):c[1] + half, max(c[0] - half, 0):c[0] + half]
            ov_c = vis[max(c[1] - half, 0):c[1] + half, max(c[0] - half, 0):c[0] + half]
            if raw_c.size and ov_c.size:
                tile = np.hstack([cv2.resize(raw_c, (160, 160)), cv2.resize(ov_c, (160, 160))])
                cv2.putText(tile, f"f{f} {'CBA'[grade]} {conf:.2f} s{obs['support']}", (4, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                review.append(tile)
        cv2.circle(vis, (int((w[0] - x0) * scale), int((w[1] - y0) * scale)), 5, (0, 255, 0), -1)
        cv2.putText(vis, f"f{f} {'-BA'[rec['grade'][f]]} {rec['conf'][f]:.2f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2)
        thumbs.append(cv2.resize(vis, (200, 200)))
    cap.release()
    d = OUT / clip_id
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "obs.npz", **rec, impact_frame=int(e.get("impact_frame_in_clip", round(e["impact_offset_sec"] * 25))),
             handedness=hand)
    cols = 15
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)])
    cv2.imwrite(str(d / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if review:
        cols = 6
        while len(review) % cols:
            review.append(np.zeros_like(review[0]))
        cv2.imwrite(str(d / "review.jpg"), np.vstack([np.hstack(review[i:i + cols]) for i in range(0, len(review), cols)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    g = rec["grade"]
    return {"clip": clip_id, "frames": F, "A": int((g == 2).sum()), "B": int((g == 1).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", default=str(WORK / "models/yolov8x-seg.pt"))
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(args.model)
    for cid in args.clips.split(","):
        print(observe_clip(model, cid.strip(), args.conf, args.device), flush=True)


if __name__ == "__main__":
    main()
