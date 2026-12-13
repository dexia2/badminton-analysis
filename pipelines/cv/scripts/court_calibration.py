#!/usr/bin/env python3
"""Single-view broadcast camera calibration from BWF court landmarks (Stage 4, step 1).

The main (high-back) broadcast camera is static for a whole match, so one calibration
per match is enough. Workflow:

1. A handful of manually picked image points with known court coordinates (court
   corners, net-post tops/bases, ...) give an initial pinhole camera
   (focal length searched, principal point at the image centre, no distortion,
   ``cv2.solvePnP`` for R, t).
2. ``--refine-lines`` snaps every painted court line to the image: points sampled
   along each projected line are moved to the nearest white-line ridge along the line
   normal, outliers are rejected, and the camera is re-solved from these hundreds of
   correspondences (a few ICP-style iterations).
3. Writes ``calib.json`` (K, R, t, camera centre, ground homographies, RMSE) and a QA
   overlay PNG with every court line, the net and post tops re-projected.

Court frame (matches ``sim/physics/shuttle_aerodynamics.py``): origin at the court
centre on the floor, +x to the right as seen from the near (camera-side) baseline,
+y towards the far baseline, +z up; metres. Near half is y < 0.

Points JSON format::

    {"image_size": [1920, 1080],
     "points": [{"name": "doubles_far_left", "uv": [650, 547]},
                {"name": "post_top_left", "uv": [541, 486]}, ...]}

``name`` must be a key of ``COURT_LANDMARKS`` (or give ``"xyz": [x, y, z]`` explicitly).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HALF_LEN = 6.70          # baseline (outer edge)
DBL_HALF_W = 3.05        # doubles sideline (outer edge) = net post position
SGL_HALF_W = 2.59        # singles sideline (outer edge)
SHORT_SVC = 1.98         # short service line (net-side edge) distance from net
DBL_LONG_SVC = 5.94      # doubles long service line distance from net (= 6.70 - 0.76)
LINE_W = 0.04            # painted line width; lines lie inside the court area
POST_H = 1.55
NET_H_CENTER = 1.524

_h = LINE_W / 2.0
COURT_LANDMARKS: dict[str, tuple[float, float, float]] = {
    # outer corners of the doubles court (outer edge of boundary lines)
    "doubles_far_left": (-DBL_HALF_W, HALF_LEN, 0.0),
    "doubles_far_right": (DBL_HALF_W, HALF_LEN, 0.0),
    "doubles_near_left": (-DBL_HALF_W, -HALF_LEN, 0.0),
    "doubles_near_right": (DBL_HALF_W, -HALF_LEN, 0.0),
    "singles_far_left": (-SGL_HALF_W, HALF_LEN, 0.0),
    "singles_far_right": (SGL_HALF_W, HALF_LEN, 0.0),
    "singles_near_left": (-SGL_HALF_W, -HALF_LEN, 0.0),
    "singles_near_right": (SGL_HALF_W, -HALF_LEN, 0.0),
    "center_short_far": (0.0, SHORT_SVC, 0.0),
    "center_short_near": (0.0, -SHORT_SVC, 0.0),
    "post_top_left": (-DBL_HALF_W, 0.0, POST_H),
    "post_top_right": (DBL_HALF_W, 0.0, POST_H),
    "post_base_left": (-DBL_HALF_W, 0.0, 0.0),
    "post_base_right": (DBL_HALF_W, 0.0, 0.0),
}

# Painted line centre-lines on the floor (z = 0): (start_xyz, end_xyz).
COURT_LINES: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
for sx in (-1, 1):
    COURT_LINES.append((f"doubles_side_{'L' if sx < 0 else 'R'}",
                        (sx * (DBL_HALF_W - _h), -HALF_LEN, 0.0), (sx * (DBL_HALF_W - _h), HALF_LEN, 0.0)))
    COURT_LINES.append((f"singles_side_{'L' if sx < 0 else 'R'}",
                        (sx * (SGL_HALF_W - _h), -HALF_LEN, 0.0), (sx * (SGL_HALF_W - _h), HALF_LEN, 0.0)))
for sy, tag in ((-1, "near"), (1, "far")):
    COURT_LINES.append((f"baseline_{tag}", (-DBL_HALF_W, sy * (HALF_LEN - _h), 0.0), (DBL_HALF_W, sy * (HALF_LEN - _h), 0.0)))
    COURT_LINES.append((f"long_service_{tag}", (-DBL_HALF_W, sy * (DBL_LONG_SVC + _h), 0.0), (DBL_HALF_W, sy * (DBL_LONG_SVC + _h), 0.0)))
    COURT_LINES.append((f"short_service_{tag}", (-DBL_HALF_W, sy * (SHORT_SVC + _h), 0.0), (DBL_HALF_W, sy * (SHORT_SVC + _h), 0.0)))
    COURT_LINES.append((f"center_{tag}", (0.0, sy * SHORT_SVC, 0.0), (0.0, sy * HALF_LEN, 0.0)))


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------

class Camera:
    """Pinhole camera (no distortion) in the court frame."""

    def __init__(self, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, image_size: tuple[int, int]):
        self.K = np.asarray(K, dtype=np.float64)
        self.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.R, _ = cv2.Rodrigues(self.rvec)
        self.image_size = (int(image_size[0]), int(image_size[1]))

    @property
    def center(self) -> np.ndarray:
        """Camera centre in court coordinates."""
        return (-self.R.T @ self.tvec).ravel()

    def project(self, xyz: np.ndarray) -> np.ndarray:
        pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        uv, _ = cv2.projectPoints(pts, self.rvec, self.tvec, self.K, None)
        return uv.reshape(-1, 2)

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Back-project pixels -> (origin, unit directions) in court coordinates."""
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        ones = np.ones((uv.shape[0], 1))
        d_cam = (np.linalg.inv(self.K) @ np.hstack([uv, ones]).T).T
        d = (self.R.T @ d_cam.T).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.center, d

    def ground_point(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Intersect pixel rays with the horizontal plane Z = z."""
        c, d = self.ray(uv)
        s = (z - c[2]) / d[:, 2]
        return c[None, :] + s[:, None] * d

    def homography_ground_to_image(self) -> np.ndarray:
        H = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.tvec.ravel()])
        return H / H[2, 2]

    def to_json(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        H = self.homography_ground_to_image()
        out = {
            "schema_version": "1.0.0",
            "coordinate_frame": "court: origin centre floor, +x right (near-baseline view), +y to far baseline, +z up, metres",
            "image_size": list(self.image_size),
            "K": self.K.round(4).tolist(),
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "rvec": self.rvec.ravel().round(6).tolist(),
            "tvec": self.tvec.ravel().round(6).tolist(),
            "R": self.R.round(6).tolist(),
            "camera_center_m": self.center.round(4).tolist(),
            "focal_px": round(float(self.K[0, 0]), 2),
            "H_ground_to_image": H.round(8).tolist(),
            "H_image_to_ground": np.linalg.inv(H).round(10).tolist(),
        }
        if extra:
            out.update(extra)
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Camera":
        return cls(np.array(data["K"]), np.array(data["rvec"]), np.array(data["tvec"]), tuple(data["image_size"]))


def _solve_fixed_f(obj: np.ndarray, img: np.ndarray, f: float, size: tuple[int, int]) -> tuple[float, np.ndarray, np.ndarray]:
    K = np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return float("inf"), rvec, tvec
    # Camera must be in front (behind the near baseline, above the floor).
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    cz = float((-R.T @ tvec).ravel()[2])
    if cz <= 0:
        err += 1e6
    return err, rvec, tvec


def calibrate(obj_pts: np.ndarray, img_pts: np.ndarray, image_size: tuple[int, int]) -> tuple[Camera, float]:
    """Search the focal length (1D) with solvePnP at each candidate; return best camera and RMSE (px)."""
    obj = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    if len(obj) < 6:
        raise ValueError("need >= 6 correspondences (incl. non-coplanar ones, e.g. post tops)")
    w = image_size[0]
    grid = np.geomspace(0.4 * w, 8.0 * w, 120)
    errs = [_solve_fixed_f(obj, img, f, image_size)[0] for f in grid]
    i = int(np.argmin(errs))
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(60):
        c, d = b - g * (b - a), a + g * (b - a)
        if _solve_fixed_f(obj, img, c, image_size)[0] < _solve_fixed_f(obj, img, d, image_size)[0]:
            b = d
        else:
            a = c
    f = (a + b) / 2
    err, rvec, tvec = _solve_fixed_f(obj, img, f, image_size)
    K = np.array([[f, 0, image_size[0] / 2.0], [0, f, image_size[1] / 2.0], [0, 0, 1.0]])
    return Camera(K, rvec, tvec, image_size), err


# ---------------------------------------------------------------------------
# Line-based refinement
# ---------------------------------------------------------------------------

def line_response(image_bgr: np.ndarray) -> np.ndarray:
    """Thin bright-line response (white top-hat on grey, suppressed where saturated colour)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    low_sat = (hsv[:, :, 1] < 90).astype(np.float32)
    return cv2.GaussianBlur(tophat * low_sat, (3, 3), 0)


def sample_line_matches(cam: Camera, resp: np.ndarray, *, step_m: float = 0.10, search_px: int = 10,
                        min_resp: float = 18.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """For points along every court line, find the white ridge along the projected normal."""
    h, w = resp.shape
    obj, img, names = [], [], []
    for name, a, b in COURT_LINES:
        a3, b3 = np.array(a), np.array(b)
        n = max(2, int(np.linalg.norm(b3 - a3) / step_m))
        pts3 = a3[None, :] + np.linspace(0.0, 1.0, n)[:, None] * (b3 - a3)[None, :]
        uv = cam.project(pts3)
        duv = cam.project(pts3 + (b3 - a3) / np.linalg.norm(b3 - a3) * 0.05) - uv
        for p3, p2, d in zip(pts3, uv, duv):
            t = d / (np.linalg.norm(d) + 1e-9)
            nrm = np.array([-t[1], t[0]])
            offs = np.arange(-search_px, search_px + 1)
            cand = p2[None, :] + offs[:, None] * nrm[None, :]
            ci = np.round(cand).astype(int)
            ok = (ci[:, 0] >= 0) & (ci[:, 0] < w) & (ci[:, 1] >= 0) & (ci[:, 1] < h)
            if ok.sum() < len(offs):
                continue
            r = resp[ci[:, 1], ci[:, 0]]
            k = int(np.argmax(r))
            if r[k] < min_resp or k in (0, len(offs) - 1):
                continue
            # sub-pixel parabola peak
            y0, y1, y2 = r[k - 1], r[k], r[k + 1]
            den = y0 - 2 * y1 + y2
            sub = 0.5 * (y0 - y2) / den if abs(den) > 1e-6 else 0.0
            obj.append(p3)
            img.append(p2 + (offs[k] + sub) * nrm)
            names.append(name)
    return np.array(obj), np.array(img), names


def refine_with_lines(cam: Camera, image_bgr: np.ndarray, iterations: int = 4) -> tuple[Camera, dict[str, Any]]:
    resp = line_response(image_bgr)
    info: dict[str, Any] = {}
    for it in range(iterations):
        search = 12 if it == 0 else 6
        obj, img, names = sample_line_matches(cam, resp, search_px=search)
        if len(obj) < 30:
            break
        # robust: drop matches whose residual w.r.t. the current camera is > 3x median
        res = np.linalg.norm(cam.project(obj) - img, axis=1)
        keep = res <= max(1.5, 3.0 * float(np.median(res)))
        cam, err = calibrate(obj[keep], img[keep], cam.image_size)
        per_line: dict[str, int] = {}
        for nm, k in zip(names, keep):
            if k:
                per_line[nm] = per_line.get(nm, 0) + 1
        info = {"iterations": it + 1, "line_points": int(keep.sum()), "line_rmse_px": round(err, 3),
                "points_per_line": per_line}
    return cam, info


def line_alignment_score(cam: Camera, image_bgr: np.ndarray, tol_px: float = 2.5) -> float:
    """Fraction of sampled court-line points whose white ridge is within ``tol_px`` (drift check)."""
    resp = line_response(image_bgr)
    obj, img, _ = sample_line_matches(cam, resp, search_px=8)
    total = sum(max(2, int(np.linalg.norm(np.array(b) - np.array(a)) / 0.10)) for _, a, b in COURT_LINES)
    if len(obj) == 0:
        return 0.0
    res = np.linalg.norm(cam.project(obj) - img, axis=1)
    return float((res <= tol_px).sum()) / float(total)


# ---------------------------------------------------------------------------
# QA overlay
# ---------------------------------------------------------------------------

def draw_overlay(cam: Camera, image_bgr: np.ndarray, manual: list[dict[str, Any]] | None = None) -> np.ndarray:
    out = image_bgr.copy()
    for _, a, b in COURT_LINES:
        p = cam.project(np.array([a, b]))
        cv2.line(out, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), (0, 0, 255), 1, cv2.LINE_AA)
    # net: posts + top cord (sagging to 1.524 m at centre)
    xs = np.linspace(-DBL_HALF_W, DBL_HALF_W, 31)
    top = np.stack([xs, np.zeros_like(xs), NET_H_CENTER + (POST_H - NET_H_CENTER) * (xs / DBL_HALF_W) ** 2], axis=1)
    pt = np.round(cam.project(top)).astype(int)
    cv2.polylines(out, [pt.reshape(-1, 1, 2)], False, (255, 255, 0), 1, cv2.LINE_AA)
    for sx in (-1, 1):
        p = np.round(cam.project(np.array([[sx * DBL_HALF_W, 0, 0], [sx * DBL_HALF_W, 0, POST_H]]))).astype(int)
        cv2.line(out, tuple(p[0]), tuple(p[1]), (255, 255, 0), 2, cv2.LINE_AA)
    # 1 m height ticks above the 4 doubles corners
    for x, y in ((-DBL_HALF_W, HALF_LEN), (DBL_HALF_W, HALF_LEN), (-DBL_HALF_W, -HALF_LEN), (DBL_HALF_W, -HALF_LEN)):
        p = np.round(cam.project(np.array([[x, y, 0], [x, y, 2.0]]))).astype(int)
        cv2.line(out, tuple(p[0]), tuple(p[1]), (0, 200, 255), 1, cv2.LINE_AA)
    for m in manual or []:
        u, v = m["uv"]
        cv2.circle(out, (int(round(u)), int(round(v))), 6, (0, 255, 0), 1, cv2.LINE_AA)
    c = cam.center
    txt = f"f={cam.K[0, 0]:.0f}px  cam=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})m"
    cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def read_frame(video: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_idx} of {video}")
    return frame


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="Reference frame (PNG/JPG) from the main camera.")
    src.add_argument("--video", type=Path, help="Video/clip to take the reference frame from (with --frame).")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--points", type=Path, required=True, help="Manual landmark points JSON (see module doc).")
    ap.add_argument("--out", type=Path, required=True, help="Output calib.json.")
    ap.add_argument("--overlay", type=Path, default=None, help="QA overlay PNG path.")
    ap.add_argument("--refine-lines", action="store_true", help="Refine with all painted court lines (recommended).")
    ap.add_argument("--match-id", default="")
    args = ap.parse_args(argv)

    image = cv2.imread(str(args.image)) if args.image else read_frame(args.video, args.frame)
    if image is None:
        print(f"cannot read {args.image}", file=sys.stderr)
        return 2
    size = (image.shape[1], image.shape[0])
    spec = json.loads(args.points.read_text(encoding="utf-8"))
    pts = spec["points"]
    obj = np.array([p.get("xyz") or COURT_LANDMARKS[p["name"]] for p in pts], dtype=np.float64)
    img = np.array([p["uv"] for p in pts], dtype=np.float64)

    cam, err0 = calibrate(obj, img, size)
    extra: dict[str, Any] = {"match_id": args.match_id, "manual_points": len(pts), "manual_rmse_px": round(err0, 3)}
    if args.refine_lines:
        cam, info = refine_with_lines(cam, image)
        extra["line_refinement"] = info
        extra["manual_rmse_after_refine_px"] = round(
            float(np.sqrt(np.mean(np.sum((cam.project(obj) - img) ** 2, axis=1)))), 3)
    extra["line_alignment_score"] = round(line_alignment_score(cam, image), 4)
    extra["reference"] = str(args.image or f"{args.video}#frame={args.frame}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cam.to_json(extra), ensure_ascii=False, indent=2), encoding="utf-8")
    if args.overlay:
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), draw_overlay(cam, image, pts))
    summary = {k: extra[k] for k in extra if k != "line_refinement"}
    summary.update({"focal_px": round(float(cam.K[0, 0]), 1), "camera_center_m": cam.center.round(2).tolist()})
    if "line_refinement" in extra:
        summary["line_points"] = extra["line_refinement"].get("line_points")
        summary["line_rmse_px"] = extra["line_refinement"].get("line_rmse_px")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
