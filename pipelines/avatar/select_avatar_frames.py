#!/usr/bin/env python3
"""Pick reference frames of one player for an LHM++ avatar.

LHM++ (aigc3d/LHM-plusplus) builds an animatable 3DGS avatar from 1..N pose-free photos of
one person.  Its reference inputs are person-centred crops with a 5:3 (h:w) aspect, e.g.
504x840 with white padding (see ``assets/example_multi_images`` in that repo).

This script scans the Stage-4 YOLOv8-Pose detections of a whole match
(``work/stage4/<match>/players/rally_XXXX.json``) instead of the 3-second Form Studio clips:
rallies contain many calm ready-stance frames, which are far less blurred than the strokes.

For every near-court detection that belongs to the target player (closest ``torso_lab`` to
the calibration reference), it scores

* size        bbox height in pixels (bigger is better; the near player is ~250-350 px tall),
* stillness   mean keypoint motion over +-2 frames, normalised by bbox height,
* visibility  confidence of shoulders, hips, wrists, ankles and the in-frame margin,
* sharpness   Laplacian variance of the crop (only for the short list, needs decoding),

and classifies the view (front / back / left / right) from the shoulder order and the face
keypoints, plus a "spread" flag (arms or legs clearly apart), as LHM++'s README asks for at
least one fully extended pose.  It then writes a short list of 12-16 candidates spread over
different rallies, and ``sets.json`` with 1-, 4- and 8-view selections.

Outputs (under ``--out-dir``, which must stay inside ``work/``; never commit them):

    candidates/<match>_f<abs_frame>.png   5:3 crop resized to 504x840 (background kept)
    candidates.json                       per-candidate metadata (frame, bbox, scores, view)
    sets.json                             {"1": [...], "4": [...], "8": [...]} file names
    contact_sheet.jpg                     the candidates side by side, labelled

    python pipelines/avatar/select_avatar_frames.py --match LD_2012_OG_F --player lin_dan \
        --out-dir work/avatar_lhmpp/lin_dan
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]

# COCO-17 keypoint indices
NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSHO, RSHO, LELB, RELB, LWRI, RWRI = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16
BODY_KPS = [LSHO, RSHO, LHIP, RHIP, LWRI, RWRI, LANK, RANK]

OUT_W, OUT_H = 504, 840  # LHM++ reference image size (h:w = 5:3)


@dataclass
class Cand:
    match: str
    rally: str
    abs_frame: int
    bbox: list[float]
    height_px: float
    kp_min_conf: float
    motion: float
    lab_margin: float
    view: str
    spread: float
    score: float = 0.0
    sharpness: float = 0.0
    file: str = ""
    tags: list[str] = field(default_factory=list)


def _lab_dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def classify_view(kp: np.ndarray, h: float) -> str:
    """front / back / left / right from COCO keypoints in image space.

    Facing the camera, the person's left shoulder is on the image right (lsho.x > rsho.x)
    and the face keypoints are confident.  Seen from behind the order flips and the face
    keypoints drop.  When the shoulders nearly overlap the player is side-on; the side is
    the direction the nose points relative to the shoulder midpoint.
    """
    sw = (kp[LSHO, 0] - kp[RSHO, 0]) / h
    face = float(np.mean(kp[[NOSE, LEYE, REYE], 2]))
    if abs(sw) < 0.06:
        mid = 0.5 * (kp[LSHO, 0] + kp[RSHO, 0])
        if kp[NOSE, 2] > 0.3:
            return "right" if kp[NOSE, 0] > mid else "left"  # image direction the body faces
        ear = kp[LEAR, 2] - kp[REAR, 2]
        return "left" if ear > 0 else "right"
    if sw > 0 and face > 0.4:
        return "front"
    if sw < 0 and face < 0.5:
        return "back"
    return "front" if face > 0.5 else "back"


def spread_score(kp: np.ndarray, h: float) -> float:
    arms = abs(kp[LWRI, 0] - kp[RWRI, 0]) / h
    legs = abs(kp[LANK, 0] - kp[RANK, 0]) / h
    raised = max(0.0, (min(kp[LSHO, 1], kp[RSHO, 1]) - min(kp[LWRI, 1], kp[RWRI, 1])) / h)
    return float(max(arms - 0.35, 0) + max(legs - 0.35, 0) + raised)


def crop_box(bbox, img_w: int, img_h: int, pad: float = 0.08) -> tuple[int, int, int, int]:
    """5:3 (h:w) box around the detection, padded; may extend outside the frame."""
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    h = (y2 - y1) * (1 + 2 * pad)
    w = (x2 - x1) * (1 + 2 * pad)
    h = max(h, w * OUT_H / OUT_W)
    w = h * OUT_W / OUT_H
    return int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))


def cut(frame: np.ndarray, box) -> np.ndarray:
    """Crop with white fill outside the frame, resized to OUT_WxOUT_H."""
    x1, y1, x2, y2 = box
    H, W = frame.shape[:2]
    out = np.full((y2 - y1, x2 - x1, 3), 255, np.uint8)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    out[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = frame[sy1:sy2, sx1:sx2]
    return cv2.resize(out, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)


def sharpness(frame: np.ndarray, bbox) -> float:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    g = cv2.cvtColor(frame[max(y1, 0) : y2, max(x1, 0) : x2], cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return 0.0
    # normalise to a fixed height so big and small boxes compare fairly
    g = cv2.resize(g, (max(int(g.shape[1] * 300 / g.shape[0]), 1), 300))
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def gather(match: str, player: str, min_h: float, min_conf: float, lab_ratio: float = 0.5) -> list[Cand]:
    calib = json.loads((REPO / "pipelines/cv/calib" / f"{match}.json").read_text())
    refs = {p["player_id"]: p["torso_lab_ref"] for p in calib["players"]}
    if player not in refs:
        raise SystemExit(f"{player} not in calib players {list(refs)}")
    other = [v for k, v in refs.items() if k != player][0]
    me = refs[player]

    players_dir = REPO / "work/stage4" / match / "players"
    cands: list[Cand] = []
    for pj in sorted(players_dir.glob("rally_*.json")):
        d = json.loads(pj.read_text())
        start = int(d.get("source_start_frame", 0))
        frames = d["frames"]
        by_idx = {int(f["clip_frame_idx"]): f for f in frames}
        for f in frames:
            n = f.get("near")
            if not n or f.get("main_view_score", 0) < 0.5:
                continue
            lab = n.get("torso_lab")
            if lab is None:
                continue
            # the near track occasionally swaps to the opponent: demand a clear colour margin
            lab_margin = _lab_dist(lab, other) - _lab_dist(lab, me)
            if _lab_dist(lab, me) > lab_ratio * _lab_dist(lab, other):
                continue
            x1, y1, x2, y2 = n["bbox"]
            h = y2 - y1
            if h < min_h:
                continue
            kp = np.asarray(n["keypoints"], float)
            kmin = float(kp[BODY_KPS, 2].min())
            if kmin < min_conf:
                continue
            # stillness: keypoint displacement over +-2 frames
            i = int(f["clip_frame_idx"])
            disp = []
            for j in (i - 2, i + 2):
                g = by_idx.get(j)
                if g and g.get("near"):
                    kp2 = np.asarray(g["near"]["keypoints"], float)
                    disp.append(np.linalg.norm(kp2[BODY_KPS, :2] - kp[BODY_KPS, :2], axis=1).max() / h)
            if len(disp) < 2:
                continue
            cands.append(
                Cand(
                    match=match,
                    rally=d["rally_id"],
                    abs_frame=start + i,
                    bbox=[round(v, 1) for v in n["bbox"]],
                    height_px=round(h, 1),
                    kp_min_conf=round(kmin, 3),
                    motion=round(float(np.mean(disp)), 4),
                    lab_margin=round(lab_margin, 1),
                    view=classify_view(kp, h),
                    spread=round(spread_score(kp, h), 3),
                )
            )
    return cands


def pick(cands: list[Cand], per_view: int, n_spread: int, gap: int,
         still_max: float, spread_still_max: float) -> list[Cand]:
    """Greedy pick per view bin with rally / temporal diversity.

    View picks must be calm (motion <= still_max): broadcast strokes are motion-blurred and
    LHM++ wants clean photos.  Spread picks (arms/legs apart) are rarely still in badminton,
    so they get the looser spread_still_max.
    """
    hs = np.array([c.height_px for c in cands])
    for c in cands:
        # bigger and stiller is better; sharpness is added after decoding
        c.score = float((c.height_px - hs.mean()) / (hs.std() + 1e-6) - 15.0 * c.motion + 0.5 * c.kp_min_conf)
    chosen: list[Cand] = []

    def ok(c: Cand) -> bool:
        same_rally = sum(1 for x in chosen if x.rally == c.rally)
        near = any(x.match == c.match and abs(x.abs_frame - c.abs_frame) < gap for x in chosen)
        return same_rally < 2 and not near

    for view in ("front", "back", "left", "right"):
        # calm frames first; fall back to the looser limit when a view is rare
        calm = sorted((c for c in cands if c.view == view and c.motion <= still_max), key=lambda c: -c.score)
        rest = sorted((c for c in cands if c.view == view and still_max < c.motion <= spread_still_max),
                      key=lambda c: -c.score)
        k = 0
        for c in calm + rest:
            if k >= per_view:
                break
            if ok(c):
                c.tags.append(view)
                chosen.append(c)
                k += 1
    pool = sorted(cands, key=lambda c: -(c.spread * 4 + c.score))
    k = 0
    for c in pool:
        if k >= n_spread:
            break
        if c.spread > 0.15 and c.motion <= spread_still_max and ok(c):
            c.tags.append("spread")
            chosen.append(c)
            k += 1
    return chosen


def make_sets(chosen: list[Cand]) -> dict[str, list[str]]:
    def best(view: str, exclude=()):
        pool = [c for c in chosen if view in c.tags and c.file not in exclude]
        return max(pool, key=lambda c: c.score + 0.002 * c.sharpness, default=None)

    order = ["front", "back", "left", "right"]
    one = best("front") or best("left") or best("right") or best("back")
    four: list[str] = []
    for v in order:
        c = best(v, four)
        if c:
            four.append(c.file)
    eight = list(four)
    sp = best("spread", eight)
    if sp:
        eight.append(sp.file)
    for v in order * 2:
        if len(eight) >= 8:
            break
        c = best(v, eight)
        if c:
            eight.append(c.file)
    for c in sorted(chosen, key=lambda c: -c.score):  # top up if some views are missing
        if len(four) < 4 and c.file not in four:
            four.append(c.file)
        if len(eight) < 8 and c.file not in eight:
            eight.append(c.file)
    return {"1": [one.file] if one else [], "4": four[:4], "8": eight[:8]}


def contact_sheet(chosen: list[Cand], cand_dir: Path, sets: dict, out: Path) -> None:
    tiles = []
    for c in chosen:
        im = cv2.imread(str(cand_dir / c.file))
        im = cv2.resize(im, (OUT_W // 2, OUT_H // 2))
        mark = "".join(k for k in ("1", "4", "8") if c.file in sets[k])
        label1 = f"{c.view} {'+spread' if 'spread' in c.tags else ''}".strip()
        label2 = f"f{c.abs_frame} h{int(c.height_px)} sh{int(c.sharpness)} set:{mark or '-'}"
        for y, t in ((18, label1), (38, label2)):
            cv2.putText(im, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True)
    ap.add_argument("--player", required=True, help="player_id in pipelines/cv/calib/<match>.json")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--video", type=Path, help="default: work/raw_videos/<match>.mp4")
    ap.add_argument("--min-height", type=float, default=0.0,
                    help="min bbox height px; 0 = 80th percentile of the player's near detections")
    ap.add_argument("--min-conf", type=float, default=0.6, help="min keypoint conf of shoulders/hips/wrists/ankles")
    ap.add_argument("--lab-ratio", type=float, default=0.5,
                    help="keep a detection only if dLab(target) <= ratio * dLab(opponent)")
    ap.add_argument("--min-pct", type=float, default=80, help="percentile for the automatic --min-height")
    ap.add_argument("--per-view", type=int, default=3)
    ap.add_argument("--n-spread", type=int, default=3)
    ap.add_argument("--gap", type=int, default=50, help="min frame distance between picks")
    args = ap.parse_args()

    out = args.out_dir.resolve()
    if REPO / "work" not in out.parents:
        raise SystemExit("--out-dir must be inside work/ (player images must never be committed)")
    cand_dir = out / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    allc = gather(args.match, args.player, 0.0, args.min_conf, args.lab_ratio)
    if not allc:
        raise SystemExit("no candidates")
    min_h = args.min_height or float(np.percentile([c.height_px for c in allc], args.min_pct))
    cands = [c for c in allc if c.height_px >= min_h]
    views = {v: sum(c.view == v for c in cands) for v in ("front", "back", "left", "right")}
    print(f"{len(allc)} detections of {args.player} -> {len(cands)} with h>={min_h:.0f}px; views {views}")

    # oversample, decode, then keep the sharpest per view
    mo = np.array([c.motion for c in cands])
    still_max, spread_still_max = float(np.percentile(mo, 30)), float(np.percentile(mo, 60))
    print(f"stillness limits: view {still_max:.3f}, spread {spread_still_max:.3f}")
    pre = pick(cands, args.per_view * 3, args.n_spread * 3, args.gap, still_max, spread_still_max)
    video = args.video or REPO / "work/raw_videos" / f"{args.match}.mp4"
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames: dict[int, np.ndarray] = {}
    for c in sorted(pre, key=lambda c: c.abs_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, c.abs_frame)
        ok, fr = cap.read()
        if not ok:
            continue
        frames[c.abs_frame] = fr
        c.sharpness = round(sharpness(fr, c.bbox), 1)
    cap.release()
    pre = [c for c in pre if c.abs_frame in frames]
    sh = np.array([c.sharpness for c in pre])
    for c in pre:
        c.score += float((c.sharpness - sh.mean()) / (sh.std() + 1e-6))
        c.tags = []
    chosen = pick(pre, args.per_view, args.n_spread, args.gap, still_max, spread_still_max)

    for c in chosen:
        c.file = f"{c.match}_f{c.abs_frame:06d}.png"
        cv2.imwrite(str(cand_dir / c.file), cut(frames[c.abs_frame], crop_box(c.bbox, W, H)))
    sets = make_sets(chosen)
    (out / "candidates.json").write_text(json.dumps(
        {"match": args.match, "player": args.player, "video_wh": [W, H], "min_height_px": round(min_h, 1),
         "n_detections": len(allc), "n_after_height": len(cands), "views": views,
         "candidates": [asdict(c) for c in chosen]}, indent=1, ensure_ascii=False))
    (out / "sets.json").write_text(json.dumps(sets, indent=1))
    contact_sheet(chosen, cand_dir, sets, out / "contact_sheet.jpg")
    print(f"{len(chosen)} candidates -> {cand_dir}")
    print("sets:", json.dumps(sets))


if __name__ == "__main__":
    main()
