#!/usr/bin/env python3
"""Convert GVHMR results into an LHM++ motion folder.

LHM++ (aigc3d/LHM-plusplus) drives an avatar with one SMPL-X JSON per frame.  The format below
was read from that repo's source (commit 906b5d9, 2026-05-29), not from its docs:

* ``core/utils/app_utils.py:get_motion_information`` loads ``<motion>/smplx_params/*.json``,
  ``<motion>/samurai_seg/<same stem>.png`` (a frame without a mask is skipped) and
  ``<motion>/bbox/bbox.json`` (``{stem: [cx, cy, w, h]}`` -- box CENTRE, see
  ``core/structures/bbox.py:to_whwh``; required: missing -> crash).  The render crop is centred
  on that box, so a top-left x, y silently cuts the legs off.
* ``core/runners/infer/utils.py:prepare_motion_seqs_eval`` reads every JSON key except
  ``pad_ratio`` as a float tensor; ``pad_ratio`` shifts the principal point (0 = none).
  The intrinsics come from ``focal`` [fx, fy] and ``princpt`` [cx, cy]; c2w is identity,
  so the pose and translation live in the camera frame (OpenCV axes, metres).
* ``core/models/rendering/skinnings/smplx_voxel_skinning.py:get_transform_mat_joint``
  concatenates root_pose (3,), body_pose (21,3), jaw/leye/reye (3,) and lhand/rhand (15,3)
  into the 55 SMPL-X joints; ``trans`` is added after LBS (standard SMPL-X semantics:
  pelvis = J_pelvis(betas) + trans).

GVHMR's ``smpl_params_incam`` (global_orient, body_pose (T,63), betas (T,10), transl) is
SMPL-X body parameters in the same camera frame, with ``K_fullimg`` per frame, so the incam
branch maps one to one.  Hands, jaw and eyes are zero; expression is left out (LHM++ fills
100 zeros).

Betas: LHM++ estimates its own betas from the reference photos and uses those for the
avatar.  Because pelvis = J_pelvis(betas) + trans, swapping betas moves the body by
J_pelvis(b_gvhmr) - J_pelvis(b_avatar) (a few cm).  We store the GVHMR betas (median over
all of the player's clips, so every clip shares one body) in each JSON and in
``motion_meta.json``; the Colab runner corrects ``trans`` once the avatar betas are known.

Masks and boxes are only used to frame the render crop, so a filled rectangle around the
projected GVHMR joints (plus head and foot margins) is written instead of a segmentation.

    python pipelines/avatar/gvhmr_to_lhmpp_motion.py --player lin_dan \
        --clips LD_2012_OG_F_s1_r005_b08_clear,LD_2012_OG_F_s1_r018_b06_jump_smash \
        --out-dir work/avatar_lhmpp/motions
    python pipelines/avatar/gvhmr_to_lhmpp_motion.py --self-test
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GVHMR_DIR = REPO / "work/gvhmr_final"
CLIPS_DIR = REPO / "work/form_clips"

JSON_SHAPES = {  # key -> expected numpy shape in each frame JSON
    "betas": (10,),
    "root_pose": (3,),
    "body_pose": (21, 3),
    "jaw_pose": (3,),
    "leye_pose": (3,),
    "reye_pose": (3,),
    "lhand_pose": (15, 3),
    "rhand_pose": (15, 3),
    "trans": (3,),
    "focal": (2,),
    "princpt": (2,),
    "img_size_wh": (2,),
}


def load_gvhmr(clip_id: str) -> dict[str, np.ndarray]:
    import torch

    r = torch.load(GVHMR_DIR / clip_id / "hmr4d_results.pt", map_location="cpu", weights_only=False)
    p = {k: v.numpy().astype(np.float64) for k, v in r["smpl_params_incam"].items()}
    p["K"] = r["K_fullimg"].numpy().astype(np.float64)
    j = np.load(GVHMR_DIR / clip_id / "joints.npz")
    p["joints_cam"] = j["joints_cam"].astype(np.float64)
    return p


def player_betas(clip_ids: list[str]) -> np.ndarray:
    return np.median(np.concatenate([load_gvhmr(c)["betas"] for c in clip_ids]), axis=0)


def joints_bbox(jc: np.ndarray, K: np.ndarray, w: int, h: int) -> list[float]:
    """Top-left xywh box of the projected joints, padded for head top / feet / hands, clipped."""
    uv = (K @ jc.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    x1, y1 = uv.min(0)
    x2, y2 = uv.max(0)
    bh = y2 - y1
    x1, x2 = x1 - 0.15 * bh, x2 + 0.15 * bh
    y1, y2 = y1 - 0.18 * bh, y2 + 0.08 * bh  # joints stop at the head centre and ankles
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    x2, y2 = min(x2, w - 1.0), min(y2, h - 1.0)
    return [round(float(x1), 1), round(float(y1), 1), round(float(x2 - x1), 1), round(float(y2 - y1), 1)]


def frame_json(p: dict[str, np.ndarray], t: int, betas: np.ndarray, w: int, h: int) -> dict:
    K = p["K"][t]
    z3 = [0.0, 0.0, 0.0]
    return {
        "betas": betas.tolist(),
        "root_pose": p["global_orient"][t].tolist(),
        "body_pose": p["body_pose"][t].reshape(21, 3).tolist(),
        "jaw_pose": z3,
        "leye_pose": z3,
        "reye_pose": z3,
        "lhand_pose": [z3] * 15,
        "rhand_pose": [z3] * 15,
        "trans": p["transl"][t].tolist(),
        "focal": [float(K[0, 0]), float(K[1, 1])],
        "princpt": [float(K[0, 2]), float(K[1, 2])],
        "img_size_wh": [w, h],
        "pad_ratio": 0.0,
    }


def convert_clip(clip_id: str, betas: np.ndarray, out_root: Path, p: dict | None = None,
                 video: Path | None = None, wh: tuple[int, int] | None = None,
                 impact_offset_sec: float | None = None) -> Path:
    import cv2

    p = p or load_gvhmr(clip_id)
    match = clip_id.split("_s")[0]
    video = video or CLIPS_DIR / match / f"{clip_id}.mp4"
    if wh is None:
        cap = cv2.VideoCapture(str(video))
        wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
    w, h = wh
    out = out_root / clip_id
    if out.exists():
        shutil.rmtree(out)
    for sub in ("smplx_params", "samurai_seg", "bbox"):
        (out / sub).mkdir(parents=True)
    T = p["body_pose"].shape[0]
    boxes = {}
    for t in range(T):
        stem = f"{t:05d}"
        (out / "smplx_params" / f"{stem}.json").write_text(json.dumps(frame_json(p, t, betas, w, h)))
        box = joints_bbox(p["joints_cam"][t], p["K"][t], w, h)
        x, y, bw, bh = box
        # LHM++'s Bbox(mode="xywh") means CENTRE x, y + w, h (core/structures/bbox.py:to_whwh)
        boxes[stem] = [round(x + bw / 2, 1), round(y + bh / 2, 1), bw, bh]
        m = np.zeros((h, w), np.uint8)
        x, y, bw, bh = (int(round(v)) for v in box)
        m[y : y + bh, x : x + bw] = 255
        cv2.imwrite(str(out / "samurai_seg" / f"{stem}.png"), m)
    (out / "bbox" / "bbox.json").write_text(json.dumps(boxes))
    if video.exists():  # get_motion_information derives the folder from <motion>/<name>.mp4
        shutil.copy2(video, out / f"{clip_id}.mp4")
    (out / "motion_meta.json").write_text(json.dumps({
        "clip_id": clip_id, "frames": T, "fps": 25, "img_size_wh": [w, h],
        "source": "GVHMR smpl_params_incam + K_fullimg", "gvhmr_betas": betas.tolist(),
        "note": "trans is for gvhmr_betas; shift by J_pelvis(gvhmr_betas) - J_pelvis(avatar_betas)",
        **({"impact_frame": int(round(impact_offset_sec * 25))} if impact_offset_sec is not None else {}),
    }, indent=1))
    return out


def validate(out: Path) -> int:
    files = sorted((out / "smplx_params").glob("*.json"))
    boxes = json.loads((out / "bbox" / "bbox.json").read_text())
    assert files, "no frames"
    for f in files:
        d = json.loads(f.read_text())
        for k, shp in JSON_SHAPES.items():
            got = np.asarray(d[k]).shape
            assert got == shp, f"{f.name}:{k} {got} != {shp}"
        assert float(d["pad_ratio"]) == 0.0
        assert (out / "samurai_seg" / f"{f.stem}.png").exists(), f"mask missing for {f.stem}"
        assert f.stem in boxes
    return len(files)


def self_test() -> None:
    rng = np.random.default_rng(0)
    T, w, h = 6, 640, 360
    K = np.tile(np.array([[800.0, 0, w / 2], [0, 800.0, h / 2], [0, 0, 1]]), (T, 1, 1))
    jc = rng.normal(0, 0.3, (T, 24, 3)) + np.array([0, 0, 8.0])
    p = {"global_orient": rng.normal(0, 0.3, (T, 3)), "body_pose": rng.normal(0, 0.3, (T, 63)),
         "betas": rng.normal(0, 1, (T, 10)), "transl": rng.normal(0, 1, (T, 3)) + [0, 0, 8], "K": K,
         "joints_cam": jc}
    with tempfile.TemporaryDirectory() as td:
        out = convert_clip("SELFTEST_s1_r001_b01_x", np.median(p["betas"], 0), Path(td), p=p,
                           video=Path(td) / "none.mp4", wh=(w, h))
        n = validate(out)
        d = json.loads((out / "smplx_params/00003.json").read_text())
        assert np.allclose(np.asarray(d["body_pose"]).reshape(-1), p["body_pose"][3])
        assert np.allclose(d["root_pose"], p["global_orient"][3]) and np.allclose(d["trans"], p["transl"][3])
        assert d["focal"] == [800.0, 800.0] and d["princpt"] == [w / 2, h / 2]
        cx, cy, bw, bh = json.loads((out / "bbox/bbox.json").read_text())["00003"]
        assert 0 <= cx - bw / 2 and 0 <= cy - bh / 2 and cx + bw / 2 <= w and cy + bh / 2 <= h
    print(f"self-test PASS ({n} frames, keys/shapes match LHM++ loader)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", help="player_id; betas = median over all of the player's GVHMR clips")
    ap.add_argument("--clips", help="comma-separated clip_ids to convert")
    ap.add_argument("--out-dir", type=Path, default=REPO / "work/avatar_lhmpp/motions")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.player and args.clips):
        ap.error("--player and --clips are required")
    out_root = args.out_dir.resolve()
    if REPO / "work" not in out_root.parents:
        raise SystemExit("--out-dir must be inside work/")

    manifests = [json.loads(p.read_text()) for p in CLIPS_DIR.glob("*/form_clips_manifest.json")]
    entries = {c["clip_id"]: c for m in manifests for c in (m["clips"] if isinstance(m, dict) else m)}
    mine = [cid for cid, c in entries.items()
            if c.get("player_id") == args.player and (GVHMR_DIR / cid / "hmr4d_results.pt").exists()]
    if not mine:
        raise SystemExit(f"no GVHMR clips for {args.player}")
    betas = player_betas(mine)
    print(f"{args.player}: betas = median of {len(mine)} clips: {np.round(betas, 3).tolist()}")
    for cid in args.clips.split(","):
        cid = cid.strip()
        out = convert_clip(cid, betas, out_root, impact_offset_sec=entries[cid].get("impact_offset_sec"))
        print(f"  {cid}: {validate(out)} frames -> {out}")


if __name__ == "__main__":
    main()
