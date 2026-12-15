#!/usr/bin/env python3
"""LHM++ avatar trial on Colab: canonical PLY + GVHMR-driven renders + comparison videos.

Run with the LHM++ venv from anywhere (it chdirs into the repo):

    /content/lvenv/bin/python run_lhmpp_trial.py --data /content/avatar --out /content/avatar_out

Inputs (uploaded from the Mac's ``work/avatar_lhmpp``):
    <data>/<player>/candidates/*.png           504x840 crops (background kept)   -> variant "raw"
    <data>/<player>/candidates_masked/*.png    white background, racket removed  -> variant "masked"
    <data>/<player>/sets.json                  {"1": [...], "4": [...], "8": [...]}
    <data>/motions/<clip_id>/                  from pipelines/avatar/gvhmr_to_lhmpp_motion.py

For each player x variant x view count it
  1. exports the canonical T-pose 3DGS PLY via LHM++'s own ``scripts/inference/to_gs_ply.py``
     functions (``_build_synthetic_motion_seq`` + ``run_tpose_export``),
  2. renders each of the player's motion clips with the neural renderer and with ``gs`` (plain
     3DGS rasterisation), in the broadcast camera (GVHMR ``K_fullimg``, camera frame),
  3. writes a side-by-side video  original | neural | gs | neural over the original frame.
It also renders a 36-frame turntable (rotation about the body's up axis) of the first frame.

Pelvis fix: LHM++ PixelShuffle predicts its own betas (``use_pred_shape_for_render``), while the
GVHMR ``trans`` was solved with GVHMR's betas.  SMPL-X puts the pelvis at J_pelvis(betas) +
trans, so trans is shifted by J_pelvis(b_gvhmr) - J_pelvis(b_avatar) to keep the pelvis where
GVHMR put it.

Outputs stay on the VM / in the Mac's work/ (CC BY-NC weights; broadcast-derived images):
    <out>/<player>/ply/<variant>_v<n>.ply
    <out>/<player>/renders/<clip>__<variant>_v<n>.mp4      side-by-side comparison
    <out>/<player>/renders/turntable__<variant>_v<n>.mp4
    <out>/<player>/impact_grid__<clip>.jpg                 neural renders of all configs at one frame
    <out>/results.json                                     timings, betas, pelvis shifts
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

LHMPP = "/content/LHM-plusplus"
MODEL_NAME = "LHMPP-700M-PixelShuffle"
# motion clip-id prefix per player (work/avatar_lhmpp/data/motions/<prefix>...)
PLAYER_PREFIX = {"lin_dan": "LD_", "wang_shixian": "WSX-", "an_seyoung": "ASY_"}  # motion clip-id prefixes (= build_avatar_bundle)
BATCH = 40


def setup():
    os.chdir(LHMPP)
    sys.path.insert(0, LHMPP)
    os.environ.update({"APP_ENABLED": "1", "APP_MODEL_NAME": MODEL_NAME,
                       "APP_TYPE": "infer.human_lrm_a4o", "NUMBA_THREADING_LAYER": "omp"})
    import torch
    torch._dynamo.config.disable = True
    from accelerate import Accelerator
    from core.utils.model_card import MODEL_CONFIG
    from scripts.inference.app_inference import build_app_model, parse_app_configs

    cards = {MODEL_NAME: {"model_path": f"./pretrained_models/Damo_XR_Lab/{MODEL_NAME}",
                          "model_config": MODEL_CONFIG[MODEL_NAME]}}
    Accelerator()
    cfg, _ = parse_app_configs(cards)
    model = build_app_model(cfg)
    model.to("cuda")  # LHM++ (as in test_app_case.py) does not chain .to()/.eval(); eval() returns None here
    model.eval()
    return model, cfg


class Pelvis:
    """J_pelvis(betas) of the SMPL-X neutral model shipped in LHMPP-Prior."""

    def __init__(self):
        import smplx
        import torch

        self.torch = torch
        # smplx.create(<dir>) looks for <dir>/smplx/SMPLX_NEUTRAL.npz
        self.model = smplx.create(f"{LHMPP}/pretrained_models/human_model_files", model_type="smplx",
                                  gender="neutral", use_pca=False, num_betas=10, ext="npz")

    def __call__(self, betas) -> np.ndarray:
        b = np.zeros((1, 10), np.float32)
        v = np.asarray(betas, np.float32).reshape(-1)[:10]
        b[0, : len(v)] = v
        with self.torch.no_grad():
            j = self.model(betas=self.torch.from_numpy(b)).joints[0, 0].numpy()
        return j


def load_refs(paths):
    import torch

    imgs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]
    return torch.from_numpy(np.stack(imgs) / 255.0).permute(0, 3, 1, 2).float()


def load_motion(cfg, clip_dir: str):
    from core.utils.app_utils import get_motion_information

    _, ms = get_motion_information(os.path.join(clip_dir, "smplx_params"), cfg, motion_size=10000)
    meta = json.load(open(os.path.join(clip_dir, "motion_meta.json")))
    w, h = meta["img_size_wh"]
    s = 1024 / max(w, h)  # prepare_motion_seqs_eval resizes the frame to 1024 on the long side
    ms["ori_size"] = (int(h * s), int(w * s))
    return ms, meta


def reconstruct(model, ref, ms):
    import torch

    dev = "cuda"
    sp = {k: v.to(dev) for k, v in ms["smplx_params"].items()}
    use_pred = getattr(model, "use_pred_shape_for_render", False)
    with torch.no_grad():
        outs = model.infer_single_view(
            ref.unsqueeze(0).to(dev), None, None,
            render_c2ws=ms["render_c2ws"].to(dev), render_intrs=ms["render_intrs"].to(dev),
            render_bg_colors=ms["render_bg_colors"].to(dev), smplx_params=sp,
            ref_imgs_bool=torch.ones(1, ref.shape[0], dtype=torch.bool, device=dev),
            return_pred_shape=use_pred)
    pred_shape = outs[7] if len(outs) == 8 else None
    pos_emb = outs[6] if len(outs) >= 7 else None
    betas = sp["betas"]
    if pred_shape is not None and use_pred:
        betas = type(model).smplx_params_with_pred_shape_betas(sp, pred_shape)["betas"]
    return {"gs_model_list": outs[0], "query_points": outs[1], "tmnp": outs[2],
            "gs_hidden_features": outs[3], "image_latents": outs[4], "motion_emb": outs[5],
            "pos_emb": pos_emb, "betas": betas}


def animate(model, rec, ms, trans_shift, renderer: str):
    """inference_results() from scripts/inference/app_inference.py, returning masks too."""
    import torch

    dev = "cuda"
    ori_h, ori_w = ms["ori_size"]
    board = torch.ones((ori_h, ori_w, 3))
    keys = ["root_pose", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "lhand_pose",
            "rhand_pose", "trans", "focal", "princpt", "img_size_wh", "expr"]
    T = ms["render_c2ws"].shape[1]
    params = {"betas": rec["betas"], "transform_mat_neutral_pose": rec["tmnp"]}
    rgbs, masks = [], []
    shift = torch.as_tensor(trans_shift, dtype=torch.float32)
    for a in range(0, T, BATCH):
        b = min(T, a + BATCH)
        for k in keys:
            v = ms["smplx_params"][k][:, a:b]
            if k == "trans":
                v = v + shift
            params[k] = v.to(dev)
        kw = dict(gs_model_list=rec["gs_model_list"], query_points=rec["query_points"], smplx_params=params,
                  render_c2ws=ms["render_c2ws"][:, a:b].to(dev), render_intrs=ms["render_intrs"][:, a:b].to(dev),
                  render_bg_colors=ms["render_bg_colors"][:, a:b].to(dev),
                  gs_hidden_features=rec["gs_hidden_features"], image_latents=rec["image_latents"],
                  motion_emb=rec["motion_emb"], offset_list=ms["offset_list"][a:b], mask_seqs=ms["masks"][a:b],
                  output_rgb=board, infer_output_renderer=renderer)
        if rec["pos_emb"] is not None:
            kw["pos_emb"] = rec["pos_emb"]
        with torch.no_grad():
            rgb, m = model.animation_infer(**kw)
        rgbs.append((rgb.clamp(0, 1) * 255).to(torch.uint8).numpy())
        masks.append((m.clamp(0, 1) * 255).to(torch.uint8).numpy())
    return np.concatenate(rgbs), np.concatenate(masks)


def turntable_motion(ms, t0: int = 0, n: int = 36):
    """Repeat frame t0 n times, spinning the root about the body's own up axis."""
    import copy

    import torch
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

    idx = [t0] * n
    tt = copy.copy(ms)
    for k in ("render_c2ws", "render_intrs", "render_bg_colors"):
        tt[k] = ms[k][:, idx]
    tt["smplx_params"] = {k: (v[:, idx] if v.dim() >= 2 and v.shape[1] == ms["render_c2ws"].shape[1] else v)
                          for k, v in ms["smplx_params"].items()}
    tt["offset_list"] = [ms["offset_list"][t0]] * n
    tt["masks"] = [ms["masks"][t0]] * n
    R = axis_angle_to_matrix(ms["smplx_params"]["root_pose"][0, t0])
    up = R @ torch.tensor([0.0, 1.0, 0.0])
    up = up / up.norm()
    roots = []
    for i in range(n):
        Ri = axis_angle_to_matrix(up * (2 * np.pi * i / n))
        roots.append(matrix_to_axis_angle(Ri @ R))
    tt["smplx_params"]["root_pose"] = torch.stack(roots)[None]
    # the per-frame boxes were made for the real pose; widen the crop so the spin stays inside
    return tt


def read_clip(path: str, size_wh) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(fr, size_wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return out


def track_boxes(bbox_json: str, scale: float, ori_hw, side_mul: float = 1.35, T: int | None = None):
    """Per-frame square crop following the player (bbox.json is LHM++ centre-format cx, cy, w, h)."""
    d = json.load(open(bbox_json))
    b = np.array([d[k] for k in sorted(d)], float) * scale
    if T is not None:
        b = b[:T]
    side = float(min(np.max(b[:, 3]) * side_mul, *ori_hw))
    k = np.ones(5) / 5  # smooth the centre a little so the crop does not jitter
    cx = np.convolve(np.pad(b[:, 0], 2, mode="edge"), k, "valid")
    cy = np.convolve(np.pad(b[:, 1], 2, mode="edge"), k, "valid")
    H, W = ori_hw
    x0 = np.clip(cx - side / 2, 0, W - side).astype(int)
    y0 = np.clip(cy - side / 2, 0, H - side).astype(int)
    return [(int(x), int(y), int(side)) for x, y in zip(x0, y0)]


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def write_mp4(path, frames, fps=25):
    import imageio.v3 as iio

    iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264", macro_block_size=16,
                ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "20"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/avatar")
    ap.add_argument("--out", default="/content/avatar_out")
    ap.add_argument("--players", default="lin_dan,wang_shixian")
    ap.add_argument("--variants", default="masked,raw")
    ap.add_argument("--views", default="1,4,8")
    ap.add_argument("--panel", type=int, default=480)
    args = ap.parse_args()
    data, out = os.path.abspath(args.data), os.path.abspath(args.out)

    t_load = time.time()
    model, cfg = setup()
    import scripts.inference.to_gs_ply as tgp

    pelvis = Pelvis()
    results = {"model": MODEL_NAME, "load_sec": round(time.time() - t_load, 1), "runs": []}
    print("model loaded", results["load_sec"], "s", flush=True)
    clips_all = sorted(os.listdir(os.path.join(data, "motions")))
    prefix = PLAYER_PREFIX

    for player in args.players.split(","):
        sets = json.load(open(os.path.join(data, player, "sets.json")))
        clips = [c for c in clips_all if c.startswith(prefix[player])]
        motions = {c: load_motion(cfg, os.path.join(data, "motions", c)) for c in clips}
        P = args.panel
        grid = {c: [] for c in clips}
        for variant in args.variants.split(","):
            img_dir = os.path.join(data, player, "candidates" if variant == "raw" else "candidates_masked")
            if not os.path.isdir(img_dir):
                print("skip", player, variant, "(no images)")
                continue
            for nv in args.views.split(","):
                paths = [os.path.join(img_dir, f) for f in sets[nv] if os.path.exists(os.path.join(img_dir, f))]
                if not paths:
                    continue
                tag = f"{variant}_v{nv}"
                ref = load_refs(paths)
                run = {"player": player, "config": tag, "n_ref": len(paths), "refs": [os.path.basename(p) for p in paths]}
                # 1. canonical PLY (LHM++'s own export path)
                t0 = time.time()
                ply = os.path.join(out, player, "ply", f"{tag}.ply")
                tgp.run_tpose_export(model, ref.cuda(), tgp._build_synthetic_motion_seq(cfg), device="cuda",
                                     output_ply=ply)
                run["ply_sec"] = round(time.time() - t0, 2)
                run["ply_mb"] = round(os.path.getsize(ply) / 2**20, 1)
                # 2. renders
                rdir = os.path.join(out, player, "renders")
                os.makedirs(rdir, exist_ok=True)
                for c in clips:
                    ms, meta = motions[c]
                    t0 = time.time()
                    rec = reconstruct(model, ref, ms)
                    b_av = rec["betas"][0].detach().cpu().numpy()
                    shift = pelvis(meta["gvhmr_betas"]) - pelvis(b_av)
                    neu, neu_m = animate(model, rec, ms, shift, "neural")
                    gs, _ = animate(model, rec, ms, shift, "gs")
                    dt = time.time() - t0
                    ori_h, ori_w = ms["ori_size"]
                    orig = read_clip(os.path.join(data, "motions", c, f"{c}.mp4"), (ori_w, ori_h))
                    T = min(len(orig), len(neu))
                    boxes = track_boxes(os.path.join(data, "motions", c, "bbox", "bbox.json"),
                                        ori_w / meta["img_size_wh"][0], (ori_h, ori_w), T=T)
                    frames = []
                    for t in range(T):
                        x0, y0, side = boxes[t]
                        a = neu_m[t][..., None].astype(np.float32) / 255.0 if neu_m[t].ndim == 2 else neu_m[t][..., :1] / 255.0
                        over = (orig[t] * (1 - a) + neu[t] * a).astype(np.uint8)
                        cr = lambda im: cv2.resize(im[y0 : y0 + side, x0 : x0 + side], (P, P))
                        frames.append(np.hstack([label(cr(orig[t]), "original"), label(cr(neu[t]), f"neural {tag}"),
                                                 label(cr(gs[t]), "gs"), label(cr(over), "overlay")]))
                    write_mp4(os.path.join(rdir, f"{c}__{tag}.mp4"), frames)
                    imp = int(round(meta.get("impact_frame", T // 2))) if "impact_frame" in meta else T // 2
                    x0, y0, side = boxes[min(imp, T - 1)]
                    grid[c].append(label(cv2.resize(neu[imp][y0 : y0 + side, x0 : x0 + side], (P, P)), tag))
                    run.setdefault("clips", {})[c] = {"render_sec_both": round(dt, 1), "frames": T,
                                                     "avatar_betas": np.round(b_av[:10], 3).tolist(),
                                                     "pelvis_shift_m": np.round(shift, 4).tolist()}
                    print(player, tag, c, f"{dt:.1f}s", "shift", np.round(shift, 3), flush=True)
                # 3. turntable of the first clip's first frame
                c = clips[0]
                ms, meta = motions[c]
                tt = turntable_motion(ms, 0)
                rec = reconstruct(model, ref, tt)
                shift = pelvis(meta["gvhmr_betas"]) - pelvis(rec["betas"][0].detach().cpu().numpy())
                neu, _ = animate(model, rec, tt, shift, "neural")
                gs, _ = animate(model, rec, tt, shift, "gs")
                x0, y0, side = track_boxes(os.path.join(data, "motions", c, "bbox", "bbox.json"),
                                           ms["ori_size"][1] / meta["img_size_wh"][0], ms["ori_size"], side_mul=1.6)[0]
                cr = lambda im: cv2.resize(im[y0 : y0 + side, x0 : x0 + side], (P, P))
                write_mp4(os.path.join(rdir, f"turntable__{tag}.mp4"),
                          [np.hstack([label(cr(a), f"neural {tag}"), label(cr(b), "gs")]) for a, b in zip(neu, gs)],
                          fps=12)
                results["runs"].append(run)
                json.dump(results, open(os.path.join(out, "results.json"), "w"), indent=1)
                open(os.path.join(out, player, f"DONE_{tag}"), "w").write("ok")
        for c, tiles in grid.items():
            if tiles:
                cv2.imwrite(os.path.join(out, player, f"impact_grid__{c}.jpg"),
                            cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
