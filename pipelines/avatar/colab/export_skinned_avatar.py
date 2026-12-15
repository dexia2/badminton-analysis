#!/usr/bin/env python3
"""Export an LHM++ avatar as a *skinnable core* for browser playback (guide step 5, method A).

Run with the LHM++ venv on the Colab VM:

    /content/lvenv/bin/python export_skinned_avatar.py --data /content/avatar --out /content/avatar_core \
        --spec lin_dan:masked:8,wang_shixian:raw:8

How LHM++ poses a Gaussian (``SMPLXVoxelSkinning.transform_to_posed_verts_from_neutral_pose``):

    m       = query_point + offset_xyz                         # neutral ("big pose") space
    W       = voxel skinning weights queried at m (hands/face: SMPL-X weights)   [N, 55]
    x0      = LBS(m; W, T_neutral->zero)                       # zero pose, mean shape
    x_rest  = x0 + shape_dirs . betas                          # zero pose, avatar shape
    x_posed = LBS(x_rest; W, A(theta, J(betas))) + trans       # A = SMPL-X relative joint transforms
    q_posed = quat(T_vertex . T_null) * q

so in zero pose the avatar is a plain SMPL-X LBS model. This script writes everything that is
needed to rebuild it for *any* betas without a GPU (``pipelines/avatar/build_avatar_bundle.py``):

    <out>/<player>/core.npz
        x0 [N,3]  x0_body [N,3] (same points without offsets)  shape_dirs [N,3,D]  rot [N,4] (wxyz, zero pose)  scale [N,3]  opacity [N,1]
        sh_dc [N,3] (SH0)  w_idx [N,4] u8  w_val [N,4] (top-4, renormalised)  w_cover [N] (mass kept)
        J_template [55,3]  J_dirs [55,3,D]  parents [55]  betas_pred [D]
    <out>/<player>/check_pose.npz   one GVHMR frame posed by LHM++ itself (for Mac/JS cross-checks)
    <out>/<player>/check.json       error of the re-implemented LBS vs LHM++ (full / top-4 / top-4 u8)

Outputs are derived from broadcast frames + CC BY-NC weights: keep them in work/, never commit.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_lhmpp_trial import PLAYER_PREFIX, load_refs, setup  # noqa: E402  (same model build as the trial)


def top_k(W: np.ndarray, k: int = 4):
    idx = np.argsort(-W, axis=1)[:, :k]
    val = np.take_along_axis(W, idx, axis=1)
    cover = val.sum(1)
    val = val / np.maximum(cover[:, None], 1e-8)
    return idx.astype(np.uint8), val.astype(np.float32), cover.astype(np.float32)


def quantize_u8(val: np.ndarray) -> np.ndarray:
    """Spark ``setSplatBones`` stores round(w*255); make each row sum to exactly 255."""
    q = np.clip(np.round(val * 255.0), 0, 255).astype(np.int32)
    q[np.arange(len(q)), 0] += 255 - q.sum(1)  # column 0 holds the largest weight
    return q.astype(np.float32) / 255.0


def rel_transforms(rot_mats, J, parents):
    """SMPL-X relative joint transforms A (numpy float64), same as smplx.lbs.batch_rigid_transform."""
    n = len(parents)
    G = np.zeros((n, 4, 4))
    for j in range(n):
        L = np.eye(4)
        L[:3, :3] = rot_mats[j]
        L[:3, 3] = J[j] - (J[parents[j]] if parents[j] >= 0 else 0.0)
        G[j] = L if parents[j] < 0 else G[parents[j]] @ L
    A = G.copy()
    A[:, :3, 3] -= np.einsum("jab,jb->ja", G[:, :3, :3], J)
    return A


def aa_to_mat(aa):
    aa = np.asarray(aa, np.float64).reshape(-1, 3)
    th = np.linalg.norm(aa, axis=1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros((len(aa), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th = th[:, :, None]
    return np.eye(3)[None] + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def full_pose(fr: dict) -> np.ndarray:
    """[55,3] axis-angle in SMPL-X joint order from an LHM++ smplx_params JSON frame."""
    z = [[0.0, 0.0, 0.0]]
    return np.concatenate([
        np.reshape(fr["root_pose"], (1, 3)), np.reshape(fr["body_pose"], (21, 3)),
        np.reshape(fr.get("jaw_pose", z), (1, 3)), np.reshape(fr.get("leye_pose", z), (1, 3)),
        np.reshape(fr.get("reye_pose", z), (1, 3)),
        np.reshape(fr.get("lhand_pose", np.zeros((15, 3))), (15, 3)),
        np.reshape(fr.get("rhand_pose", np.zeros((15, 3))), (15, 3)),
    ]).astype(np.float64)


def export_one(model, cfg, ref, out_dir: str, check_frame: str | None) -> dict:
    import torch
    import torch.nn.functional as F
    from pytorch3d.transforms import matrix_to_quaternion, quaternion_multiply

    from core.models.rendering.smplx.smplx.lbs import blend_shapes
    from scripts.inference import to_gs_ply as tgp

    dev = "cuda"
    os.makedirs(out_dir, exist_ok=True)
    ms = tgp.slice_motion_seq_to_single_frame(tgp._build_synthetic_motion_seq(cfg), 0)
    sp = {k: v.to(dev) for k, v in ms["smplx_params"].items()}
    use_pred = getattr(model, "use_pred_shape_for_render", False)
    t0 = time.time()
    with torch.no_grad():
        outs = model.infer_single_view(
            ref.unsqueeze(0).to(dev), None, None,
            render_c2ws=ms["render_c2ws"].to(dev), render_intrs=ms["render_intrs"].to(dev),
            render_bg_colors=ms["render_bg_colors"].to(dev), smplx_params=sp,
            ref_imgs_bool=torch.ones(1, ref.shape[0], dtype=torch.bool, device=dev),
            return_pred_shape=use_pred)
    t_infer = time.time() - t0
    gs, qp, tmnp = outs[0][0], outs[1], outs[2]
    pred_shape = outs[7] if len(outs) == 8 else None
    betas = type(model).smplx_params_with_pred_shape_betas(sp, pred_shape)["betas"].float()  # [1,D]

    sk = model.renderer.smplx_model
    nj = sk.base_skinning.joint_num
    with torch.no_grad():
        m = (qp["neutral_coords"][0] + gs.offset_xyz).float()[None]  # [1,N,3]
        Tn = tmnp.reshape(1, nj, 4, 4).float()
        mask = ((sk.is_rhand + sk.is_lhand + sk.is_face) > 0).unsqueeze(0)
        W = sk.query_voxel_skinning_weights(m.view(1, -1, 3)).view(1, -1, nj)
        W[mask] = sk.skinning_weight.unsqueeze(0)[mask].to(W)
        T_null = torch.matmul(W, Tn.view(1, nj, 16)).view(1, -1, 4, 4)
        ref_T_null = sk.get_transform_mat_vertex(Tn, m, mask)
        x0 = sk.lbs(m, T_null, None)[0]
        # body surface without the predicted offsets (clothes / hair / blur): for the thickness check
        nb = qp["neutral_coords"][0].float()[None]
        Wb = sk.query_voxel_skinning_weights(nb.view(1, -1, 3)).view(1, -1, nj)
        Wb[mask] = sk.skinning_weight.unsqueeze(0)[mask].to(Wb)
        x0_body = sk.lbs(nb, torch.matmul(Wb, Tn.view(1, nj, 16)).view(1, -1, 4, 4), None)[0]
        shape_dirs = sk.shape_dirs.float()  # [N,3,D]
        D = shape_dirs.shape[-1]
        if betas.shape[-1] != D:
            raise RuntimeError(f"betas dim {betas.shape[-1]} != shape_dirs dim {D}")
        x_rest = x0 + blend_shapes(betas, shape_dirs)[0]
        q_rest = quaternion_multiply(F.normalize(matrix_to_quaternion(T_null[0, :, :3, :3]), dim=-1),
                                     gs.rotation.float())
        q_rest = F.normalize(q_rest, dim=-1)

        layer = sk.smplx_layer
        Jr = layer.J_regressor.float()
        J_template = Jr @ layer.v_template.float()
        J_dirs = torch.einsum("jv,vkd->jkd", Jr, layer.shapedirs.float()[..., :D])[:nj]
        J_template = J_template[:nj]
        J_pred = sk.get_zero_pose_human(shape_param=betas, device=dev, face_offset=None,
                                        joint_offset=None)[0]
        J_lin = J_template + torch.einsum("jkd,d->jk", J_dirs, betas[0])
        parents = layer.parents[:nj].cpu().numpy().astype(np.int64)

        shs = gs.shs.float()
        if shs.dim() == 2:
            shs = shs[:, None, :]
        sh_dc = shs[:, 0, :]
        if getattr(gs, "use_rgb", False) or model.renderer.gs_net.use_rgb:
            sh_dc = (sh_dc - 0.5) / 0.28209479177387814  # RGB2SH

    Wn = W[0].cpu().numpy().astype(np.float32)
    w_idx, w_val, w_cover = top_k(Wn, 4)
    core = dict(
        x0=x0.cpu().numpy().astype(np.float32), x0_body=x0_body.cpu().numpy().astype(np.float32),
        shape_dirs=shape_dirs.cpu().numpy().astype(np.float32),
        rot=q_rest.cpu().numpy().astype(np.float32), scale=gs.scaling.float().cpu().numpy(),
        opacity=gs.opacity.float().cpu().numpy().reshape(-1, 1), sh_dc=sh_dc.cpu().numpy(),
        w_idx=w_idx, w_val=w_val, w_cover=w_cover,
        J_template=J_template.cpu().numpy(), J_dirs=J_dirs.cpu().numpy(), parents=parents,
        betas_pred=betas[0].cpu().numpy(),
    )
    np.savez_compressed(os.path.join(out_dir, "core.npz"), **core)

    info = {
        "n_splats": int(len(Wn)), "shape_dim": int(D), "t_infer_s": round(t_infer, 2),
        "betas_pred": [round(float(b), 4) for b in betas[0, :10].tolist()],
        "T_null_vs_lhm_max_abs": float((T_null - ref_T_null).abs().max()),
        "J_linear_vs_lhm_max_m": float((J_lin - J_pred).abs().max()),
        "top4_mass_min": float(w_cover.min()), "top4_mass_p01": float(np.percentile(w_cover, 1)),
        "top4_mass_mean": float(w_cover.mean()),
        "scale_m_p50_p99": [float(np.percentile(core["scale"].max(1), q)) for q in (50, 99)],
    }

    if check_frame:
        fr = json.load(open(check_frame))
        pose = full_pose(fr)
        trans = np.asarray(fr["trans"], np.float64).reshape(3)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        sd = {
            "betas": betas, "root_pose": t(pose[0])[None], "body_pose": t(pose[1:22])[None],
            "jaw_pose": t(pose[22])[None], "leye_pose": t(pose[23])[None], "reye_pose": t(pose[24])[None],
            "lhand_pose": t(pose[25:40])[None], "rhand_pose": t(pose[40:55])[None], "trans": t(trans)[None],
            "expr": torch.zeros(1, sk.expr_dirs.shape[-1], device=dev),
        }
        with torch.no_grad():
            pts = {"neutral_coords": m, "transform_mat_to_null_pose": Tn, "mesh_meta": qp["mesh_meta"]}
            lhm = sk.transform_to_posed_verts_from_neutral_pose(pts, sd, dev)["posed_coords"][0]
        lhm = lhm.cpu().numpy().astype(np.float64)
        J = J_pred.cpu().numpy().astype(np.float64)
        A = rel_transforms(aa_to_mat(pose), J, parents)
        xr = x_rest.cpu().numpy().astype(np.float64)
        xr_h = np.concatenate([xr, np.ones((len(xr), 1))], 1)

        def lbs(idx, val):
            T = np.einsum("nk,nkab->nab", val, A[idx.astype(np.int64)])
            return np.einsum("nab,nb->na", T, xr_h)[:, :3] + trans

        full_idx = np.tile(np.arange(nj), (len(Wn), 1))
        errs = {}
        for name, (ii, vv) in {"full": (full_idx, Wn), "top4": (w_idx, w_val),
                               "top4_u8": (w_idx, quantize_u8(w_val))}.items():
            e = np.linalg.norm(lbs(ii, vv) - lhm, axis=1) * 1000.0
            errs[name] = {"mean_mm": round(float(e.mean()), 3), "p99_mm": round(float(np.percentile(e, 99)), 3),
                          "max_mm": round(float(e.max()), 3)}
        info["check_frame"] = os.path.relpath(check_frame, os.path.dirname(os.path.dirname(check_frame)))
        info["lbs_vs_lhm"] = errs
        np.savez_compressed(os.path.join(out_dir, "check_pose.npz"), pose=pose.astype(np.float32),
                            trans=trans.astype(np.float32), posed=lhm.astype(np.float32))

    json.dump(info, open(os.path.join(out_dir, "check.json"), "w"), indent=1)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/avatar")
    ap.add_argument("--out", default="/content/avatar_core")
    ap.add_argument("--spec", default="lin_dan:masked:8,wang_shixian:raw:8",
                    help="player:variant:views,...  (masked = candidates_masked, raw = candidates, else a sub-directory)")
    args = ap.parse_args()
    data = os.path.abspath(args.data)
    out = os.path.abspath(args.out)

    model, cfg = setup()  # chdirs into the LHM++ repo
    report = {}
    for item in args.spec.split(","):
        player, variant, views = item.split(":")
        sets = json.load(open(f"{data}/{player}/sets.json"))
        sub = {"masked": "candidates_masked", "raw": "candidates"}.get(variant, variant)  # or any sub-directory
        paths = [f"{data}/{player}/{sub}/{s}" for s in sets[views]]  # names include .png
        clips = sorted(glob.glob(f"{data}/motions/*"))
        prefix = PLAYER_PREFIX.get(player, player)
        clip = next((c for c in clips if os.path.basename(c).startswith(prefix)), None)
        check = None
        if clip:
            frames = sorted(glob.glob(f"{clip}/smplx_params/*.json"))
            meta = json.load(open(f"{clip}/motion_meta.json"))
            if frames:  # no frames -> export without the LHM++ cross-check
                check = frames[min(len(frames) - 1, int(meta.get("impact_frame", len(frames) // 2)))]
        info = export_one(model, cfg, load_refs(paths), f"{out}/{player}", check)
        info.update({"variant": variant, "views": int(views), "refs": sets[views]})
        report[player] = info
        print(player, json.dumps(info), flush=True)
    json.dump(report, open(f"{out}/report.json", "w"), indent=1)
    open(f"{out}/EXPORT_DONE", "w").write("ok\n")
    print("EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
