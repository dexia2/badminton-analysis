#!/usr/bin/env python3
"""GVHMR の出力（hmr4d_results.pt）を共通形式 joints.npz に変える。

Colab の VM の上で、GVHMR のリポジトリ直下を作業ディレクトリにして、GVHMR の仮想環境の
python で走らせる（hmr4d と SMPL-X の重みが要る）。手元の Mac では動かない。

    cd /content/GVHMR
    /content/venv/bin/python /content/gvhmr_to_joints.py <hmr4d_results.pt> <joints.npz> --fps 25

座標は GVHMR のデモの「global」描画と同じ取り方にする（tools/demo/demo.py の render_global）:
  - SMPL-X の出力を SMPL のメッシュへ写し、SMPL の関節回帰行列で 24 関節を出す
  - 上は +y。最初のフレームの骨盤の水平位置を原点、全フレームの頂点の最低点を床 (y=0) にする
  - 最初のフレームで正面が +z を向くように回す
単位はメートル。fps は元のクリップの値を渡す（GVHMR のデモは入力を 30fps として書き直すが、
フレームの数と並びは変えないので、関節の並びは元のクリップのフレームと 1 対 1 に対応する）。
"""

import argparse

import numpy as np
import torch
from einops import einsum

from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
from hmr4d.utils.smplx_utils import make_smplx

SMPL_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck",
    "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
]


def to_cuda(d):
    return {k: v.cuda() for k, v in d.items()}


@torch.no_grad()
def convert(results_path: str, fps: float):
    pred = torch.load(results_path)
    smplx = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt").cuda()

    out = smplx(**to_cuda(pred["smpl_params_global"]))
    verts = torch.stack([torch.matmul(smplx2smpl, v) for v in out.vertices])  # (L, 6890, 3)

    # demo.py の move_to_start_point_face_z と同じ
    offset = einsum(J_regressor, verts[0], "j v, v i -> j i")[0].clone()
    offset[1] = verts[:, :, [1]].min()
    verts = verts - offset
    T = compute_T_ayfz2ay(einsum(J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
    verts = apply_T_on_points(verts, T)
    joints = einsum(J_regressor, verts, "j v, l v i -> l j i")  # (L, 24, 3)

    # カメラ座標の関節も残す（元の映像に重ねて見るときに使う）
    out_c = smplx(**to_cuda(pred["smpl_params_incam"]))
    verts_c = torch.stack([torch.matmul(smplx2smpl, v) for v in out_c.vertices])
    joints_c = einsum(J_regressor, verts_c, "j v, l v i -> l j i")
    return joints.cpu().numpy(), joints_c.cpu().numpy(), pred["K_fullimg"].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, required=True)
    a = ap.parse_args()
    j, jc, K = convert(a.results, a.fps)
    np.savez(
        a.out,
        joints_world=j.astype(np.float32),
        fps=np.float32(a.fps),
        joint_names=np.array(SMPL_JOINT_NAMES),
        up_axis=np.array("y"),
        joints_cam=jc.astype(np.float32),
        K_fullimg=K.astype(np.float32),
    )
    print(a.out, j.shape)


if __name__ == "__main__":
    main()
