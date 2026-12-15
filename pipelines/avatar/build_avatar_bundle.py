#!/usr/bin/env python3
"""Build browser avatar bundles (PLY + skin + skeleton) from an LHM++ skinnable core (guide step 5).

Input: ``core.npz`` written on Colab by ``pipelines/avatar/colab/export_skinned_avatar.py``.
No GPU and no LHM++ install needed: the rest pose is ``x0 + shape_dirs . betas`` and the joints
are ``J_template + J_dirs . betas``, so the body shape can be changed here (e.g. LHM++'s own
predicted betas vs. GVHMR's betas, or a blend of the two).

    python pipelines/avatar/build_avatar_bundle.py --player lin_dan \
        --core work/avatar_lhmpp/core/lin_dan/core.npz --betas pred,gvhmr,mix50

Writes (inside work/, never committed: broadcast-derived appearance + CC BY-NC weights):

    work/avatar_lhmpp/web/<player>/<variant>/avatar.ply     3DGS PLY, SH0, SMPL-X zero pose, y-up, metres
    work/avatar_lhmpp/web/<player>/<variant>/skin.bin       uint16[N,4]: (weight_u8) | (bone << 8)
                                                            = Spark 2.x SplatSkinning.skinData layout
    work/avatar_lhmpp/web/<player>/<variant>/skeleton.json  55 SMPL-X joints: names, parents, rest
    work/avatar_lhmpp/web/manifest.json                     players / variants / clips for the viewer

Betas variants: ``pred`` (LHM++), ``gvhmr`` (median of the player's GVHMR clips), ``mixNN``
(NN % of the way from pred to gvhmr), ``slimNN`` (pred with beta1 lowered by NN/10: thinner
torso, same height) or ``name=b0;b1;...``. Append ``@<metres>`` or ``@real`` to fit beta0 to a
height (``slim10@real`` -> ``slim10_h168`` for Wang Shixian). Splats below ``--min-opacity`` are dropped. ``smplx_body`` is not an avatar but
the bare SMPL-X surface with GVHMR betas (needs the local SMPL-X model, no core): a reference for
how thick the avatar is and a viewer test that does not depend on Colab.

``--verify`` re-reads the written files and re-poses them with the GVHMR check frame that
LHM++ itself posed on Colab (``check_pose.npz``): this is the same arithmetic the viewer runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "work"
WEB = WORK / "avatar_lhmpp/web"
MOTIONS = WORK / "avatar_lhmpp/motions"

SMPLX_JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
    "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "jaw", "left_eye", "right_eye",
    *[f"left_{f}{i}" for f in ("index", "middle", "pinky", "ring", "thumb") for i in (1, 2, 3)],
    *[f"right_{f}{i}" for f in ("index", "middle", "pinky", "ring", "thumb") for i in (1, 2, 3)],
]
import os
import re

# SMPL-X neutral model (not redistributable, never committed): $SMPLX_NEUTRAL_NPZ, else the local staging copy.
SMPLX_CANDIDATES = [Path(p) for p in (os.environ.get("SMPLX_NEUTRAL_NPZ"),) if p] + [
    Path.home() / "Downloads/動画3D_staging/weights/smplx/SMPLX_NEUTRAL.npz"]
SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
# slim10 (beta1 - 1) is the default: LHM++'s own betas read as too thick (user review 2026-12-15)
DEFAULT_ORDER = ["jo15m_pred_h", "slim10_h", "slim10", "pred"]  # jo15m_ = 2015 1080p source; slim10_h = height-fitted
REAL_HEIGHT_M = {"lin_dan": 1.78, "wang_shixian": 1.68, "an_seyoung": 1.70}  # Wikipedia / BWF profiles (Dec 2026)
PLAYER_PREFIX = {"lin_dan": "LD_", "wang_shixian": "WSX-", "an_seyoung": "ASY_"}  # motion clip-id prefixes (= run_lhmpp_trial)
DISPLAY = {"lin_dan": "林丹 (Lin Dan)", "wang_shixian": "王適嫻 (Wang Shixian)", "an_seyoung": "安洗瑩 (An Se-young)"}


# ----------------------------------------------------------------------------- betas

def gvhmr_betas(player: str) -> np.ndarray:
    metas = [json.loads(p.read_text()) for p in sorted(MOTIONS.glob(f"{PLAYER_PREFIX[player]}*/motion_meta.json"))]
    if not metas:
        raise SystemExit(f"no motion_meta.json for {player} under {MOTIONS}")
    return np.median(np.array([m["gvhmr_betas"] for m in metas], np.float64), axis=0)


def fit_height(betas: np.ndarray, core: dict, height_m: float) -> np.ndarray:
    """Shift beta0 (mostly stature) until the bare body (no clothes/hair offsets) is height_m tall."""
    base = core.get("x0_body", core["x0"]).astype(np.float64)
    sd = core["shape_dirs"].astype(np.float64)

    def h(b0: float) -> float:
        b = betas.copy()
        b[0] = b0
        y = (base + np.einsum("nkd,d->nk", sd, b))[:, 1]
        return float(np.percentile(y, 99.9) - np.percentile(y, 0.1))

    lo, hi = -5.0, 5.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if h(mid) < height_m else (lo, mid)
    out = betas.copy()
    out[0] = 0.5 * (lo + hi)
    return out


def resolve_betas(spec: str, pred: np.ndarray, player: str) -> tuple[str, np.ndarray]:
    D = len(pred)
    pad = lambda b: np.concatenate([b, np.zeros(D - len(b))])[:D]  # noqa: E731
    if spec == "pred":
        return spec, pred.astype(np.float64)
    if spec == "gvhmr":
        return spec, pad(gvhmr_betas(player))
    if spec.startswith("slim") and spec[4:].isdigit():
        # SMPL-X beta 1 is mostly girth: -1 keeps the height (+-1 cm) and takes ~3 cm off the
        # chest / waist width (measured on Lin Dan's avatar). slim10 = beta1 - 1.0, slim20 = - 2.0.
        b = pred.astype(np.float64).copy()
        b[1] -= int(spec[4:]) / 10.0
        return spec, b
    if spec.startswith("mix") and spec[3:].isdigit():
        a = int(spec[3:]) / 100.0
        return spec, (1 - a) * pred + a * pad(gvhmr_betas(player))
    if "=" in spec:
        name, vals = spec.split("=", 1)
        if not SAFE_NAME.match(name):  # becomes a directory name under work/: no paths
            raise SystemExit(f"variant name must match {SAFE_NAME.pattern}: {name!r}")
        return name, pad(np.array([float(v) for v in vals.split(";")]))
    raise SystemExit(f"unknown betas spec {spec!r}")


# ----------------------------------------------------------------------------- SMPL-X math (numpy)

def aa_to_mat(aa: np.ndarray) -> np.ndarray:
    aa = np.asarray(aa, np.float64).reshape(-1, 3)
    th = np.linalg.norm(aa, axis=1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros((len(aa), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th = th[:, :, None]
    return np.eye(3)[None] + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rel_transforms(rot_mats: np.ndarray, J: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """SMPL-X relative joint transforms (== smplx.lbs.batch_rigid_transform's second output)."""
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


def skin_decode(skin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (skin >> 8).astype(np.int64), (skin & 0xFF).astype(np.float64) / 255.0


def lbs(x: np.ndarray, idx: np.ndarray, w: np.ndarray, A: np.ndarray, trans) -> np.ndarray:
    T = np.einsum("nk,nkab->nab", w, A[idx])
    return np.einsum("nab,nb->na", T[:, :3, :3], x) + T[:, :3, 3] + np.asarray(trans)


# ----------------------------------------------------------------------------- PLY I/O

PLY_FIELDS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def write_ply(path: Path, xyz, sh_dc, opacity, scale, rot) -> None:
    n = len(xyz)
    op = np.clip(opacity.reshape(-1), 1e-3, 1 - 1e-3)
    cols = [xyz, np.zeros((n, 3)), sh_dc, np.log(op / (1 - op))[:, None], np.log(np.maximum(scale, 1e-8)), rot]
    data = np.concatenate([np.asarray(c, np.float64).reshape(n, -1) for c in cols], 1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    header += "".join(f"property float {f}\n" for f in PLY_FIELDS) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def read_ply_xyz(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii").splitlines()
    n = int(next(l for l in head if l.startswith("element vertex")).split()[-1])
    props = [l.split()[-1] for l in head if l.startswith("property")]
    assert props == PLY_FIELDS, props
    return np.frombuffer(raw[end:], "<f4").reshape(n, len(props))[:, :3].astype(np.float64)


# ----------------------------------------------------------------------------- thickness report

def torso_widths(x: np.ndarray, J: np.ndarray, opacity: np.ndarray | None = None) -> dict:
    """Left-right width and front-back depth of horizontal slices (zero pose, metres)."""
    keep = np.ones(len(x), bool) if opacity is None else opacity.reshape(-1) > 0.5
    out = {}
    pel, neck = J[0], J[12]
    arm_x = 1.3 * min(abs(J[16, 0] - pel[0]), abs(J[17, 0] - pel[0]))  # T-pose arms are above both slices
    for name, t in (("waist", 0.25), ("chest", 0.70)):
        y = pel[1] + t * (neck[1] - pel[1])
        s = keep & (np.abs(x[:, 1] - y) < 0.015) & (np.abs(x[:, 0] - pel[0]) < arm_x)
        if s.sum() < 20:
            continue
        px, pz = x[s, 0], x[s, 2]
        out[name] = {"width_m": round(float(np.percentile(px, 99) - np.percentile(px, 1)), 3),
                     "depth_m": round(float(np.percentile(pz, 99) - np.percentile(pz, 1)), 3)}
    out["height_m"] = round(float(np.percentile(x[keep, 1], 99.9) - np.percentile(x[keep, 1], 0.1)), 3)
    return out


# ----------------------------------------------------------------------------- build

def smplx_body_core(betas: np.ndarray) -> dict:
    """Reference "avatar": the bare SMPL-X surface (10,475 vertices as small grey splats) with the
    official SMPL-X LBS weights. Same file layout as an LHM++ core, so the viewer treats it alike;
    useful to see how much thicker the LHM++ avatar is than the body under it."""
    path = next((p for p in SMPLX_CANDIDATES if p.exists()), None)
    if path is None:
        raise SystemExit(f"SMPL-X neutral model not found: set SMPLX_NEUTRAL_NPZ (looked in {SMPLX_CANDIDATES})")
    m = np.load(path, allow_pickle=True)
    D = len(betas)
    sd = m["shapedirs"][:, :, :D].astype(np.float64)
    W = m["weights"].astype(np.float64)
    idx = np.argsort(-W, 1)[:, :4]
    val = np.take_along_axis(W, idx, 1)
    n = len(m["v_template"])
    parents = m["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    Jr = m["J_regressor"]
    return {"x0": m["v_template"], "shape_dirs": sd, "rot": np.tile([1.0, 0, 0, 0], (n, 1)),
            "scale": np.full((n, 3), 0.009), "opacity": np.full((n, 1), 0.95),
            "sh_dc": np.full((n, 3), (0.72 - 0.5) / 0.28209479177387814),
            "w_idx": idx.astype(np.uint8), "w_val": val / val.sum(1, keepdims=True),
            "J_template": Jr @ m["v_template"], "J_dirs": np.einsum("jv,vkd->jkd", Jr, sd),
            "parents": parents, "betas_pred": betas}


def prune(core: dict, min_opacity: float) -> tuple[dict, np.ndarray]:
    """Drop nearly transparent splats (haze); returns the reduced core and the kept indices."""
    keep = np.flatnonzero(core["opacity"].reshape(-1) >= min_opacity)
    per_splat = {"x0", "x0_body", "shape_dirs", "rot", "scale", "opacity", "sh_dc", "w_idx", "w_val", "w_cover"}
    return {k: (v[keep] if k in per_splat else v) for k, v in core.items()}, keep


def build_variant(core: dict, player: str, spec: str, out_root: Path, min_opacity: float = 0.0,
                  prefix: str = "") -> dict:
    height = None
    if "@" in spec:  # e.g. slim10@1.68 -> "slim10_h168": beta0 fitted to the given height
        spec, hs = spec.split("@", 1)
        if spec == "smplx_body":
            raise SystemExit("smplx_body is the GVHMR-betas reference body; '@height' is not supported for it")
        try:
            height = float(hs) if hs != "real" else REAL_HEIGHT_M[player]
        except ValueError:
            raise SystemExit(f"bad height in {spec}@{hs}: use metres (e.g. @1.68) or @real")
    keep = np.arange(len(core["x0"]))
    if spec == "smplx_body":
        name, betas = spec, resolve_betas("gvhmr", core["betas_pred"].astype(np.float64), player)[1]
        core = smplx_body_core(betas)
        keep = np.arange(len(core["x0"]))
    else:
        name, betas = resolve_betas(spec, core["betas_pred"].astype(np.float64), player)
        if height:
            betas = fit_height(betas, core, height)
            name = f"{name}_h{round(height * 100)}"
        if min_opacity > 0:
            core, keep = prune(core, min_opacity)
    xr = core["x0"].astype(np.float64) + np.einsum("nkd,d->nk", core["shape_dirs"], betas)
    J = core["J_template"].astype(np.float64) + np.einsum("jkd,d->jk", core["J_dirs"], betas)
    parents = core["parents"].astype(np.int64)

    # Spark's skinData: per splat 4 x uint16 = round(w*255) | (bone << 8); rows sum to 255.
    q = np.clip(np.round(core["w_val"] * 255.0), 0, 255).astype(np.int64)
    q[:, 0] += 255 - q.sum(1)
    skin = (q | (core["w_idx"].astype(np.int64) << 8)).astype("<u2")

    name = prefix + name
    d = (out_root / player / name).resolve()
    if d.parent != (out_root / player).resolve():
        raise SystemExit(f"refusing to write outside {out_root / player}: {d}")
    d.mkdir(parents=True, exist_ok=True)
    write_ply(d / "avatar.ply", xr, core["sh_dc"], core["opacity"], core["scale"], core["rot"])
    (d / "skin.bin").write_bytes(skin.tobytes())
    body = None
    if "x0_body" in core:
        body = core["x0_body"].astype(np.float64) + np.einsum("nkd,d->nk", core["shape_dirs"], betas)
    sk = {
        "format": "smplx55-lbs-v1",
        "n_splats": int(len(xr)),
        "joint_names": SMPLX_JOINTS[: len(J)],
        "parents": parents.tolist(),
        "rest_joints": np.round(J, 6).tolist(),
        "betas": np.round(betas[:10], 5).tolist(),
        "betas_variant": name,
        "space": "SMPL-X zero pose, y-up, +z = facing, metres; pose with SMPL-X axis-angle FK",
        "skin": "skin.bin: uint16[n_splats*4], low byte = weight*255 (row sum 255), high byte = joint",
        "measure": {"avatar": torso_widths(xr, J, core["opacity"]),
                    **({"body_only": torso_widths(body, J)} if body is not None else {})},
    }
    if min_opacity > 0 and spec != "smplx_body":
        sk["pruned_min_opacity"] = min_opacity
    np.save(d / "kept_index.npy", keep)  # original splat index of each written splat (check.json remap)
    (d / "skeleton.json").write_text(json.dumps(sk, ensure_ascii=False, indent=1))
    return {"variant": name, "dir": d, "J": J, "betas": betas, "measure": sk["measure"], "keep": keep}


def write_check_json(variant_dir: Path, check_npz: Path, keep: np.ndarray, n: int = 400) -> None:
    """Sampled LHM++-posed points for the viewer's ?selftest=1 (JS FK + file layout check).
    ``idx`` refers to the written (possibly pruned) PLY; ``posed`` to LHM++'s original points."""
    c = np.load(check_npz)
    idx = np.random.default_rng(0).choice(len(keep), min(n, len(keep)), replace=False)
    (variant_dir / "check.json").write_text(json.dumps({
        "pose": np.round(c["pose"].astype(np.float64), 6).tolist(), "trans": np.round(c["trans"].astype(np.float64), 6).tolist(),
        "idx": idx.tolist(), "posed": np.round(c["posed"][keep[idx]].astype(np.float64), 6).tolist()}))


def verify(variant_dir: Path, check_npz: Path) -> dict:
    """Pose the written files like the viewer does; compare with LHM++'s own posed points."""
    sk = json.loads((variant_dir / "skeleton.json").read_text())
    x = read_ply_xyz(variant_dir / "avatar.ply")
    idx, w = skin_decode(np.frombuffer((variant_dir / "skin.bin").read_bytes(), "<u2").reshape(-1, 4))
    c = np.load(check_npz)
    A = rel_transforms(aa_to_mat(c["pose"]), np.array(sk["rest_joints"]), np.array(sk["parents"]))
    keep = np.load(variant_dir / "kept_index.npy")
    e = np.linalg.norm(lbs(x, idx, w, A, c["trans"]) - c["posed"][keep].astype(np.float64), axis=1) * 1000
    return {"mean_mm": round(float(e.mean()), 2), "p99_mm": round(float(np.percentile(e, 99)), 2),
            "max_mm": round(float(e.max()), 2)}


def write_manifest(web: Path = WEB, motions_dir: Path | None = None) -> Path:
    """Scan web/ and list players, betas variants and motion clips for sim/viewer/avatar_studio.html.

    Clip files are listed relative to ``web`` (the manifest's directory); players without any clip
    are left out, since the viewer has nothing to play for them."""
    motions_dir = (motions_dir or web / "motions").resolve()
    web = web.resolve()
    clips = []
    for m in sorted(motions_dir.glob("*.json")):
        j = json.loads(m.read_text())
        clips.append({k: j.get(k) for k in ("clip_id", "player_id", "category", "category_ja",
                                            "n_frames", "fps", "impact_frame")}
                     | {"file": os.path.relpath(m, web)})
    with_clips = {c["player_id"] for c in clips}
    players = {}
    for pdir in sorted(p for p in web.iterdir() if p.is_dir() and p.name in DISPLAY):
        variants = sorted(v.name for v in pdir.iterdir() if (v / "skeleton.json").exists())
        if variants and pdir.name in with_clips:
            players[pdir.name] = {"display_name": DISPLAY[pdir.name], "variants": variants,
                                  "default_variant": next((v for p in DEFAULT_ORDER for v in variants if v.startswith(p)), variants[0])}
    path = web / "manifest.json"
    path.write_text(json.dumps({"format": "avatar-studio-v1", "players": players, "clips": clips},
                               ensure_ascii=False, indent=1))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True, choices=sorted(DISPLAY))
    ap.add_argument("--core", type=Path, help="core.npz from Colab (not needed for --betas smplx_body)")
    ap.add_argument("--betas", default="pred,gvhmr")
    ap.add_argument("--out-dir", type=Path, default=WEB)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--variant-prefix", default="",
                    help="prepended to variant names, e.g. jo15_ for an avatar built from another match")
    ap.add_argument("--min-opacity", type=float, default=0.03,
                    help="drop splats below this opacity (0.03 removes ~15%% of splats, ~0.6%% of the opacity)")
    args = ap.parse_args()
    out_root = args.out_dir.resolve()
    if WORK not in out_root.parents:
        raise SystemExit("--out-dir must be inside work/")
    if args.core is None and args.betas != "smplx_body":
        ap.error("--core is required unless --betas smplx_body")
    core = dict(np.load(args.core)) if args.core else {"betas_pred": np.zeros(10)}
    check = args.core.parent / "check_pose.npz" if args.core else Path("/nonexistent")
    for spec in args.betas.split(","):
        if args.variant_prefix and not SAFE_NAME.match(args.variant_prefix):
            raise SystemExit(f"--variant-prefix must match {SAFE_NAME.pattern}")
        r = build_variant(core, args.player, spec.strip(), out_root, args.min_opacity, args.variant_prefix)
        line = f"{args.player}/{r['variant']}: betas[:4]={np.round(r['betas'][:4], 2).tolist()} {json.dumps(r['measure'])}"
        if r["variant"] == args.variant_prefix + "pred" and check.exists() and not args.no_verify:
            line += f"\n    verify vs LHM++ posed check frame: {verify(r['dir'], check)}"
            write_check_json(r["dir"], check, r["keep"])
        print(line)
    print("manifest:", write_manifest(out_root))


if __name__ == "__main__":
    main()
