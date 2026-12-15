# 3DGS avatar trial (LHM++)

Trial of the plan in `docs/gaussian_avatar_lhmpp_guide.md`, steps 1–4: build an LHM++ 3D
Gaussian avatar of the near-court player from broadcast frames, drive it with the GVHMR motion,
and judge the quality before any browser (Spark) work.

**Nothing produced here is committed.** Frames, masks, PLYs, renders and weights stay in
`work/avatar_lhmpp/` (gitignored). This repo is public; the LHM++ weights are CC BY-NC 4.0 and
the inputs are broadcast frames.

## Mac

```bash
# 1. reference frames: near-court, calm, sharp, 4 views + spread poses, from whole rallies (Stage 4)
python pipelines/avatar/select_avatar_frames.py --match LD_2012_OG_F --player lin_dan \
    --out-dir work/avatar_lhmpp/lin_dan
python pipelines/avatar/select_avatar_frames.py --match WSX-2014-AE-F --player wang_shixian \
    --lab-ratio 0.7 --min-pct 70 --out-dir work/avatar_lhmpp/wang_shixian
# -> candidates/*.png (504x840, LHM++ input size), sets.json (1/4/8 views), contact_sheet.jpg

# 2. GVHMR -> LHM++ motion folders (smplx_params/*.json, samurai_seg/*.png, bbox/bbox.json)
python pipelines/avatar/gvhmr_to_lhmpp_motion.py --self-test
python pipelines/avatar/gvhmr_to_lhmpp_motion.py --player lin_dan \
    --clips LD_2012_OG_F_s1_r005_b08_clear,LD_2012_OG_F_s1_r018_b06_jump_smash,LD_2012_OG_F_s1_r020_b11_under_pressure
```

The JSON format was read from LHM++'s loaders (see the docstring of `gvhmr_to_lhmpp_motion.py`):
`root_pose (3) body_pose (21,3) jaw/leye/reye (3) lhand/rhand (15,3) trans (3) betas (10)
focal (2) princpt (2) img_size_wh (2) pad_ratio`, camera frame, identity c2w. GVHMR
`smpl_params_incam` + `K_fullimg` map one to one.

Results of the 2026-12-15 trial (12 configs, both players): see the "検証結果" section of the guide.
Short version: 4+ reference views keep the back print (1 view loses it); background removal is
optional (it tinted Wang Shixian's hair green on 720p); neural vs. plain 3DGS rendering look the
same at broadcast scale; ~20 s to render a 75-frame clip both ways on an L4.

## Colab (L4)

```bash
colab new -s lhmpp --gpu L4
colab upload -s lhmpp pipelines/avatar/colab/setup_lhmpp.sh /content/setup_lhmpp.sh       # env (see notes)
colab upload -s lhmpp pipelines/avatar/colab/download_weights.sh /content/download_weights.sh
# run both with setsid nohup; upload work/avatar_lhmpp/{<player>/candidates,<player>/sets.json,motions} to /content/avatar
python3 mask_inputs.py --stage person ...          # system Python + ultralytics (YOLOv8x-seg)
/content/lvenv/bin/python mask_inputs.py --stage matte ...   # BiRefNet from LHMPP-Prior
/content/lvenv/bin/python run_lhmpp_trial.py --data /content/avatar --out /content/avatar_out
colab stop -s lhmpp
```

Environment notes (Dec 2026):
- The Colab image is Ubuntu 24.04 with nvcc 13.0; torch 2.3.0+cu121 will not build extensions
  against a different CUDA major, so `setup_lhmpp.sh` installs `cuda-toolkit-12-5` from the
  NVIDIA apt repo (no 12.1 there) and builds with `CUDA_HOME=/usr/local/cuda-12.5`.
- torch 2.3 headers do not compile under nvcc with the image's gcc 13, so extensions are built with
  gcc 11 (`NVCC_PREPEND_FLAGS=-ccbin g++-11`); pytorch3d needs fvcore/iopath first (its wheel
  index has no deps); requirements.txt installs the PyPI gsplat, which JIT-compiles at first use,
  so it is replaced by the prebuilt `gsplat==1.4.0+pt23cu121` wheel.
- ModelScope downloads ran at ~0.5 MB/s per file. LHMPP-Prior and LHMPP-Assets come from the
  official HF repos (`3DAIGC/*`, seconds); `LHMPP-700M-PixelShuffle` exists only on ModelScope
  and is fetched with parallel range requests, checked against the API's SHA-256.

## Steps 5–6: skinning export and browser playback (Spark 2.4, Three.js 0.180)

LHM++ poses a Gaussian with plain SMPL-X linear blend skinning once it is in zero pose
(`SMPLXVoxelSkinning.transform_to_posed_verts_from_neutral_pose`): neutral point + predicted offset
→ zero pose with the voxel skinning weights → `+ shape_dirs · betas` → LBS with the SMPL-X joint
transforms of `J(betas)`. Betas are only added in zero pose (`use_id_info=False`), so the body
shape can be swapped after the fact without touching the predicted offsets (clothes, hair).

```bash
# Colab (same VM setup as above): skinnable core per player + LHM++'s own posing of one GVHMR frame
/content/lvenv/bin/python export_skinned_avatar.py --data /content/avatar --out /content/avatar_core \
    --spec lin_dan:masked:8,wang_shixian:raw:8
# -> <player>/core.npz, check_pose.npz, check.json (re-implemented LBS vs LHM++: full / top-4 / top-4 u8)

# Mac: PLY + skin + skeleton for one or more body shapes (no GPU), then motions + manifest
python pipelines/avatar/build_avatar_bundle.py --player lin_dan \
    --core work/avatar_lhmpp/core/lin_dan/core.npz --betas pred,slim10,slim20,slim10@real,gvhmr,smplx_body
# slim10@real -> slim10_h178: beta0 fitted to the real height (Wang Shixian 1.68 m); --min-opacity 0.03 drops
# ~15% of the splats (0.6% of the opacity)
python pipelines/avatar/export_avatar_motion.py --self-test
python pipelines/avatar/export_avatar_motion.py --player lin_dan     # all GVHMR clips of the player

# viewer (data is read from work/, so serve the repo root locally)
python3 -m http.server 8777 --bind 127.0.0.1
open "http://127.0.0.1:8777/sim/viewer/avatar_studio.html"        # ?selftest=1  ?mode=dq
```

Files (all in `work/avatar_lhmpp/web/`, never committed):

| file | content |
|---|---|
| `<player>/<betas>/avatar.ply` | 3DGS PLY (SH0), SMPL-X zero pose, y-up, metres |
| `<player>/<betas>/skin.bin` | `uint16[N,4]` = `weight_u8 \| bone << 8`, exactly Spark's `SplatSkinning.skinData` |
| `<player>/<betas>/skeleton.json` | 55 SMPL-X joints: names, parents, rest positions for these betas; torso widths |
| `motions/<clip>.json` | per frame: root + 21 body joints axis-angle, pelvis position, GVHMR 24-joint stick figure |
| `manifest.json` | players, betas variants, clips |

Betas variants (default `slim10`: LHM++'s own betas looked too thick, beta1 − 1 keeps the height and slims the torso ~3 cm): `pred` (LHM++'s own), `gvhmr` (median over the player's GVHMR clips), `mixNN`,
`name=b0;b1;...`, and `smplx_body` — the bare SMPL-X surface with GVHMR betas drawn as grey splats
(reference for the thickness check, and a viewer test that needs no Colab output).

Notes:
- `work/gvhmr_final/*.npz` `joints_world` is GVHMR's world frame turned about y (and shifted so the
  first-frame pelvis is at the origin), so `export_avatar_motion.py` fits that yaw per clip from the
  SMPL-X FK of `smpl_params_global` and turns the root by it (FK vs stored joints: ~2 cm, the
  SMPL-vs-SMPL-X joint difference). Placement then follows Form Studio (impact pelvis at x=z=0, floor y=0).
- The viewer puts the avatar's root joint on the GVHMR pelvis each frame, so the J_pelvis(betas)
  shift that the LHM++ renderer needed is not needed here.
- Spark 2.4: linear blend skinning needs `SplatMesh({extSplats: true, covSplats: true})` and
  `SparkRenderer({covSplats: true, accumExtSplats: true})` (otherwise "Generator must be provided").
  Bones are passed as full matrices with identity rest matrices; weights are 8-bit (rows sum to 255).

Extra appearance source (sharper video of another match, no Stage-4 tracking):

```bash
python pipelines/avatar/select_avatar_frames_video.py --video work/raw_videos/WSX-2015-JO-SF.mp4 \
    --match WSX-2015-JO-SF --kit orange --out-dir work/avatar_lhmpp/wang_shixian_2015   # --probe 40 to read kit Lab
# Colab: mask_inputs.py --stage matte despills court green on the person by default (--raw-out-dir also
# writes the despilled frame with its background kept)
```

Viewer: fractional frames (slerp between the 25 fps frames) for smooth slow motion; A / B are turned so
their impact facing is +Z ("インパクト時の向きを揃える") and placed along the camera's right vector;
each avatar is grounded with its own legs.

Racket: the viewer attaches an **estimated** racket to the dominant wrist with a fixed forehand
"handshake" grip (fingers of the dominant hand closed on the handle, face parallel to the palm) and
draws the head path of the last 0.5 s coloured by speed. It is not measured: the racket experiment
(`racket_observations.py`, `fit_racket.py` on branch feat/racket-experiment, results in
`work/avatar_lhmpp/racket/RESULTS.md`) found that the 3D shaft depth is not identifiable from the
broadcast clips (two mirror solutions; a body-collision prior made it look determined but flipped
under cm-level noise), so the face angle and the depth direction can differ from reality.
