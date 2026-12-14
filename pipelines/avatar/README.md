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
