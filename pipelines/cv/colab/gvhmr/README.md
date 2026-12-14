# GVHMR on Colab (Form Studio clips)

`run_gvhmr.sh` / `gvhmr_to_joints.py` are ported from the author's own `Dachengquan/ツール/動画3D`
prototype (2026-12-13); `setup.sh` reproduces its environment recipe. Body models and
checkpoints are **not** in the repo (SMPL / SMPL-X: non-commercial licence, no redistribution;
GVHMR code: non-commercial research use).

## What ran on 2026-12-14 (35 clips + 5 masked re-runs, L4, ~1 h session incl. setup, ~2.7 CU)

```bash
colab new -s gvhmr-bd --gpu L4
colab upload ... setup.sh → colab ssh -s gvhmr-bd -- 'setsid nohup bash /content/setup.sh > setup.log 2>&1 &'
# SMPL_NEUTRAL.pkl / SMPLX_NEUTRAL.npz: split -b 40m locally, upload parts, cat + sha256sum on the VM
#   → /content/GVHMR/inputs/checkpoints/body_models/{smpl,smplx}/
# GVHMR / HMR2 / ViTPose / YOLO checkpoints: the official Drive folder rate-limits VM downloads,
#   so they are read from a copy in the user's own Drive via `colab drivemount` (browser consent)
#   and symlinked into inputs/checkpoints/{gvhmr,hmr2,vitpose,yolo}/
# clips → /content/clips/*.mp4 (flat), then:
colab ssh -s gvhmr-bd -- 'cd /content && (setsid nohup bash run_gvhmr.sh > run.log 2>&1 &)'
./sync_gvhmr.sh            # pulls each finished clip (VM can be reclaimed) → work/gvhmr_out/<clip_id>/
colab stop -s gvhmr-bd
```

Per clip: `hmr4d_results.pt` (kept for future re-processing) and `joints.npz`
(`joints_world` (T,24,3) y-up metres, `joints_cam`, `K_fullimg`, `fps`).

## Far-court clips: mask before GVHMR

GVHMR's demo tracks the most prominent person. For a far-court target that is the near-court
opponent (all 5 far clips failed this way), and hiding only the opponent made it latch onto a
seated line judge. `pipelines/cv/scripts/form_clips_mask_opponent.py` (default `keep-target`)
blanks everything outside the target's padded Stage-4 box; with that all 35 clips tracked the
intended player (GVHMR pelvis vs Stage-4 player position at impact: 2–40 px, opponent ≥ 92 px).

## To Form Studio

```bash
python pipelines/cv/scripts/gvhmr_to_form_json.py --manifest work/form_clips/<match>/form_clips_manifest.json \
    --gvhmr-dir work/gvhmr_final --coord-system y_up --align-facing --source-type gvhmr_real \
    --out work/form_studio/form_studio_<match>.json
# view: http://localhost:8000/sim/viewer/form_studio.html?bundle=/work/form_studio/form_studio_real.json
```
