"""Colab CLI job: TrackNetV3 + YOLOv8-Pose players for colab_bundle clips (resumable).

Run with the Colab CLI from the Mac (see README "Colab CLI"):

    colab exec -s <session> -f pipelines/cv/colab/tracknet_players_colab.py \
        --env WORK=/content/ba --env MATCHES=LD_2012_OG_F,WSX-2014-AE-F --timeout 0

Expected remote layout (uploaded beforehand):

    $WORK/colab_bundle/<match>/{bundle_manifest.json, clips/*.mp4}
    $WORK/calib/<match>_calib.json
    $WORK/scripts/{court_calibration.py, detect_players_yolo.py}

Outputs (skip-if-exists, so a lost connection or a restart just continues; pull them to the Mac
incrementally while the job runs: a Colab VM without an attached client can be reclaimed and
everything under /content is lost):

    $WORK/out/<match>/tracknet/<rally_id>_ball.csv
    $WORK/out/<match>/players/<rally_id>.json
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "/content/ba"))
MATCHES = [m for m in os.environ.get("MATCHES", "").split(",") if m]
TN = Path("/content/TrackNetV3")
BATCH = int(os.environ.get("TN_BATCH", "16"))
PAR = int(os.environ.get("TN_PAR", "3"))


def sh(cmd, **kw):
    return subprocess.run(cmd, check=False, **kw)


def setup():
    if not TN.exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/qaz812345/TrackNetV3.git", str(TN)])
        keep = {"torch", "torchvision", "torchaudio", "numpy", "opencv-python", "opencv-python-headless"}
        pkgs = []
        for line in (TN / "requirements.txt").read_text().splitlines():
            name = re.split(r"[<>=!~\[ ;]", line.strip(), maxsplit=1)[0]
            if name and not line.strip().startswith("#") and name.lower() not in keep:
                pkgs.append(name)
        sh([sys.executable, "-m", "pip", "install", "-q", *pkgs, "pycocotools", "gdown", "ultralytics"])
    if not (TN / "ckpts" / "TrackNet_best.pt").exists():
        z = TN / "TrackNetV3_ckpts.zip"
        sh([sys.executable, "-m", "gdown", "--fuzzy",
            "https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view", "-O", str(z)])
        sh(["unzip", "-o", "-q", str(z), "-d", str(TN / "_ckpt")])
        (TN / "ckpts").mkdir(exist_ok=True)
        for name in ("TrackNet_best.pt", "InpaintNet_best.pt"):
            shutil.move(str(next((TN / "_ckpt").rglob(name))), str(TN / "ckpts" / name))
    import torch
    print("setup ok | cuda:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)


def tracknet(match):
    """TrackNetV3 per clip, TN_PAR clips in parallel (predict.py is partly CPU-bound: video
    decoding + median background), skipping clips whose CSV already exists."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    bundle = WORK / "colab_bundle" / match
    out = WORK / "out" / match / "tracknet"
    out.mkdir(parents=True, exist_ok=True)
    clips = json.loads((bundle / "bundle_manifest.json").read_text())["clips"]
    todo = [c for c in clips if not (out / f"{Path(c['file_name']).stem}_ball.csv").exists()]
    t0, failed = time.time(), []

    def run(c):
        stem = Path(c["file_name"]).stem
        r = sh([sys.executable, "predict.py", "--video_file", str(bundle / c["relative_path"]),
                "--tracknet_file", "ckpts/TrackNet_best.pt", "--inpaintnet_file", "ckpts/InpaintNet_best.pt",
                "--batch_size", str(BATCH), "--save_dir", str(out)], cwd=str(TN), capture_output=True, text=True)
        return stem, (r.returncode == 0 and (out / f"{stem}_ball.csv").exists()), r.stderr[-400:]

    print(f"[tracknet {match}] {len(clips) - len(todo)} already done, {len(todo)} to run, {PAR} in parallel", flush=True)
    with ThreadPoolExecutor(max_workers=PAR) as ex:
        futs = [ex.submit(run, c) for c in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            stem, ok, err = fu.result()
            if not ok:
                failed.append(stem)
                print(f"  FAIL {stem}: {err}", flush=True)
            if i % 5 == 0 or i == len(todo):
                print(f"[tracknet {match}] {i}/{len(todo)} failed={len(failed)} {time.time() - t0:.0f}s", flush=True)
    done = len(list(out.glob("*_ball.csv")))
    return done, failed


def players(match):
    out = WORK / "out" / match / "players"
    r = sh([sys.executable, str(WORK / "scripts" / "detect_players_yolo.py"),
            "--bundle", str(WORK / "colab_bundle" / match), "--calib", str(WORK / "calib" / f"{match}_calib.json"),
            "--out-dir", str(out), "--device", "cuda:0"])
    n = len(list(out.glob("*.json")))
    print(f"[players {match}] rc={r.returncode} files={n}", flush=True)
    return n


setup()
summary = {}
for m in MATCHES:
    d, f = tracknet(m)
    p = players(m)
    summary[m] = {"tracknet_csv": d, "tracknet_failed": f, "player_json": p}
(WORK / "out" / "colab_job_summary.json").write_text(json.dumps(summary, indent=1))
print("JOB DONE", json.dumps(summary), flush=True)
