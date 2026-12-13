#!/usr/bin/env python3
"""One command for a whole match: calibration -> players -> Stage 4 3D -> validation -> QA queue.

Run this after the Colab ``colab_bundle`` notebook has produced TrackNetV3 CSVs and they have
been copied to ``work/colab_outputs/<match_id>/tracknet/``. Every step is resumable:

1. camera calibration (only if ``work/calib/<match_id>_calib.json`` is missing), from
   ``pipelines/cv/calib/<match_id>.json`` landmarks + its ``calib_reference`` frame;
2. YOLOv8-Pose player detection for every clip that has a TrackNetV3 CSV but no player JSON;
3. ``reconstruct_3d_from_tracknet.py`` on all those rallies (process-parallel);
4. ``validate_shuttleset_3d.py`` (jsonschema backend when installed);
5. ``qa_anomaly_flagger.py`` -> ``qa_queue.json`` / ``qa_queue.csv`` (top 5 %);
6. ``stage4_run_summary.json`` + the viewer / QA-viewer URLs.

Example::

    python3 pipelines/cv/scripts/run_stage4_match.py --match-id LD_2012_OG_F
    python3 pipelines/cv/scripts/run_stage4_match.py --match-id WSX-2014-AE-F --workers 8

Requires opencv-python, scipy, ultralytics (torch) in the interpreter that runs this script.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "pipelines" / "cv" / "scripts"


def run(cmd: list[str], log: list[dict]) -> int:
    t0 = time.time()
    print("$", " ".join(str(c) for c in cmd), flush=True)
    rc = subprocess.call([str(c) for c in cmd], cwd=str(REPO))
    log.append({"cmd": [str(c) for c in cmd], "rc": rc, "seconds": round(time.time() - t0, 1)})
    if rc != 0:
        print(f"!! step failed (rc={rc})", flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--work", type=Path, default=REPO / "work", help="Work root (default: <repo>/work).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--yolo-model", default="yolov8m-pose.pt")
    ap.add_argument("--rally-ids", default="", help="Optional comma-separated subset.")
    ap.add_argument("--skip-players", action="store_true", help="Use existing player JSONs only.")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args(argv)

    mid, w, py = args.match_id, args.work, sys.executable
    bundle = w / "colab_bundle" / mid
    tracknet = w / "colab_outputs" / mid / "tracknet"
    calib = w / "calib" / f"{mid}_calib.json"
    cfg_path = REPO / "pipelines" / "cv" / "calib" / f"{mid}.json"
    players = w / "stage4" / mid / "players"
    out = w / "stage4" / mid / "out"
    log: list[dict] = []

    for p, what in ((bundle / "bundle_manifest.json", "bundle"), (tracknet, "TrackNetV3 CSV dir"), (cfg_path, "match config")):
        if not p.exists():
            print(f"missing {what}: {p}", file=sys.stderr)
            return 2
    manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    wanted = {x.strip() for x in args.rally_ids.split(",") if x.strip()}
    clips = [c for c in manifest["clips"] if (not wanted or c["rally_id"] in wanted)
             and (tracknet / f"{Path(c['file_name']).stem}_ball.csv").exists()]
    print(f"{mid}: {len(clips)}/{len(manifest['clips'])} clips have TrackNetV3 CSVs")
    if not clips:
        return 2

    # 1) calibration
    if not calib.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ref = cfg.get("calib_reference") or {"clip": manifest["clips"][0]["relative_path"], "frame": 0}
        if run([py, SCRIPTS / "court_calibration.py", "--video", bundle / ref["clip"], "--frame", ref["frame"],
                "--points", cfg_path, "--refine-lines", "--match-id", mid, "--out", calib,
                "--overlay", w / f"qa_court_calib_{mid}.png"], log):
            return 1

    # 2) players (only missing ones)
    todo = [c["rally_id"] for c in clips if not (players / f"{c['rally_id']}.json").exists()]
    if todo and not args.skip_players:
        if run([py, SCRIPTS / "detect_players_yolo.py", "--bundle", bundle, "--calib", calib, "--out-dir", players,
                "--model", args.yolo_model, "--rally-ids", ",".join(todo)], log):
            return 1

    # 3) Stage 4
    ids = ",".join(c["rally_id"] for c in clips if (players / f"{c['rally_id']}.json").exists())
    cmd = [py, SCRIPTS / "reconstruct_3d_from_tracknet.py", "--bundle", bundle, "--tracknet-dir", tracknet,
           "--calib", calib, "--players-dir", players, "--match-config", cfg_path, "--out-dir", out,
           "--workers", args.workers, "--rally-ids", ids]
    if not args.no_overlays:
        cmd.append("--overlays")
    if run(cmd, log):
        return 1

    # 4) validation, 5) QA queue
    rc_val = run([py, SCRIPTS / "validate_shuttleset_3d.py", "--input", out / "shuttleset_3d.jsonl",
                  "--schema", REPO / "docs" / "schema" / "shuttleset_3d_schema.json",
                  "--report-json", out / "validation_report.json"], log)
    rc_qa = run([py, SCRIPTS / "qa_anomaly_flagger.py", "--input", out / "rally_outputs",
                 "--output-json", out / "qa_queue.json", "--output-csv", out / "qa_queue.csv",
                 "--top-percent", "5.0", "--include-all-in-json"], log)

    diag = json.loads((out / "stage4_diagnostics.json").read_text(encoding="utf-8"))["summary"]
    summary = {
        "match_id": mid, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "clips_with_tracknet": len(clips), "clips_total": len(manifest["clips"]),
        "stage4": diag, "validation_rc": rc_val, "qa_rc": rc_qa, "steps": log,
        "outputs": {
            "shuttleset_3d": str(out / "shuttleset_3d.jsonl"),
            "qa_queue": str(out / "qa_queue.json"),
            "replay": str(out / f"replay_{mid}.json"),
        },
    }
    (out / "stage4_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("match_id", "clips_with_tracknet", "validation_rc", "qa_rc")}, ensure_ascii=False))
    replay = out / f"replay_{mid}.json"
    if replay.resolve().is_relative_to(REPO.resolve()):
        rel = replay.resolve().relative_to(REPO.resolve())
        print(f"3D replay : python3 -m http.server 8000  ->  http://localhost:8000/sim/viewer/index.html?replay=/{rel}")
    else:
        print(f"3D replay : {replay} (serve it next to sim/viewer and open index.html?replay=<url>)")
    print(f"QA review : open pipelines/cv/qa_viewer/index.html and drop {out / 'qa_queue.json'}")
    return 0 if rc_val == 0 and rc_qa == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
