#!/usr/bin/env python3
"""Package rally-only clips + rallies.json + manifest into a Colab-ready bundle.

Cuts each active rally interval from ``rallies.json`` (output of
``rally_segmenter.py``) out of the full broadcast video with ffmpeg, dropping
intervals, replays and close-ups so that only fixed broadcast-camera play is
uploaded to Google Drive for the Colab GPU stage (TrackNetV3 / GVHMR).

Clips are re-encoded (frame-accurate cut, H.264, no audio, original FPS) so that
clip frame ``i`` maps exactly to source frame ``start_frame + i``. The mapping is
recorded in ``bundle_manifest.json``.

Bundle layout::

    <out-dir>/
      bundle_manifest.json   # match / source / clip index (frame mapping, sizes)
      rallies.json           # copy of rally_segmenter.py output
      clips/<rally_id>.mp4   # one clip per rally
      preview/contact_sheet.jpg  # mid-frame of each clip (visual sanity check)

Example::

    python3 pipelines/cv/scripts/build_colab_bundle.py \\
        --video work/raw_videos/LD_2012_OG_F.mp4 \\
        --rallies work/rallies/LD_2012_OG_F_rallies.json \\
        --ingest-manifest work/raw_videos/manifest.json \\
        --out-dir work/colab_bundle/LD_2012_OG_F
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("build_colab_bundle")


def ffprobe_frames(ffprobe_bin: str, path: Path) -> dict[str, Any]:
    cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-count_packets",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_packets",
        "-of", "json", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-300:]}
    st = (json.loads(proc.stdout).get("streams") or [{}])[0]
    num, _, den = str(st.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "width": st.get("width"),
        "height": st.get("height"),
        "fps": round(fps, 4),
        "n_frames": int(st.get("nb_read_packets") or 0),
    }


def cut_clip(
    ffmpeg_bin: str,
    src: Path,
    dst: Path,
    start_frame: int,
    n_frames: int,
    fps: float,
    crf: int,
    preset: str,
    max_height: int | None,
) -> None:
    # Output-side seeking after a coarse input seek keeps the cut frame-accurate.
    # Frame-aligned coarse seek ~5 s early, then drop exactly `offset` decoded frames.
    coarse_frame = max(0, start_frame - int(round(5.0 * fps)))
    coarse = coarse_frame / fps
    offset = start_frame - coarse_frame
    vf = [f"select=gte(n\\,{offset})", "setpts=PTS-STARTPTS"]
    if max_height:
        vf.append(f"scale=-2:'min({max_height},ih)'")
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{coarse:.3f}", "-i", str(src),
        "-vf", ",".join(vf),
        "-frames:v", str(n_frames),
        "-fps_mode", "passthrough",
        "-an", "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {dst.name}: {proc.stderr.strip()[-400:]}")


def make_contact_sheet(ffmpeg_bin: str, clips: list[dict[str, Any]], clip_dir: Path, out_path: Path) -> None:
    """Mid-frame of every clip tiled 8 per row, in rally order (no text: drawtext is often missing)."""
    tmp = out_path.parent / "_thumbs"
    tmp.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(clips):
        mid = max(0.0, c["duration_sec"] / 2.0)
        subprocess.run(
            [ffmpeg_bin, "-loglevel", "error", "-y", "-ss", f"{mid:.2f}", "-i", str(clip_dir / c["file_name"]),
             "-frames:v", "1", "-vf", "scale=256:-2",
             str(tmp / f"{i:04d}.jpg")],
            capture_output=True, check=False,
        )
    cols = 8
    rows = max(1, math.ceil(len(clips) / cols))
    subprocess.run(
        [ffmpeg_bin, "-loglevel", "error", "-y", "-framerate", "1", "-i", str(tmp / "%04d.jpg"),
         "-vf", f"tile={cols}x{rows}", "-frames:v", "1", "-q:v", "4", str(out_path)],
        capture_output=True, check=False,
    )
    shutil.rmtree(tmp, ignore_errors=True)


def load_ingest_entry(manifest_path: Path | None, match_id: str) -> dict[str, Any]:
    if not manifest_path or not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for e in data.get("entries", []):
        if e.get("match_id") == match_id:
            return e
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", required=True, type=Path, help="Full source match video.")
    ap.add_argument("--rallies", required=True, type=Path, help="rallies.json from rally_segmenter.py.")
    ap.add_argument("--out-dir", required=True, type=Path, help="Bundle output dir (e.g. work/colab_bundle/<match_id>).")
    ap.add_argument("--ingest-manifest", type=Path, default=None, help="Optional ingest_and_filter.py manifest.json.")
    ap.add_argument("--player", default="", help="Player id (lin_dan / wang_shixian / an_seyoung) recorded in the manifest.")
    ap.add_argument("--era", default="", help="Era policy id recorded in the manifest (e.g. lin_dan_2012).")
    ap.add_argument("--pad-sec", type=float, default=0.5, help="Extra context added before/after each rally.")
    ap.add_argument("--crf", type=int, default=20, help="x264 CRF (default 20; visually lossless-ish for tracking).")
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--max-height", type=int, default=None, help="Optional downscale (e.g. 720). Default keeps source.")
    ap.add_argument("--exclude", default="", help="Comma-separated rally_ids to drop after visual QA (e.g. replays).")
    ap.add_argument("--exclude-note", default="", help="Reason recorded in the manifest for --exclude.")
    ap.add_argument("--limit", type=int, default=None, help="Only cut the first N rallies (debug).")
    ap.add_argument("--ffmpeg-bin", default="ffmpeg")
    ap.add_argument("--ffprobe-bin", default="ffprobe")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    for b in (args.ffmpeg_bin, args.ffprobe_bin):
        if not shutil.which(b):
            LOGGER.error("Binary not found: %s", b)
            return 127

    rallies_payload = json.loads(args.rallies.read_text(encoding="utf-8"))
    match_id = rallies_payload.get("match_id") or args.video.stem
    meta = rallies_payload.get("video_meta", {})
    fps = float(meta.get("fps") or 0.0)
    total_frames = int(meta.get("total_frames") or 0)
    if fps <= 0:
        LOGGER.error("rallies.json has no video_meta.fps")
        return 2

    rallies = rallies_payload.get("rallies", [])
    excluded = {x.strip() for x in args.exclude.split(",") if x.strip()}
    unknown = excluded - {r["rally_id"] for r in rallies}
    if unknown:
        LOGGER.error("--exclude ids not in rallies.json: %s", sorted(unknown))
        return 2
    rallies = [r for r in rallies if r["rally_id"] not in excluded]
    if args.limit is not None:
        rallies = rallies[: args.limit]

    out_dir: Path = args.out_dir
    clip_dir = out_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preview").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.rallies, out_dir / "rallies.json")

    pad = int(round(args.pad_sec * fps))
    clips: list[dict[str, Any]] = []
    for i, r in enumerate(rallies, start=1):
        s = max(0, int(r["start_frame"]) - pad)
        e = int(r["end_frame"]) + pad
        if total_frames:
            e = min(e, total_frames - 1)
        n = e - s + 1
        name = f"{r['rally_id']}.mp4"
        dst = clip_dir / name
        if not dst.exists() or args.overwrite:
            cut_clip(args.ffmpeg_bin, args.video, dst, s, n, fps, args.crf, args.preset, args.max_height)
        probe = ffprobe_frames(args.ffprobe_bin, dst)
        if probe.get("n_frames") and probe["n_frames"] != n:
            LOGGER.warning("%s: expected %d frames, got %d", name, n, probe["n_frames"])
        clips.append({
            "rally_id": r["rally_id"],
            "rally_index": r.get("rally_index", i),
            "segment_id": r.get("segment_id"),
            "file_name": name,
            "relative_path": f"clips/{name}",
            "source_start_frame": s,
            "source_end_frame": e,
            "source_start_sec": round(s / fps, 3),
            "n_frames_expected": n,
            "n_frames": probe.get("n_frames"),
            "duration_sec": round(n / fps, 3),
            "width": probe.get("width"),
            "height": probe.get("height"),
            "fps": probe.get("fps") or fps,
            "size_bytes": dst.stat().st_size,
            "activity_score": r.get("activity_score"),
            "court_visibility_score": r.get("court_visibility_score"),
        })
        if i % 10 == 0 or i == len(rallies):
            LOGGER.info("cut %d/%d clips", i, len(rallies))

    make_contact_sheet(args.ffmpeg_bin, clips, clip_dir, out_dir / "preview" / "contact_sheet.jpg")

    entry = load_ingest_entry(args.ingest_manifest, match_id)
    total_bytes = sum(c["size_bytes"] for c in clips)
    manifest = {
        "schema_version": "1.0.0",
        "bundle_type": "colab_rally_clips",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "match_id": match_id,
        "player": args.player or (entry.get("extra_metadata") or {}).get("player", ""),
        "era": args.era or (entry.get("extra_metadata") or {}).get("era", ""),
        "source": {
            "video_file": args.video.name,
            "url": entry.get("resolved_url") or entry.get("source_url"),
            "title": entry.get("resolved_title") or entry.get("title"),
            "probe": entry.get("probe"),
            "fps": fps,
            "total_frames": total_frames,
            "width": meta.get("width"),
            "height": meta.get("height"),
        },
        "segmentation": {
            "rallies_file": "rallies.json",
            "excluded_rally_ids": sorted(excluded),
            "exclude_note": args.exclude_note,
            "summary": rallies_payload.get("summary"),
            "config": rallies_payload.get("config"),
        },
        "clip_encoding": {
            "codec": "h264", "crf": args.crf, "preset": args.preset, "audio": False,
            "pad_sec": args.pad_sec, "max_height": args.max_height,
            "frame_mapping": "source_frame = source_start_frame + clip_frame_idx",
        },
        "totals": {
            "n_clips": len(clips),
            "total_clip_sec": round(sum(c["duration_sec"] for c in clips), 2),
            "total_size_bytes": total_bytes,
            "total_size_mb": round(total_bytes / 1e6, 1),
        },
        "clips": clips,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Bundle ready: %s | clips=%d | %.1f min | %.1f MB", out_dir, len(clips),
                manifest["totals"]["total_clip_sec"] / 60.0, manifest["totals"]["total_size_mb"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
