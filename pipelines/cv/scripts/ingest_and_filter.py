#!/usr/bin/env python3
"""Batch ingest, yt-dlp search/download, and ffprobe filtering for badminton broadcast videos.

Reads a match_catalog.csv file, resolves or downloads candidate match videos via
``yt-dlp`` (supporting ``--dry-run`` mode without downloading media), probes video
resolution/FPS/duration using ``ffprobe``, evaluates broadcast suitability filters,
and writes a structured JSON manifest for downstream CV stages.

Each probed video is also checked for repeated-frame padding (e.g. a 25 fps broadcast
uploaded as 30 fps with one frame in every 6 repeated; see ``repeated_frame_check.py``).
Such a video fails the filter with a ``repeated_frames`` reason: Stage 4 assumes evenly
spaced frames, so de-duplicate it to its real frame rate before rally segmentation.

Expected ``match_catalog.csv`` columns (extra columns are preserved in metadata):
    match_id,title,url,query,tournament,date

Example usage:
    python3 ingest_and_filter.py \
        --catalog match_catalog.csv \
        --output-dir data/raw_videos \
        --manifest data/manifest.json \
        --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("ingest_and_filter")


@dataclass
class ProbeResult:
    """Video stream metadata extracted via ffprobe."""

    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration_sec: float | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    bit_rate: int | None = None
    probe_error: str | None = None


@dataclass
class ManifestEntry:
    """Structured manifest record for a single match video."""

    match_id: str
    title: str
    source_url: str
    search_query: str
    tournament: str
    match_date: str
    status: str  # dry_run | downloaded | existing | failed | skipped
    video_path: str | None = None
    resolved_url: str | None = None
    resolved_title: str | None = None
    probe: ProbeResult = field(default_factory=ProbeResult)
    repeated_frames: dict[str, Any] | None = None
    passes_filter: bool = False
    filter_reasons: list[str] = field(default_factory=list)
    error: str | None = None
    extra_metadata: dict[str, str] = field(default_factory=dict)


def parse_fraction(rate_str: str | None) -> float | None:
    """Parse ffprobe rational frame-rate strings like '30000/1001' or '60/1'."""
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", 1)
        try:
            num, den = float(num_str), float(den_str)
            return round(num / den, 4) if den != 0 else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 4)
    except ValueError:
        return None


def build_yt_dlp_target(url: str, query: str) -> str:
    """Return direct URL if provided, otherwise a yt-dlp YouTube search target."""
    if url.strip():
        return url.strip()
    if query.strip():
        return f"ytsearch1:{query.strip()}"
    return ""


def run_yt_dlp(
    target: str,
    output_template: Path,
    dry_run: bool,
    max_height: int,
    yt_dlp_bin: str,
    vcodec_prefix: str = "",
) -> tuple[str | None, str | None, str | None, str | None]:
    """Search or download a video using yt-dlp.

    Returns:
        (video_path, resolved_url, resolved_title, error_message)
    """
    if not shutil.which(yt_dlp_bin):
        return None, None, None, f"Binary not found in PATH: {yt_dlp_bin}"

    # Optional codec pin (e.g. "avc1" = H.264) so OpenCV / Colab decoders never hit AV1/VP9.
    codec_pref = (
        f"bestvideo[height<={max_height}][vcodec^={vcodec_prefix}]+bestaudio[ext=m4a]/"
        if vcodec_prefix
        else ""
    )
    fmt_selector = (
        codec_pref
        + f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]/best"
    )

    if dry_run:
        cmd = [
            yt_dlp_bin,
            "--dump-single-json",
            "--no-playlist",
            "--skip-download",
            "-f",
            fmt_selector,
            target,
        ]
        LOGGER.info("[dry-run] Resolving metadata: %s", target)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["yt-dlp failed"]
            return None, None, None, err[0]
        try:
            info = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return None, None, None, f"Failed to parse yt-dlp JSON: {exc}"

        # ytsearch1 returns a playlist-like wrapper with 'entries'.
        if isinstance(info.get("entries"), list) and info["entries"]:
            info = info["entries"][0]

        resolved_url = info.get("webpage_url") or info.get("original_url") or target
        resolved_title = info.get("title")
        return None, resolved_url, resolved_title, None

    cmd = [
        yt_dlp_bin,
        "--no-playlist",
        "--merge-output-format",
        "mp4",
        "-f",
        fmt_selector,
        "-o",
        str(output_template),
        "--print",
        "after_move:filepath",
        "--print",
        "webpage_url",
        "--print",
        "title",
        target,
    ]
    LOGGER.info("Downloading target: %s", target)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["yt-dlp download failed"]
        return None, None, None, err[0]

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    # Expected print order: webpage_url, title, filepath (after_move prints last).
    resolved_url = lines[0] if len(lines) >= 1 else target
    resolved_title = lines[1] if len(lines) >= 2 else None
    filepath = lines[-1] if len(lines) >= 3 else str(output_template.with_suffix(".mp4"))
    return filepath, resolved_url, resolved_title, None


def probe_video_ffprobe(video_path: Path, ffprobe_bin: str) -> ProbeResult:
    """Inspect video resolution, FPS, duration, and codecs using ffprobe."""
    if not shutil.which(ffprobe_bin):
        return ProbeResult(probe_error=f"Binary not found in PATH: {ffprobe_bin}")
    if not video_path.exists():
        return ProbeResult(probe_error=f"Video file does not exist: {video_path}")

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or "ffprobe failed").strip()
        return ProbeResult(probe_error=err)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return ProbeResult(probe_error=f"Invalid ffprobe JSON: {exc}")

    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        return ProbeResult(probe_error="No video stream found")

    fps = parse_fraction(video_stream.get("avg_frame_rate")) or parse_fraction(
        video_stream.get("r_frame_rate")
    )

    duration_raw = fmt.get("duration") or video_stream.get("duration")
    duration_sec: float | None = None
    if duration_raw is not None:
        try:
            duration_sec = round(float(duration_raw), 2)
        except ValueError:
            duration_sec = None

    bit_rate: int | None = None
    if fmt.get("bit_rate"):
        try:
            bit_rate = int(fmt["bit_rate"])
        except ValueError:
            bit_rate = None

    return ProbeResult(
        width=int(video_stream["width"]) if video_stream.get("width") else None,
        height=int(video_stream["height"]) if video_stream.get("height") else None,
        fps=fps,
        duration_sec=duration_sec,
        video_codec=video_stream.get("codec_name"),
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        bit_rate=bit_rate,
    )


def _repeated_frame_check():
    """Imported on first use: it needs numpy, which a dry run does not."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import repeated_frame_check
    except ImportError as exc:
        raise RuntimeError(
            f"the repeated-frame check needs numpy ({exc}); run with an environment that has it, "
            "or pass --skip-repeated-frame-check"
        ) from exc
    return repeated_frame_check


def evaluate_quality_filter(
    probe: ProbeResult,
    min_height: int,
    min_fps: float,
    min_duration_sec: float,
    max_duration_sec: float,
) -> tuple[bool, list[str]]:
    """Check whether probed video meets minimum specs for 3D CV extraction."""
    reasons: list[str] = []
    if probe.probe_error:
        reasons.append(f"probe_error:{probe.probe_error}")
        return False, reasons

    if probe.height is None or probe.height < min_height:
        reasons.append(f"height_below_min({probe.height}<{min_height})")
    if probe.fps is None or probe.fps < min_fps:
        reasons.append(f"fps_below_min({probe.fps}<{min_fps})")
    if probe.duration_sec is None or probe.duration_sec < min_duration_sec:
        reasons.append(f"duration_too_short({probe.duration_sec}<{min_duration_sec}s)")
    if probe.duration_sec is not None and probe.duration_sec > max_duration_sec:
        reasons.append(f"duration_too_long({probe.duration_sec}>{max_duration_sec}s)")

    return len(reasons) == 0, reasons


def load_catalog(catalog_path: Path) -> list[dict[str, str]]:
    """Read match rows from CSV catalog."""
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty or headerless CSV: {catalog_path}")
        return [dict(row) for row in reader]


def process_catalog(args: argparse.Namespace) -> dict[str, Any]:
    """Run batch ingest and probing over all catalog rows."""
    catalog_path = Path(args.catalog)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_catalog(catalog_path)
    entries: list[ManifestEntry] = []

    known_cols = {"match_id", "title", "url", "query", "tournament", "date"}

    for idx, row in enumerate(rows, start=1):
        match_id = (row.get("match_id") or f"match_{idx:04d}").strip()
        title = (row.get("title") or "").strip()
        url = (row.get("url") or "").strip()
        query = (row.get("query") or title).strip()
        tournament = (row.get("tournament") or "").strip()
        match_date = (row.get("date") or "").strip()
        extra = {k: (v or "").strip() for k, v in row.items() if k not in known_cols and k}

        target = build_yt_dlp_target(url, query)
        entry = ManifestEntry(
            match_id=match_id,
            title=title,
            source_url=url,
            search_query=query,
            tournament=tournament,
            match_date=match_date,
            status="skipped",
            extra_metadata=extra,
        )

        if not target:
            entry.status = "failed"
            entry.error = "Neither 'url' nor 'query'/'title' was provided in CSV row"
            entries.append(entry)
            continue

        expected_mp4 = output_dir / f"{match_id}.mp4"

        if expected_mp4.exists() and not args.overwrite:
            LOGGER.info("Using existing file for %s: %s", match_id, expected_mp4)
            entry.status = "existing"
            entry.video_path = str(expected_mp4)
            entry.resolved_url = url or None
        elif args.dry_run:
            if args.skip_remote_lookup:
                entry.status = "dry_run"
                entry.resolved_url = target
                entry.resolved_title = title or None
                entry.filter_reasons = ["dry_run_not_probed"]
                entries.append(entry)
                continue

            _, resolved_url, resolved_title, err = run_yt_dlp(
                target=target,
                output_template=output_dir / f"{match_id}.%(ext)s",
                dry_run=True,
                max_height=args.max_height,
                yt_dlp_bin=args.yt_dlp_bin,
                vcodec_prefix=args.vcodec_prefix,
            )
            entry.resolved_url = resolved_url
            entry.resolved_title = resolved_title
            if err:
                entry.status = "failed"
                entry.error = err
            else:
                entry.status = "dry_run"
                entry.filter_reasons = ["dry_run_not_probed"]
            entries.append(entry)
            continue
        else:
            video_path, resolved_url, resolved_title, err = run_yt_dlp(
                target=target,
                output_template=output_dir / f"{match_id}.%(ext)s",
                dry_run=False,
                max_height=args.max_height,
                yt_dlp_bin=args.yt_dlp_bin,
                vcodec_prefix=args.vcodec_prefix,
            )
            entry.resolved_url = resolved_url
            entry.resolved_title = resolved_title
            if err or not video_path:
                entry.status = "failed"
                entry.error = err or "Unknown download failure"
                entries.append(entry)
                continue
            entry.status = "downloaded"
            entry.video_path = video_path

        if entry.video_path:
            entry.probe = probe_video_ffprobe(Path(entry.video_path), args.ffprobe_bin)
            passed, reasons = evaluate_quality_filter(
                probe=entry.probe,
                min_height=args.min_height,
                min_fps=args.min_fps,
                min_duration_sec=args.min_duration_sec,
                max_duration_sec=args.max_duration_sec,
            )
            if not args.skip_repeated_frame_check and not entry.probe.probe_error:
                rf = _repeated_frame_check().check_video(
                    Path(entry.video_path), entry.probe.fps, entry.probe.duration_sec, ffmpeg_bin=args.ffmpeg_bin
                )
                rf.pop("windows", None)
                entry.repeated_frames = rf
                if rf.get("error"):
                    LOGGER.warning("%s: repeated-frame check not run: %s", match_id, rf["error"])
                if rf.get("detected"):
                    passed = False
                    reasons.append(
                        f"repeated_frames(1_in_{rf['period']}_repeated;source_fps~{rf['source_fps_estimate']})"
                    )
                    LOGGER.warning(
                        "%s: 1 frame in every %s is a repeat (source ~%s fps in a %s fps file). "
                        "De-duplicate to the source frame rate before rally segmentation / Colab.",
                        match_id, rf["period"], rf["source_fps_estimate"], entry.probe.fps,
                    )
            entry.passes_filter = passed
            entry.filter_reasons = reasons

        entries.append(entry)

    summary = {
        "total_rows": len(entries),
        "downloaded": sum(1 for e in entries if e.status == "downloaded"),
        "existing": sum(1 for e in entries if e.status == "existing"),
        "dry_run": sum(1 for e in entries if e.status == "dry_run"),
        "failed": sum(1 for e in entries if e.status == "failed"),
        "passed_filter": sum(1 for e in entries if e.passes_filter),
        "repeated_frames": sum(1 for e in entries if (e.repeated_frames or {}).get("detected")),
    }

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_path": str(catalog_path),
        "dry_run": bool(args.dry_run),
        "filter_config": {
            "min_height": args.min_height,
            "max_height": args.max_height,
            "min_fps": args.min_fps,
            "min_duration_sec": args.min_duration_sec,
            "max_duration_sec": args.max_duration_sec,
            "repeated_frame_check": not args.skip_repeated_frame_check,
        },
        "summary": summary,
        "entries": [asdict(e) for e in entries],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest badminton broadcast videos from match_catalog.csv and probe metadata."
    )
    parser.add_argument(
        "--catalog",
        required=True,
        help="Path to match_catalog.csv (columns: match_id,title,url,query,tournament,date).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/raw_videos",
        help="Directory where downloaded MP4 files are stored.",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifest.json",
        help="Output path for the structured JSON manifest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve video metadata via yt-dlp without downloading video files.",
    )
    parser.add_argument(
        "--skip-remote-lookup",
        action="store_true",
        help="With --dry-run, skip remote yt-dlp metadata calls (offline catalog check).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download videos even if <match_id>.mp4 already exists locally.",
    )
    parser.add_argument(
        "--min-height",
        type=int,
        default=720,
        help="Minimum vertical resolution in pixels to pass filter (default: 720).",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=1080,
        help="Maximum vertical resolution to request from yt-dlp (default: 1080).",
    )
    parser.add_argument(
        "--min-fps",
        type=float,
        default=25.0,
        help="Minimum frame rate (FPS) to pass filter (default: 25.0).",
    )
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=120.0,
        help="Minimum video duration in seconds (default: 120.0).",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=10800.0,
        help="Maximum video duration in seconds (default: 10800.0 = 3h).",
    )
    parser.add_argument(
        "--yt-dlp-bin",
        default="yt-dlp",
        help="Path or command name for yt-dlp binary.",
    )
    parser.add_argument(
        "--vcodec-prefix",
        default="",
        help="Prefer video streams whose codec starts with this prefix, e.g. 'avc1' for H.264 (default: no preference).",
    )
    parser.add_argument(
        "--ffprobe-bin",
        default="ffprobe",
        help="Path or command name for ffprobe binary.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default="ffmpeg",
        help="Path or command name for ffmpeg binary (used by the repeated-frame check).",
    )
    parser.add_argument(
        "--skip-repeated-frame-check",
        action="store_true",
        help="Do not check probed videos for repeated-frame padding (about 5 s per video).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        manifest = process_catalog(args)
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Ingest pipeline failed: %s", exc)
        return 1

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    LOGGER.info("Wrote manifest to %s | summary=%s", manifest_path, manifest["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
