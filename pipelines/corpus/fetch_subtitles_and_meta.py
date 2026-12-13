#!/usr/bin/env python3
"""Batch-fetch YouTube and Bilibili metadata and subtitles via yt-dlp.

Stdlib-only Python 3 CLI designed for `dexia2/badminton-analysis`.
Reads player `match_catalog.csv` files (with `search_query_yt` / `search_query_bili`)
or a custom query list, invokes `yt-dlp` with rate limiting and resumable state
tracking, and supports `--dry-run` for offline inspection.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SUB_LANGS = "ja,zh-Hans,zh-Hant,en"
DEFAULT_PLATFORMS = ("youtube", "bilibili")
SUPPORTED_PLATFORMS = ("youtube", "bilibili")

LOG = logging.getLogger("fetch_subtitles_and_meta")


@dataclass
class FetchJob:
    """Single platform query or URL job derived from a catalog row or query list."""

    item_id: str
    platform: str
    query_or_url: str
    era: str = ""
    year: str = ""
    tournament: str = ""
    opponent: str = ""
    priority: str = ""
    source_file: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def state_key(self) -> str:
        return f"{self.item_id}::{self.platform}"

    @property
    def is_url(self) -> bool:
        return bool(re.match(r"^https?://", self.query_or_url.strip(), re.IGNORECASE))


def slugify(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    cleaned = cleaned.strip("_.-") or "item"
    return cleaned[:max_len]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"schema_version": "1.0", "updated_at": utc_now_iso(), "jobs": {}}
    with state_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "jobs" not in data or not isinstance(data["jobs"], dict):
        data["jobs"] = {}
    return data


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = utc_now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)
    tmp_path.replace(state_path)


def load_jobs_from_catalog(
    catalog_path: Path,
    platforms: list[str],
    era_filter: str | None = None,
    priority_filter: set[str] | None = None,
) -> list[FetchJob]:
    jobs: list[FetchJob] = []
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            match_id = (row.get("match_id") or f"row_{idx:03d}").strip()
            era = (row.get("era") or "").strip()
            priority = (row.get("camera_priority") or "").strip()

            if era_filter and era_filter.lower() not in era.lower():
                continue
            if priority_filter and priority.lower() not in priority_filter:
                continue

            col_map = {
                "youtube": (row.get("search_query_yt") or "").strip(),
                "bilibili": (row.get("search_query_bili") or "").strip(),
            }
            for platform in platforms:
                query = col_map.get(platform, "")
                if not query:
                    continue
                jobs.append(
                    FetchJob(
                        item_id=match_id,
                        platform=platform,
                        query_or_url=query,
                        era=era,
                        year=(row.get("year") or "").strip(),
                        tournament=(row.get("tournament") or "").strip(),
                        opponent=(row.get("opponent") or "").strip(),
                        priority=priority,
                        source_file=str(catalog_path),
                        extra={
                            "round": (row.get("round") or "").strip(),
                            "result": (row.get("result") or "").strip(),
                            "score": (row.get("score") or "").strip(),
                            "tactical_focus": (row.get("tactical_focus") or "").strip(),
                        },
                    )
                )
    return jobs


def load_jobs_from_queries_file(
    queries_path: Path,
    platforms: list[str],
) -> list[FetchJob]:
    jobs: list[FetchJob] = []
    suffix = queries_path.suffix.lower()
    if suffix == ".json":
        with queries_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        entries = payload if isinstance(payload, list) else payload.get("queries", [])
        for idx, entry in enumerate(entries, start=1):
            if isinstance(entry, str):
                text = entry.strip()
                if not text:
                    continue
                for platform in platforms:
                    jobs.append(
                        FetchJob(
                            item_id=f"query_{idx:03d}_{slugify(text, 32)}",
                            platform=platform,
                            query_or_url=text,
                            source_file=str(queries_path),
                        )
                    )
            elif isinstance(entry, dict):
                item_id = str(entry.get("id") or f"query_{idx:03d}")
                query = str(entry.get("query") or entry.get("url") or "").strip()
                if not query:
                    continue
                entry_platform = str(entry.get("platform") or "").strip().lower()
                target_platforms = [entry_platform] if entry_platform else platforms
                for platform in target_platforms:
                    if platform not in SUPPORTED_PLATFORMS:
                        continue
                    jobs.append(
                        FetchJob(
                            item_id=item_id,
                            platform=platform,
                            query_or_url=query,
                            era=str(entry.get("era") or ""),
                            source_file=str(queries_path),
                        )
                    )
        return jobs

    with queries_path.open("r", encoding="utf-8") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            target_platforms = platforms
            if re.match(r"^https?://", line, re.IGNORECASE):
                if "bilibili.com" in line or "b23.tv" in line:
                    target_platforms = ["bilibili"]
                else:
                    target_platforms = ["youtube"]
            for platform in target_platforms:
                jobs.append(
                    FetchJob(
                        item_id=f"query_{idx:03d}_{slugify(line, 32)}",
                        platform=platform,
                        query_or_url=line,
                        source_file=str(queries_path),
                    )
                )
    return jobs


def load_jobs_from_cli_queries(queries: list[str], platforms: list[str]) -> list[FetchJob]:
    jobs: list[FetchJob] = []
    for idx, q in enumerate(queries, start=1):
        text = q.strip()
        if not text:
            continue
        target_platforms = platforms
        if re.match(r"^https?://", text, re.IGNORECASE):
            target_platforms = ["bilibili"] if ("bilibili.com" in text or "b23.tv" in text) else ["youtube"]
        for platform in target_platforms:
            jobs.append(
                FetchJob(
                    item_id=f"cli_{idx:03d}_{slugify(text, 32)}",
                    platform=platform,
                    query_or_url=text,
                    source_file="cli",
                )
            )
    return jobs


def build_yt_dlp_target(job: FetchJob, max_results: int) -> str:
    if job.is_url:
        return job.query_or_url.strip()
    if job.platform == "youtube":
        return f"ytsearch{max_results}:{job.query_or_url.strip()}"
    if job.platform == "bilibili":
        return f"bilisearch{max_results}:{job.query_or_url.strip()}"
    raise ValueError(f"Unsupported platform: {job.platform}")


def build_yt_dlp_command(
    yt_dlp_bin: str,
    job: FetchJob,
    job_out_dir: Path,
    *,
    sub_langs: str,
    sub_format: str,
    max_results: int,
    sleep_requests: float,
    sleep_subtitles: float,
    cookies_from_browser: str | None,
    cookies_file: Path | None,
    auto_subs: str = "all",
) -> list[str]:
    target = build_yt_dlp_target(job, max_results=max_results)
    out_template = str(job_out_dir / "%(id)s.%(ext)s")
    cmd = [
        yt_dlp_bin,
        "--skip-download",
        "--write-info-json",
        "--write-subs",
        *(["--write-auto-subs"] if auto_subs == "all" else []),
        "--sub-langs",
        sub_langs,
        "--sub-format",
        sub_format,
        "--ignore-errors",
        "--no-overwrites",
        "--no-progress",
        "--sleep-requests",
        str(sleep_requests),
        "--sleep-subtitles",
        str(sleep_subtitles),
        "-o",
        out_template,
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    if cookies_file:
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(target)
    return cmd


def fetch_original_auto_subs(
    yt_dlp_bin: str,
    job_out_dir: Path,
    *,
    sub_langs: str,
    sub_format: str,
    sleep_subtitles: float,
    cookies_from_browser: str | None,
    cookies_file: Path | None,
    timeout_sec: int,
) -> dict[str, Any]:
    """Second pass: original-language ASR track only (e.g. ``en-orig``) for videos without manual subs.

    YouTube exposes ~150 machine-translated auto-caption tracks per video; requesting
    ``ja`` / ``zh-Hans`` from them returns translations of the same ASR text and quickly
    triggers HTTP 429 on the timedtext endpoint, which then also blocks the original
    track. Fetching only the ``*-orig`` track keeps one subtitle request per video.
    """
    result: dict[str, Any] = {"requested": [], "rate_limited": False, "stderr_tail": ""}
    for info_path in sorted(job_out_dir.glob("*.info.json")):
        if _is_playlist_info(info_path):
            continue
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        vid = info.get("id") or info_path.name.split(".")[0]
        have_manual = any(job_out_dir.glob(f"{glob_escape(vid)}.*.vtt")) or any(
            job_out_dir.glob(f"{glob_escape(vid)}.*.srt")
        )
        auto = info.get("automatic_captions") or {}
        if have_manual or not auto:
            continue
        orig = [k for k in auto if k.endswith("-orig")]
        if not orig and info.get("language") in auto:
            orig = [info["language"]]
        if not orig:
            continue
        # Fetched even if the original language is outside --sub-langs (e.g. ms/ko commentary).
        lang = orig[0]
        cmd = [
            yt_dlp_bin, "--skip-download", "--write-auto-subs", "--sub-langs", lang,
            "--sub-format", sub_format, "--no-overwrites", "--no-progress",
            "--sleep-subtitles", str(sleep_subtitles),
            "-o", str(job_out_dir / "%(id)s.%(ext)s"),
        ]
        if cookies_from_browser:
            cmd.extend(["--cookies-from-browser", cookies_from_browser])
        if cookies_file:
            cmd.extend(["--cookies", str(cookies_file)])
        cmd.append(info.get("webpage_url") or vid)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
            err = proc.stderr or ""
        except subprocess.TimeoutExpired:
            err = "timeout"
        result["requested"].append(f"{vid}:{lang}")
        if "429" in err:
            result["rate_limited"] = True
        result["stderr_tail"] = err[-400:]
    return result


def glob_escape(text: str) -> str:
    return re.sub(r"([*?\[\]])", r"[\1]", text)


def _is_playlist_info(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh).get("_type") == "playlist"
    except (OSError, ValueError, AttributeError):
        return False


def collect_job_artifacts(job_out_dir: Path) -> dict[str, list[str]]:
    if not job_out_dir.exists():
        return {"info_json": [], "subtitles": []}
    # Exclude the search/playlist wrapper info.json (written even when every entry fails,
    # e.g. Bilibili HTTP 412), so that only real per-video metadata marks a job completed.
    info_files = sorted(str(p) for p in job_out_dir.glob("*.info.json") if not _is_playlist_info(p))
    sub_exts = {".vtt", ".srt", ".ass", ".lrc", ".json3"}
    sub_files = sorted(str(p) for p in job_out_dir.iterdir() if p.is_file() and p.suffix.lower() in sub_exts)
    return {"info_json": info_files, "subtitles": sub_files}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fetch_subtitles_and_meta.py",
        description=(
            "Batch-fetch YouTube/Bilibili video metadata and subtitles "
            "(ja,zh-Hans,zh-Hant,en) from match_catalog.csv or custom queries using yt-dlp."
        ),
    )
    input_group = parser.add_argument_group("Inputs (provide at least one)")
    input_group.add_argument(
        "--catalog",
        type=Path,
        action="append",
        default=[],
        help="Path to a match_catalog.csv file (repeatable).",
    )
    input_group.add_argument(
        "--queries-file",
        type=Path,
        help="Path to a custom query list (.txt one per line, or .json list of strings/objects).",
    )
    input_group.add_argument(
        "--query",
        action="append",
        default=[],
        help="Ad-hoc search query or direct video URL (repeatable).",
    )

    filter_group = parser.add_argument_group("Filtering & Platforms")
    filter_group.add_argument(
        "--platforms",
        default=",".join(DEFAULT_PLATFORMS),
        help="Comma-separated platforms to query: youtube,bilibili (default: youtube,bilibili).",
    )
    filter_group.add_argument(
        "--era",
        default=None,
        help="Substring filter on the catalog `era` column (case-insensitive).",
    )
    filter_group.add_argument(
        "--priority",
        default=None,
        help="Comma-separated filter on `camera_priority` (e.g. P1,P2 or high).",
    )
    filter_group.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of jobs to process in this run.",
    )
    filter_group.add_argument(
        "--max-results",
        type=int,
        default=1,
        help="Number of top search results per query (default: 1).",
    )

    ytdlp_group = parser.add_argument_group("yt-dlp & Subtitle Options")
    ytdlp_group.add_argument(
        "--sub-langs",
        default=DEFAULT_SUB_LANGS,
        help=f"Comma-separated subtitle languages for yt-dlp (default: {DEFAULT_SUB_LANGS}).",
    )
    ytdlp_group.add_argument(
        "--sub-format",
        default="vtt/srt/best",
        help="Preferred subtitle format passed to yt-dlp (default: vtt/srt/best).",
    )
    ytdlp_group.add_argument(
        "--auto-subs",
        choices=("original", "all", "none"),
        default="original",
        help=(
            "Auto-caption policy: 'original' = only the original-language ASR track (*-orig) for "
            "videos without manual subs (default; avoids HTTP 429 from ~150 machine-translated tracks), "
            "'all' = yt-dlp --write-auto-subs for every --sub-langs entry, 'none' = manual subs only."
        ),
    )
    ytdlp_group.add_argument(
        "--yt-dlp-bin",
        default="yt-dlp",
        help="yt-dlp executable name or path (default: yt-dlp).",
    )
    ytdlp_group.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Optional browser name for yt-dlp --cookies-from-browser (useful for Bilibili).",
    )
    ytdlp_group.add_argument(
        "--cookies-file",
        type=Path,
        default=None,
        help="Optional Netscape cookies.txt file for yt-dlp --cookies.",
    )
    ytdlp_group.add_argument(
        "--timeout-sec",
        type=int,
        default=180,
        help="Per-job subprocess timeout in seconds (default: 180).",
    )

    rate_group = parser.add_argument_group("Rate Limiting & Resumable State")
    rate_group.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/corpus/raw"),
        help="Directory to store fetched metadata, subtitles, and state (default: data/corpus/raw).",
    )
    rate_group.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Path to resumable JSON state file (default: <output-dir>/fetch_state.json).",
    )
    rate_group.add_argument(
        "--sleep-interval",
        type=float,
        default=2.5,
        help="Base sleep seconds between jobs for rate limiting (default: 2.5).",
    )
    rate_group.add_argument(
        "--sleep-jitter",
        type=float,
        default=1.0,
        help="Additional random jitter [0, jitter] seconds between jobs (default: 1.0).",
    )
    rate_group.add_argument(
        "--yt-dlp-sleep-requests",
        type=float,
        default=1.0,
        help="Delay in seconds between yt-dlp HTTP requests (default: 1.0).",
    )
    rate_group.add_argument(
        "--yt-dlp-sleep-subtitles",
        type=float,
        default=1.5,
        help="Delay in seconds between yt-dlp subtitle requests (default: 1.5).",
    )
    rate_group.add_argument(
        "--rate-limit-backoff",
        type=float,
        default=90.0,
        help="Seconds to pause after a job hits HTTP 429 (default: 90).",
    )
    rate_group.add_argument(
        "--force",
        action="store_true",
        help="Re-run jobs even if already marked completed in state file.",
    )
    rate_group.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry jobs previously marked failed in state file.",
    )
    rate_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan jobs and print yt-dlp commands without executing yt-dlp or modifying state.",
    )
    rate_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not args.catalog and not args.queries_file and not args.query:
        LOG.error("No inputs provided. Specify --catalog, --queries-file, and/or --query.")
        return 2

    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    invalid = [p for p in platforms if p not in SUPPORTED_PLATFORMS]
    if invalid:
        LOG.error("Unsupported platform(s): %s. Supported: %s", ", ".join(invalid), ", ".join(SUPPORTED_PLATFORMS))
        return 2

    priority_filter = (
        {p.strip().lower() for p in args.priority.split(",") if p.strip()} if args.priority else None
    )

    jobs: list[FetchJob] = []
    for catalog_path in args.catalog:
        if not catalog_path.exists():
            LOG.error("Catalog file not found: %s", catalog_path)
            return 2
        jobs.extend(load_jobs_from_catalog(catalog_path, platforms, args.era, priority_filter))

    if args.queries_file:
        if not args.queries_file.exists():
            LOG.error("Queries file not found: %s", args.queries_file)
            return 2
        jobs.extend(load_jobs_from_queries_file(args.queries_file, platforms))

    if args.query:
        jobs.extend(load_jobs_from_cli_queries(args.query, platforms))

    if args.limit is not None and args.limit >= 0:
        jobs = jobs[: args.limit]

    if not jobs:
        LOG.warning("No matching jobs found after filtering.")
        return 0

    if not args.dry_run and shutil.which(args.yt_dlp_bin) is None:
        LOG.error("yt-dlp binary not found on PATH: %s (install yt-dlp or use --dry-run).", args.yt_dlp_bin)
        return 127

    state_path = args.state_file or (args.output_dir / "fetch_state.json")
    state = load_state(state_path)

    summary = {"total_jobs": len(jobs), "executed": 0, "skipped": 0, "succeeded": 0, "failed": 0, "dry_run": args.dry_run}
    dry_run_plan: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        prev = state["jobs"].get(job.state_key)
        prev_status = prev.get("status") if isinstance(prev, dict) else None

        if prev_status == "completed" and not args.force:
            LOG.info("SKIP [completed] %s", job.state_key)
            summary["skipped"] += 1
            continue
        if prev_status == "failed" and not (args.retry_failed or args.force):
            LOG.info("SKIP [prev failed; pass --retry-failed] %s", job.state_key)
            summary["skipped"] += 1
            continue

        job_out_dir = args.output_dir / job.platform / slugify(job.item_id)
        cmd = build_yt_dlp_command(
            args.yt_dlp_bin,
            job,
            job_out_dir,
            sub_langs=args.sub_langs,
            sub_format=args.sub_format,
            max_results=args.max_results,
            sleep_requests=args.yt_dlp_sleep_requests,
            sleep_subtitles=args.yt_dlp_sleep_subtitles,
            cookies_from_browser=args.cookies_from_browser,
            cookies_file=args.cookies_file,
            auto_subs=args.auto_subs,
        )

        if args.dry_run:
            LOG.info("DRY-RUN %s -> %s", job.state_key, " ".join(cmd))
            dry_run_plan.append(
                {
                    "state_key": job.state_key,
                    "item_id": job.item_id,
                    "platform": job.platform,
                    "era": job.era,
                    "query_or_url": job.query_or_url,
                    "output_dir": str(job_out_dir),
                    "command": cmd,
                }
            )
            summary["executed"] += 1
            continue

        job_out_dir.mkdir(parents=True, exist_ok=True)
        LOG.info("FETCH [%d/%d] %s", idx + 1, len(jobs), job.state_key)
        summary["executed"] += 1
        started_at = utc_now_iso()

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=args.timeout_sec,
                check=False,
            )
            auto_pass: dict[str, Any] = {}
            if args.auto_subs == "original" and collect_job_artifacts(job_out_dir)["info_json"]:
                auto_pass = fetch_original_auto_subs(
                    args.yt_dlp_bin,
                    job_out_dir,
                    sub_langs=args.sub_langs,
                    sub_format=args.sub_format,
                    sleep_subtitles=args.yt_dlp_sleep_subtitles,
                    cookies_from_browser=args.cookies_from_browser,
                    cookies_file=args.cookies_file,
                    timeout_sec=args.timeout_sec,
                )
            artifacts = collect_job_artifacts(job_out_dir)
            ok = proc.returncode == 0 or bool(artifacts["info_json"])
            rate_limited = "HTTP Error 429" in (proc.stderr or "") or bool(auto_pass.get("rate_limited"))
            # A 429 on subtitles leaves the job retryable (--retry-failed) instead of silently "completed".
            status = "completed" if ok and not rate_limited else "failed"
            state["jobs"][job.state_key] = {
                "status": status,
                "item_id": job.item_id,
                "platform": job.platform,
                "era": job.era,
                "query_or_url": job.query_or_url,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "returncode": proc.returncode,
                "artifacts": artifacts,
                "stderr_tail": (proc.stderr or "")[-600:],
                "auto_subs_pass": auto_pass,
                "rate_limited": rate_limited,
            }
            if ok:
                summary["succeeded"] += 1
            else:
                summary["failed"] += 1
                LOG.warning("FAILED %s (rc=%d, rate_limited=%s)", job.state_key, proc.returncode, rate_limited)
                if rate_limited and args.rate_limit_backoff > 0:
                    LOG.info("HTTP 429: backing off %.0fs", args.rate_limit_backoff)
                    time.sleep(args.rate_limit_backoff)
        except subprocess.TimeoutExpired:
            summary["failed"] += 1
            state["jobs"][job.state_key] = {
                "status": "failed",
                "item_id": job.item_id,
                "platform": job.platform,
                "era": job.era,
                "query_or_url": job.query_or_url,
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "error": f"Timeout after {args.timeout_sec}s",
            }
            LOG.warning("TIMEOUT %s after %ds", job.state_key, args.timeout_sec)

        save_state(state_path, state)

        if idx < len(jobs) - 1 and args.sleep_interval > 0:
            delay = args.sleep_interval + random.uniform(0.0, max(0.0, args.sleep_jitter))
            LOG.debug("Rate-limit sleep %.2fs", delay)
            time.sleep(delay)

    if args.dry_run:
        print(json.dumps({"summary": summary, "planned_jobs": dry_run_plan}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"summary": summary, "state_file": str(state_path)}, ensure_ascii=False, indent=2))

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
