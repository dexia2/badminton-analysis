#!/usr/bin/env python3
"""Collect fetched subtitles into de-duplicated, cleaned per-video text files for insight extraction.

Walks the ``fetch_subtitles_and_meta.py`` output tree (``<root>/<platform>/<item_id>/``),
keeps one subtitle track per video (manual > original-language ASR, language preference
ja > zh > en), drops languages outside ``--langs`` (e.g. Indonesian/Bengali ASR noise on
English commentary), de-duplicates videos reached from several catalog rows, and writes:

    <out-dir>/<video_id>.txt        # cleaned transcript (same cleaning as extract_structured_insights.py)
    <out-dir>/index.json            # per video: title, channel, url, upload date, catalog items, track, chars

The cleaned text is byte-identical to ``extract_structured_insights.load_source_text`` on
the subtitle file, so evidence quotes taken from it pass ``merge_knowledge_base.py``'s
verbatim grounding check against the original subtitle file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_structured_insights import load_source_text  # noqa: E402

SUB_EXTS = (".vtt", ".srt")


def track_rank(lang: str, manual: bool, video_lang: str | None, pref: list[str]) -> tuple[int, int]:
    """manual > original-language ASR > machine-translated ASR; then language preference."""
    base = lang.replace("-orig", "")
    family = base.split("-")[0]
    try:
        p = pref.index(family)
    except ValueError:
        p = len(pref)
    original = lang.endswith("-orig") or (video_lang is not None and base.split("-")[0] == video_lang.split("-")[0])
    return (0 if manual else (1 if original else 2), p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-root", type=Path, default=Path("work/corpus/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("work/corpus/clean"))
    ap.add_argument("--langs", default="ja,zh,en", help="Allowed language families, in preference order.")
    ap.add_argument("--allow-translated", action="store_true",
                    help="Also use machine-translated auto captions when no original track exists (default: skip).")
    ap.add_argument("--min-chars", type=int, default=800, help="Skip transcripts shorter than this.")
    args = ap.parse_args(argv)
    pref = [x.strip() for x in args.langs.split(",") if x.strip()]

    videos: dict[str, dict[str, Any]] = {}
    for info_path in sorted(args.raw_root.glob("*/*/*.info.json")):
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if info.get("_type") == "playlist":
            continue
        vid = info.get("id") or info_path.name.split(".")[0]
        item_id = info_path.parent.name
        v = videos.setdefault(vid, {
            "video_id": vid,
            "platform": info_path.parent.parent.name,
            "title": info.get("title"),
            "channel": info.get("channel") or info.get("uploader"),
            "url": info.get("webpage_url"),
            "upload_date": info.get("upload_date"),
            "duration_sec": info.get("duration"),
            "catalog_items": [],
            "candidates": [],
        })
        if item_id not in v["catalog_items"]:
            v["catalog_items"].append(item_id)
        manual_langs = set((info.get("subtitles") or {}).keys())
        for sub in info_path.parent.glob(f"{vid}.*"):
            if sub.suffix not in SUB_EXTS:
                continue
            lang = sub.name[len(vid) + 1: -len(sub.suffix)]
            family = lang.replace("-orig", "").split("-")[0]
            if family not in pref:
                continue
            rank = track_rank(lang, lang in manual_langs, info.get("language"), pref)
            v["candidates"].append((rank, str(sub), lang, lang in manual_langs, rank[0] == 2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for vid, v in sorted(videos.items()):
        cands = sorted(v.pop("candidates"))
        if not args.allow_translated:
            cands = [c for c in cands if not c[4]]
        if not cands:
            skipped.append({"video_id": vid, "reason": "no_subtitle_in_allowed_langs", "title": v["title"]})
            continue
        _, path, lang, manual, translated = cands[0]
        text = load_source_text(Path(path))
        if len(text) < args.min_chars:
            skipped.append({"video_id": vid, "reason": f"too_short({len(text)})", "title": v["title"]})
            continue
        (args.out_dir / f"{vid}.txt").write_text(text, encoding="utf-8")
        v.update({"subtitle_file": path, "subtitle_name": Path(path).name, "lang": lang,
                  "manual": manual, "machine_translated": translated,
                  "chars": len(text), "clean_file": f"{vid}.txt"})
        index.append(v)

    (args.out_dir / "index.json").write_text(
        json.dumps({"videos": index, "skipped": skipped}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"videos": len(index), "skipped": len(skipped),
                      "total_chars": sum(v["chars"] for v in index)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
