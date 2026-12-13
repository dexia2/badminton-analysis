#!/usr/bin/env python3
"""Bilibili audio download (playurl + Range) and local mlx-whisper transcription.

Follows the procedure proven in the user's badminton_cowork repo:

* Video metadata (title, cid, duration, pages) must be fetched **inside a logged-in
  bilibili.com Chrome tab** (``fetch(view?bvid=..., {credentials:'include'})``); calling
  ``x/web-interface/view`` or search APIs directly from this Mac returns 412 / -352
  (risk control). Save those rows as JSONL and pass them with ``--meta``.
* ``x/player/playurl?...&fnval=4048`` with ``Referer: <video url>`` works directly.
* The CDN (upos-*.bilivideo.com) rejects GETs without a ``Range`` header (567/403), so every
  audio request sends ``Range: bytes=N-`` (also used to resume partial files).

Meta JSONL row (one per video; multi-part videos list every page)::

    {"bvid": "BV1bBoTYJEVZ", "title": "...", "owner": "...", "duration": 1039,
     "pubdate": 1700000000, "pages": [{"cid": 29450503494, "page": 1, "part": "...", "duration": 1039}]}

Commands::

    download   -> <out>/audio/<bvid>[_pN].m4a
    transcribe -> <out>/transcripts/<id>.txt (one segment per line, no timestamps: the
                  file is the verbatim-grounding source for merge_knowledge_base.py),
                  <id>.segments.json (timestamps) and <id>.info.json (title / owner / url
                  so source_ref citations resolve)

Example::

    python3 pipelines/corpus/bilibili_audio_whisper.py download   --meta work/corpus/bilibili/meta.jsonl --out work/corpus/bilibili
    python3 pipelines/corpus/bilibili_audio_whisper.py transcribe --meta work/corpus/bilibili/meta.jsonl --out work/corpus/bilibili
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

UA = ("Mozilla/5.0 (Windows NT 6.1) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/99.0.4844.84 Safari/537.36")
PLAYURL = "https://api.bilibili.com/x/player/playurl?bvid={}&cid={}&qn=0&fnver=0&fnval=4048&fourk=1"


def load_meta(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def items(meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One item per (video, page); id = bvid or bvid_pN for multi-part videos."""
    out = []
    for m in meta:
        pages = m.get("pages") or [{"cid": m["cid"], "page": 1, "duration": m.get("duration")}]
        for p in pages:
            pid = m["bvid"] if len(pages) == 1 else f"{m['bvid']}_p{p['page']}"
            out.append({**m, "id": pid, "cid": p["cid"], "page": p["page"], "part": p.get("part"),
                        "page_duration": p.get("duration") or m.get("duration")})
    return out


def audio_urls(session: Any, bvid: str, cid: int) -> list[str]:
    r = session.get(PLAYURL.format(bvid, cid), timeout=20,
                    headers={"Referer": f"https://www.bilibili.com/video/{bvid}/"})
    j = r.json()
    if j.get("code") != 0:
        raise RuntimeError(f"playurl code={j.get('code')} {j.get('message')}")
    audio = sorted(((j.get("data") or {}).get("dash") or {}).get("audio") or [], key=lambda a: a["id"], reverse=True)
    if not audio:
        raise RuntimeError("no DASH audio stream")
    best = audio[0]
    return [best["baseUrl"]] + list(best.get("backupUrl") or best.get("backup_url") or [])


def download_one(session: Any, it: dict[str, Any], dst: Path, retries: int = 3) -> int:
    referer = f"https://www.bilibili.com/video/{it['bvid']}/"
    for url in audio_urls(session, it["bvid"], it["cid"]):
        for attempt in range(retries):
            have = dst.stat().st_size if dst.exists() else 0
            try:
                r = session.get(url, stream=True, timeout=60,
                                headers={"Referer": referer, "Range": f"bytes={have}-"})
                if r.status_code == 416:  # already complete
                    return have
                if r.status_code not in (200, 206):
                    time.sleep(2 * (attempt + 1))
                    continue
                with dst.open("ab" if (r.status_code == 206 and have) else "wb") as fh:
                    for chunk in r.iter_content(1 << 16):
                        fh.write(chunk)
                total = int((r.headers.get("Content-Range") or "/0").split("/")[-1] or 0)
                if not total or dst.stat().st_size >= total:
                    return dst.stat().st_size
            except Exception:  # noqa: BLE001  (CDN disconnects: resume with Range)
                time.sleep(3 * (attempt + 1))
    raise RuntimeError("all audio URLs failed (if 403 persists, ask for a VPN switch)")


def cmd_download(args: argparse.Namespace) -> int:
    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Cookie": "CURRENT_FNVAL=4048"})
    adir = args.out / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    log = []
    for it in items(load_meta(args.meta)):
        dst = adir / f"{it['id']}.m4a"
        if dst.exists() and dst.stat().st_size > 10_000 and not args.force:
            continue
        try:
            n = download_one(session, it, dst)
            log.append({"id": it["id"], "status": "ok", "bytes": n})
            print(f"ok   {it['id']}  {n / 1e6:.1f} MB  {it['title'][:40]}")
        except Exception as exc:  # noqa: BLE001
            log.append({"id": it["id"], "status": "failed", "error": str(exc)})
            print(f"FAIL {it['id']}  {exc}")
        time.sleep(args.sleep)
    (args.out / "download_log.jsonl").open("a", encoding="utf-8").write(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in log))
    return 0 if all(x["status"] == "ok" for x in log) else 1


def cmd_transcribe(args: argparse.Namespace) -> int:
    import mlx_whisper

    tdir = args.out / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in args.ids.split(",") if x.strip()}
    for it in items(load_meta(args.meta)):
        if only and it["id"] not in only:
            continue
        audio = args.out / "audio" / f"{it['id']}.m4a"
        txt = tdir / f"{it['id']}.txt"
        if not audio.exists() or (txt.exists() and not args.force):
            continue
        t0 = time.time()
        lang = None if args.language == "auto" else args.language
        res = mlx_whisper.transcribe(str(audio), path_or_hf_repo=args.model, language=lang,
                                     initial_prompt=args.initial_prompt if lang == "zh" else None,
                                     condition_on_previous_text=False, verbose=None)
        prompt = (args.initial_prompt or "").replace(" ", "")
        segs = []
        for sg in res.get("segments", []):
            text = sg.get("text", "").replace("\ufffd", "").strip()
            # whisper sometimes echoes the initial prompt as the first segment(s)
            if not text or (prompt and text.replace(" ", "") in prompt):
                continue
            segs.append({"start": round(sg["start"], 2), "end": round(sg["end"], 2), "text": text})
        # drop exact consecutive repeats (whisper loops on music / crowd noise)
        clean = [s for k, s in enumerate(segs) if k == 0 or s["text"] != segs[k - 1]["text"]]
        txt.write_text("\n".join(s["text"] for s in clean) + "\n", encoding="utf-8")
        (tdir / f"{it['id']}.segments.json").write_text(json.dumps(clean, ensure_ascii=False, indent=1), encoding="utf-8")
        url = f"https://www.bilibili.com/video/{it['bvid']}/" + (f"?p={it['page']}" if "_p" in it["id"] else "")
        (tdir / f"{it['id']}.info.json").write_text(json.dumps({
            "id": it["id"], "title": it["title"] + (f" / P{it['page']} {it.get('part') or ''}" if "_p" in it["id"] else ""),
            "channel": it.get("owner"), "uploader": it.get("owner"), "webpage_url": url,
            "duration": it.get("page_duration"), "upload_date": it.get("pubdate"),
            "subtitles": {}, "transcription": f"mlx-whisper {args.model} (language={res.get('language', args.language)})",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{it['id']}: {len(clean)} segments, {sum(len(s['text']) for s in clean)} chars, "
              f"{time.time() - t0:.0f}s  {it['title'][:40]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "transcribe"):
        sp = sub.add_parser(name)
        sp.add_argument("--meta", type=Path, required=True, help="JSONL of video metadata from the logged-in Chrome tab.")
        sp.add_argument("--out", type=Path, required=True, help="Work dir (e.g. work/corpus/bilibili; never committed).")
        sp.add_argument("--force", action="store_true")
    sub.choices["download"].add_argument("--sleep", type=float, default=1.0)
    sub.choices["transcribe"].add_argument("--ids", default="", help="Comma-separated subset of item ids.")
    t = sub.choices["transcribe"]
    t.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    t.add_argument("--language", default="zh", help="zh (default) | en | auto (detect; for English commentary)")
    t.add_argument("--initial-prompt", default="以下是普通话的羽毛球技术分析与比赛解说。")
    args = ap.parse_args(argv)
    return cmd_download(args) if args.cmd == "download" else cmd_transcribe(args)


if __name__ == "__main__":
    sys.exit(main())
