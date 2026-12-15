#!/usr/bin/env python3
"""Validate, ground-check, de-duplicate and merge extracted insights into players/*/knowledge_base.jsonl.

Takes candidate insights produced by ``extract_structured_insights.py`` (or any
LLM run that follows the same prompt schema) and:

1. Validates the schema (required keys + enums shared with extract_structured_insights.py).
2. Grounding check: ``evidence_quote`` must occur verbatim (whitespace-normalised)
   in the cleaned source text it claims to come from (``source_file`` resolved
   under ``--source-root``). Ungrounded candidates are rejected.
3. Resolves ``source_file`` into a human-readable ``source_ref`` (video title +
   URL from the yt-dlp ``.info.json`` next to the subtitle file).
4. De-duplicates against the existing knowledge base and within the batch
   (same evidence quote, or near-identical insight text by difflib ratio).
5. Appends accepted entries to ``players/<player>/knowledge_base.jsonl`` and
   writes a JSON report. ``--dry-run`` writes nothing but the report.

``--validate-only`` just checks that every existing KB line parses and conforms.

Stdlib only. Example::

    python3 pipelines/corpus/merge_knowledge_base.py \\
        --candidates work/corpus/insights/candidates.jsonl \\
        --source-root work/corpus/raw \\
        --report work/corpus/merge_report.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_structured_insights import (  # noqa: E402
    VALID_CATEGORIES,
    VALID_ERAS,
    VALID_PLAYERS,
    load_source_text,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_KEYS = ("player", "era", "category", "insight", "evidence_quote", "source_ref", "sim_parameter_hint")
PLAYER_ERA_PREFIX = {"lin_dan": "lin_dan_", "wang_shixian": "wang_shixian_", "an_seyoung": "an_seyoung_"}
DUP_RATIO = 0.82


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[\s　]+", " ", s)
    return re.sub(r"[「」『』\"'“”‘’.,，。、!?！？:：;；()（）\[\]【】…-]", "", s).strip()


def validate_entry(e: dict[str, Any], *, require_source_ref: bool) -> list[str]:
    errs: list[str] = []
    keys = KB_KEYS if require_source_ref else tuple(k for k in KB_KEYS if k != "source_ref")
    for k in keys:
        if k not in e:
            errs.append(f"missing:{k}")
    if errs:
        return errs
    if e["player"] not in VALID_PLAYERS or e["player"] == "other":
        errs.append(f"player:{e['player']}")
    if e["era"] not in VALID_ERAS:
        errs.append(f"era:{e['era']}")
    elif e["era"] != "general" and not e["era"].startswith(PLAYER_ERA_PREFIX.get(e["player"], "?")):
        errs.append(f"era_player_mismatch:{e['era']}")
    if e["category"] not in VALID_CATEGORIES:
        errs.append(f"category:{e['category']}")
    for k in ("insight", "evidence_quote"):
        if not isinstance(e.get(k), str) or len(e[k].strip()) < 8:
            errs.append(f"too_short:{k}")
    hint = e.get("sim_parameter_hint")
    if not isinstance(hint, dict) or not hint.get("parameter"):
        errs.append("sim_parameter_hint:not_object_with_parameter")
    return errs


def validate_kb_file(path: Path) -> dict[str, Any]:
    bad: list[str] = []
    n = 0
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        n += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            bad.append(f"{ln}:json:{exc}")
            continue
        errs = validate_entry(obj, require_source_ref=True)
        if errs:
            bad.append(f"{ln}:{','.join(errs)}")
    return {"file": str(path), "entries": n, "invalid": bad}


def load_jsonl_or_json(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


class SourceIndex:
    """Resolve candidate ``source_file`` names to cleaned text + a citation string."""

    def __init__(self, roots: list[Path]):
        self.by_name: dict[str, Path] = {}
        for root in roots:
            if root.is_file():
                self.by_name.setdefault(root.name, root)
                continue
            for p in root.rglob("*"):
                if p.is_file() and not p.name.endswith(".info.json"):
                    self.by_name.setdefault(p.name, p)
        self._text_cache: dict[str, str] = {}

    def resolve(self, source_file: str) -> Path | None:
        p = Path(source_file)
        if p.exists():
            return p
        return self.by_name.get(p.name)

    def text(self, path: Path) -> str:
        key = str(path)
        if key not in self._text_cache:
            self._text_cache[key] = norm_text(load_source_text(path).replace("\n", " "))
        return self._text_cache[key]

    @staticmethod
    def citation(path: Path) -> str:
        vid = path.name.split(".")[0]
        info = path.with_name(f"{vid}.info.json")
        if info.exists():
            try:
                d = json.loads(info.read_text(encoding="utf-8"))
                url = d.get("webpage_url") or ""
                if d.get("transcription"):  # e.g. Bilibili audio transcribed with mlx-whisper
                    return f"{d.get('title', vid)} ({d.get('channel') or d.get('uploader') or '?'}, {url}; {d['transcription']})"
                lang = path.suffixes[-2].lstrip(".") if len(path.suffixes) >= 2 else ""
                auto = " 自動字幕" if lang and lang not in (d.get("subtitles") or {}) else " 字幕"
                return f"{d.get('title', vid)} ({d.get('channel') or d.get('uploader') or '?'}, {url};{auto}[{lang}])"
            except (OSError, ValueError):
                pass
        return path.name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, action="append", default=[], help="Candidate insights (.jsonl/.json), repeatable.")
    ap.add_argument("--source-root", type=Path, action="append", default=[], help="Dir(s)/file(s) holding the source transcripts/abstracts.")
    ap.add_argument("--kb-dir", type=Path, default=REPO_ROOT / "players", help="players/ directory (default: repo players/).")
    ap.add_argument("--report", type=Path, default=None, help="Write JSON merge report here.")
    ap.add_argument("--no-grounding", action="store_true", help="Skip the verbatim evidence_quote check (not recommended).")
    ap.add_argument("--dry-run", action="store_true", help="Do not modify knowledge_base.jsonl files.")
    ap.add_argument("--validate-only", action="store_true", help="Only validate existing KB files.")
    args = ap.parse_args(argv)

    kb_files = {p.parent.name: p for p in sorted(args.kb_dir.glob("*/knowledge_base.jsonl"))}
    if args.validate_only:
        results = [validate_kb_file(p) for p in kb_files.values()]
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(not r["invalid"] for r in results) else 1

    if not args.candidates:
        ap.error("--candidates is required unless --validate-only")

    existing: dict[str, list[dict[str, Any]]] = {}
    for player, p in kb_files.items():
        existing[player] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    index = SourceIndex(args.source_root)
    accepted: dict[str, list[dict[str, Any]]] = {p: [] for p in kb_files}
    rejected: list[dict[str, Any]] = []

    def is_dup(entry: dict[str, Any], pool: list[dict[str, Any]]) -> str | None:
        q, ins = norm_text(entry["evidence_quote"]), norm_text(entry["insight"])
        for other in pool:
            oq, oi = norm_text(other.get("evidence_quote", "")), norm_text(other.get("insight", ""))
            if q and (q == oq or (len(q) > 20 and (q in oq or oq in q))):
                return "duplicate_evidence_quote"
            if difflib.SequenceMatcher(None, ins, oi).ratio() >= DUP_RATIO:
                return "near_duplicate_insight"
        return None

    candidates: list[dict[str, Any]] = []
    for cpath in args.candidates:
        candidates.extend(load_jsonl_or_json(cpath))

    for raw in candidates:
        cand = dict(raw)
        reasons = validate_entry(cand, require_source_ref=False)
        src_path = index.resolve(str(cand.get("source_file", ""))) if cand.get("source_file") else None
        if not reasons and not args.no_grounding:
            if src_path is None:
                reasons.append("source_not_found")
            elif norm_text(cand["evidence_quote"]) not in index.text(src_path):
                reasons.append("evidence_quote_not_verbatim_in_source")
        player = cand.get("player")
        if not reasons and player not in kb_files:
            reasons.append(f"no_kb_for_player:{player}")
        if not reasons:
            dup = is_dup(cand, existing[player] + accepted[player])
            if dup:
                reasons.append(dup)
        if reasons:
            rejected.append({"reasons": reasons, "candidate": raw})
            continue
        source_ref = cand.get("source_ref") or (SourceIndex.citation(src_path) if src_path else "")
        accepted[player].append({
            "player": player,
            "era": cand["era"],
            "category": cand["category"],
            "insight": cand["insight"].strip(),
            "evidence_quote": cand["evidence_quote"].strip(),
            "source_ref": source_ref,
            "sim_parameter_hint": cand["sim_parameter_hint"],
        })

    if not args.dry_run:
        for player, rows in accepted.items():
            if rows:
                with kb_files[player].open("a", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    post = [validate_kb_file(p) for p in kb_files.values()] if not args.dry_run else []
    report = {
        "dry_run": args.dry_run,
        "candidates": len(candidates),
        "accepted": {p: len(v) for p, v in accepted.items()},
        "rejected": len(rejected),
        "kb_before": {p: len(v) for p, v in existing.items()},
        "kb_after_validation": post,
        "accepted_entries": accepted,
        "rejected_entries": rejected,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("dry_run", "candidates", "accepted", "rejected", "kb_before")}, ensure_ascii=False))
    if post and any(r["invalid"] for r in post):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
