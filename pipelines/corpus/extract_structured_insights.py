#!/usr/bin/env python3
"""Extract structured badminton tactical/biomechanical insights from transcripts & papers.

Stdlib-only Python 3 CLI + Japanese/English prompt templates for `dexia2/badminton-analysis`.
Converts fetched subtitle files (.vtt/.srt), plain text transcripts, or paper abstracts
(.txt/.md/.json) into validated structured JSON insights with fields:
  - player
  - era
  - category
  - insight
  - evidence_quote
  - sim_parameter_hint

Supports OpenAI-compatible and Gemini API endpoints via environment variables, plus
`--dry-run` prompt-export mode for offline inspection or external batch execution.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

LOG = logging.getLogger("extract_structured_insights")

VALID_PLAYERS = ("lin_dan", "wang_shixian", "an_seyoung", "other")

VALID_ERAS = (
    "lin_dan_2008",
    "lin_dan_2012",
    "lin_dan_2016",
    "wang_shixian_2011",
    "wang_shixian_2014",
    "an_seyoung_2024",
    "an_seyoung_2026",
    "general",
)

ERA_MAPPING_NOTES = {
    "lin_dan_2008": "2004-2008_explosive_attack (Beijing 2008 peak: explosive jump smash, high tempo)",
    "lin_dan_2012": "2009-2013_allround_control (London 2012 peak: La-Diao + sudden gear-shift attack)",
    "lin_dan_2016": "2014-2019_economical_taiji (Rio 2016 / All England 2016: ultra-economical Taiji control)",
    "wang_shixian_2011": "2009-2011_breakout_world_no1 (2011 All England / World No.1: front-court touch & 4-corner control)",
    "wang_shixian_2014": "2014-2016_tactical_maturity (2014 All England: mature rally control, defense-to-counter)",
    "an_seyoung_2024": "2023-2024_defensive_control (2023 World / 2024 Paris gold: multi-shot rallies, low-energy coverage)",
    "an_seyoung_2026": "2025-2026_attacking_evolution (2025-2026 dominance: added power and deception to the defence)",
}

VALID_CATEGORIES = (
    "shot_distribution",
    "footwork_kinematics",
    "net_deception",
    "tactical_pattern",
    "defense_transition",
    "clutch_gear_shift",
    "matchup_dynamics",
    "biomechanics",
)

REQUIRED_INSIGHT_FIELDS = (
    "player",
    "era",
    "category",
    "insight",
    "evidence_quote",
    "sim_parameter_hint",
)

# ---------------------------------------------------------------------------
# Structured Prompt Templates (Japanese & English)
# ---------------------------------------------------------------------------

PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "ja": {
        "system": (
            "あなたはバドミントン戦術・バイオメカニクス研究アシスタントです。"
            "入力された試合解説字幕（VTT/SRT由来テキスト）または学術論文アブストラクトから、"
            "3Dバドミントン戦術シミュレータ（ShuttleSet-3D / CoachAI+ 時代条件付き方策）の"
            "パラメータ設計に資する構造化インサイトのみを厳密なJSON配列で抽出してください。\n\n"
            "【出力スキーマ（JSONオブジェクトの配列）】\n"
            "各要素は必ず以下の6キーを持つこと:\n"
            '  - "player": "lin_dan" | "wang_shixian" | "an_seyoung" | "other"\n'
            '  - "era": "lin_dan_2008" | "lin_dan_2012" | "lin_dan_2016" | '
            '"wang_shixian_2011" | "wang_shixian_2014" | "an_seyoung_2024" | "an_seyoung_2026" | "general"\n'
            '  - "category": "shot_distribution" | "footwork_kinematics" | "net_deception" | '
            '"tactical_pattern" | "defense_transition" | "clutch_gear_shift" | '
            '"matchup_dynamics" | "biomechanics"\n'
            '  - "insight": 戦術・動作の本質を1〜2文で簡潔に記述（日本語）\n'
            '  - "evidence_quote": 入力テキスト内の該当する原文引用（改変せず抜粋）\n'
            '  - "sim_parameter_hint": シミュレータ／時代別事前分布への反映ヒント '
            '（例: {"parameter": "hold_duration_ms", "direction": "increase", "notes": "ネット前の停頓が長い"}）\n\n'
            "【時代ID対応表】\n"
            "- lin_dan_2008: 2004-2008 暴力美学・爆発的攻撃期\n"
            "- lin_dan_2012: 2009-2013 拉吊突撃・オールラウンド緩急支配期\n"
            "- lin_dan_2016: 2014-2019 超省エネ・拉吊太極コントロール期\n"
            "- wang_shixian_2011: 2009-2011 ブレイクアウト＆世界1位期\n"
            "- wang_shixian_2014: 2014-2016 戦術的成熟＆全英制覇期\n"
            "- an_seyoung_2024: 2023-2024 多球ラリー・省エネ守備支配期（世界選手権・パリ五輪制覇）\n"
            "- an_seyoung_2026: 2025-2026 攻撃進化期（パワー・ディセプションの上積み）\n\n"
            "【厳守事項】\n"
            "1. 入力テキストに根拠がない推測や創作は絶対に含めないこと。\n"
            "2. 該当する戦術・動作インサイトが無い場合は空配列 `[]` のみを返すこと。\n"
            "3. JSON以外の説明文・Markdownコードフェンスは出力しないこと。"
        ),
        "user": (
            "以下のソーステキストから構造化インサイトを抽出してください。\n"
            "メタデータヒント: player={player_hint}, era={era_hint}, source={source_name}, chunk={chunk_index}/{chunk_total}\n\n"
            "--- SOURCE TEXT START ---\n"
            "{text}\n"
            "--- SOURCE TEXT END ---"
        ),
    },
    "en": {
        "system": (
            "You are a badminton tactics and biomechanics research assistant. "
            "From the provided match commentary transcript or academic paper abstract, extract "
            "only grounded, actionable insights useful for parameterizing a 3D badminton tactical "
            "simulator (ShuttleSet-3D / CoachAI+ era-conditioned policies). Return a strict JSON array.\n\n"
            "Required keys for EVERY object in the JSON array:\n"
            '  - "player": "lin_dan" | "wang_shixian" | "an_seyoung" | "other"\n'
            '  - "era": "lin_dan_2008" | "lin_dan_2012" | "lin_dan_2016" | '
            '"wang_shixian_2011" | "wang_shixian_2014" | "an_seyoung_2024" | "an_seyoung_2026" | "general"\n'
            '  - "category": "shot_distribution" | "footwork_kinematics" | "net_deception" | '
            '"tactical_pattern" | "defense_transition" | "clutch_gear_shift" | '
            '"matchup_dynamics" | "biomechanics"\n'
            '  - "insight": 1-2 concise sentences summarizing the tactical or biomechanical finding.\n'
            '  - "evidence_quote": Verbatim substring quoted directly from the source text.\n'
            '  - "sim_parameter_hint": Mapping hint for simulator / era prior parameters '
            '(e.g. {"parameter": "distance_per_shot_m", "direction": "decrease", "notes": "minimal steps in 2016"}).\n\n'
            "Era Policy ID Reference:\n"
            "- lin_dan_2008: 2004-2008_explosive_attack (explosive jump smash, fast tempo)\n"
            "- lin_dan_2012: 2009-2013_allround_control (La-Diao + clutch gear shift)\n"
            "- lin_dan_2016: 2014-2019_economical_taiji (ultra-economical Taiji control)\n"
            "- wang_shixian_2011: 2009-2011_breakout_world_no1 (front-court touch & 4-corner control)\n"
            "- wang_shixian_2014: 2014-2016_tactical_maturity (mature rally control & defense-to-counter)\n"
            "- an_seyoung_2024: 2023-2024_defensive_control (multi-shot rallies, low-energy court coverage)\n"
            "- an_seyoung_2026: 2025-2026_attacking_evolution (added power and deception)\n\n"
            "Rules:\n"
            "1. Never fabricate facts not supported by the source text.\n"
            "2. If no relevant insight exists in this chunk, return `[]`.\n"
            "3. Output raw JSON only with no markdown fences or extra commentary."
        ),
        "user": (
            "Extract structured badminton insights from the following source text.\n"
            "Metadata hints: player={player_hint}, era={era_hint}, source={source_name}, chunk={chunk_index}/{chunk_total}\n\n"
            "--- SOURCE TEXT START ---\n"
            "{text}\n"
            "--- SOURCE TEXT END ---"
        ),
    },
}


# ---------------------------------------------------------------------------
# Text Cleaning & Chunking
# ---------------------------------------------------------------------------

_VTT_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3}.*$")
_TAG_RE = re.compile(r"<[^>]+>")


def clean_subtitle_text(raw: str) -> str:
    """Strip VTT/SRT headers, cue indices, timestamps, HTML tags, and adjacent duplicates."""
    lines: list[str] = []
    prev = ""
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.upper().startswith(("WEBVTT", "KIND:", "LANGUAGE:", "NOTE")):
            continue
        if s.isdigit():
            continue
        if _VTT_TIME_RE.match(s):
            continue
        s = _TAG_RE.sub("", s).strip()
        if not s or s == prev:
            continue
        lines.append(s)
        prev = s
    return "\n".join(lines)


def load_source_text(path: Path) -> str:
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".vtt", ".srt"}:
        return clean_subtitle_text(raw)
    if suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if isinstance(data, dict):
            parts = []
            for key in ("title", "abstract", "description", "transcript", "text", "body"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(f"{key.upper()}: {val.strip()}")
            if parts:
                return "\n\n".join(parts)
        return json.dumps(data, ensure_ascii=False, indent=2)
    return raw.strip()


def chunk_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    step = max(1, max_chars - max(0, overlap))
    while start < len(text):
        end = min(len(text), start + max_chars)
        # Prefer splitting on a newline near the end of the window.
        if end < len(text):
            nl = text.rfind("\n", start + step // 2, end)
            if nl > start:
                end = nl
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - max(0, overlap))
    return chunks


def render_prompt(
    lang: str,
    text: str,
    *,
    player_hint: str,
    era_hint: str,
    source_name: str,
    chunk_index: int,
    chunk_total: int,
) -> tuple[str, str]:
    tpl = PROMPT_TEMPLATES[lang]
    system_prompt = tpl["system"]
    user_prompt = tpl["user"].format(
        player_hint=player_hint,
        era_hint=era_hint,
        source_name=source_name,
        chunk_index=chunk_index,
        chunk_total=chunk_total,
        text=text,
    )
    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# LLM API Clients (Stdlib urllib only)
# ---------------------------------------------------------------------------

def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:500]}") from exc


def call_openai_compatible(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    timeout: int,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    data = _http_post_json(url, headers, payload, timeout=timeout)
    return data["choices"][0]["message"]["content"]


def call_gemini_api(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    timeout: int,
) -> str:
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    data = _http_post_json(url, headers, payload, timeout=timeout)
    candidates = data.get("candidates") or []
    if not candidates:
        return "[]"
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts)


def parse_json_array_response(raw_text: str) -> list[dict[str, Any]]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict) and "insights" in parsed and isinstance(parsed["insights"], list):
        return parsed["insights"]
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array from model, got {type(parsed).__name__}")
    return parsed


def validate_and_normalize_insight(
    item: dict[str, Any],
    *,
    source_name: str,
    chunk_index: int,
) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    missing = [k for k in REQUIRED_INSIGHT_FIELDS if k not in item]
    if missing:
        LOG.warning("Dropping malformed insight missing keys %s", missing)
        return None
    player = str(item["player"]).strip()
    era = str(item["era"]).strip()
    category = str(item["category"]).strip()
    if player not in VALID_PLAYERS:
        player = "other"
    if era not in VALID_ERAS:
        era = "general"
    if category not in VALID_CATEGORIES:
        category = "tactical_pattern"
    return {
        "player": player,
        "era": era,
        "category": category,
        "insight": str(item["insight"]).strip(),
        "evidence_quote": str(item["evidence_quote"]).strip(),
        "sim_parameter_hint": item["sim_parameter_hint"],
        "source_file": source_name,
        "chunk_index": chunk_index,
    }


def collect_input_files(inputs: list[Path]) -> list[Path]:
    supported_exts = {".vtt", ".srt", ".txt", ".md", ".json"}
    files: list[Path] = []
    for p in inputs:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in supported_exts and not child.name.endswith(".info.json"):
                    files.append(child)
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="extract_structured_insights.py",
        description=(
            "Convert fetched transcripts (.vtt/.srt/.txt) and paper abstracts (.md/.txt/.json) "
            "into structured badminton JSON insights via OpenAI-compatible or Gemini APIs, "
            "or export rendered prompts in --dry-run mode."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Input file or directory of transcripts/abstracts (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (.jsonl or .json). If omitted, prints to stdout.",
    )
    parser.add_argument(
        "--lang",
        choices=("ja", "en"),
        default="ja",
        help="Prompt template language (default: ja).",
    )
    parser.add_argument(
        "--player-hint",
        choices=VALID_PLAYERS,
        default="lin_dan",
        help="Player metadata hint passed to prompt (default: lin_dan).",
    )
    parser.add_argument(
        "--era-hint",
        choices=VALID_ERAS,
        default="general",
        help="Era policy ID hint passed to prompt (default: general).",
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "gemini"),
        default="gemini",
        help="LLM API provider (default: gemini). Ignored in --dry-run mode.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model override (defaults to GEMINI_MODEL/gemini-2.5-flash or OPENAI_MODEL/gpt-4o-mini).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1).",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=6000,
        help="Maximum characters per prompt chunk (default: 6000).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=400,
        help="Character overlap between consecutive chunks (default: 400).",
    )
    parser.add_argument(
        "--sleep-interval",
        type=float,
        default=1.0,
        help="Seconds to sleep between API calls (default: 1.0).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=90,
        help="HTTP request timeout in seconds (default: 90).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Export rendered prompts without calling any LLM API.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def write_records(records: list[dict[str, Any]], output_path: Path | None) -> None:
    if output_path is None:
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".jsonl":
        with output_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    else:
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    files = collect_input_files(args.input)
    if not files:
        LOG.error("No supported input files found under: %s", [str(p) for p in args.input])
        return 2

    api_key = ""
    base_url = ""
    model = args.model
    if not args.dry_run:
        if args.provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
            model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
            if not api_key:
                LOG.error("OPENAI_API_KEY is not set (set it or pass --dry-run).")
                return 2
        else:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            base_url = os.environ.get(
                "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
            ).strip()
            model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
            if not api_key:
                LOG.error("GEMINI_API_KEY is not set (set it or pass --dry-run).")
                return 2

    exported_prompts: list[dict[str, Any]] = []
    extracted_insights: list[dict[str, Any]] = []
    errors = 0

    for file_path in files:
        text = load_source_text(file_path)
        if not text:
            LOG.warning("Skipping empty file: %s", file_path)
            continue
        chunks = chunk_text(text, max_chars=args.chunk_chars, overlap=args.chunk_overlap)
        LOG.info("Processing %s (%d chunk(s))", file_path, len(chunks))

        for idx, chunk in enumerate(chunks, start=1):
            sys_prompt, usr_prompt = render_prompt(
                args.lang,
                chunk,
                player_hint=args.player_hint,
                era_hint=args.era_hint,
                source_name=file_path.name,
                chunk_index=idx,
                chunk_total=len(chunks),
            )
            if args.dry_run:
                exported_prompts.append(
                    {
                        "source_file": str(file_path),
                        "chunk_index": idx,
                        "chunk_total": len(chunks),
                        "lang": args.lang,
                        "player_hint": args.player_hint,
                        "era_hint": args.era_hint,
                        "system_prompt": sys_prompt,
                        "user_prompt": usr_prompt,
                    }
                )
                continue

            try:
                if args.provider == "openai":
                    raw_resp = call_openai_compatible(
                        sys_prompt,
                        usr_prompt,
                        model=model or "gpt-4o-mini",
                        api_key=api_key,
                        base_url=base_url,
                        temperature=args.temperature,
                        timeout=args.timeout_sec,
                    )
                else:
                    raw_resp = call_gemini_api(
                        sys_prompt,
                        usr_prompt,
                        model=model or "gemini-2.5-flash",
                        api_key=api_key,
                        base_url=base_url,
                        temperature=args.temperature,
                        timeout=args.timeout_sec,
                    )
                raw_items = parse_json_array_response(raw_resp)
                for item in raw_items:
                    norm = validate_and_normalize_insight(item, source_name=file_path.name, chunk_index=idx)
                    if norm is not None:
                        extracted_insights.append(norm)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                LOG.error("Extraction failed for %s chunk %d: %s", file_path.name, idx, exc)

            if args.sleep_interval > 0:
                time.sleep(args.sleep_interval)

    if args.dry_run:
        write_records(exported_prompts, args.output)
        LOG.info("Dry-run exported %d prompt(s).", len(exported_prompts))
        return 0

    write_records(extracted_insights, args.output)
    LOG.info("Extracted %d validated insight(s) with %d error(s).", len(extracted_insights), errors)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
