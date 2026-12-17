#!/usr/bin/env python3
"""Build the Clip Studio index: virtual playlists over the original match MP4s.

Clips are never cut out of the video. Each clip is just ``video_path`` plus a
``start_sec``..``end_sec`` window, so the viewer (``sim/viewer/clip_studio.html``)
can filter, chain and slow-play them straight from the source file.

Two kinds of clip are written:

* ``shot``  -- one per Stage 4 shot record, ``impact - pre`` .. ``impact + post``
* ``rally`` -- one per segmented rally (``work/rallies/<match>_rallies.json``)

Inputs per match (auto-discovered under ``work/``):

* ``work/stage4/<match>/<stage4-subdir>/shuttleset_3d.jsonl``  shot records
* ``work/rallies/<match>_rallies.json``                       rally windows + video
* ``work/form_clips/<match>/form_clips_manifest.json``        (optional) GVHMR clips
* ``work/avatar_lhmpp/web/manifest.json``                     (optional) avatar clips

Videos without Stage 4 data (e.g. ``work/raw_videos/WSX-2015-JO-SF.mp4``) are listed
in ``videos`` too (``analyzed: false``), so clips can be registered on them by hand:
either from the viewer (stored in ``work/clip_studio/annotations.json`` -> ``manual_clips``)
or with ``--manual-clips FILE`` (a JSON list, merged here with ``source: "manual"``).
Every clip, automatic or manual, uses the same fields; manual ones may leave the
metadata empty.

Output: ``work/clip_studio/clip_index.json`` (never committed).

Usage::

    python3 pipelines/cv/scripts/build_clip_index.py
    python3 pipelines/cv/scripts/build_clip_index.py --match LD_2012_OG_F --pre 1.5 --post 1.2
    python3 pipelines/cv/scripts/build_clip_index.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "clip-index-v1"
KINDS = ("shot", "rally")
SOURCES = ("stage4", "manual")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
VIDEO_EXTS = (".mp4", ".m4v", ".webm", ".mov")

# Stage 4 stroke_type -> viewer stroke group (one group per "集")
STROKE_GROUPS = {
    "smash": ("smash", "スマッシュ"),
    "drop": ("cut_drop", "カット・ドロップ"),
    "clear": ("clear", "クリア"),
    "lob": ("lob", "ロブ"),
    "net_shot": ("net", "ネット"),
    "push": ("push", "プッシュ"),
    "drive": ("drive", "ドライブ"),
    "short_service": ("serve", "サーブ"),
    "long_service": ("serve", "サーブ"),
}
GROUP_LABELS = {
    "smash": "スマッシュ", "cut_drop": "カット／ドロップ", "clear": "クリア", "lob": "ロブ",
    "net": "ヘアピン／ネット", "block": "ショートレシーブ／ブロック", "push": "プッシュ", "drive": "ドライブ",
    "serve": "サーブ", "unknown": "不明",
}
STROKE_LABELS = {
    "smash": "スマッシュ", "drop": "ドロップ／カット", "clear": "クリア", "lob": "ロブ",
    "net_shot": "ネットショット", "push": "プッシュ", "drive": "ドライブ",
    "short_service": "ショートサーブ", "long_service": "ロングサーブ", "unknown": "不明",
}
# ---- MECE collections: every shot has exactly one stroke_class (sub-type of its stroke_group), and
# every facet below assigns every shot exactly one value (including "unknown" when data is missing).
STROKE_CLASSES = [  # (class, group, label) in display order
    ("short_serve", "serve", "ショートサーブ"), ("long_serve", "serve", "ロングサーブ"),
    ("jump_smash", "smash", "ジャンピングスマッシュ"), ("smash", "smash", "スマッシュ（ジャンプなし）"),
    ("cut_drop", "cut_drop", "カット／ドロップ"),
    # one clear class: in these finals clears form a single tempo population (next shot 0.7-1.6 s), so any
    # high / attacking split by the (noisy) apex estimate was arbitrary
    ("clear", "clear", "クリア"),
    ("hairpin", "net", "ヘアピン（ネット前の柔らかい球）"), ("net_kill", "net", "ネット前の押し込み（下向き）"),
    ("block", "block", "ショートレシーブ／ブロック"),
    ("net_lift", "lob", "ネット前からのロブ"), ("defensive_lob", "lob", "強打を高く返すロブ"),
    ("lob_other", "lob", "その他のロブ（中盤から）"),
    ("drive", "drive", "ドライブ"),
    ("unknown", "unknown", "不明"),
]
STROKE_CLASS_LABELS = {k: ja for k, _, ja in STROKE_CLASSES}
FACETS = {  # facet -> (title, [(value, label)]) ; values are exhaustive and mutually exclusive
    "zone": ("打者の位置", [("front", "前衛（ネットから 3 m 未満）"), ("mid", "中盤（3〜4.5 m）"),
                            ("rear", "後衛（4.5 m 以上）"), ("unknown", "不明")]),
    "contact": ("打点の高さ", [("high", "高い（1.9 m 以上）"), ("mid", "中（1.0〜1.9 m）"),
                              ("low", "低い（1.0 m 未満）"), ("unknown", "不明")]),
    "side": ("打った側", [("fore", "フォア側"), ("back", "バック側（ラウンド含む）"), ("body", "体の正面"), ("unknown", "不明")]),
    "course": ("コース", [("straight", "ストレート"), ("center", "中間"), ("cross", "クロス"), ("unknown", "不明")]),
    "phase": ("ラリー内の局面", [("first", "1 打目"), ("second", "2 打目（レシーブ）"), ("rally", "ラリー中"),
                                 ("last", "最後の一打")]),
    "incoming": ("受けた球", [("none", "なし（1 打目）"), ("serve", "サーブ"), ("smash", "スマッシュ"),
                               ("cut_drop", "カット／ドロップ"), ("clear", "クリア"), ("lob", "ロブ"),
                               ("net", "ヘアピン／ネット"), ("block", "ショートレシーブ"), ("drive", "ドライブ"),
                               ("unknown", "不明")]),
}
# Rally length by duration: Stage 4 misses many hits inside long rallies (e.g. 2 detected in an 18 s rally),
# so the detected shot count under-states length. ~1 shot per second, rally window starts near the serve.
RALLY_SHORT_SEC, RALLY_LONG_SEC = 5.0, 11.0
RALLY_CLASSES = [("short", "短いラリー（5 秒以下・約 4 打まで）"), ("medium", "中くらい（5〜11 秒・約 5〜10 打）"),
                 ("long", "長いラリー（11 秒超・約 11 打以上）")]
RALLY_FACETS = {
    "best": ("ハイライト", [("best", "ベストラリー（上位）"), ("other", "その他")]),
    "finish": ("最後の一打", [(g, GROUP_LABELS.get(g, g)) for g in
                              ("smash", "cut_drop", "clear", "lob", "net", "block", "drive", "serve", "unknown")]),
}
# Racket hand (court x grows to the image right; the near player faces away from the camera).
HANDEDNESS = {"lin_dan": "left", "lee_chong_wei": "right", "chen_long": "right", "viktor_axelsen": "right",
              "wang_shixian": "right", "li_xuerui": "right",
              "an_seyoung": "right", "he_bingjiao": "left", "nozomi_okuhara": "right", "akane_yamaguchi": "right",
              "saina_nehwal": "right", "wang_zhiyi": "right", "tai_tzu_ying": "right"}
# Add a player to HANDEDNESS and PLAYER_LABELS when a video with them is ingested.
SIDE_MARGIN_M = 0.25      # contact this far to one side of the body counts as fore / back side
COURSE_STRAIGHT_M = 0.9   # lateral travel below this -> straight
COURSE_CROSS_M = 1.5      # crossing the centre line with at least this lateral travel -> cross


def stroke_class(g: str, st: str, jump: bool, m: dict, incoming_group: str | None, reason: str) -> str:
    if g == "serve":
        if st == "long_service":
            return "long_serve"
        if st == "short_service":
            return "short_serve"
        ld = m.get("landing_net_dist_m")
        return "long_serve" if (ld is not None and ld >= 3.6) or (m.get("apex_height_m") or 0) >= 3.0 else "short_serve"
    if g == "smash":
        return "jump_smash" if jump else "smash"
    if g == "net":
        ang = m.get("launch_angle_deg")
        return "net_kill" if ang is not None and ang <= -5 else "hairpin"
    if g == "lob":
        pd = m.get("player_net_dist_m")
        if reason == "net_lift" or (pd is not None and pd < REFINE["player_at_net_m"]):
            return "net_lift"
        if incoming_group in ("smash", "drive", "push") or reason == "long_return":
            return "defensive_lob"
        return "lob_other"
    return g if g in STROKE_CLASS_LABELS else "unknown"


def shot_facets(rec: dict, m: dict, ctx: dict, incoming_group: str | None) -> dict:
    pd, hz = m.get("player_net_dist_m"), m.get("hit_height_m")
    zone = ("unknown" if pd is None else "front" if pd < REFINE["player_at_net_m"] else
            "mid" if pd < REFINE["rear_m"] else "rear")
    contact = "unknown" if hz is None else "high" if hz >= 1.9 else "mid" if hz >= 1.0 else "low"
    side = "unknown"
    com = (rec.get("player_kinematics_3d") or {}).get("com_pos_3d")
    hit, land = m.get("hit_pos_3d"), m.get("landing_pos_3d")
    hand = HANDEDNESS.get(rec.get("player_id"))
    if com and hit and hand and rec.get("player_side") in ("near", "far"):
        off = (hit[0] - com[0]) * (1 if rec["player_side"] == "near" else -1) * (1 if hand == "right" else -1)
        side = "fore" if off >= SIDE_MARGIN_M else "back" if off <= -SIDE_MARGIN_M else "body"
    course = "unknown"
    if hit and land:
        dx = land[0] - hit[0]
        course = ("straight" if abs(dx) < COURSE_STRAIGHT_M else
                  "cross" if hit[0] * land[0] < 0 and abs(dx) >= COURSE_CROSS_M else "center")
    phase = ("first" if ctx["shot_index"] == 1 else "second" if ctx["shot_index"] == 2 else
             "last" if ctx["is_rally_last"] else "rally")
    inc = incoming_group if incoming_group in dict(FACETS["incoming"][1]) else ("none" if incoming_group is None else "unknown")
    return {"zone": zone, "contact": contact, "side": side, "course": course, "phase": phase, "incoming": inc}


PLAYER_LABELS = {
    "lin_dan": "林丹", "lee_chong_wei": "李宗偉", "chen_long": "諶龍", "viktor_axelsen": "アクセルセン",
    "wang_shixian": "王適嫻", "li_xuerui": "李雪芮",
    "an_seyoung": "安洗瑩", "he_bingjiao": "何冰嬌", "nozomi_okuhara": "奥原希望", "akane_yamaguchi": "山口茜",
    "saina_nehwal": "サイナ・ネワール", "wang_zhiyi": "王祉怡", "tai_tzu_ying": "戴資穎",
}


def stroke_group(stroke_type: str | None) -> str:
    return STROKE_GROUPS.get(stroke_type or "", ("unknown", ""))[0]


# Short-return refinement (Stage 4 labels come from shuttle kinematics alone; its "drop" also catches
# net play and blocks when the contact point is estimated high). Distances are |y| from the net (m).
REFINE = {
    "short_landing_m": 3.3,       # a return that lands this close to the net counts as "short"
    "soft_speed_kmh": 110.0,      # drive/unknown candidates must be slower than this
    "player_at_net_m": 3.0,       # hitter's centre of mass closer than this -> net play
    "contact_near_net_m": 2.6,    # contact this close to the net ...
    "player_near_net_m": 3.8,     # ... with the hitter not further back than this -> net play
    "net_reply_m": 3.8,           # replying to a net shot from this close -> net play
    "overhead_m": 1.9,            # contact height for an overhead (cut / drop)
    "hard_speed_kmh": 140.0,      # incoming shot at least this fast ...
    "hard_angle_deg": 12.0,       # ... and this flat or steeper (or a smash) -> "hard" incoming
    "fast_drop_kmh": 250.0,       # Stage 4 "drop" this fast and not rising -> really a smash
    "lob_apex_m": 3.5,            # a short-return candidate that climbs this high ...
    "lob_flight_ms": 1300.0,      # ... and stays up this long (rising) -> really a lob / lift
    "lob_angle_deg": 15.0,
    "serve_still_m": 0.4,         # first shot of a rally, hitter moved less than this in the 0.6 s before ...
    "serve_contact_m": 1.4,       # ... contact at or below this height, rising -> a serve Stage 4 missed
    "opp_back_m": 0.4,            # opponent moves this much further from the net within 0.9 s -> a long ball
    "opp_fwd_m": 0.3,             # a block / short receive must pull the opponent at least this much forward
    "rear_m": 4.5,                # overhead contact this far back is a cut / drop even after a fast shot
    "clear_min_angle_deg": 3.0,   # a Stage 4 "clear" launched flatter than this is not a clear ...
    "flat_smash_angle_deg": -2.0, # ... it is a smash when this steep (or steeper) and fast,
    "flat_smash_kmh": 250.0,      #     otherwise an overhead drive
    "overhead_attack_max_angle_deg": 6.0,  # overhead reply to a high ball, launched flatter than this -> attack
}
HARD_FROM = ("drive", "push", "unknown")  # flat shots that count as "hard" when fast (plus smashes)
SERVES = ("short_service", "long_service")


def _speed_kmh(rec: dict | None):
    v = ((rec or {}).get("shuttle_physics_3d") or {}).get("init_speed_mps")
    return None if v is None else float(v) * 3.6


def incoming_info(prev: dict | None) -> dict:
    """The opponent's previous shot (the one being returned)."""
    if not prev:
        return {"stroke_type": None, "speed_kmh": None, "angle_deg": None, "is_hard": False}
    st = prev.get("stroke_type")
    sp = _speed_kmh(prev)
    ang = (prev.get("shuttle_physics_3d") or {}).get("launch_angle_deg")
    # smashes (incl. Stage 4 "drops" that are really smashes) and fast flat drives / pushes. Clears, lobs,
    # drops and net shots are not "hard": returning them short is a cut / drop or net play, not a block.
    fast_drop = (st == "drop" and sp is not None and sp >= REFINE["fast_drop_kmh"]
                 and ang is not None and float(ang) <= 0)
    flat_fast = (st in HARD_FROM and sp is not None and sp >= REFINE["hard_speed_kmh"]
                 and ang is not None and float(ang) <= REFINE["hard_angle_deg"])
    hard = st == "smash" or fast_drop or flat_fast
    return {"stroke_type": st, "speed_kmh": _num(sp, 1), "angle_deg": _num(ang, 1), "is_hard": bool(hard)}


def pre_contact_motion(track: dict | None, side: str | None, impact_frame: int | None, fps: float,
                       a: float = -0.6, b: float = -0.04):
    """How far (m) the hitter moved on court just before contact (robust to tracking jumps), or None.

    ``track`` maps absolute frame -> Stage 4 player frame ({"near": {"court_xy": [x, y]}, "far": ...}).
    """
    if not track or side not in ("near", "far") or impact_frame is None:
        return None
    pts = []
    for f in range(int(impact_frame) + round(a * fps), int(impact_frame) + round(b * fps) + 1):
        xy = ((track.get(f) or {}).get(side) or {}).get("court_xy")
        if xy:
            pts.append((float(xy[0]), float(xy[1])))
    if len(pts) < 4:
        return None
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    mx, my = med([p[0] for p in pts]), med([p[1] for p in pts])
    good = [p for p in pts if math.hypot(p[0] - mx, p[1] - my) < 1.2]
    if len(good) < 4:
        return None
    k = max(2, len(good) // 3)
    a0 = (med([p[0] for p in good[:k]]), med([p[1] for p in good[:k]]))
    a1 = (med([p[0] for p in good[-k:]]), med([p[1] for p in good[-k:]]))
    return round(math.hypot(a1[0] - a0[0], a1[1] - a0[1]), 3)


def opponent_retreat(track: dict | None, opp_side: str | None, impact_frame: int | None, fps: float,
                     a: float = 0.0, b: float = 0.9):
    """Change (m) of the opponent's distance from the net in the 0.9 s after contact; + = moving back.

    A short ball pulls the opponent forward, a lob / long ball sends them back. Robust to tracking jumps.
    """
    if not track or opp_side not in ("near", "far") or impact_frame is None:
        return None
    pts = []
    for f in range(int(impact_frame) + round(a * fps), int(impact_frame) + round(b * fps) + 1):
        xy = ((track.get(f) or {}).get(opp_side) or {}).get("court_xy")
        if xy:
            pts.append((float(xy[0]), float(xy[1])))
    if len(pts) < 6:
        return None
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    mx, my = med([p[0] for p in pts]), med([p[1] for p in pts])
    good = [p for p in pts if math.hypot(p[0] - mx, p[1] - my) < 2.0]
    if len(good) < 6:
        return None
    k = max(2, len(good) // 4)
    return round(med([abs(p[1]) for p in good[-k:]]) - med([abs(p[1]) for p in good[:k]]), 3)


HIGH_IN = ("lob", "clear", "long_service")      # a high ball arriving from above -> answered overhead
FLAT_IN = ("drive", "push", "smash")            # a flat / downward ball -> answered with a drive or block


def refine_group(rec: dict, incoming: dict, motion_m: float | None = None,
                 opp_back_m: float | None = None) -> tuple[str, str]:
    """Stroke group + reason (see ``_refine_core``), then three consistency passes:
    Stage 4 "push" (any low flat ball) is not a badminton push -> drive / net / lob;
    a flat overhead reply to a high ball is an overhead attack (cut / drop, or smash), not a drive;
    a "cut" that answers a flat drive from mid court is a drive exchange."""
    g, reason = _refine_core(rec, incoming, motion_m, opp_back_m)
    ph = rec.get("shuttle_physics_3d") or {}
    hit, land = ph.get("hit_pos_3d"), ph.get("landing_pos_3d")
    com = (rec.get("player_kinematics_3d") or {}).get("com_pos_3d")
    ang, sp = ph.get("launch_angle_deg"), _speed_kmh(rec)
    hz = float(hit[2]) if hit else None
    pd = abs(float(com[1])) if com else None
    ld = abs(float(land[1])) if land else None
    inc = incoming.get("stroke_type")
    if g == "push":
        rising = ang is not None and float(ang) >= REFINE["lob_angle_deg"]
        long_ = (opp_back_m >= REFINE["opp_back_m"]) if opp_back_m is not None else (ld is not None and ld >= 4.0)
        short = (opp_back_m <= -REFINE["opp_fwd_m"]) if opp_back_m is not None else (ld is not None and ld < REFINE["short_landing_m"])
        if rising and long_:
            return "lob", "low_lift"
        if rising and short:
            return "net", "soft_short_return"
        return "drive", "low_drive"
    if (g == "drive" and hz is not None and hz >= REFINE["overhead_m"] and ang is not None
            and float(ang) < REFINE["overhead_attack_max_angle_deg"] and inc in HIGH_IN):
        if float(ang) <= REFINE["flat_smash_angle_deg"] and sp is not None and sp >= REFINE["flat_smash_kmh"]:
            return "smash", "overhead_flat_smash"
        return "cut_drop", "overhead_vs_high_ball"
    if g == "cut_drop" and inc in FLAT_IN and inc != "smash" and pd is not None and pd < REFINE["rear_m"]:
        return "drive", "head_high_intercept"
    return g, reason


def _refine_core(rec: dict, incoming: dict, motion_m: float | None = None,
                 opp_back_m: float | None = None) -> tuple[str, str]:
    """Return (stroke_group, reason). Splits short returns into cut_drop / net / block, and pulls out
    lobs and serves Stage 4 missed. ``motion_m``: hitter's movement just before contact (first shots);
    ``opp_back_m``: how far the opponent moved away from the net right after contact (+ = back)."""
    st = rec.get("stroke_type") or "unknown"
    base = stroke_group(st)
    if st in SERVES:
        return base, "stage4"
    ph = rec.get("shuttle_physics_3d") or {}
    ang0 = ph.get("launch_angle_deg")
    hit0 = ph.get("hit_pos_3d")
    if (int(rec.get("ball_round") or 0) == 1 and incoming.get("stroke_type") is None and motion_m is not None
            and motion_m <= REFINE["serve_still_m"] and hit0 and float(hit0[2]) <= REFINE["serve_contact_m"]
            and ang0 is not None and float(ang0) > 0):
        return "serve", "missed_serve"
    hit, land = ph.get("hit_pos_3d"), ph.get("landing_pos_3d")
    com = (rec.get("player_kinematics_3d") or {}).get("com_pos_3d")
    if not com or not hit or not land:
        return base, "stage4"
    pd, hd, hz, ld = abs(float(com[1])), abs(float(hit[1])), float(hit[2]), abs(float(land[1]))
    sp = _speed_kmh(rec)
    ang = ph.get("launch_angle_deg")
    short = ld < REFINE["short_landing_m"]
    cand = st in ("drop", "net_shot", "push") or (st in ("drive", "unknown") and short and sp is not None
                                                  and sp < REFINE["soft_speed_kmh"])
    if st == "clear" and pd < REFINE["player_at_net_m"]:
        return "lob", "clear_at_net"  # nobody plays an overhead clear from the net: a lift with a high contact estimate
    ang_c, sp_c = ph.get("launch_angle_deg"), _speed_kmh(rec)
    if st == "clear" and ang_c is not None and float(ang_c) < REFINE["clear_min_angle_deg"]:
        # Stage 4 calls anything from >=1.9 m that lands >=4.3 m deep a clear; a flat/downward one is a drive
        if float(ang_c) <= REFINE["flat_smash_angle_deg"] and sp_c is not None and sp_c >= REFINE["flat_smash_kmh"]:
            return "smash", "flat_clear_smash"
        return "drive", "flat_clear"
    if not cand:
        return base, "stage4"
    apex, flight = ph.get("apex_height_m"), ph.get("flight_duration_ms")
    if (apex is not None and flight is not None and ang is not None and float(apex) >= REFINE["lob_apex_m"]
            and float(flight) >= REFINE["lob_flight_ms"] and float(ang) >= REFINE["lob_angle_deg"]):
        return ("lob", "high_lift") if hz < REFINE["overhead_m"] or pd < REFINE["player_near_net_m"] \
            else ("clear", "high_lift")
    if st == "drop" and sp is not None and sp >= REFINE["fast_drop_kmh"] and ang is not None and float(ang) <= 0:
        return "smash", "fast_drop"
    went_long = (opp_back_m >= REFINE["opp_back_m"]) if opp_back_m is not None else not short
    rising = ang is not None and float(ang) >= REFINE["lob_angle_deg"]

    def net(reason):
        # a "net" ball that sends the opponent back was lifted, not played short
        if opp_back_m is not None and opp_back_m >= REFINE["opp_back_m"] and rising:
            return "lob", "net_lift"
        return "net", reason

    if pd < REFINE["player_at_net_m"]:
        return net("player_at_net")
    if incoming.get("stroke_type") == "net_shot" and pd < REFINE["net_reply_m"]:
        return net("net_reply")
    if incoming["is_hard"]:
        if hz >= REFINE["overhead_m"] and pd >= REFINE["rear_m"]:
            return "cut_drop", "overhead_mid_rear"
        if went_long:
            return ("lob", "long_return") if rising else ("drive", "long_return")
        if opp_back_m is not None and opp_back_m > -REFINE["opp_fwd_m"]:
            return ("drive", "flat_exchange") if not rising else (base, "stage4")
        return "block", "hard_incoming"
    if hz >= REFINE["overhead_m"]:
        return "cut_drop", "overhead_mid_rear"
    if hd < REFINE["contact_near_net_m"] and pd < REFINE["player_near_net_m"]:
        return net("contact_near_net")
    if st == "net_shot":
        return net("soft_short_return")
    return base, "stage4"


REFINE_REASONS = {
    "stage4": "Stage 4 の判定のまま", "fast_drop": "Stage 4 はドロップだが初速が速く下向き → スマッシュ",
    "player_at_net": "打者がネット際（重心がネットから {player_at_net_m} m 未満）",
    "hard_incoming": "相手の強打（スマッシュ、または {hard_speed_kmh:.0f} km/h 以上の平らなドライブ・プッシュ）への短い返球",
    "net_reply": "相手のネットショットへの返球（打者がネットから {net_reply_m} m 未満）",
    "contact_near_net": "打点が低くネット近く（{contact_near_net_m} m 未満）",
    "overhead_mid_rear": "中盤〜後方の高い打点（{overhead_m} m 以上）からの短い球",
    "soft_short_return": "強打ではない球への短い返球",
    "high_lift": "高く（頂点 {lob_apex_m} m 以上）長く（{lob_flight_ms:.0f} ms 以上）上がる球 → ロブ／クリア",
    "net_lift": "ネット前からの球だが、直後に相手が {opp_back_m} m 以上下がった → ロブ（ネット前からの持ち上げ）",
    "flat_clear": "Stage 4 はクリアだが、打ち出しが平ら〜下向き（{clear_min_angle_deg:.0f}° 未満）で上がらない → 高い打点からのドライブ",
    "flat_clear_smash": "Stage 4 はクリアだが、下向き（{flat_smash_angle_deg:.0f}° 以下）で速い（{flat_smash_kmh:.0f} km/h 以上） → スマッシュ",
    "low_lift": "低い打点から上向きで、相手が下がった → ロブ（Stage 4 の「プッシュ」は低い平らな球の総称で、ネット前のプッシュではない）",
    "low_drive": "低い打点からの平らな球 → ドライブ（Stage 4 の「プッシュ」）",
    "overhead_vs_high_ball": "高い球（ロブ・クリア）を頭上から平ら〜下向きに打った → カット／ドロップ（攻撃球）",
    "overhead_flat_smash": "高い球を頭上から下向きに速く（{flat_smash_kmh:.0f} km/h 以上）打った → スマッシュ",
    "head_high_intercept": "相手のドライブを中盤で頭の高さで返した → ドライブの打ち合い",
    "clear_at_net": "Stage 4 はクリアだが打者がネット際（{player_at_net_m} m 未満） → ネット前からのロブ",
    "long_return": "強打への返球だが、直後に相手が {opp_back_m} m 以上下がった（または落下点が深い） → 長い返球",
    "flat_exchange": "強打への返球だが、相手が前に出ていない（{opp_fwd_m} m 未満） → ドライブの打ち合い",
    "missed_serve": "ラリー最初の球で、打つ前 0.6 秒ほぼ静止（{serve_still_m} m 未満）・低い打点（{serve_contact_m} m 以下）・上向き → サーブ",
}


def _num(v, nd=3):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, nd)


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _repo_path(p: str | None, root: Path) -> Path | None:
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else root / q


def discover_matches(work: Path, subdir: str) -> list[str]:
    out = []
    for d in sorted((work / "stage4").glob("*")):
        if (d / subdir / "shuttleset_3d.jsonl").is_file() and (work / "rallies" / f"{d.name}_rallies.json").is_file():
            out.append(d.name)
    return out


def load_shots(path: Path) -> list[dict]:
    recs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


_TRACKS: dict = {}


def load_track(work: Path, match_id: str, rally_id: int) -> dict | None:
    """Stage 4 player tracks for one rally as {absolute frame: frame record} (cached)."""
    key = (str(work), match_id, rally_id)
    if key not in _TRACKS:
        p = work / "stage4" / match_id / "players" / f"rally_{rally_id:04d}.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            base = int(d.get("source_start_frame") or 0)
            _TRACKS[key] = {base + int(f["clip_frame_idx"]): f for f in d.get("frames", [])}
        except (OSError, ValueError, KeyError, TypeError):
            _TRACKS[key] = None
    return _TRACKS[key]


def load_avatar_links(work: Path, match_id: str) -> dict:
    """(rally_id, ball_round) -> {avatar_clip_id, form_clip_path, category}."""
    man = work / "form_clips" / match_id / "form_clips_manifest.json"
    if not man.is_file():
        return {}
    avatar_ids = None
    web = work / "avatar_lhmpp" / "web" / "manifest.json"
    if web.is_file():
        avatar_ids = {c["clip_id"] for c in json.loads(web.read_text(encoding="utf-8")).get("clips", [])}
    links = {}
    for c in json.loads(man.read_text(encoding="utf-8")).get("clips", []):
        key = (int(c["rally_id"]), int(c["ball_round"]))
        links[key] = {
            "form_clip_id": c["clip_id"],
            "form_clip_path": c.get("clip_path"),
            "form_category": c.get("category"),
            "form_category_ja": c.get("category_ja"),
            "avatar_clip_id": c["clip_id"] if avatar_ids is None or c["clip_id"] in avatar_ids else None,
        }
    return links


def focus_players(root: Path) -> set[str]:
    d = root / "players"
    return {p.name for p in d.iterdir() if p.is_dir()} if d.is_dir() else set()


def shot_metrics(r: dict) -> dict:
    phys = r.get("shuttle_physics_3d") or {}
    kin = r.get("player_kinematics_3d") or {}
    hit = phys.get("hit_pos_3d") or [None, None, None]
    land = phys.get("landing_pos_3d")
    com = kin.get("com_pos_3d") or [None, None, None]
    return {
        "init_speed_mps": _num(phys.get("init_speed_mps"), 2),
        "init_speed_kmh": _num(phys["init_speed_mps"] * 3.6, 1) if phys.get("init_speed_mps") is not None else None,
        "launch_angle_deg": _num(phys.get("launch_angle_deg"), 1),
        "hit_height_m": _num(hit[2], 3),
        "hit_height_code": r.get("hit_height"),
        "apex_height_m": _num(phys.get("apex_height_m"), 3),
        "flight_duration_ms": _num(phys.get("flight_duration_ms"), 0),
        "hit_pos_3d": [_num(v) for v in hit] if phys.get("hit_pos_3d") else None,
        "landing_pos_3d": [_num(v) for v in land] if land else None,
        "com_height_m": _num(com[2], 3),
        "balance_score": _num(kin.get("balance_score"), 3),
        "is_jump_stroke": kin.get("is_jump_stroke"),
        "split_step_offset_ms": _num(kin.get("split_step_offset_ms"), 0),
        "backhand": r.get("backhand"),
        "aroundhead": r.get("aroundhead"),
    }


def build_match(work: Path, root: Path, match_id: str, args, focus: set[str]) -> tuple[dict, list[dict]]:
    rally_doc = json.loads((work / "rallies" / f"{match_id}_rallies.json").read_text(encoding="utf-8"))
    meta = rally_doc.get("video_meta") or {}
    fps = float(meta.get("fps") or 25.0)
    duration = float(meta.get("duration_sec") or 0.0) or None
    video = _repo_path(rally_doc.get("video_path"), root)
    if video is None or not video.is_file():
        print(f"[warn] {match_id}: video not found ({rally_doc.get('video_path')})", file=sys.stderr)
    shots = load_shots(work / "stage4" / match_id / args.stage4_subdir / "shuttleset_3d.jsonl")
    links = load_avatar_links(work, match_id)
    rallies = {int(r["rally_index"]): r for r in rally_doc.get("rallies", [])}
    by_rally = defaultdict(list)
    for s in shots:
        by_rally[int(s["rally_id"])].append(s)
    for v in by_rally.values():
        v.sort(key=lambda s: (int(s.get("ball_round") or 0), float(s.get("time_sec") or 0)))

    players = sorted({s["player_id"] for s in shots} | {s.get("opponent_id") for s in shots if s.get("opponent_id")})
    focus_here = [p for p in players if p in focus]
    video_rel = _rel(video) if video else rally_doc.get("video_path")

    def clamp(t: float) -> float:
        t = max(0.0, t)
        return min(t, duration) if duration else t

    clips: list[dict] = []
    refined: dict = {}
    linked = 0
    # ---- shot clips
    for rid, seq in sorted(by_rally.items()):
        rally = rallies.get(rid)
        n = len(seq)
        for i, s in enumerate(seq):
            impact = (float(s["frame_num"]) / fps) if s.get("frame_num") is not None else float(s["time_sec"])
            start, end = clamp(impact - args.pre), clamp(impact + args.post)
            if args.clamp_to_rally and rally:
                start = max(start, float(rally["start_sec"]) - args.rally_pad)
                end = min(end, float(rally["end_sec"]) + args.rally_pad)
            if end - start < 0.2:
                continue
            br = int(s.get("ball_round") or 0)
            link = links.get((rid, br), {})
            linked += bool(link.get("avatar_clip_id"))
            prev_s = seq[i - 1] if i > 0 else None
            next_s = seq[i + 1] if i + 1 < n else None
            st = s.get("stroke_type") or "unknown"
            prev_adj = prev_s if prev_s and int(prev_s.get("ball_round") or 0) == br - 1 else None
            incoming = incoming_info(prev_adj)
            motion = None
            if args.refine and br == 1 and st not in SERVES:
                motion = pre_contact_motion(load_track(work, match_id, rid), s.get("player_side"),
                                            s.get("frame_num"), fps)
            opp_back = None
            if args.refine:
                opp_back = opponent_retreat(load_track(work, match_id, rid),
                                            {"near": "far", "far": "near"}.get(s.get("player_side")),
                                            s.get("frame_num"), fps)
            g, reason = refine_group(s, incoming, motion, opp_back) if args.refine else (stroke_group(st), "stage4")
            refined[(rid, br)] = g
            com = (s.get("player_kinematics_3d") or {}).get("com_pos_3d")
            hitp = (s.get("shuttle_physics_3d") or {}).get("hit_pos_3d")
            landp = (s.get("shuttle_physics_3d") or {}).get("landing_pos_3d")
            jump = bool((s.get("player_kinematics_3d") or {}).get("is_jump_stroke"))
            qa = s.get("qa_flags") or {}
            metrics = {**shot_metrics(s),
                       "player_net_dist_m": _num(abs(com[1]), 2) if com else None,
                       "hit_net_dist_m": _num(abs(hitp[1]), 2) if hitp else None,
                       "landing_net_dist_m": _num(abs(landp[1]), 2) if landp else None}
            context = {"shot_index": i + 1, "rally_shots": n, "is_rally_first": i == 0, "is_rally_last": i + 1 == n,
                       "prev_stroke_type": prev_s.get("stroke_type") if prev_s else None,
                       "next_stroke_type": next_s.get("stroke_type") if next_s else None}
            inc_group = refined.get((rid, br - 1)) if prev_adj else None
            if prev_adj is None and i > 0:
                inc_group = "unknown"
            sclass = stroke_class(g, st, jump, metrics, inc_group, reason)
            clips.append({
                "clip_id": f"{match_id}_s{s.get('set_id')}_r{rid:03d}_b{br:02d}",
                "kind": "shot",
                "source": "stage4",
                "player_id": s["player_id"],
                "opponent_id": s.get("opponent_id"),
                "match_id": match_id,
                "set_id": s.get("set_id"),
                "rally_id": rid,
                "ball_round": br,
                "video_path": video_rel,
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "impact_sec": round(impact, 3),
                "impact_frame": s.get("frame_num"),
                "player_side": s.get("player_side"),
                "stroke_type": st,
                "stroke_type_ja": STROKE_LABELS.get(st, st),
                "stroke_type_confidence": _num(s.get("stroke_type_confidence"), 2),
                "stroke_group": g,
                "stroke_group_ja": GROUP_LABELS.get(g, g),
                "stroke_group_stage4": stroke_group(st),
                "refine_reason": reason,
                "stroke_class": sclass,
                "stroke_class_ja": STROKE_CLASS_LABELS[sclass],
                "facets": shot_facets(s, metrics, context, inc_group),
                "is_jump_smash": g == "smash" and jump,
                "metrics": metrics,
                "incoming": {**incoming, "group": inc_group},
                "pre_contact_motion_m": motion,
                "opponent_retreat_m": opp_back,
                "context": context,
                "qa": {"review_status": qa.get("review_status"), "anomaly_score": _num(qa.get("anomaly_score"), 4),
                       "flags": qa.get("flags") or []},
                "avatar_clip_id": link.get("avatar_clip_id"),
                "form_clip_path": link.get("form_clip_path"),
                "form_category": link.get("form_category"),
                "form_category_ja": link.get("form_category_ja"),
            })

    # ---- rally clips
    rally_clips = []
    for rid, r in sorted(rallies.items()):
        seq = by_rally.get(rid, [])
        start = clamp(float(r["start_sec"]) - args.rally_pad)
        end = clamp(float(r["end_sec"]) + args.rally_pad)
        groups = Counter(refined.get((rid, int(s.get("ball_round") or 0)), stroke_group(s.get("stroke_type")))
                         for s in seq)
        per_player = Counter(s["player_id"] for s in seq)
        speeds = [s["shuttle_physics_3d"]["init_speed_mps"] for s in seq
                  if (s.get("shuttle_physics_3d") or {}).get("init_speed_mps") is not None]
        jumps = sum(1 for s in seq if (s.get("player_kinematics_3d") or {}).get("is_jump_stroke"))
        last = seq[-1] if seq else None
        avatar_ids = sorted({links[(rid, int(s.get("ball_round") or 0))]["avatar_clip_id"]
                             for s in seq if links.get((rid, int(s.get("ball_round") or 0)), {}).get("avatar_clip_id")})
        rally_clips.append({
            "clip_id": f"{match_id}_rally_{rid:03d}",
            "kind": "rally",
            "source": "stage4",
            "player_id": focus_here[0] if focus_here else None,
            "players": players,
            "match_id": match_id,
            "set_id": seq[0].get("set_id") if seq else None,
            "rally_id": rid,
            "video_path": video_rel,
            "start_sec": round(start, 3),
            "end_sec": round(end, 3),
            "impact_sec": None,
            "rally": {
                "n_shots": len(seq),
                "duration_sec": _num(float(r["end_sec"]) - float(r["start_sec"]), 2),
                "shots_by_group": dict(groups),
                "shots_by_player": dict(per_player),
                "n_smash": groups.get("smash", 0),
                "n_jump": jumps,
                "max_speed_mps": _num(max(speeds), 2) if speeds else None,
                "mean_speed_mps": _num(sum(speeds) / len(speeds), 2) if speeds else None,
                "last_shot_player": last["player_id"] if last else None,
                "last_stroke_type": last.get("stroke_type") if last else None,
                "court_visibility_score": _num(r.get("court_visibility_score"), 3),
            },
            "avatar_clip_ids": avatar_ids,
        })

    # "best rally" score: length, pace and attacking content, rank-normalised within the match
    def pct_rank(vals):
        order = sorted(vals)
        n = len(order)
        return [0.0 if n <= 1 else order.index(v) / (n - 1) for v in vals]

    if rally_clips:
        keys = [
            [c["rally"]["n_shots"] for c in rally_clips],
            [c["rally"]["duration_sec"] or 0 for c in rally_clips],
            [c["rally"]["n_smash"] + c["rally"]["n_jump"] for c in rally_clips],
            [c["rally"]["max_speed_mps"] or 0 for c in rally_clips],
        ]
        weights = [0.35, 0.25, 0.25, 0.15]
        ranks = [pct_rank(k) for k in keys]
        for i, c in enumerate(rally_clips):
            score = sum(w * rk[i] for w, rk in zip(weights, ranks))
            c["rally"]["highlight_score"] = round(100 * score, 1)
        top = sorted(rally_clips, key=lambda c: -c["rally"]["highlight_score"])
        cut = max(1, round(len(top) * args.best_fraction))
        for j, c in enumerate(top):
            c["rally"]["highlight_rank"] = j + 1
            c["rally"]["is_best"] = j < cut
    for c in rally_clips:
        dur = c["rally"]["duration_sec"] or 0.0
        c["rally_class"] = "short" if dur <= RALLY_SHORT_SEC else "medium" if dur <= RALLY_LONG_SEC else "long"
        c["rally"]["est_shots"] = max(c["rally"]["n_shots"], round(max(0.0, dur - 1.5) / 0.97) + 1)
        seq = by_rally.get(c["rally_id"], [])
        last_g = refined.get((c["rally_id"], int(seq[-1].get("ball_round") or 0))) if seq else None
        c["facets"] = {"best": "best" if c["rally"].get("is_best") else "other",
                       "finish": last_g if last_g in dict(RALLY_FACETS["finish"][1]) else "unknown"}
    clips.extend(rally_clips)

    match_info = {
        "match_id": match_id,
        "video_path": video_rel,
        "video_exists": bool(video and video.is_file()),
        "fps": fps,
        "duration_sec": duration,
        "width": meta.get("width"),
        "height": meta.get("height"),
        "players": players,
        "focus_players": focus_here,
        "n_shots": sum(1 for c in clips if c["kind"] == "shot"),
        "n_rallies": len(rally_clips),
        "n_avatar_linked_shots": linked,
        "stage4_source": _rel(work / "stage4" / match_id / args.stage4_subdir / "shuttleset_3d.jsonl"),
    }
    return match_info, clips


def build_index(work: Path, root: Path, args) -> dict:
    matches = args.match or discover_matches(work, args.stage4_subdir)
    if not matches:
        raise SystemExit(f"no Stage 4 matches found under {work}/stage4/*/{args.stage4_subdir}")
    focus = focus_players(root)
    out = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"pre_sec": args.pre, "post_sec": args.post, "rally_pad_sec": args.rally_pad,
                   "clamp_to_rally": args.clamp_to_rally, "best_fraction": args.best_fraction,
                   "stage4_subdir": args.stage4_subdir, "refine": args.refine,
                   "refine_thresholds": REFINE if args.refine else None},
        "collections": {
            "shot": {"classes": [{"key": k, "group": g, "label": ja} for k, g, ja in STROKE_CLASSES],
                     "facets": {f: {"title": t, "values": [{"key": k, "label": ja} for k, ja in v]}
                                for f, (t, v) in FACETS.items()}},
            "rally": {"classes": [{"key": k, "group": "rally", "label": ja} for k, ja in RALLY_CLASSES],
                      "facets": {f: {"title": t, "values": [{"key": k, "label": ja} for k, ja in v]}
                                 for f, (t, v) in RALLY_FACETS.items()}},
        },
        "labels": {"stroke_group": GROUP_LABELS, "stroke_type": STROKE_LABELS, "player": PLAYER_LABELS,
                   "stroke_class": STROKE_CLASS_LABELS,
                   "refine_reason": {k: v.format(**REFINE) for k, v in REFINE_REASONS.items()}},
        "matches": {},
        "videos": {},
        "clips": [],
    }
    for m in matches:
        info, clips = build_match(work, root, m, args, focus)
        out["matches"][m] = info
        out["videos"][m] = {"video_path": info["video_path"], "match_id": m, "analyzed": True,
                            "fps": info["fps"], "duration_sec": info["duration_sec"],
                            "width": info["width"], "height": info["height"], "exists": info["video_exists"]}
        out["clips"].extend(clips)
    for vid, info in discover_videos(work, root, args.video or []).items():
        out["videos"].setdefault(vid, info)
    titles = _ingest_titles(work)
    for vid, v in out["videos"].items():
        v.setdefault("title", titles.get(vid))
        if v.get("title") is None:
            v["title"] = titles.get(vid)
    if args.manual_clips:
        out["clips"].extend(load_manual_clips(Path(args.manual_clips), out["videos"]))
    errors = validate_index(out)
    if errors:
        raise SystemExit("clip index validation failed:\n  " + "\n  ".join(errors[:20]))
    return out


def _ingest_titles(work: Path) -> dict:
    man = work / "raw_videos" / "manifest.json"
    if not man.is_file():
        return {}
    try:
        entries = json.loads(man.read_text(encoding="utf-8")).get("entries", [])
    except (OSError, ValueError):
        return {}
    return {e["match_id"]: e.get("title") for e in entries if e.get("match_id")}


def probe_video(path: Path) -> dict:
    """fps / duration / size via ffprobe when available (optional)."""
    exe = shutil.which("ffprobe")
    if not exe or not path.is_file():
        return {}
    try:
        res = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=30, check=False)
        d = json.loads(res.stdout or "{}")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    st = (d.get("streams") or [{}])[0]
    num, _, den = (st.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else None
    return {"fps": round(fps, 3) if fps else None, "width": st.get("width"), "height": st.get("height"),
            "duration_sec": _num((d.get("format") or {}).get("duration"), 2)}


def discover_videos(work: Path, root: Path, extra: list[str]) -> dict:
    """Videos without Stage 4 data: work/raw_videos/*.mp4 plus --video ID=PATH."""
    found = {}
    rv = work / "raw_videos"
    cands = [(p.stem, p) for p in sorted(rv.glob("*")) if p.suffix.lower() in VIDEO_EXTS] if rv.is_dir() else []
    for item in extra:
        vid, sep, path = item.partition("=")
        if not sep or not SAFE_ID.match(vid):
            raise SystemExit(f"--video expects ID=PATH with a safe ID, got {item!r}")
        p = _repo_path(path, root) if path else None
        if p is None:
            raise SystemExit(f"--video {vid}=: the path is empty")
        cands.append((vid, p))
    for vid, p in cands:
        info = probe_video(p)
        found[vid] = {"video_path": _rel(p), "match_id": vid, "analyzed": False,
                      "fps": info.get("fps") or 25.0, "fps_probed": bool(info.get("fps")),
                      "duration_sec": info.get("duration_sec"), "width": info.get("width"),
                      "height": info.get("height"), "exists": p.is_file()}
    return found


def load_manual_clips(path: Path, videos: dict) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("manual_clips", [])
    out = []
    for c in raw:
        c = dict(c)
        c.setdefault("source", "manual")
        c.setdefault("kind", "shot" if c.get("impact_sec") is not None else "rally")
        v = videos.get(c.get("match_id") or "")
        if v and not c.get("video_path"):
            c["video_path"] = v["video_path"]
        if c["kind"] == "shot":
            c.setdefault("stroke_group", "unknown")
        out.append(c)
    return out


def validate_index(idx: dict) -> list[str]:
    """Return a list of problems (empty when the index is usable by the viewer)."""
    errs = []
    if idx.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    seen = set()
    for i, c in enumerate(idx.get("clips", [])):
        cid = c.get("clip_id")
        where = f"clip[{i}] {cid}"
        if not isinstance(cid, str) or not SAFE_ID.match(cid):
            errs.append(f"{where}: bad clip_id")
        elif cid in seen:
            errs.append(f"{where}: duplicate clip_id")
        seen.add(cid)
        if c.get("kind") not in KINDS:
            errs.append(f"{where}: kind must be one of {KINDS}")
        if c.get("source") not in SOURCES:
            errs.append(f"{where}: source must be one of {SOURCES}")
        vp = c.get("video_path")
        if not isinstance(vp, str) or not vp or vp.startswith("/") or ".." in Path(vp).parts or "\\" in vp:
            errs.append(f"{where}: video_path must be repo-relative without '..'")
        try:
            st, en = float(c["start_sec"]), float(c["end_sec"])
            if not (math.isfinite(st) and math.isfinite(en) and 0 <= st < en):
                errs.append(f"{where}: need 0 <= start_sec < end_sec")
            imp = c.get("impact_sec")
            if c.get("kind") == "shot" and c.get("source") == "stage4" and imp is None:
                errs.append(f"{where}: stage4 shot needs impact_sec")
            if imp is not None and not (st - 1e-6 <= float(imp) <= en + 1e-6):
                errs.append(f"{where}: impact_sec outside the window")
        except (KeyError, TypeError, ValueError):
            errs.append(f"{where}: start_sec/end_sec missing or not numbers")
        if not c.get("match_id"):
            errs.append(f"{where}: match_id missing")
    return errs


def _safe_out(path: Path, root: Path) -> Path:
    p = path if path.is_absolute() else root / path
    p = p.resolve()
    work = (root / "work").resolve()
    if p != work and work not in p.parents:
        raise SystemExit(f"refusing to write outside work/: {p}")
    return p


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(REPO_ROOT / "work"), help="work/ directory (default: repo work/)")
    ap.add_argument("--match", action="append", help="match_id (repeatable; default: auto-discover)")
    ap.add_argument("--stage4-subdir", default="out", help="Stage 4 output sub-directory (default: out)")
    ap.add_argument("--pre", type=float, default=1.2, help="seconds before impact for shot clips (default 1.2)")
    ap.add_argument("--post", type=float, default=1.0, help="seconds after impact for shot clips (default 1.0)")
    ap.add_argument("--rally-pad", type=float, default=0.5, help="padding around rally windows (default 0.5)")
    ap.add_argument("--clamp-to-rally", action="store_true", help="keep shot clips inside their rally window")
    ap.add_argument("--no-refine", dest="refine", action="store_false",
                    help="keep Stage 4 stroke groups (no cut / net / block split of short returns)")
    ap.add_argument("--best-fraction", type=float, default=0.15, help="top fraction marked is_best (default 0.15)")
    ap.add_argument("--video", action="append", metavar="ID=PATH",
                    help="register an extra (un-analysed) video for manual clips; repeatable")
    ap.add_argument("--manual-clips", metavar="FILE",
                    help="JSON list (or annotations.json) of manual clips to merge into the index")
    ap.add_argument("--out", default="work/clip_studio/clip_index.json", help="output path (must be under work/)")
    ap.add_argument("--self-test", action="store_true", help="run a synthetic self-test and exit")
    return ap.parse_args(argv)


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        work = root / "work"
        (root / "players" / "hero").mkdir(parents=True)
        (work / "stage4" / "M1" / "out").mkdir(parents=True)
        (work / "rallies").mkdir(parents=True)
        (work / "raw_videos").mkdir(parents=True)
        (work / "raw_videos" / "M1.mp4").write_bytes(b"")
        (work / "raw_videos" / "NEW_1080p.mp4").write_bytes(b"")
        (work / "manual.json").write_text(json.dumps({"manual_clips": [
            {"clip_id": "manual_NEW_1080p_0001", "match_id": "NEW_1080p", "player_id": "hero",
             "start_sec": 10.0, "end_sec": 12.5, "impact_sec": 11.2, "label": "手動"}]}))
        (work / "rallies" / "M1_rallies.json").write_text(json.dumps({
            "video_path": "work/raw_videos/M1.mp4",
            "video_meta": {"fps": 25.0, "duration_sec": 100.0, "width": 1920, "height": 1080},
            "rallies": [{"rally_index": 1, "start_sec": 0.2, "end_sec": 6.0},
                        {"rally_index": 2, "start_sec": 20.0, "end_sec": 40.0}],
        }))
        recs = []
        def rec(rid, br, t, st, pid, speed, jump=False):
            return {"match_id": "M1", "set_id": 1, "rally_id": rid, "ball_round": br, "frame_num": round(t * 25),
                    "time_sec": t, "player_id": pid, "opponent_id": "rival" if pid == "hero" else "hero",
                    "player_side": "near", "stroke_type": st, "stroke_type_confidence": 0.8, "hit_height": 1,
                    "shuttle_physics_3d": {"hit_pos_3d": [0, -5, 2.5], "init_speed_mps": speed,
                                           "launch_angle_deg": -10, "landing_pos_3d": [0, 5, 0]},
                    "player_kinematics_3d": {"com_pos_3d": [0, -5, 0.9], "balance_score": 0.9, "is_jump_stroke": jump},
                    "qa_flags": {"review_status": "auto_accepted", "anomaly_score": 0.01, "flags": []}}
        recs.append(rec(1, 1, 0.5, "short_service", "hero", 10))
        recs.append(rec(1, 2, 1.5, "lob", "rival", 15))
        for k in range(10):
            recs.append(rec(2, k + 1, 21 + k * 1.5, "smash" if k % 3 == 0 else "drive",
                            "hero" if k % 2 == 0 else "rival", 60 if k % 3 == 0 else 25, jump=k == 0))
        recs.append(rec(2, 11, 39.9, "unknown", "rival", None))
        (work / "stage4" / "M1" / "out" / "shuttleset_3d.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
        (work / "form_clips" / "M1").mkdir(parents=True)
        (work / "form_clips" / "M1" / "form_clips_manifest.json").write_text(json.dumps(
            {"clips": [{"clip_id": "M1_s1_r002_b01_jump_smash", "rally_id": 2, "ball_round": 1,
                        "clip_path": "work/form_clips/M1/x.mp4", "category": "jump_smash", "category_ja": "ジャンピングスマッシュ"}]}))
        args = parse_args(["--work", str(work), "--manual-clips", str(work / "manual.json")])
        global REPO_ROOT
        saved, REPO_ROOT = REPO_ROOT, root
        try:
            idx = build_index(work, root, args)
            args2 = parse_args(["--work", str(work), "--clamp-to-rally"])
            idx2 = build_index(work, root, args2)
        finally:
            REPO_ROOT = saved
        shots = [c for c in idx["clips"] if c["kind"] == "shot" and c["source"] == "stage4"]
        rallies = [c for c in idx["clips"] if c["kind"] == "rally" and c["source"] == "stage4"]
        checks = {
            "shot count": len(shots) == 13,
            "rally count": len(rallies) == 2,
            "first shot clamped at 0": shots[0]["start_sec"] == 0.0,
            "window = impact-1.2..+1.0": abs(shots[2]["start_sec"] - (shots[2]["impact_sec"] - 1.2)) < 1e-6
                                          and abs(shots[2]["end_sec"] - (shots[2]["impact_sec"] + 1.0)) < 1e-6,
            "end clamped to duration": all(c["end_sec"] <= 100.0 for c in shots + rallies),
            "clamp-to-rally": min(c["start_sec"] for c in idx2["clips"] if c["kind"] == "shot" and c["rally_id"] == 2) >= 19.5,
            "stroke groups": {c["stroke_group"] for c in shots} == {"serve", "lob", "smash", "drive", "unknown"},
            "jump smash flag": sum(c["is_jump_smash"] for c in shots) == 1,
            "avatar link": shots[2]["avatar_clip_id"] == "M1_s1_r002_b01_jump_smash"
                           and rallies[1]["avatar_clip_ids"] == ["M1_s1_r002_b01_jump_smash"],
            "rally stats": rallies[1]["rally"]["n_shots"] == 11 and rallies[1]["rally"]["n_smash"] == 4,
            "best rally": rallies[1]["rally"]["is_best"] and rallies[1]["rally"]["highlight_rank"] == 1,
            "context last": shots[-1]["context"]["is_rally_last"] and shots[-1]["context"]["prev_stroke_type"] == "smash",
            "focus player": rallies[0]["player_id"] == "hero",
            "relative video path": shots[0]["video_path"] == "work/raw_videos/M1.mp4",
            "json serialisable": bool(json.dumps(idx, ensure_ascii=False)),
            "un-analysed video listed": idx["videos"].get("NEW_1080p", {}).get("analyzed") is False
                                        and idx["videos"]["M1"]["analyzed"] is True,
            "manual clip merged": any(c["clip_id"] == "manual_NEW_1080p_0001" and c["source"] == "manual"
                                      and c["video_path"] == "work/raw_videos/NEW_1080p.mp4" for c in idx["clips"]),
            "validation clean": validate_index(idx) == [],
            "validation catches bad clips": len(validate_index({"schema_version": SCHEMA_VERSION, "clips": [
                {"clip_id": "a", "kind": "shot", "source": "stage4", "match_id": "M1", "video_path": "../x.mp4",
                 "start_sec": 3, "end_sec": 2, "impact_sec": None},
                {"clip_id": "a", "kind": "x", "source": "y", "match_id": "", "video_path": "/abs.mp4",
                 "start_sec": "a", "end_sec": 1}]})) >= 8,
        }
        try:
            _safe_out(Path("/tmp/x.json"), root)
            checks["refuse outside work/"] = False
        except SystemExit:
            checks["refuse outside work/"] = True
    def _between(v, lo, hi):
        return v is not None and lo <= v <= hi

    def mk(st, com_y, hit_y, hit_z, land_y, speed_kmh, ang):
        return {"stroke_type": st, "player_kinematics_3d": {"com_pos_3d": [0, com_y, 0.9]},
                "shuttle_physics_3d": {"hit_pos_3d": [0, hit_y, hit_z], "landing_pos_3d": [0, land_y, 0],
                                       "init_speed_mps": speed_kmh / 3.6, "launch_angle_deg": ang}}
    smash_in = incoming_info(mk("smash", 5, 5, 2.4, -4, 300, -10))
    drive_in = incoming_info(mk("drive", 4, 4, 1.6, -4, 180, 5))
    lob_in = incoming_info(mk("lob", 1, 1, 1.0, -6, 90, 35))
    serve_in = incoming_info(mk("short_service", 3, 3, 1.1, -2, 150, 5))
    cases = {
        "overhead cut from rear stays cut_drop": (refine_group(mk("drop", -6.5, -6.0, 2.3, 2.0, 80, 2), lob_in)[0], "cut_drop"),
        "drop at the net -> net": (refine_group(mk("drop", -2.2, -1.8, 2.1, 1.0, 30, -10), lob_in)[0], "net"),
        "net_shot after a smash, mid court -> block": (refine_group(mk("net_shot", -4.4, -2.9, 1.2, 1.5, 45, 20), smash_in)[0], "block"),
        "drop after a fast flat drive, mid court -> block": (refine_group(mk("drop", -3.5, -2.7, 2.0, 2.2, 50, 2), drive_in)[0], "block"),
        "drive soft & short after smash -> block": (refine_group(mk("drive", -4.6, -4.0, 1.3, 1.5, 55, 20), smash_in)[0], "block"),
        "hairpin (net_shot at net) stays net": (refine_group(mk("net_shot", -1.8, -0.8, 1.3, 1.0, 20, 35), lob_in)[0], "net"),
        "mid-court overhead near the net -> cut_drop": (refine_group(mk("drop", -3.4, -2.0, 2.2, 2.9, 48, 5), lob_in)[0], "cut_drop"),
        "reply to a net shot from 3.2 m -> net": (refine_group(mk("drop", -3.2, -2.8, 2.0, 1.5, 40, 10),
                                                               incoming_info(mk("net_shot", 1.5, 1.0, 1.2, -1, 30, 30)))[0], "net"),
        "low contact near the net, mid court -> net": (refine_group(mk("unknown", -3.3, -1.7, 1.2, 1.2, 30, 30), lob_in)[0], "net"),
        "fast drop -> smash": (refine_group(mk("drop", -7, -6.5, 2.1, 3.0, 300, -4), lob_in)[0], "smash"),
        "fast drive untouched": (refine_group(mk("drive", -4.0, -4.0, 1.5, 2.5, 150, 5), smash_in)[0], "drive"),
        "block that sends the opponent back -> lob": (refine_group(mk("net_shot", -4.4, -2.9, 1.2, 1.5, 45, 20), smash_in, None, 1.2)[0], "lob"),
        "block that pulls the opponent in stays block": (refine_group(mk("net_shot", -4.4, -2.9, 1.2, 1.5, 45, 20), smash_in, None, -1.5)[0], "block"),
        "flat return, opponent stays -> drive": (refine_group(mk("drive", -3.7, -3.0, 1.7, 1.9, 60, 1), drive_in, None, 0.0)[0], "drive"),
        "overhead from the rear after a fast clear -> cut_drop": (refine_group(mk("drop", -6.2, -5.5, 2.2, 2.4, 72, 4),
            incoming_info(mk("clear", 5, 5, 2.4, -6, 300, 5)), None, -1.5)[0], "cut_drop"),
        "hairpin-ish net ball that sends the opponent back -> lob": (refine_group(mk("net_shot", -2.0, -1.0, 1.0, 1.2, 25, 30), lob_in, None, 0.8)[0], "lob"),
        "flat 'clear' answering a drive -> drive": (refine_group(mk("clear", -5.0, -4.8, 2.2, 4.6, 190, -1.5), drive_in)[0], "drive"),
        "flat 'clear' answering a lob -> cut_drop": (refine_group(mk("clear", -5.0, -4.8, 2.2, 4.6, 190, -1.5), lob_in)[0], "cut_drop"),
        "fast downward clear -> smash": (refine_group(mk("clear", -5.8, -5.5, 2.3, 4.8, 330, -4.9), lob_in)[0], "smash"),
        "rising attack clear stays clear": (refine_group(mk("clear", -5.5, -5.2, 2.5, 6.9, 170, 11), lob_in)[0], "clear"),
        "low flat push -> drive": (refine_group(mk("push", -5.0, -4.6, 0.8, 3.5, 120, 4), drive_in, None, 0.0)[0], "drive"),
        "low rising push, opponent back -> lob": (refine_group(mk("push", -5.0, -4.6, 0.9, 5.9, 40, 31), lob_in, None, 1.0)[0], "lob"),
        "flat overhead reply to a lob -> cut_drop": (refine_group(mk("drive", -6.0, -5.7, 2.1, 3.5, 110, 3), lob_in)[0], "cut_drop"),
        "fast downward overhead reply to a lob -> smash": (refine_group(mk("drive", -7.4, -7.0, 2.0, 3.5, 280, -4.7), lob_in)[0], "smash"),
        "head-high reply to a drive stays drive": (refine_group(mk("drive", -4.0, -3.8, 2.0, 3.9, 160, -1), drive_in, None, -0.5)[0], "drive"),
        "mid-court 'cut' answering a drive -> drive": (refine_group(mk("drop", -4.0, -3.5, 2.1, 2.5, 90, 1),
            incoming_info(mk("drive", 4, 4, 1.5, -4, 120, 5)), None, -1.0)[0], "drive"),
        "clear from the net -> lob": (refine_group(mk("clear", -2.2, -1.5, 2.0, 6.0, 80, 30), lob_in)[0], "lob"),
        "lob untouched": (refine_group(mk("lob", -1.5, -1.0, 1.0, 6.0, 90, 35), smash_in)[0], "lob"),
        "serve is not a hard incoming shot": (serve_in["is_hard"], False),
        "high long net lift -> lob": (refine_group({**mk("drop", -2.0, -1.5, 2.4, 1.2, 40, 62),
            "shuttle_physics_3d": {**mk("drop", -2.0, -1.5, 2.4, 1.2, 40, 62)["shuttle_physics_3d"],
                                   "apex_height_m": 5.0, "flight_duration_ms": 1850}}, lob_in)[0], "lob"),
        "low hairpin (apex 2 m) stays net": (refine_group({**mk("net_shot", -1.8, -0.8, 1.3, 1.0, 20, 45),
            "shuttle_physics_3d": {**mk("net_shot", -1.8, -0.8, 1.3, 1.0, 20, 45)["shuttle_physics_3d"],
                                   "apex_height_m": 2.0, "flight_duration_ms": 800}}, lob_in)[0], "net"),
        "still first shot, low & rising -> serve": (refine_group({**mk("net_shot", -3.0, -2.8, 1.0, 2.2, 30, 20),
            "ball_round": 1}, incoming_info(None), 0.15)[0], "serve"),
        "moving first shot -> not a serve": (refine_group({**mk("net_shot", -3.0, -2.8, 1.0, 2.2, 30, 20),
            "ball_round": 1}, incoming_info(None), 0.8)[0], "net"),
        "still first shot hit downward -> not a serve": (refine_group({**mk("drop", -2.9, -2.0, 2.0, 0.5, 20, -25),
            "ball_round": 1}, incoming_info(None), 0.1)[0] != "serve", True),
        "pre-contact motion: still vs moving vs tracking jump": (
            _between(pre_contact_motion({f: {"near": {"court_xy": [0.0, -3.0 + (0.002 * f)]}} for f in range(85, 100)}, "near", 100, 25.0), 0, 0.1)
            and _between(pre_contact_motion({f: {"near": {"court_xy": [0.0, -3.0 + 0.06 * (f - 85)]}} for f in range(85, 100)}, "near", 100, 25.0), 0.4, 9)
            and _between(pre_contact_motion({f: {"near": {"court_xy": [0.0 if f != 90 else 5.0, -3.0]}} for f in range(85, 100)}, "near", 100, 25.0), 0, 0.1)
            and pre_contact_motion({}, "near", 100, 25.0) is None, True),
    }
    for name, (got, want) in cases.items():
        checks[f"refine: {name}"] = got == want
    st_shots = [c for c in idx["clips"] if c["kind"] == "shot" and c["source"] == "stage4"]
    checks["MECE: every shot has one known class"] = all(c["stroke_class"] in STROKE_CLASS_LABELS for c in st_shots)
    checks["MECE: class belongs to its group"] = all(
        dict((k, g) for k, g, _ in STROKE_CLASSES)[c["stroke_class"]] == c["stroke_group"] for c in st_shots)
    checks["MECE: every facet has exactly one listed value"] = all(
        set(c["facets"]) == set(FACETS) and all(c["facets"][f] in dict(FACETS[f][1]) for f in FACETS) for c in st_shots)
    checks["MECE: rally classes and facets"] = all(
        c["rally_class"] in dict(RALLY_CLASSES) and all(c["facets"][f] in dict(RALLY_FACETS[f][1]) for f in RALLY_FACETS)
        for c in idx["clips"] if c["kind"] == "rally")
    checks["MECE: every group has a class"] = {g for _, g, _ in STROKE_CLASSES} >= set(GROUP_LABELS) - {"push"}
    checks["no push group left (Stage 4 push is redistributed)"] = all(c["stroke_group"] != "push" for c in st_shots)
    checks["facet: fore/back by handedness and side"] = (
        shot_facets({"player_id": "lin_dan", "player_side": "near", "player_kinematics_3d": {"com_pos_3d": [0, -3, 1]}},
                    {"hit_pos_3d": [-0.6, -2.5, 1.2], "landing_pos_3d": [-0.5, 3, 0]},
                    {"shot_index": 3, "is_rally_last": False}, "drive")["side"] == "fore"   # left-hander, near, hit to the left
        and shot_facets({"player_id": "wang_shixian", "player_side": "far", "player_kinematics_3d": {"com_pos_3d": [0, 3, 1]}},
                        {"hit_pos_3d": [-0.6, 2.5, 1.2], "landing_pos_3d": [1.5, -3, 0], "hit_height_m": 1.2},
                        {"shot_index": 3, "is_rally_last": True}, "smash")
        == {"zone": "unknown", "contact": "mid", "side": "fore", "course": "cross", "phase": "last", "incoming": "smash"})
    ok = all(checks.values())
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("self-test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    work = Path(args.work).resolve()
    out = _safe_out(Path(args.out), REPO_ROOT)
    idx = build_index(work, REPO_ROOT, args)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    for m, info in idx["matches"].items():
        print(f"{m}: {info['n_shots']} shots, {info['n_rallies']} rallies, "
              f"{info['n_avatar_linked_shots']} avatar-linked, video={'ok' if info['video_exists'] else 'MISSING'}")
    for vid, v in idx["videos"].items():
        if not v["analyzed"]:
            print(f"{vid}: un-analysed video (manual clips only), fps={v['fps']}, exists={v['exists']}")
    g = Counter(c["stroke_group"] for c in idx["clips"] if c["kind"] == "shot")
    print("stroke groups:", dict(g.most_common()))
    print(f"wrote {_rel(out)} ({out.stat().st_size / 1024:.0f} KiB, {len(idx['clips'])} clips)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
