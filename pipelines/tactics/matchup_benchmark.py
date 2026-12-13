#!/usr/bin/env python3
"""Monte Carlo Matchup Benchmark CLI for the Stage-1 3D Badminton Simulator.

Runs N 21-point (or custom-target) matches between two player-era profiles via
``sim/engine/rally_simulator.py``—supporting both built-in profiles and custom
``era_parameters_prior.json`` / ``era_parameters_posterior.json`` overrides—and
outputs a clean JSON and Markdown report covering:
  - Win rates (with 95% Wilson confidence intervals) & score margins
  - Average rally length (shots & seconds: mean, std, p50, p90, max)
  - Shot-type shares per player
  - Scoring-shot breakdown (winning shots & error-producing shots)

Zero external dependencies (Python 3.9+ standard library only).

Example CLI:
    python3 pipelines/tactics/matchup_benchmark.py \\
        --player-a lin_dan_2008 \\
        --player-b lin_dan_2012 \\
        --matches 10 \\
        --out-json reports/ld08_vs_ld12.json \\
        --out-md reports/ld08_vs_ld12.md
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from sim.engine.rally_simulator import (
        PLAYER_PROFILES,
        PlayerProfile,
        RallySimulator,
        load_player_profile_from_json,
    )
    from sim.physics.shuttle_aerodynamics import ShuttlePhysicsParams
except ImportError:  # pragma: no cover - allow direct script execution
    _ROOT = Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from sim.engine.rally_simulator import (
        PLAYER_PROFILES,
        PlayerProfile,
        RallySimulator,
        load_player_profile_from_json,
    )
    from sim.physics.shuttle_aerodynamics import ShuttlePhysicsParams


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 100] over a pre-sorted sequence."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def wilson_ci_95(wins: int, total: int) -> Tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


# ---------------------------------------------------------------------------
# Single-Match Worker (pickle-friendly for optional ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _run_single_match(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        player_a,
        player_b,
        profile_a_json,
        profile_b_json,
        target_points,
        seed,
        terminal_velocity,
        fps,
    ) = task
    physics = ShuttlePhysicsParams(terminal_velocity=terminal_velocity)
    sim = RallySimulator(
        player_a=player_a,
        player_b=player_b,
        physics=physics,
        seed=seed,
        fps=fps,
        profile_a_json=profile_a_json,
        profile_b_json=profile_b_json,
    )
    replay = sim.simulate_match(
        target_points=target_points,
        include_frames=False,
    )

    shot_counts_a: Counter[str] = Counter()
    shot_counts_b: Counter[str] = Counter()
    winner_shots_a: Counter[str] = Counter()
    winner_shots_b: Counter[str] = Counter()
    error_shots_a: Counter[str] = Counter()
    error_shots_b: Counter[str] = Counter()
    lose_reasons_for_a_win: Counter[str] = Counter()
    lose_reasons_for_b_win: Counter[str] = Counter()

    rally_shots: List[int] = []
    rally_durations: List[float] = []
    speeds_a: List[float] = []
    speeds_b: List[float] = []

    for rally in replay["rallies"]:
        shots = rally["shots"]
        rally_shots.append(int(rally["num_shots"]))
        rally_durations.append(float(rally["duration_sec"]))

        for s in shots:
            st = s["shot_type"]
            spd = float(s["init_speed_kmh"])
            if s["player"] == "A":
                shot_counts_a[st] += 1
                speeds_a.append(spd)
            else:
                shot_counts_b[st] += 1
                speeds_b.append(spd)

        if not shots:
            continue
        last_shot = shots[-1]
        last_type = last_shot["shot_type"]
        last_hitter = last_shot["player"]
        winner = rally["winner"]
        reason = rally["lose_reason"]

        if winner == "A":
            lose_reasons_for_a_win[reason] += 1
        else:
            lose_reasons_for_b_win[reason] += 1

        if reason == "in_court_winner":
            if winner == "A":
                winner_shots_a[last_type] += 1
            else:
                winner_shots_b[last_type] += 1
        else:
            # Unforced/forced fault committed by last_hitter
            if last_hitter == "A":
                error_shots_a[last_type] += 1
            else:
                error_shots_b[last_type] += 1

    s_a, s_b = replay["summary"]["final_score"]
    return {
        "seed": seed,
        "winner": replay["summary"]["winner"],
        "score_a": int(s_a),
        "score_b": int(s_b),
        "deuce": (s_a >= target_points - 1 and s_b >= target_points - 1 and target_points >= 21),
        "rallies": int(replay["summary"]["total_rallies"]),
        "rally_shots": rally_shots,
        "rally_durations": rally_durations,
        "speeds_a": speeds_a,
        "speeds_b": speeds_b,
        "shot_counts_a": dict(shot_counts_a),
        "shot_counts_b": dict(shot_counts_b),
        "winner_shots_a": dict(winner_shots_a),
        "winner_shots_b": dict(winner_shots_b),
        "error_shots_a": dict(error_shots_a),
        "error_shots_b": dict(error_shots_b),
        "lose_reasons_a_win": dict(lose_reasons_for_a_win),
        "lose_reasons_b_win": dict(lose_reasons_for_b_win),
        "player_a_meta": replay["players"]["A"],
        "player_b_meta": replay["players"]["B"],
    }


# ---------------------------------------------------------------------------
# Benchmark Aggregation & Report Rendering
# ---------------------------------------------------------------------------

def run_benchmark(
    player_a: str = "lin_dan_2008",
    player_b: str = "lin_dan_2012",
    matches: int = 10,
    target_points: int = 21,
    seed: int = 42,
    terminal_velocity: float = 6.8,
    fps: int = 15,
    profile_a_json: Optional[str] = None,
    profile_b_json: Optional[str] = None,
    workers: int = 1,
) -> Dict[str, Any]:
    """Run N Monte Carlo matches and return a structured benchmark report dict."""
    if matches < 1:
        raise ValueError("matches must be >= 1")

    t0 = time.perf_counter()
    tasks = [
        (
            player_a,
            player_b,
            profile_a_json,
            profile_b_json,
            target_points,
            seed + i,
            terminal_velocity,
            fps,
        )
        for i in range(matches)
    ]

    if workers > 1 and matches > 1:
        with ProcessPoolExecutor(max_workers=min(workers, matches)) as pool:
            results = list(pool.map(_run_single_match, tasks))
    else:
        results = [_run_single_match(t) for t in tasks]

    elapsed_s = round(time.perf_counter() - t0, 3)

    wins_a = sum(1 for r in results if r["winner"] == "A")
    wins_b = matches - wins_a
    deuce_matches = sum(1 for r in results if r["deuce"])
    scores_a = [r["score_a"] for r in results]
    scores_b = [r["score_b"] for r in results]
    margins = [r["score_a"] - r["score_b"] for r in results]

    all_rally_shots: List[float] = []
    all_rally_durs: List[float] = []
    all_speeds_a: List[float] = []
    all_speeds_b: List[float] = []

    shot_counts_a: Counter[str] = Counter()
    shot_counts_b: Counter[str] = Counter()
    winner_shots_a: Counter[str] = Counter()
    winner_shots_b: Counter[str] = Counter()
    error_shots_a: Counter[str] = Counter()
    error_shots_b: Counter[str] = Counter()
    reasons_a_win: Counter[str] = Counter()
    reasons_b_win: Counter[str] = Counter()

    for r in results:
        all_rally_shots.extend(float(x) for x in r["rally_shots"])
        all_rally_durs.extend(float(x) for x in r["rally_durations"])
        all_speeds_a.extend(r["speeds_a"])
        all_speeds_b.extend(r["speeds_b"])
        shot_counts_a.update(r["shot_counts_a"])
        shot_counts_b.update(r["shot_counts_b"])
        winner_shots_a.update(r["winner_shots_a"])
        winner_shots_b.update(r["winner_shots_b"])
        error_shots_a.update(r["error_shots_a"])
        error_shots_b.update(r["error_shots_b"])
        reasons_a_win.update(r["lose_reasons_a_win"])
        reasons_b_win.update(r["lose_reasons_b_win"])

    sorted_shots = sorted(all_rally_shots)
    sorted_durs = sorted(all_rally_durs)

    total_shots_a = sum(shot_counts_a.values())
    total_shots_b = sum(shot_counts_b.values())
    all_shot_types = sorted(
        set(shot_counts_a.keys()) | set(shot_counts_b.keys()),
        key=lambda k: shot_counts_a[k] + shot_counts_b[k],
        reverse=True,
    )

    shot_type_shares = {
        st: {
            "A_count": shot_counts_a[st],
            "A_share": round(shot_counts_a[st] / max(total_shots_a, 1), 4),
            "B_count": shot_counts_b[st],
            "B_share": round(shot_counts_b[st] / max(total_shots_b, 1), 4),
        }
        for st in all_shot_types
    }

    total_winners_a = sum(winner_shots_a.values())
    total_winners_b = sum(winner_shots_b.values())
    all_scoring_types = sorted(
        set(winner_shots_a.keys()) | set(winner_shots_b.keys()),
        key=lambda k: winner_shots_a[k] + winner_shots_b[k],
        reverse=True,
    )
    scoring_shot_breakdown = {
        st: {
            "A_winners": winner_shots_a[st],
            "A_winner_share": round(winner_shots_a[st] / max(total_winners_a, 1), 4),
            "B_winners": winner_shots_b[st],
            "B_winner_share": round(winner_shots_b[st] / max(total_winners_b, 1), 4),
        }
        for st in all_scoring_types
    }

    total_errors_a = sum(error_shots_a.values())
    total_errors_b = sum(error_shots_b.values())
    all_error_types = sorted(
        set(error_shots_a.keys()) | set(error_shots_b.keys()),
        key=lambda k: error_shots_a[k] + error_shots_b[k],
        reverse=True,
    )
    error_shot_breakdown = {
        st: {
            "A_errors": error_shots_a[st],
            "A_error_share": round(error_shots_a[st] / max(total_errors_a, 1), 4),
            "B_errors": error_shots_b[st],
            "B_error_share": round(error_shots_b[st] / max(total_errors_b, 1), 4),
        }
        for st in all_error_types
    }

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "matches": matches,
            "target_points": target_points,
            "base_seed": seed,
            "terminal_velocity_mps": terminal_velocity,
            "elapsed_sec": elapsed_s,
        },
        "players": {
            "A": results[0]["player_a_meta"],
            "B": results[0]["player_b_meta"],
        },
        "win_rates": {
            "A_wins": wins_a,
            "B_wins": wins_b,
            "A_win_rate": round(wins_a / matches, 4),
            "B_win_rate": round(wins_b / matches, 4),
            "A_win_rate_ci95": list(wilson_ci_95(wins_a, matches)),
            "B_win_rate_ci95": list(wilson_ci_95(wins_b, matches)),
            "A_avg_points": round(statistics.fmean(scores_a), 2),
            "B_avg_points": round(statistics.fmean(scores_b), 2),
            "avg_point_margin_A_minus_B": round(statistics.fmean(margins), 2),
            "deuce_matches": deuce_matches,
        },
        "rally_length": {
            "total_rallies": len(all_rally_shots),
            "avg_rallies_per_match": round(len(all_rally_shots) / matches, 2),
            "mean_shots": round(statistics.fmean(all_rally_shots), 2) if all_rally_shots else 0.0,
            "std_shots": round(statistics.stdev(all_rally_shots), 2) if len(all_rally_shots) >= 2 else 0.0,
            "p50_shots": round(percentile(sorted_shots, 50.0), 1),
            "p90_shots": round(percentile(sorted_shots, 90.0), 1),
            "max_shots": int(max(sorted_shots)) if sorted_shots else 0,
            "mean_duration_s": round(statistics.fmean(all_rally_durs), 2) if all_rally_durs else 0.0,
            "p50_duration_s": round(percentile(sorted_durs, 50.0), 2),
            "p90_duration_s": round(percentile(sorted_durs, 90.0), 2),
        },
        "speed_kmh": {
            "A_mean": round(statistics.fmean(all_speeds_a), 1) if all_speeds_a else 0.0,
            "A_max": round(max(all_speeds_a), 1) if all_speeds_a else 0.0,
            "B_mean": round(statistics.fmean(all_speeds_b), 1) if all_speeds_b else 0.0,
            "B_max": round(max(all_speeds_b), 1) if all_speeds_b else 0.0,
        },
        "point_outcome_reasons": {
            "A_points_by_reason": dict(reasons_a_win),
            "B_points_by_reason": dict(reasons_b_win),
        },
        "shot_type_shares": shot_type_shares,
        "scoring_shot_breakdown": scoring_shot_breakdown,
        "error_shot_breakdown": error_shot_breakdown,
        "match_scores": [
            {"seed": r["seed"], "winner": r["winner"], "score": [r["score_a"], r["score_b"]], "rallies": r["rallies"]}
            for r in results
        ],
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a clean Markdown benchmark report from the aggregated JSON dict."""
    pa = report["players"]["A"]
    pb = report["players"]["B"]
    cfg = report["config"]
    wr = report["win_rates"]
    rl = report["rally_length"]
    spd = report["speed_kmh"]

    name_a = pa["display_name"]
    name_b = pb["display_name"]

    lines: List[str] = [
        f"# Matchup Benchmark: {name_a} vs {name_b}",
        "",
        f"- **Matches:** {cfg['matches']} × {cfg['target_points']}-point games (seeds `{cfg['base_seed']}..{cfg['base_seed'] + cfg['matches'] - 1}`, elapsed `{cfg['elapsed_sec']}s`)",
        f"- **Player A:** `{pa['policy_id']}` (`{pa.get('profile_source', 'builtin')}`)",
        f"- **Player B:** `{pb['policy_id']}` (`{pb.get('profile_source', 'builtin')}`)",
        "",
        "## Win Rates & Match Summary",
        "",
        "| Metric | " + name_a + " (A) | " + name_b + " (B) |",
        "| --- | ---: | ---: |",
        f"| Wins | {wr['A_wins']} / {cfg['matches']} | {wr['B_wins']} / {cfg['matches']} |",
        f"| Win Rate | {wr['A_win_rate'] * 100:.1f}% | {wr['B_win_rate'] * 100:.1f}% |",
        f"| 95% Wilson CI | [{wr['A_win_rate_ci95'][0] * 100:.1f}%, {wr['A_win_rate_ci95'][1] * 100:.1f}%] | [{wr['B_win_rate_ci95'][0] * 100:.1f}%, {wr['B_win_rate_ci95'][1] * 100:.1f}%] |",
        f"| Avg Points / Game | {wr['A_avg_points']:.2f} | {wr['B_avg_points']:.2f} |",
        f"| Mean / Peak Shot Speed (km/h) | {spd['A_mean']:.1f} / {spd['A_max']:.1f} | {spd['B_mean']:.1f} / {spd['B_max']:.1f} |",
        "",
        "## Rally Length & Point Endings",
        "",
        f"- **Total Rallies:** {rl['total_rallies']} ({rl['avg_rallies_per_match']:.1f}/game, deuce games: {wr['deuce_matches']})",
        f"- **Shots / Rally:** mean **{rl['mean_shots']:.2f}** (std {rl['std_shots']:.2f}, p50 {rl['p50_shots']:.1f}, p90 {rl['p90_shots']:.1f}, max {rl['max_shots']})",
        f"- **Duration / Rally:** mean **{rl['mean_duration_s']:.2f}s** (p50 {rl['p50_duration_s']:.2f}s, p90 {rl['p90_duration_s']:.2f}s)",
        "",
        "## Shot-Type Shares",
        "",
        f"| Shot Type | {name_a} Count | {name_a} Share | {name_b} Count | {name_b} Share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for st, vals in report["shot_type_shares"].items():
        lines.append(
            f"| `{st}` | {vals['A_count']} | {vals['A_share'] * 100:.1f}% | "
            f"{vals['B_count']} | {vals['B_share'] * 100:.1f}% |"
        )

    lines.extend([
        "",
        "## Scoring-Shot Breakdown (In-Court Winners)",
        "",
        f"| Winning Shot | {name_a} Winners | {name_a} Share | {name_b} Winners | {name_b} Share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for st, vals in report["scoring_shot_breakdown"].items():
        lines.append(
            f"| `{st}` | {vals['A_winners']} | {vals['A_winner_share'] * 100:.1f}% | "
            f"{vals['B_winners']} | {vals['B_winner_share'] * 100:.1f}% |"
        )

    if report["error_shot_breakdown"]:
        lines.extend([
            "",
            "## Error-Producing Shots (Out of Bounds / Net Fault)",
            "",
            f"| Fault Shot | {name_a} Errors | {name_a} Share | {name_b} Errors | {name_b} Share |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for st, vals in report["error_shot_breakdown"].items():
            lines.append(
                f"| `{st}` | {vals['A_errors']} | {vals['A_error_share'] * 100:.1f}% | "
                f"{vals['B_errors']} | {vals['B_error_share'] * 100:.1f}% |"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Monte Carlo 21-point matchup benchmark for sim/engine/rally_simulator.py."
    )
    parser.add_argument(
        "--player-a",
        default="lin_dan_2008",
        help=f"Player A policy/era ID (built-in: {', '.join(sorted(PLAYER_PROFILES.keys()))}).",
    )
    parser.add_argument(
        "--player-b",
        default="lin_dan_2012",
        help=f"Player B policy/era ID (built-in: {', '.join(sorted(PLAYER_PROFILES.keys()))}).",
    )
    parser.add_argument(
        "--profile-a-json",
        type=str,
        default=None,
        help="Optional custom era_parameters_{prior,posterior}.json for Player A.",
    )
    parser.add_argument(
        "--profile-b-json",
        type=str,
        default=None,
        help="Optional custom era_parameters_{prior,posterior}.json for Player B.",
    )
    parser.add_argument(
        "-n",
        "--matches",
        type=int,
        default=10,
        help="Number of Monte Carlo matches to simulate (default: 10).",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=21,
        help="Target points per match (default: 21).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed; match i uses seed + i (default: 42).",
    )
    parser.add_argument(
        "--terminal-velocity",
        type=float,
        default=6.8,
        help="Shuttlecock terminal velocity v_T in m/s (default: 6.8).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Nominal FPS metadata for simulator (frames are skipped for speed; default: 15).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional output path for JSON benchmark report.",
    )
    parser.add_argument(
        "--out-md",
        type=str,
        default=None,
        help="Optional output path for Markdown benchmark report.",
    )
    parser.add_argument(
        "--no-stdout-md",
        action="store_true",
        help="Suppress printing the Markdown report to stdout.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_benchmark(
        player_a=args.player_a,
        player_b=args.player_b,
        matches=args.matches,
        target_points=args.points,
        seed=args.seed,
        terminal_velocity=args.terminal_velocity,
        fps=args.fps,
        profile_a_json=args.profile_a_json,
        profile_b_json=args.profile_b_json,
        workers=args.workers,
    )
    md = render_markdown_report(report)

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")

    if not args.no_stdout_md:
        sys.stdout.write(md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
