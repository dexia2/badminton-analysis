#!/usr/bin/env python3
"""Bayesian Posterior Updater for Player Era Parameters (Dirichlet-Multinomial & Normal-Normal).

Updates a player's literature-derived ``era_parameters_prior.json`` using one or more
ShuttleSet-3D JSON/JSONL files (either CV-extracted or simulator-generated), optionally
filtering out QA-rejected rallies via ``qa_decisions.json``.

Statistical models (zero external dependencies, Python 3.9+ stdlib only):
  1. Dirichlet-Multinomial conjugate update:
       - ``shot_type_distribution_prior`` -> ``shot_type_distribution_posterior``
       - ``service_mix_prior`` -> ``service_mix_posterior``
       - ``straight_vs_cross_attack_ratio``
       - ``phase_ratios`` (4 core rally phases: net_play, attack, defense, neutral_rally_build)
  2. Beta-Binomial conjugate update (2-class Dirichlet):
       - ``phase_ratios.unforced_error_rate_prior`` -> ``unforced_error_rate_posterior``
       - ``hold_and_deception.hold_frequency``
  3. Normal-Normal conjugate update (known/empirical observation variance):
       - ``kinematic_movement_priors`` -> ``kinematic_movement_posterior``
         (``smash_initial_speed_kmh_mean``, ``smash_steepness_deg``,
          ``contact_height_ratio``, ``split_step_offset_ms``, ``distance_per_shot_m``)
       - ``hold_and_deception.hold_duration_ms_mean``
       - ``target_rally_length.mean_strokes`` & ``mean_duration_s``

The emitted ``era_parameters_posterior.json`` preserves full compatibility with
``sim/engine/rally_simulator.py --profile-a-json / --profile-b-json``.

Example CLI:
    python3 pipelines/tactics/fit_era_posteriors.py \\
        --prior players/lin_dan/era_parameters_prior.json \\
        --input data/exports/lin_dan_2012_shuttleset_3d.json \\
        --qa-decisions data/qa_decisions.json \\
        --era lin_dan_2012 \\
        --out players/lin_dan/era_parameters_posterior.json

Quick verification:
    python3 pipelines/tactics/fit_era_posteriors.py --synthetic-test
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Shot-Type & Phase Mapping (ShuttleSet-3D <-> era_parameters_prior.json)
# ---------------------------------------------------------------------------

SERVICE_STROKE_TYPES = {"short_service", "long_service"}

ATTACK_STROKE_TYPES = {
    "smash",
    "half_smash",
    "wrist_smash",
    "rush",
    "net_kill",
    "drive",
    "attacking_clear",
}

NET_PLAY_STROKE_TYPES = {
    "net_shot",
    "cross_net",
    "cross_court_net_shot",
    "net_kill",
    "return_net",
    "drop",
    "slice_drop",
    "passive_drop",
    "rush",
}

DEFENSE_STROKE_TYPES = {
    "defensive_return",
    "defensive_return_lob",
    "defensive_return_drive",
    "block",
}

# Prior continuous parameter defaults: (prior_std_tau0, obs_std_sigma_fallback)
CONTINUOUS_PRIOR_SPECS: Dict[str, Tuple[float, float]] = {
    "smash_initial_speed_kmh_mean": (22.0, 32.0),
    "smash_steepness_deg": (3.0, 4.5),
    "contact_height_ratio": (0.08, 0.14),
    "split_step_offset_ms": (18.0, 28.0),
    "distance_per_shot_m": (0.35, 0.75),
    "hold_duration_ms_mean": (25.0, 45.0),
    "mean_strokes": (2.2, 5.5),
    "mean_duration_s": (2.5, 6.0),
}


def map_shuttleset_stroke_to_prior_key(
    record: Dict[str, Any],
    allowed_keys: Set[str],
) -> Optional[str]:
    """Map a ShuttleSet-3D stroke record to a key in ``shot_type_distribution_prior``."""
    raw = str(record.get("stroke_type") or "").strip().lower()
    if not raw or raw == "unknown" or raw in SERVICE_STROKE_TYPES:
        return None

    phys = record.get("shuttle_physics_3d") or {}
    launch_angle = phys.get("launch_angle_deg")
    hit_pos = phys.get("hit_pos_3d")

    # Direct match if already using prior key vocabulary
    if raw in allowed_keys:
        if raw == "clear" and "attacking_clear" in allowed_keys and launch_angle is not None:
            try:
                if float(launch_angle) < 37.5:
                    return "attacking_clear"
            except (TypeError, ValueError):
                pass
        if raw == "lob" and "flat_lift" in allowed_keys and launch_angle is not None:
            try:
                if float(launch_angle) < 43.0:
                    return "flat_lift"
            except (TypeError, ValueError):
                pass
        if raw == "rush" and "net_kill" in allowed_keys and isinstance(hit_pos, list) and len(hit_pos) >= 3:
            try:
                if abs(float(hit_pos[1])) < 1.9 and float(hit_pos[2]) >= 1.55:
                    return "net_kill"
            except (TypeError, ValueError):
                pass
        return raw

    # ShuttleSet-3D -> prior vocabulary crosswalk
    crosswalk = {
        "wrist_smash": "half_smash",
        "passive_drop": "slice_drop",
        "cross_court_net_shot": "cross_net",
        "return_net": "net_shot",
        "defensive_return_lob": "defensive_return",
        "defensive_return_drive": "defensive_return",
    }
    mapped = crosswalk.get(raw)
    if mapped and mapped in allowed_keys:
        return mapped
    return None


def classify_phase(prior_shot_key: str) -> str:
    """Map a prior shot key to one of the 4 core phase_ratios buckets."""
    if prior_shot_key in DEFENSE_STROKE_TYPES:
        return "defense_ratio"
    if prior_shot_key in ("smash", "half_smash", "rush", "net_kill", "drive", "attacking_clear"):
        return "attack_ratio"
    if prior_shot_key in ("net_shot", "cross_net", "drop", "slice_drop"):
        return "net_play_ratio"
    return "neutral_rally_build_ratio"


# ---------------------------------------------------------------------------
# Conjugate Bayesian Updating Primitives
# ---------------------------------------------------------------------------

def dirichlet_multinomial_update(
    prior_probs: Dict[str, float],
    observed_counts: Dict[str, int],
    concentration: float,
) -> Tuple[Dict[str, float], Dict[str, float], float, int]:
    """Perform Dirichlet-Multinomial conjugate update.

    Returns:
        (posterior_probs, posterior_stds, effective_sample_size, total_observed)
    """
    keys = list(prior_probs.keys())
    if not keys:
        return {}, {}, 0.0, 0

    alpha0 = max(1e-6, float(concentration))
    prior_sum = sum(max(0.0, float(prior_probs[k])) for k in keys)
    if prior_sum <= 1e-12:
        norm_prior = {k: 1.0 / len(keys) for k in keys}
    else:
        norm_prior = {k: max(0.0, float(prior_probs[k])) / prior_sum for k in keys}

    n_obs = sum(max(0, int(observed_counts.get(k, 0))) for k in keys)
    ess = alpha0 + n_obs

    post_probs: Dict[str, float] = {}
    post_stds: Dict[str, float] = {}
    for k in keys:
        alpha_post_k = alpha0 * norm_prior[k] + max(0, int(observed_counts.get(k, 0)))
        mean_k = alpha_post_k / ess
        var_k = (mean_k * (1.0 - mean_k)) / (ess + 1.0)
        post_probs[k] = round(mean_k, 6)
        post_stds[k] = round(math.sqrt(max(0.0, var_k)), 6)

    # Renormalize tiny rounding drift onto the largest category so sum == 1.000000
    drift = round(1.0 - sum(post_probs.values()), 6)
    if abs(drift) > 0.0:
        max_k = max(keys, key=lambda k: post_probs[k])
        post_probs[max_k] = round(post_probs[max_k] + drift, 6)

    return post_probs, post_stds, round(ess, 2), n_obs


def beta_binomial_update(
    prior_rate: float,
    successes: int,
    trials: int,
    prior_strength: float,
) -> Tuple[float, float, float]:
    """Perform Beta-Binomial conjugate update for a scalar rate in (0, 1).

    Returns:
        (posterior_mean, posterior_std, effective_sample_size)
    """
    p0 = min(max(float(prior_rate), 1e-4), 1.0 - 1e-4)
    m0 = max(1.0, float(prior_strength))
    a0 = m0 * p0
    b0 = m0 * (1.0 - p0)
    k = max(0, int(successes))
    n = max(k, int(trials))
    a_post = a0 + k
    b_post = b0 + (n - k)
    ess = a_post + b_post
    mean = a_post / ess
    std = math.sqrt((mean * (1.0 - mean)) / (ess + 1.0))
    return round(mean, 6), round(std, 6), round(ess, 2)


def normal_normal_update(
    prior_mean: float,
    observations: Sequence[float],
    prior_std: float,
    obs_std_fallback: float,
) -> Dict[str, Any]:
    """Perform Normal-Normal conjugate update with empirical-Bayes observation variance.

    Returns a summary dict with prior_mean, observed_mean, observed_n,
    posterior_mean, posterior_std, and effective_sample_size.
    """
    mu0 = float(prior_mean)
    tau0 = max(1e-6, float(prior_std))
    sigma_fb = max(1e-6, float(obs_std_fallback))

    clean = [float(x) for x in observations if x is not None and math.isfinite(float(x))]
    n = len(clean)
    if n == 0:
        n0 = (sigma_fb / tau0) ** 2
        return {
            "prior_mean": round(mu0, 4),
            "prior_std": round(tau0, 4),
            "observed_mean": None,
            "observed_std": None,
            "observed_n": 0,
            "posterior_mean": round(mu0, 4),
            "posterior_std": round(tau0, 4),
            "effective_sample_size": round(n0, 2),
        }

    x_bar = statistics.fmean(clean)
    if n >= 3:
        emp_std = statistics.stdev(clean)
        # Shrink empirical std mildly toward fallback to avoid degenerate zero variance
        sigma = math.sqrt(((n - 1) * emp_std * emp_std + 2.0 * sigma_fb * sigma_fb) / (n + 1.0))
    else:
        emp_std = statistics.stdev(clean) if n == 2 else None
        sigma = sigma_fb
    sigma = max(1e-4, sigma)

    prec0 = 1.0 / (tau0 * tau0)
    prec_data = n / (sigma * sigma)
    prec_post = prec0 + prec_data
    mu_post = (prec0 * mu0 + prec_data * x_bar) / prec_post
    tau_post = math.sqrt(1.0 / prec_post)
    n0 = (sigma / tau0) ** 2
    ess = n0 + n

    return {
        "prior_mean": round(mu0, 4),
        "prior_std": round(tau0, 4),
        "observed_mean": round(x_bar, 4),
        "observed_std": round(emp_std, 4) if emp_std is not None else None,
        "observed_n": n,
        "posterior_mean": round(mu_post, 4),
        "posterior_std": round(tau_post, 4),
        "effective_sample_size": round(ess, 2),
    }


# ---------------------------------------------------------------------------
# Data Loading & QA Decisions Filtering
# ---------------------------------------------------------------------------

def load_shuttleset_3d_records(input_paths: Sequence[str | Path]) -> List[Dict[str, Any]]:
    """Load ShuttleSet-3D stroke records from JSON files, JSONL files, or directories."""
    files: List[Path] = []
    for raw_p in input_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
            files.extend(sorted(p.rglob("*.jsonl")))
        else:
            files.append(p)

    records: List[Dict[str, Any]] = []
    for fp in files:
        if fp.suffix.lower() == ".jsonl":
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
            continue

        with fp.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        if isinstance(data, list):
            records.extend(item for item in data if isinstance(item, dict))
        elif isinstance(data, dict):
            for key in ("shuttleset_3d_records", "records", "strokes"):
                if isinstance(data.get(key), list):
                    records.extend(item for item in data[key] if isinstance(item, dict))
                    break
            else:
                if "stroke_type" in data and "rally_id" in data:
                    records.append(data)
    return records


def _is_rejected_decision(val: Any) -> bool:
    """Interpret flexible QA decision values as rejected vs accepted."""
    if isinstance(val, bool):
        return not val
    if isinstance(val, str):
        return val.strip().lower() in {"reject", "rejected", "exclude", "excluded", "drop", "bad", "fail"}
    if isinstance(val, dict):
        if val.get("rejected") is True or val.get("exclude") is True:
            return True
        if val.get("approved") is False or val.get("accepted") is False:
            return True
        for k in ("decision", "status", "review_status", "action"):
            if k in val and _is_rejected_decision(val[k]):
                return True
    return False


def load_rejected_rallies(qa_decisions_path: Optional[str | Path]) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    """Parse ``qa_decisions.json`` into sets of rejected ``(match_id, rally_id)`` pairs and bare ``rally_id``s.

    Supports:
      - ``{"decisions": [{"match_id": ..., "rally_id": ..., "decision": "rejected"}, ...]}``
      - ``{"rejected_rallies": ["match:rally", ...]}`` or list of dicts
      - ``{"match_1:3": "rejected", "5": {"status": "rejected"}}``
      - Top-level list of decision dicts
    """
    rejected_pairs: Set[Tuple[str, str]] = set()
    rejected_ids: Set[str] = set()
    if qa_decisions_path is None:
        return rejected_pairs, rejected_ids

    path = Path(qa_decisions_path)
    if not path.exists():
        raise FileNotFoundError(f"qa_decisions.json not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    def _add_entry(entry: Any) -> None:
        if isinstance(entry, str):
            if ":" in entry:
                m, r = entry.rsplit(":", 1)
                rejected_pairs.add((m.strip(), r.strip()))
            else:
                rejected_ids.add(entry.strip())
        elif isinstance(entry, int):
            rejected_ids.add(str(entry))
        elif isinstance(entry, dict):
            r_id = entry.get("rally_id")
            m_id = entry.get("match_id")
            if r_id is None:
                return
            if m_id is not None:
                rejected_pairs.add((str(m_id), str(r_id)))
            else:
                rejected_ids.add(str(r_id))

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and _is_rejected_decision(item):
                _add_entry(item)
    elif isinstance(data, dict):
        if isinstance(data.get("rejected_rallies"), list):
            for item in data["rejected_rallies"]:
                _add_entry(item)

        handled_list_key = False
        for key in ("decisions", "rallies", "review_queue", "items"):
            if isinstance(data.get(key), list):
                handled_list_key = True
                for item in data[key]:
                    if isinstance(item, dict) and _is_rejected_decision(item):
                        _add_entry(item)

        if not handled_list_key:
            for k, v in data.items():
                if k in ("schema_version", "generated_at_utc", "summary", "config", "rejected_rallies"):
                    continue
                if _is_rejected_decision(v):
                    _add_entry(k)

    return rejected_pairs, rejected_ids


def filter_records_with_qa(
    records: Sequence[Dict[str, Any]],
    rejected_pairs: Set[Tuple[str, str]],
    rejected_ids: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter out QA-rejected strokes and QA-rejected rallies."""
    accepted: List[Dict[str, Any]] = []
    rejected_by_record_qa = 0
    rejected_by_decisions = 0

    for rec in records:
        qa = rec.get("qa_flags") or {}
        review_status = str(qa.get("review_status") or "").lower()
        flags = set(qa.get("flags") or [])
        if review_status == "rejected" or "excluded_from_training" in flags:
            rejected_by_record_qa += 1
            continue

        m_id = str(rec.get("match_id") or "")
        r_id = str(rec.get("rally_id") or "")
        if (m_id, r_id) in rejected_pairs or r_id in rejected_ids:
            rejected_by_decisions += 1
            continue

        accepted.append(rec)

    unique_rallies = {(str(r.get("match_id")), str(r.get("set_id")), str(r.get("rally_id"))) for r in accepted}
    summary = {
        "total_records_loaded": len(records),
        "rejected_by_record_qa": rejected_by_record_qa,
        "rejected_by_qa_decisions": rejected_by_decisions,
        "accepted_records": len(accepted),
        "accepted_rallies": len(unique_rallies),
    }
    return accepted, summary


# ---------------------------------------------------------------------------
# Era Posterior Fitting Engine
# ---------------------------------------------------------------------------

def _record_matches_era(record: Dict[str, Any], era_id: str, era_prior: Dict[str, Any]) -> bool:
    """Check if a ShuttleSet-3D record explicitly tags a given era_policy_id."""
    qa = record.get("qa_flags") or {}
    note = str(qa.get("reviewer_note") or "")
    if era_id in note:
        return True
    era_tags = set(record.get("era_tags") or [])
    if era_id in era_tags:
        return True
    # Heuristic match for known era_tag_enum values
    if era_id in ("lin_dan_2008", "lin_dan_2012") and "lin_dan_prime_2008_2013" in era_tags:
        return True
    if era_id == "lin_dan_2016" and "lin_dan_late_2014_2019" in era_tags:
        return True
    if era_id.startswith("wang_shixian_") and "wang_shixian_career_2010_2016" in era_tags:
        return True
    return False


def _extract_rally_and_player_observations(
    all_accepted_records: Sequence[Dict[str, Any]],
    player_id: str,
    height_m: float,
    prior_shot_keys: Set[str],
) -> Dict[str, Any]:
    """Extract stroke counts, phase counts, attack direction, errors, and kinematics."""
    # Group all accepted records by rally to compute rally length, duration, and consecutive displacement
    rallies: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for rec in all_accepted_records:
        key = (
            str(rec.get("match_id") or ""),
            int(rec.get("set_id") or 1),
            int(rec.get("rally_id") or 0),
        )
        rallies[key].append(rec)

    shot_counts: Counter[str] = Counter()
    raw_stroke_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    phase_counts: Counter[str] = Counter()
    straight_cross_counts: Counter[str] = Counter()

    smash_speeds_kmh: List[float] = []
    smash_steepness_deg: List[float] = []
    contact_height_ratios: List[float] = []
    split_step_offsets: List[float] = []
    hold_durations: List[float] = []
    hold_events = 0
    hold_trials = 0
    distances_per_shot: List[float] = []

    unforced_errors = 0
    player_rally_strokes = 0
    # strokes in rallies whose outcome (lose_reason / getpoint_player) is known: only these can
    # inform the unforced-error rate (CV-extracted rallies often have no outcome labels)
    outcome_known_strokes = 0
    player_total_strokes = 0

    rally_stroke_lengths: List[float] = []
    rally_durations_s: List[float] = []
    observed_rallies = 0

    for _, r_recs in rallies.items():
        r_recs.sort(key=lambda r: int(r.get("ball_round") or 0))
        player_recs = [r for r in r_recs if str(r.get("player_id") or "") == player_id]
        if not player_recs:
            continue

        observed_rallies += 1
        rally_stroke_lengths.append(float(len(r_recs)))
        outcome_known = any(r.get("lose_reason") is not None or r.get("getpoint_player") is not None
                            for r in r_recs)
        if outcome_known:
            outcome_known_strokes += sum(
                1 for r in player_recs
                if str(r.get("stroke_type") or "unknown") not in SERVICE_STROKE_TYPES | {"unknown"})

        # Compute rally duration from time_sec + last shot flight_duration_ms
        t_vals = [float(r["time_sec"]) for r in r_recs if r.get("time_sec") is not None]
        if t_vals:
            last_flight_ms = (r_recs[-1].get("shuttle_physics_3d") or {}).get("flight_duration_ms")
            extra_s = float(last_flight_ms) / 1000.0 if last_flight_ms is not None else 0.6
            dur_s = max(0.2, (max(t_vals) - min(t_vals)) + extra_s)
            rally_durations_s.append(dur_s)

        prev_com: Optional[Tuple[float, float]] = None

        for rec in player_recs:
            player_total_strokes += 1
            raw_type = str(rec.get("stroke_type") or "unknown").strip().lower()
            raw_stroke_counts[raw_type] += 1

            phys = rec.get("shuttle_physics_3d") or {}
            kin = rec.get("player_kinematics_3d") or {}

            if raw_type in SERVICE_STROKE_TYPES:
                service_counts[raw_type] += 1
            else:
                player_rally_strokes += 1
                mapped = map_shuttleset_stroke_to_prior_key(rec, prior_shot_keys)
                if mapped is not None:
                    shot_counts[mapped] += 1
                    phase_counts[classify_phase(mapped)] += 1

                    # Straight vs cross on attacking strokes
                    if mapped in ATTACK_STROKE_TYPES:
                        hit_p = phys.get("hit_pos_3d")
                        land_p = phys.get("landing_pos_3d")
                        if (
                            isinstance(hit_p, list)
                            and isinstance(land_p, list)
                            and len(hit_p) >= 2
                            and len(land_p) >= 2
                        ):
                            dx = abs(float(land_p[0]) - float(hit_p[0]))
                            if dx >= 1.65:
                                straight_cross_counts["cross"] += 1
                            else:
                                straight_cross_counts["straight"] += 1

            # Unforced error proxy: player hit the last shot of the rally and lost via out/net/miss
            lose_reason = rec.get("lose_reason")
            getpoint_player = rec.get("getpoint_player")
            if lose_reason in ("out_of_bounds", "net_fault", "miss_hit") and getpoint_player != player_id:
                unforced_errors += 1

            # Kinematics: smash speed & steepness
            if raw_type in ("smash", "wrist_smash", "half_smash"):
                spd = phys.get("init_speed_mps")
                if spd is not None and float(spd) > 10.0:
                    smash_speeds_kmh.append(float(spd) * 3.6)
                ang = phys.get("launch_angle_deg")
                if ang is not None and float(ang) < 0.0:
                    smash_steepness_deg.append(abs(float(ang)))

            # Overhead contact height ratio
            hit_p = phys.get("hit_pos_3d")
            if (
                raw_type in ("smash", "wrist_smash", "clear", "drop", "passive_drop")
                and isinstance(hit_p, list)
                and len(hit_p) >= 3
                and height_m > 0.5
            ):
                hz = float(hit_p[2])
                if hz >= 1.8:
                    contact_height_ratios.append(hz / height_m)

            # Split-step offset
            sso = kin.get("split_step_offset_ms")
            if sso is not None and int(rec.get("ball_round") or 0) > 1:
                split_step_offsets.append(float(sso))

            # Hold duration & frequency
            hd = kin.get("hold_duration_ms")
            if hd is not None and raw_type not in SERVICE_STROKE_TYPES:
                hd_f = float(hd)
                hold_durations.append(hd_f)
                hold_trials += 1
                if hd_f >= 130.0:
                    hold_events += 1

            # Consecutive movement distance per shot
            com = kin.get("com_pos_3d")
            if isinstance(com, list) and len(com) >= 2:
                curr_com = (float(com[0]), float(com[1]))
                if prev_com is not None:
                    d = math.hypot(curr_com[0] - prev_com[0], curr_com[1] - prev_com[1])
                    if 0.05 <= d <= 9.0:
                        distances_per_shot.append(d)
                prev_com = curr_com

    return {
        "observed_rallies": observed_rallies,
        "observed_strokes_total": player_total_strokes,
        "observed_rally_strokes": player_rally_strokes,
        "observed_serves": sum(service_counts.values()),
        "shot_counts": dict(shot_counts),
        "raw_stroke_counts": dict(raw_stroke_counts),
        "service_counts": dict(service_counts),
        "phase_counts": dict(phase_counts),
        "straight_cross_counts": dict(straight_cross_counts),
        "unforced_errors": unforced_errors,
        "outcome_known_strokes": outcome_known_strokes,
        "hold_events": hold_events,
        "hold_trials": hold_trials,
        "smash_speeds_kmh": smash_speeds_kmh,
        "smash_steepness_deg": smash_steepness_deg,
        "contact_height_ratios": contact_height_ratios,
        "split_step_offsets": split_step_offsets,
        "hold_durations": hold_durations,
        "distances_per_shot": distances_per_shot,
        "rally_stroke_lengths": rally_stroke_lengths,
        "rally_durations_s": rally_durations_s,
    }


def fit_era_posterior(
    era_prior: Dict[str, Any],
    obs: Dict[str, Any],
    concentration_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Produce a posterior era parameter dict from an era prior and extracted observations."""
    era_post = copy.deepcopy(era_prior)
    unc = era_prior.get("prior_uncertainty") or {}
    alpha0 = float(
        concentration_override
        if concentration_override is not None
        else unc.get("dirichlet_concentration", 25.0)
    )
    conf_w = float(unc.get("confidence_weight", 0.25))

    # 1. Shot type distribution (Dirichlet-Multinomial)
    shot_prior = era_prior.get("shot_type_distribution_prior") or {}
    shot_post, shot_std, shot_ess, shot_n = dirichlet_multinomial_update(
        prior_probs=shot_prior,
        observed_counts=obs["shot_counts"],
        concentration=alpha0,
    )
    era_post["shot_type_distribution_posterior"] = shot_post
    l1_shift = round(
        0.5 * sum(abs(shot_post[k] - float(shot_prior[k])) for k in shot_prior),
        6,
    )

    # 2. Service mix (Dirichlet-Multinomial)
    srv_prior = era_prior.get("service_mix_prior") or {"short_service": 0.85, "long_service": 0.15}
    srv_alpha0 = max(5.0, 0.30 * alpha0)
    srv_post, _, srv_ess, srv_n = dirichlet_multinomial_update(
        prior_probs=srv_prior,
        observed_counts=obs["service_counts"],
        concentration=srv_alpha0,
    )
    era_post["service_mix_posterior"] = srv_post

    # 3. Straight vs cross attack ratio (Dirichlet-Multinomial)
    sc_prior = era_prior.get("straight_vs_cross_attack_ratio") or {"straight": 0.68, "cross": 0.32}
    sc_alpha0 = max(6.0, 0.35 * alpha0)
    sc_post, _, sc_ess, sc_n = dirichlet_multinomial_update(
        prior_probs=sc_prior,
        observed_counts=obs["straight_cross_counts"],
        concentration=sc_alpha0,
    )
    era_post["straight_vs_cross_attack_ratio_prior"] = copy.deepcopy(sc_prior)
    era_post["straight_vs_cross_attack_ratio"] = sc_post

    # 4. Phase ratios + unforced error rate
    phase_prior = era_prior.get("phase_ratios") or {}
    core_phase_keys = ["net_play_ratio", "attack_ratio", "defense_ratio", "neutral_rally_build_ratio"]
    core_phase_prior = {k: float(phase_prior.get(k, 0.25)) for k in core_phase_keys}
    core_phase_post, _, phase_ess, _ = dirichlet_multinomial_update(
        prior_probs=core_phase_prior,
        observed_counts=obs["phase_counts"],
        concentration=alpha0,
    )
    phase_post = copy.deepcopy(phase_prior)
    phase_post.update(core_phase_post)
    ue_prior = float(phase_prior.get("unforced_error_rate_prior", 0.09))
    ue_post, _, ue_ess = beta_binomial_update(
        prior_rate=ue_prior,
        successes=obs["unforced_errors"],
        trials=max(obs.get("outcome_known_strokes", obs["observed_rally_strokes"]), 0),
        prior_strength=max(10.0, alpha0),
    )
    phase_post["unforced_error_rate_posterior"] = ue_post
    era_post["phase_ratios_prior"] = copy.deepcopy(phase_prior)
    era_post["phase_ratios"] = phase_post

    # 5. Hold & deception (Beta-Binomial for frequency + Normal-Normal for duration)
    hold_prior = era_prior.get("hold_and_deception") or {}
    hold_post = copy.deepcopy(hold_prior)
    hf_prior = float(hold_prior.get("hold_frequency", 0.25))
    hf_post, _, hf_ess = beta_binomial_update(
        prior_rate=hf_prior,
        successes=obs["hold_events"],
        trials=obs["hold_trials"],
        prior_strength=max(10.0, 0.6 * alpha0),
    )
    hold_post["hold_frequency"] = hf_post

    hd_prior = float(hold_prior.get("hold_duration_ms_mean", 115.0))
    tau0, sig_fb = CONTINUOUS_PRIOR_SPECS["hold_duration_ms_mean"]
    hd_res = normal_normal_update(hd_prior, obs["hold_durations"], tau0, sig_fb)
    hold_post["hold_duration_ms_mean"] = round(hd_res["posterior_mean"], 2)
    era_post["hold_and_deception_prior"] = copy.deepcopy(hold_prior)
    era_post["hold_and_deception"] = hold_post

    # 6. Target rally length (Normal-Normal)
    trl_prior = era_prior.get("target_rally_length") or {}
    trl_post = copy.deepcopy(trl_prior)
    ms_res = normal_normal_update(
        float(trl_prior.get("mean_strokes", 10.0)),
        obs["rally_stroke_lengths"],
        *CONTINUOUS_PRIOR_SPECS["mean_strokes"],
    )
    md_res = normal_normal_update(
        float(trl_prior.get("mean_duration_s", 10.0)),
        obs["rally_durations_s"],
        *CONTINUOUS_PRIOR_SPECS["mean_duration_s"],
    )
    trl_post["mean_strokes"] = round(ms_res["posterior_mean"], 2)
    trl_post["mean_duration_s"] = round(md_res["posterior_mean"], 2)
    era_post["target_rally_length_prior"] = copy.deepcopy(trl_prior)
    era_post["target_rally_length"] = trl_post

    # 7. Kinematic movement parameters (Normal-Normal)
    kin_prior = era_prior.get("kinematic_movement_priors") or {}
    kin_post = copy.deepcopy(kin_prior)
    kin_details: Dict[str, Any] = {
        "hold_duration_ms_mean": hd_res,
        "rally_mean_strokes": ms_res,
        "rally_mean_duration_s": md_res,
    }

    kin_obs_map = {
        "smash_initial_speed_kmh_mean": obs["smash_speeds_kmh"],
        "smash_steepness_deg": obs["smash_steepness_deg"],
        "contact_height_ratio": obs["contact_height_ratios"],
        "split_step_offset_ms": obs["split_step_offsets"],
        "distance_per_shot_m": obs["distances_per_shot"],
    }
    for param_name, values in kin_obs_map.items():
        if param_name not in kin_prior or kin_prior[param_name] is None:
            continue
        tau0, sig_fb = CONTINUOUS_PRIOR_SPECS[param_name]
        # Scale prior std mildly inversely with confidence_weight
        scale = math.sqrt(0.25 / max(0.05, conf_w))
        res = normal_normal_update(float(kin_prior[param_name]), values, tau0 * scale, sig_fb)
        kin_post[param_name] = round(res["posterior_mean"], 3)
        kin_details[param_name] = res

    era_post["kinematic_movement_posterior"] = kin_post
    era_post["source"] = "bayesian_posterior_v1" if obs["observed_strokes_total"] > 0 else era_prior.get("source", "literature_prior_v1")

    # 8. Diagnostics block
    era_post["posterior_diagnostics"] = {
        "conjugate_models": {
            "categorical": "Dirichlet-Multinomial",
            "rates": "Beta-Binomial",
            "continuous_kinematics": "Normal-Normal (empirical-Bayes variance)",
        },
        "observed_rallies": obs["observed_rallies"],
        "observed_strokes_total": obs["observed_strokes_total"],
        "observed_rally_strokes": obs["observed_rally_strokes"],
        "observed_serves": obs["observed_serves"],
        "observed_stroke_counts": {k: int(obs["shot_counts"].get(k, 0)) for k in shot_prior},
        "observed_raw_shuttleset_counts": dict(sorted(obs["raw_stroke_counts"].items())),
        "shot_type_posterior_std": shot_std,
        "shot_distribution_l1_shift": l1_shift,
        "effective_sample_sizes": {
            "shot_type_distribution": shot_ess,
            "service_mix": srv_ess,
            "straight_vs_cross_attack_ratio": sc_ess,
            "phase_ratios": phase_ess,
            "unforced_error_rate": ue_ess,
            "hold_frequency": hf_ess,
            **{k: v["effective_sample_size"] for k, v in kin_details.items()},
        },
        "kinematic_posterior_details": kin_details,
    }
    return era_post


def update_player_posteriors(
    prior_data: Dict[str, Any],
    records: Sequence[Dict[str, Any]],
    rejected_pairs: Set[Tuple[str, str]],
    rejected_ids: Set[str],
    target_era: Optional[str] = None,
    concentration_override: Optional[float] = None,
    prior_source_file: str = "",
    input_files: Sequence[str] = (),
    qa_decisions_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full QA-filtered Bayesian updating for a player's prior JSON."""
    accepted_records, qa_summary = filter_records_with_qa(records, rejected_pairs, rejected_ids)

    player_id = str(prior_data.get("player_id") or "")
    anthro = prior_data.get("anthropometrics") or {}
    height_m = float(anthro.get("height_cm", 175.0)) / 100.0
    eras_prior: Dict[str, Dict[str, Any]] = prior_data.get("eras") or {}

    if target_era is not None and target_era not in eras_prior:
        raise ValueError(
            f"Era '{target_era}' not found in prior JSON. Available: {sorted(eras_prior.keys())}"
        )

    out = copy.deepcopy(prior_data)
    out["source"] = "bayesian_posterior_v1"
    out["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["prior_source_file"] = prior_source_file
    out["input_files"] = list(input_files)
    out["qa_decisions_file"] = qa_decisions_file
    out["qa_filtering_summary"] = qa_summary

    total_updated_strokes = 0
    updated_eras: Dict[str, Dict[str, Any]] = {}

    for era_id, era_prior in eras_prior.items():
        if target_era is not None and era_id != target_era:
            updated_eras[era_id] = copy.deepcopy(era_prior)
            continue

        # Select records for this era: if target_era is explicitly chosen, use all accepted records
        # (so rally-level context is preserved); otherwise prefer records tagged with this era.
        if target_era is not None:
            era_records = accepted_records
        else:
            tagged = [r for r in accepted_records if _record_matches_era(r, era_id, era_prior)]
            era_records = tagged if tagged else accepted_records

        prior_shot_keys = set((era_prior.get("shot_type_distribution_prior") or {}).keys())
        obs = _extract_rally_and_player_observations(
            all_accepted_records=era_records,
            player_id=player_id,
            height_m=height_m,
            prior_shot_keys=prior_shot_keys,
        )
        total_updated_strokes += obs["observed_strokes_total"]
        updated_eras[era_id] = fit_era_posterior(
            era_prior=era_prior,
            obs=obs,
            concentration_override=concentration_override,
        )

    out["eras"] = updated_eras
    out["status"] = (
        "posterior_updated"
        if total_updated_strokes > 0
        else "prior_only_no_matching_observations"
    )
    return out


# ---------------------------------------------------------------------------
# Built-in Synthetic Verification Mode (--synthetic-test)
# ---------------------------------------------------------------------------

def run_synthetic_test(out_path: Optional[str] = None) -> int:
    """Verify Dirichlet-Multinomial, Normal-Normal, and QA rejection filtering end-to-end."""
    rng = random.Random(2026)

    repo_root = Path(__file__).resolve().parents[2]
    default_prior = repo_root / "players" / "lin_dan" / "era_parameters_prior.json"
    if default_prior.exists():
        with default_prior.open("r", encoding="utf-8") as fh:
            prior_data = json.load(fh)
        prior_label = str(default_prior)
    else:
        prior_data = {
            "schema_version": "1.0.0",
            "player_id": "lin_dan",
            "display_name": "Lin Dan (Synthetic)",
            "handedness": "left",
            "anthropometrics": {"height_cm": 178, "weight_kg": 70},
            "eras": {
                "lin_dan_2012": {
                    "era_policy_id": "lin_dan_2012",
                    "shot_type_distribution_prior": {
                        "smash": 0.10, "half_smash": 0.07, "drop": 0.08, "slice_drop": 0.07,
                        "clear": 0.14, "attacking_clear": 0.05, "net_shot": 0.11, "cross_net": 0.04,
                        "net_kill": 0.03, "push": 0.05, "rush": 0.02, "drive": 0.04,
                        "flat_lift": 0.03, "lob": 0.09, "defensive_return": 0.04, "block": 0.04,
                    },
                    "service_mix_prior": {"short_service": 0.91, "long_service": 0.09},
                    "straight_vs_cross_attack_ratio": {"straight": 0.72, "cross": 0.28},
                    "target_rally_length": {"mean_strokes": 10.4, "mean_duration_s": 10.6},
                    "phase_ratios": {
                        "net_play_ratio": 0.23, "attack_ratio": 0.29,
                        "defense_ratio": 0.20, "neutral_rally_build_ratio": 0.28,
                        "unforced_error_rate_prior": 0.075,
                    },
                    "hold_and_deception": {"hold_frequency": 0.26, "hold_duration_ms_mean": 115},
                    "kinematic_movement_priors": {
                        "contact_height_ratio": 1.62, "smash_initial_speed_kmh_mean": 330.0,
                        "smash_steepness_deg": 18.8, "distance_per_shot_m": 2.20,
                        "split_step_offset_ms": 5, "max_sprint_speed_mps": 6.1,
                        "fatigue_resistance_index": 0.92,
                    },
                    "prior_uncertainty": {"confidence_weight": 0.30, "dirichlet_concentration": 30.0},
                }
            },
        }
        prior_label = "<embedded_synthetic_prior>"

    # Synthesize 25 rallies (rallies 21..25 intentionally corrupted and marked rejected in QA)
    records: List[Dict[str, Any]] = []
    for rally_id in range(1, 26):
        is_bad = rally_id > 20
        n_shots = 12 if not is_bad else 6
        t_cur = 0.0
        for rnd in range(1, n_shots + 1):
            is_ld = (rnd % 2 == 1)
            if rnd == 1:
                stype = "short_service" if rng.random() < 0.85 else "long_service"
            elif is_bad:
                # Corrupted rallies have absurd block-only spam & 500 km/h smashes
                stype = "block"
            else:
                # Deliberately smash-heavy & fast synthetic sample to verify posterior shift
                stype = rng.choices(
                    ["smash", "drop", "clear", "net_shot", "lob", "drive", "push", "block"],
                    weights=[0.32, 0.14, 0.14, 0.14, 0.08, 0.08, 0.06, 0.04],
                    k=1,
                )[0]

            init_spd_mps = (
                (rng.gauss(365.0, 12.0) / 3.6) if stype == "smash" else rng.uniform(18.0, 42.0)
            )
            if is_bad:
                init_spd_mps = 140.0
            launch_ang = -rng.uniform(19.0, 23.0) if stype == "smash" else rng.uniform(5.0, 45.0)
            hit_z = rng.uniform(2.85, 3.05) if stype in ("smash", "clear", "drop") else rng.uniform(0.9, 1.5)
            is_last = (rnd == n_shots)
            rec = {
                "schema_version": "1.0.0",
                "match_id": "synthetic_match_001",
                "set_id": 1,
                "rally_id": rally_id,
                "ball_round": rnd,
                "frame_num": int(t_cur * 30),
                "time_sec": round(t_cur, 3),
                "player_id": "lin_dan" if is_ld else "lee_chong_wei",
                "opponent_id": "lee_chong_wei" if is_ld else "lin_dan",
                "stroke_type": stype,
                "getpoint_player": ("lin_dan" if is_last else None),
                "lose_reason": ("in_court_winner" if is_last else None),
                "shuttle_physics_3d": {
                    "hit_pos_3d": [rng.uniform(-1.8, 1.8), -rng.uniform(1.0, 5.5), round(hit_z, 3)],
                    "landing_pos_3d": [rng.uniform(-2.0, 2.0), rng.uniform(1.0, 5.8), 0.0],
                    "init_vel_3d": [0.0, init_spd_mps, 0.0],
                    "init_speed_mps": round(init_spd_mps, 2),
                    "launch_angle_deg": round(launch_ang, 2),
                    "drag_residual_m": 0.02 if not is_bad else 0.95,
                    "flight_duration_ms": 850.0,
                },
                "player_kinematics_3d": {
                    "smpl_frame_ref": None,
                    "com_pos_3d": [rng.uniform(-1.5, 1.5), -rng.uniform(1.5, 4.5), 0.95],
                    "split_step_offset_ms": round(rng.gauss(-5.0, 12.0), 1),
                    "hold_duration_ms": round(rng.gauss(145.0, 20.0), 1),
                    "balance_score": 0.85,
                },
                "era_tags": ["lin_dan_prime_2008_2013", "pre_115cm_service_rule"],
                "qa_flags": {
                    "review_status": "rejected" if rally_id == 25 else "auto_accepted",
                    "anomaly_score": 0.95 if is_bad else 0.05,
                    "flags": ["high_drag_residual"] if is_bad else [],
                    "reviewer_note": "synthetic_test:lin_dan_2012",
                },
            }
            records.append(rec)
            t_cur += 0.9

    # Reject rallies 21..24 via qa_decisions (rally 25 is rejected via record qa_flags)
    rejected_pairs = {("synthetic_match_001", str(rid)) for rid in range(21, 25)}
    posterior = update_player_posteriors(
        prior_data=prior_data,
        records=records,
        rejected_pairs=rejected_pairs,
        rejected_ids=set(),
        target_era="lin_dan_2012",
        prior_source_file=prior_label,
        input_files=["<synthetic_25_rallies>"],
        qa_decisions_file="<synthetic_qa_decisions>",
    )

    qa_s = posterior["qa_filtering_summary"]
    era_p = posterior["eras"]["lin_dan_2012"]
    diag = era_p["posterior_diagnostics"]
    prior_smash = era_p["shot_type_distribution_prior"]["smash"]
    post_smash = era_p["shot_type_distribution_posterior"]["smash"]
    prior_spd = era_p["kinematic_movement_priors"]["smash_initial_speed_kmh_mean"]
    post_spd = era_p["kinematic_movement_posterior"]["smash_initial_speed_kmh_mean"]

    # Sanity assertions
    assert qa_s["accepted_rallies"] == 20, f"Expected 20 accepted rallies, got {qa_s['accepted_rallies']}"
    assert qa_s["rejected_by_qa_decisions"] == 24, f"Expected 24 strokes rejected by qa_decisions, got {qa_s['rejected_by_qa_decisions']}"
    assert qa_s["rejected_by_record_qa"] == 6, f"Expected 6 strokes rejected by record qa_flags, got {qa_s['rejected_by_record_qa']}"
    prob_sum = sum(era_p["shot_type_distribution_posterior"].values())
    assert abs(prob_sum - 1.0) < 1e-5, f"Posterior shot probs sum to {prob_sum}"
    assert post_smash > prior_smash, f"Expected smash share to increase ({prior_smash} -> {post_smash})"
    assert post_spd > prior_spd, f"Expected smash speed to increase ({prior_spd} -> {post_spd})"

    if out_path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(posterior, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[synthetic-test] PASS")
    print(
        f"  QA filtering: {qa_s['total_records_loaded']} loaded -> "
        f"{qa_s['accepted_records']} accepted across {qa_s['accepted_rallies']} rallies "
        f"(rejected: {qa_s['rejected_by_qa_decisions']} via qa_decisions, "
        f"{qa_s['rejected_by_record_qa']} via record qa_flags)"
    )
    print(
        f"  Dirichlet-Multinomial (lin_dan_2012): observed_rally_strokes={diag['observed_rally_strokes']}, "
        f"ESS={diag['effective_sample_sizes']['shot_type_distribution']}, "
        f"smash prior={prior_smash:.3f} -> post={post_smash:.3f}, "
        f"L1_shift={diag['shot_distribution_l1_shift']:.4f}"
    )
    print(
        f"  Normal-Normal (smash speed km/h): prior={prior_spd:.1f} -> post={post_spd:.1f} "
        f"(n={diag['kinematic_posterior_details']['smash_initial_speed_kmh_mean']['observed_n']}, "
        f"ESS={diag['effective_sample_sizes']['smash_initial_speed_kmh_mean']})"
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bayesian (Dirichlet-Multinomial / Normal-Normal) posterior fitter for player era parameters."
    )
    parser.add_argument(
        "--prior",
        type=str,
        default=None,
        help="Path to player's era_parameters_prior.json.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=None,
        help="One or more ShuttleSet-3D JSON/JSONL files or directories.",
    )
    parser.add_argument(
        "--qa-decisions",
        type=str,
        default=None,
        help="Optional path to qa_decisions.json to filter out QA-rejected rallies.",
    )
    parser.add_argument(
        "--era",
        type=str,
        default=None,
        help="Optional specific era_policy_id to update (default: update all matching eras).",
    )
    parser.add_argument(
        "--concentration",
        type=float,
        default=None,
        help="Optional override for Dirichlet prior concentration alpha_0.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path for era_parameters_posterior.json (use '-' for stdout).",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run built-in synthetic Bayesian update & QA-filtering verification.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.synthetic_test:
        return run_synthetic_test(out_path=args.out)

    if not args.prior or not args.input:
        print("Error: --prior and --input are required (unless --synthetic-test is set).", file=sys.stderr)
        return 2

    prior_path = Path(args.prior)
    if not prior_path.exists():
        print(f"Error: prior JSON not found: {prior_path}", file=sys.stderr)
        return 2

    with prior_path.open("r", encoding="utf-8") as fh:
        prior_data = json.load(fh)

    records = load_shuttleset_3d_records(args.input)
    rejected_pairs, rejected_ids = load_rejected_rallies(args.qa_decisions)

    posterior = update_player_posteriors(
        prior_data=prior_data,
        records=records,
        rejected_pairs=rejected_pairs,
        rejected_ids=rejected_ids,
        target_era=args.era,
        concentration_override=args.concentration,
        prior_source_file=str(prior_path),
        input_files=args.input,
        qa_decisions_file=args.qa_decisions,
    )

    payload = json.dumps(posterior, ensure_ascii=False, indent=2) + "\n"
    if args.out is None or args.out == "-":
        sys.stdout.write(payload)
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        qa_s = posterior["qa_filtering_summary"]
        print(
            f"Updated {posterior['player_id']} posteriors ({posterior['status']}) -> {out_path}"
        )
        print(
            f"  Records: {qa_s['total_records_loaded']} loaded, {qa_s['accepted_records']} accepted "
            f"across {qa_s['accepted_rallies']} rallies "
            f"(rejected: {qa_s['rejected_by_record_qa']} record QA, {qa_s['rejected_by_qa_decisions']} qa_decisions)"
        )
        for era_id, era_obj in posterior["eras"].items():
            diag = era_obj.get("posterior_diagnostics")
            if not diag:
                continue
            print(
                f"  Era {era_id}: strokes={diag['observed_strokes_total']} "
                f"(rally={diag['observed_rally_strokes']}, serves={diag['observed_serves']}), "
                f"shot_ESS={diag['effective_sample_sizes']['shot_type_distribution']}, "
                f"L1_shift={diag['shot_distribution_l1_shift']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
