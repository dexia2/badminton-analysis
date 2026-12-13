"""Stage-1 3D Badminton Rally & Match Simulator.

Integrates the 3D quadratic-drag shuttlecock aerodynamics engine
(`sim.physics.shuttle_aerodynamics`) with:
  1. Kinematic player movement (split-step reaction delay, acceleration,
     fatigue decay, shot-aware tactical base recovery, and 3D reach).
  2. Era-conditioned tactical shot-selection policies:
       - lin_dan_2008     (Beijing prime: explosive jump-smash & rapid attack)
       - lin_dan_2012     (London peak: tactical control + lethal counter-attack)
       - lin_dan_2016     (Rio late-career: economy, deception, four-corner control)
       - wang_shixian_2011 (Peak WS four-corner rally & net artistry)
       - wang_shixian_2014 (All England champion: hold deception & sharp pace)
     plus direct JSON loading of `era_parameters_prior.json` or
     `era_parameters_posterior.json` via `--profile-a-json` / `--profile-b-json`.
  3. Replay & ShuttleSet-3D JSON exporter compatible with both
     `sim/viewer/index.html` and `docs/schema/shuttleset_3d_schema.json`.

Zero external dependencies (Python 3.9+ standard library only).

  4. Optional trained Behavioral Cloning policy guidance via
     `--policy-checkpoint <policy_checkpoint.json>` (`PortablePolicyInference`)
     blended with heuristics via `--policy-weight <0..1>`.
  5. Optional Stage-2 SMPL-24 3D skeleton attachment via `--attach-skeleton`
     (`sim.motion.smpl_motion_library.MotionMatcher`), emitting `skeleton_a` /
     `skeleton_b` frames in one command ready for `sim/viewer/index.html`.

Example CLI:
    python3 -m sim.engine.rally_simulator \\
        --player-a lin_dan_2012 \\
        --player-b wang_shixian_2014 \\
        --points 5 \\
        --policy-checkpoint policy_checkpoint.json \\
        --attach-skeleton \\
        --out replay.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from sim.physics.shuttle_aerodynamics import (
        BWFSinglesCourt,
        InverseSolveResult,
        ShuttlePhysicsParams,
        TrajectoryPoint,
        TrajectoryResult,
        Vec3,
        simulate_trajectory,
        solve_initial_velocity_for_angle,
        vec_norm,
    )
except ImportError:  # pragma: no cover - allow direct script execution
    _ROOT = Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from sim.physics.shuttle_aerodynamics import (
        BWFSinglesCourt,
        InverseSolveResult,
        ShuttlePhysicsParams,
        TrajectoryPoint,
        TrajectoryResult,
        Vec3,
        simulate_trajectory,
        solve_initial_velocity_for_angle,
        vec_norm,
    )


# ---------------------------------------------------------------------------
# Era-Conditioned Player Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlayerProfile:
    """Kinematic, reach, fatigue, and tactical parameters for a player-era."""

    policy_id: str
    player_id: str
    display_name: str
    era_label: str
    handedness: str  # "left" or "right"
    height_m: float
    # Kinematics & reach
    v_max: float                # max court sprint speed (m/s)
    a_max: float                # max acceleration (m/s^2)
    react_time: float           # split-step reaction delay (s)
    reach_radius: float         # normal horizontal racket reach (m)
    lunge_reach: float          # max stretched lunge reach (m)
    max_hit_z: float            # max jump/overhead contact height (m)
    max_smash_speed: float      # physical ceiling for initial smash speed (m/s)
    stamina: float              # higher = slower fatigue buildup
    # Precision & deception
    base_aim_sigma: float       # baseline landing dispersion std (m)
    clutch_composure: float     # 0..1; higher = tighter accuracy & discipline in clutch
    deception_hold_ms: float    # typical hold/deception duration (ms)
    # Tactical preferences (relative weights)
    aggression: float           # smash / rush / wrist_smash preference
    net_craft: float            # net_shot / cross_court_net_shot / drop preference
    rally_control: float        # clear / lob / four-corner construction preference
    era_tags: Tuple[str, ...]
    jersey_color: str           # hex hint for 3D viewer
    shot_weights: Optional[Tuple[Tuple[str, float], ...]] = None
    long_service_prob: Optional[float] = None
    profile_source: str = "builtin"


PLAYER_PROFILES: Dict[str, PlayerProfile] = {
    "lin_dan_2008": PlayerProfile(
        policy_id="lin_dan_2008",
        player_id="lin_dan",
        display_name="Lin Dan (2008)",
        era_label="2008 Beijing Prime",
        handedness="left",
        height_m=1.78,
        v_max=5.85,
        a_max=10.2,
        react_time=0.160,
        reach_radius=0.92,
        lunge_reach=1.22,
        max_hit_z=3.08,
        max_smash_speed=114.0,
        stamina=1.08,
        base_aim_sigma=0.26,
        clutch_composure=0.82,
        deception_hold_ms=135.0,
        aggression=1.45,
        net_craft=1.00,
        rally_control=0.88,
        era_tags=("lin_dan_prime_2008_2013", "pre_115cm_service_rule"),
        jersey_color="#e63946",
    ),
    "lin_dan_2012": PlayerProfile(
        policy_id="lin_dan_2012",
        player_id="lin_dan",
        display_name="Lin Dan (2012)",
        era_label="2012 London Peak",
        handedness="left",
        height_m=1.78,
        v_max=5.60,
        a_max=9.6,
        react_time=0.165,
        reach_radius=0.92,
        lunge_reach=1.20,
        max_hit_z=3.02,
        max_smash_speed=108.0,
        stamina=1.12,
        base_aim_sigma=0.20,
        clutch_composure=0.95,
        deception_hold_ms=175.0,
        aggression=1.22,
        net_craft=1.20,
        rally_control=1.18,
        era_tags=("lin_dan_prime_2008_2013", "pre_115cm_service_rule"),
        jersey_color="#d62828",
    ),
    "lin_dan_2016": PlayerProfile(
        policy_id="lin_dan_2016",
        player_id="lin_dan",
        display_name="Lin Dan (2016)",
        era_label="2016 Rio Control",
        handedness="left",
        height_m=1.78,
        v_max=5.15,
        a_max=8.6,
        react_time=0.175,
        reach_radius=0.90,
        lunge_reach=1.16,
        max_hit_z=2.92,
        max_smash_speed=98.0,
        stamina=0.96,
        base_aim_sigma=0.19,
        clutch_composure=0.92,
        deception_hold_ms=205.0,
        aggression=0.88,
        net_craft=1.32,
        rally_control=1.38,
        era_tags=("lin_dan_late_2014_2019", "pre_115cm_service_rule"),
        jersey_color="#f77f00",
    ),
    "wang_shixian_2011": PlayerProfile(
        policy_id="wang_shixian_2011",
        player_id="wang_shixian",
        display_name="Wang Shixian (2011)",
        era_label="2011 Peak Control",
        handedness="right",
        height_m=1.68,
        v_max=5.15,
        a_max=9.0,
        react_time=0.168,
        reach_radius=0.88,
        lunge_reach=1.15,
        max_hit_z=2.74,
        max_smash_speed=88.0,
        stamina=1.20,
        base_aim_sigma=0.20,
        clutch_composure=0.86,
        deception_hold_ms=170.0,
        aggression=0.78,
        net_craft=1.42,
        rally_control=1.38,
        era_tags=("wang_shixian_career_2010_2016", "pre_115cm_service_rule"),
        jersey_color="#0096c7",
    ),
    "wang_shixian_2014": PlayerProfile(
        policy_id="wang_shixian_2014",
        player_id="wang_shixian",
        display_name="Wang Shixian (2014)",
        era_label="2014 All England",
        handedness="right",
        height_m=1.68,
        v_max=5.05,
        a_max=8.8,
        react_time=0.170,
        reach_radius=0.88,
        lunge_reach=1.15,
        max_hit_z=2.70,
        max_smash_speed=90.0,
        stamina=1.16,
        base_aim_sigma=0.18,
        clutch_composure=0.90,
        deception_hold_ms=195.0,
        aggression=0.92,
        net_craft=1.38,
        rally_control=1.32,
        era_tags=("wang_shixian_career_2010_2016", "pre_115cm_service_rule"),
        jersey_color="#00b4d8",
    ),
}


# ---------------------------------------------------------------------------
# JSON Prior / Posterior Profile Bridge
# ---------------------------------------------------------------------------

def _map_prior_shot_dist_to_sim_weights(
    shot_dist: Dict[str, Any],
) -> Optional[Tuple[Tuple[str, float], ...]]:
    """Map era_parameters_{prior,posterior}.json shot keys onto SHOT_SPECS keys."""
    if not isinstance(shot_dist, dict) or not shot_dist:
        return None

    def g(key: str, default: float = 0.0) -> float:
        try:
            v = float(shot_dist.get(key, default))
            return v if math.isfinite(v) and v >= 0.0 else default
        except (TypeError, ValueError):
            return default

    mapped: Dict[str, float] = {
        "smash": g("smash"),
        "wrist_smash": g("half_smash", g("wrist_smash")),
        "drop": g("drop"),
        "passive_drop": g("slice_drop", g("passive_drop")),
        "clear": g("clear") + g("attacking_clear"),
        "net_shot": g("net_shot"),
        "return_net": 0.65 * g("net_shot") + 0.35 * g("block"),
        "cross_court_net_shot": g("cross_net", g("cross_court_net_shot")),
        "rush": g("rush") + g("net_kill"),
        "push": g("push"),
        "drive": g("drive"),
        "lob": g("lob") + g("flat_lift"),
        "defensive_return_lob": 0.65 * g("defensive_return", g("defensive_return_lob")) + 0.35 * g("lob"),
        "defensive_return_drive": 0.55 * g("defensive_return", g("defensive_return_drive")) + 0.45 * g("drive"),
        "block": g("block"),
    }
    total = sum(mapped.values())
    if total <= 1e-9:
        return None
    return tuple((k, round(v / total, 6)) for k, v in sorted(mapped.items()))


def load_player_profile_from_json(
    json_path: str | Path,
    era_id: Optional[str] = None,
) -> PlayerProfile:
    """Load a PlayerProfile from an era_parameters_prior.json or era_parameters_posterior.json file.

    Supports:
      - Multi-era player JSON files with top-level ``eras: {era_id: {...}}``
      - Single-era parameter dicts
      - Direct PlayerProfile-style dicts
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Profile JSON not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")

    # Direct serialized PlayerProfile dict
    if "v_max" in data and "a_max" in data and "max_smash_speed" in data:
        sw_raw = data.get("shot_weights")
        sw = (
            tuple((str(k), float(v)) for k, v in sw_raw.items())
            if isinstance(sw_raw, dict)
            else None
        )
        return PlayerProfile(
            policy_id=str(data.get("policy_id", path.stem)),
            player_id=str(data.get("player_id", "custom_player")),
            display_name=str(data.get("display_name", data.get("policy_id", path.stem))),
            era_label=str(data.get("era_label", "Custom Profile")),
            handedness=str(data.get("handedness", "right")),
            height_m=float(data.get("height_m", 1.75)),
            v_max=float(data["v_max"]),
            a_max=float(data["a_max"]),
            react_time=float(data.get("react_time", 0.168)),
            reach_radius=float(data.get("reach_radius", 0.90)),
            lunge_reach=float(data.get("lunge_reach", 1.18)),
            max_hit_z=float(data.get("max_hit_z", 2.95)),
            max_smash_speed=float(data["max_smash_speed"]),
            stamina=float(data.get("stamina", 1.05)),
            base_aim_sigma=float(data.get("base_aim_sigma", 0.21)),
            clutch_composure=float(data.get("clutch_composure", 0.88)),
            deception_hold_ms=float(data.get("deception_hold_ms", 150.0)),
            aggression=float(data.get("aggression", 1.0)),
            net_craft=float(data.get("net_craft", 1.0)),
            rally_control=float(data.get("rally_control", 1.0)),
            era_tags=tuple(data.get("era_tags", ("modern_bwf_2018_2022",))),
            jersey_color=str(data.get("jersey_color", "#2a9d8f")),
            shot_weights=sw,
            long_service_prob=(
                float(data["long_service_prob"])
                if data.get("long_service_prob") is not None
                else None
            ),
            profile_source=str(path),
        )

    # Multi-era or single-era prior/posterior JSON
    eras = data.get("eras")
    if isinstance(eras, dict) and eras:
        if era_id and era_id in eras:
            selected_era_id = era_id
            era = eras[era_id]
        elif len(eras) == 1:
            selected_era_id = next(iter(eras.keys()))
            era = eras[selected_era_id]
        elif era_id is None:
            selected_era_id = next(iter(eras.keys()))
            era = eras[selected_era_id]
        else:
            raise ValueError(
                f"Era '{era_id}' not found in {path}. Available eras: {sorted(eras.keys())}"
            )
    else:
        era = data
        selected_era_id = str(era.get("era_policy_id") or era_id or path.stem)

    policy_id = str(era.get("era_policy_id") or selected_era_id)
    base = PLAYER_PROFILES.get(policy_id)

    player_id = str(data.get("player_id") or (base.player_id if base else policy_id))
    handedness = str(data.get("handedness") or (base.handedness if base else "right"))
    anthro = data.get("anthropometrics") if isinstance(data.get("anthropometrics"), dict) else {}
    height_cm = anthro.get("height_cm")
    height_m = (
        float(height_cm) / 100.0
        if height_cm is not None
        else (base.height_m if base else 1.75)
    )

    source_tag = str(era.get("source") or data.get("source") or "json")
    is_posterior = "posterior" in source_tag or "shot_type_distribution_posterior" in era
    suffix = " [Post]" if is_posterior else " [Prior]"
    base_display = base.display_name if base else str(data.get("display_name") or policy_id)
    display_name = f"{base_display}{suffix}"
    era_label = str(era.get("label_en") or (base.era_label if base else policy_id))

    shot_dist = (
        era.get("shot_type_distribution_posterior")
        or era.get("shot_type_distribution_prior")
        or era.get("shot_type_distribution")
        or {}
    )
    service_mix = (
        era.get("service_mix_posterior")
        or era.get("service_mix_prior")
        or era.get("service_mix")
        or {}
    )
    phase = era.get("phase_ratios_posterior") or era.get("phase_ratios") or {}
    hold = era.get("hold_and_deception_posterior") or era.get("hold_and_deception") or {}
    kin = (
        era.get("kinematic_movement_posterior")
        or era.get("kinematic_movement_priors")
        or {}
    )

    if "max_sprint_speed_mps" in kin and kin["max_sprint_speed_mps"] is not None:
        v_max = max(4.4, min(6.6, float(kin["max_sprint_speed_mps"]) * 0.92))
    else:
        v_max = base.v_max if base else 5.35
    a_max = round(v_max * 1.72, 2)

    if "split_step_offset_ms" in kin and kin["split_step_offset_ms"] is not None:
        react_time = max(0.130, min(0.230, 0.168 + float(kin["split_step_offset_ms"]) / 2500.0))
    else:
        react_time = base.react_time if base else 0.168

    if "contact_height_ratio" in kin and kin["contact_height_ratio"] is not None:
        max_hit_z = max(2.45, min(3.25, float(kin["contact_height_ratio"]) * height_m + 0.12))
    else:
        max_hit_z = base.max_hit_z if base else round(height_m * 1.62 + 0.12, 3)

    if "smash_initial_speed_kmh_mean" in kin and kin["smash_initial_speed_kmh_mean"] is not None:
        max_smash_speed = max(
            72.0,
            min(128.0, (float(kin["smash_initial_speed_kmh_mean"]) / 3.6) * 1.18),
        )
    else:
        max_smash_speed = base.max_smash_speed if base else 98.0

    if "fatigue_resistance_index" in kin and kin["fatigue_resistance_index"] is not None:
        stamina = max(0.75, min(1.35, 0.55 + 0.65 * float(kin["fatigue_resistance_index"])))
    else:
        stamina = base.stamina if base else 1.08

    ue_rate = phase.get("unforced_error_rate_posterior", phase.get("unforced_error_rate_prior"))
    if ue_rate is not None:
        base_aim_sigma = max(0.14, min(0.34, 0.08 + 1.60 * float(ue_rate)))
    else:
        base_aim_sigma = base.base_aim_sigma if base else 0.21

    if "clutch_gear_shift_delta_attack" in phase and phase["clutch_gear_shift_delta_attack"] is not None:
        clutch_composure = max(
            0.65,
            min(0.98, 0.78 + 1.30 * float(phase["clutch_gear_shift_delta_attack"])),
        )
    else:
        clutch_composure = base.clutch_composure if base else 0.88

    if "hold_duration_ms_mean" in hold and hold["hold_duration_ms_mean"] is not None:
        deception_hold_ms = max(40.0, min(300.0, float(hold["hold_duration_ms_mean"]) * 1.45))
    else:
        deception_hold_ms = base.deception_hold_ms if base else 160.0

    if "attack_ratio" in phase and phase["attack_ratio"] is not None:
        aggression = max(0.55, min(1.85, float(phase["attack_ratio"]) / 0.25))
    else:
        aggression = base.aggression if base else 1.0

    if "net_play_ratio" in phase and phase["net_play_ratio"] is not None:
        net_craft = max(0.65, min(1.85, float(phase["net_play_ratio"]) / 0.22))
    else:
        net_craft = base.net_craft if base else 1.0

    neutral = phase.get("neutral_rally_build_ratio")
    defense = phase.get("defense_ratio")
    if neutral is not None or defense is not None:
        n_val = float(neutral) if neutral is not None else 0.25
        d_val = float(defense) if defense is not None else 0.18
        rally_control = max(0.65, min(1.85, (n_val + 0.5 * d_val) / 0.34))
    else:
        rally_control = base.rally_control if base else 1.0

    reach_radius = base.reach_radius if base else round(0.50 * height_m, 2)
    lunge_reach = base.lunge_reach if base else round(0.67 * height_m, 2)
    era_tags = base.era_tags if base else ("pre_115cm_service_rule",)
    jersey_color = base.jersey_color if base else ("#e63946" if player_id == "lin_dan" else "#0096c7")

    long_srv_prob: Optional[float] = None
    if isinstance(service_mix, dict) and service_mix.get("long_service") is not None:
        long_srv_prob = max(0.02, min(0.60, float(service_mix["long_service"])))

    return PlayerProfile(
        policy_id=policy_id,
        player_id=player_id,
        display_name=display_name,
        era_label=era_label,
        handedness=handedness,
        height_m=round(height_m, 3),
        v_max=round(v_max, 3),
        a_max=a_max,
        react_time=round(react_time, 4),
        reach_radius=reach_radius,
        lunge_reach=lunge_reach,
        max_hit_z=round(max_hit_z, 3),
        max_smash_speed=round(max_smash_speed, 2),
        stamina=round(stamina, 3),
        base_aim_sigma=round(base_aim_sigma, 3),
        clutch_composure=round(clutch_composure, 3),
        deception_hold_ms=round(deception_hold_ms, 1),
        aggression=round(aggression, 3),
        net_craft=round(net_craft, 3),
        rally_control=round(rally_control, 3),
        era_tags=era_tags,
        jersey_color=jersey_color,
        shot_weights=_map_prior_shot_dist_to_sim_weights(shot_dist),
        long_service_prob=long_srv_prob,
        profile_source=str(path),
    )


# ---------------------------------------------------------------------------
# Shot Templates & Court Zone Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShotSpec:
    """Physical and tactical target parameters for a stroke category."""

    stroke_type: str
    elev_range: Tuple[float, float]       # launch elevation angle range (deg)
    y_depth_range: Tuple[float, float]    # target depth on opponent half (m from net)
    x_spread: Tuple[float, float]         # target |x| range (m from center)
    min_net_clearance: float              # desired net clearance (m)
    speed_cap_ratio: float                # fraction of profile.max_smash_speed
    is_attack: bool = False
    is_net_play: bool = False


SHOT_SPECS: Dict[str, ShotSpec] = {
    "short_service": ShotSpec("short_service", (16.0, 22.0), (2.10, 2.55), (0.15, 0.85), 0.10, 0.35, False, True),
    "long_service": ShotSpec("long_service", (45.0, 53.0), (5.65, 6.45), (0.20, 1.35), 1.40, 0.65, False, False),
    "clear": ShotSpec("clear", (34.0, 44.0), (5.55, 6.42), (0.80, 2.28), 1.20, 0.78, False, False),
    "smash": ShotSpec("smash", (-10.5, -5.0), (3.20, 5.20), (1.05, 2.38), 0.08, 1.00, True, False),
    "wrist_smash": ShotSpec("wrist_smash", (-6.0, -1.5), (3.50, 5.45), (1.00, 2.35), 0.10, 0.88, True, False),
    "drop": ShotSpec("drop", (3.0, 9.5), (1.25, 2.40), (0.95, 2.30), 0.10, 0.48, True, True),
    "passive_drop": ShotSpec("passive_drop", (8.0, 15.0), (1.50, 2.80), (0.75, 2.15), 0.14, 0.45, False, True),
    "net_shot": ShotSpec("net_shot", (26.0, 38.0), (0.65, 1.40), (0.65, 2.20), 0.07, 0.30, False, True),
    "cross_court_net_shot": ShotSpec("cross_court_net_shot", (22.0, 32.0), (0.75, 1.50), (1.45, 2.32), 0.08, 0.36, True, True),
    "return_net": ShotSpec("return_net", (26.0, 36.0), (0.85, 1.65), (0.60, 2.05), 0.09, 0.32, False, True),
    "lob": ShotSpec("lob", (40.0, 52.0), (5.45, 6.40), (0.85, 2.28), 1.30, 0.72, False, False),
    "defensive_return_lob": ShotSpec("defensive_return_lob", (44.0, 55.0), (5.10, 6.28), (0.55, 2.10), 1.40, 0.68, False, False),
    "drive": ShotSpec("drive", (3.5, 8.5), (3.80, 5.70), (1.00, 2.30), 0.12, 0.72, True, False),
    "defensive_return_drive": ShotSpec("defensive_return_drive", (9.0, 16.0), (3.60, 5.45), (0.85, 2.20), 0.14, 0.66, False, False),
    "push": ShotSpec("push", (7.0, 14.0), (4.20, 5.90), (1.10, 2.32), 0.14, 0.62, True, False),
    "rush": ShotSpec("rush", (-10.0, -3.0), (2.60, 4.40), (0.85, 2.25), 0.08, 0.85, True, True),
    "block": ShotSpec("block", (14.0, 22.0), (1.25, 2.30), (0.80, 2.20), 0.10, 0.40, False, True),
}


def court_grid_area(x: float, y: float, court: BWFSinglesCourt) -> int:
    """Map (x, y) to ShuttleSet-style 1..16 discrete court grid ID on a half-court."""
    depth = min(max(abs(y) / court.half_length, 0.0), 0.9999)
    lat = min(max((x + court.singles_half_width) / court.singles_width, 0.0), 0.9999)
    row = int(depth * 4)   # 0 (front) .. 3 (back)
    col = int(lat * 4)     # 0 (left) .. 3 (right)
    return row * 4 + col + 1


def compute_clutch_index(score_a: int, score_b: int, target_points: int) -> float:
    """Compute a normalized clutch pressure index in [0, 1] from current score."""
    max_s = max(score_a, score_b)
    diff = abs(score_a - score_b)
    progress = min(max_s / max(float(target_points), 1.0), 1.0)
    closeness = max(0.0, 1.0 - diff / 6.0)
    late_bonus = 0.25 if max_s >= max(target_points - 3, 1) else 0.0
    deuce_bonus = 0.20 if (max_s >= target_points - 1 and diff <= 1) else 0.0
    return round(min(1.0, max(0.0, 0.45 * progress + 0.35 * closeness + late_bonus + deuce_bonus)), 3)


def sprint_lunge_time(distance: float, v_max: float, a_max: float) -> float:
    """Time to reach `distance` with explosive acceleration into a lunge (no full stop required)."""
    if distance <= 1e-6:
        return 0.0
    t_acc = v_max / a_max
    d_acc = 0.5 * a_max * t_acc * t_acc
    if distance <= d_acc:
        return math.sqrt(2.0 * distance / a_max)
    return t_acc + (distance - d_acc) / v_max


def smoothstep(u: float) -> float:
    """C1-smooth Hermite interpolation factor on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Player Runtime State & Interception Model
# ---------------------------------------------------------------------------

@dataclass
class PlayerState:
    key: str               # "A" or "B"
    side: str              # "near" (y < 0) or "far" (y > 0)
    profile: PlayerProfile
    pos: Tuple[float, float]
    fatigue: float = 0.0
    balance: float = 0.95

    @property
    def side_sign(self) -> float:
        return -1.0 if self.side == "near" else 1.0

    def base_pos(self, shuttle_x: float = 0.0, shot_type: str = "clear") -> Tuple[float, float]:
        """Tactical base recovery coordinate conditioned on the shot just played."""
        bx = max(-0.60, min(0.60, 0.26 * shuttle_x))
        if shot_type in ("short_service", "net_shot", "cross_court_net_shot", "return_net"):
            # Guard front-mid court after tight net play / short serve
            by = self.side_sign * 2.35
        elif shot_type in ("drop", "block", "rush"):
            by = self.side_sign * 2.75
        else:
            # Standard center-base after clear / lob / smash / drive
            by = self.side_sign * 3.30
        return (bx, by)

    def effective_v_max(self) -> float:
        return self.profile.v_max * (1.0 - 0.14 * self.fatigue)

    def effective_a_max(self) -> float:
        return self.profile.a_max * (1.0 - 0.16 * self.fatigue)

    def effective_react(self) -> float:
        return self.profile.react_time * (1.0 + 0.18 * self.fatigue)


@dataclass
class InterceptionChoice:
    """Candidate interception point on an incoming shuttle trajectory."""

    point_idx: int
    t_flight: float
    hit_pos: Vec3
    player_target_xy: Tuple[float, float]
    time_margin: float
    balance_score: float
    is_jump_stroke: bool
    split_step_offset_ms: float


def _build_policy_features(
    hitter: PlayerState,
    opponent: PlayerState,
    hit_pos: Vec3,
    balance: float,
    score_a: int,
    score_b: int,
    clutch_index: float,
    set_id: int,
    ball_round: int,
    history: Sequence[Tuple[int, float, float, float]],
    num_classes: int = 18,
    history_len: int = 4,
    singles_half_width: float = 2.59,
    court_half_length: float = 6.70,
) -> List[float]:
    """Construct the 35-dim side-invariant feature vector for PortablePolicyInference."""
    side_sign = hitter.side_sign
    p_x, p_y = hitter.pos
    o_x, o_y = opponent.pos
    hit_x, hit_y, hit_z = hit_pos
    opp_dist = math.hypot(p_x - o_x, p_y - o_y)
    score_diff = float(score_a - score_b) / 21.0

    feat: List[float] = [
        (p_x * (-side_sign)) / singles_half_width,
        abs(p_y) / court_half_length,
        (o_x * (-side_sign)) / singles_half_width,
        abs(o_y) / court_half_length,
        (hit_x * (-side_sign)) / singles_half_width,
        abs(hit_y) / court_half_length,
        hit_z / 3.5,
        float(balance),
        side_sign,
        opp_dist / 14.0,
        score_diff,
        float(clutch_index),
        (set_id - 1) / 2.0,
        min(ball_round / 25.0, 1.0),
        1.0 if ball_round == 1 else 0.0,
    ]
    denom = max(1.0, float(num_classes - 1))
    for h in range(1, history_len + 1):
        if len(history) >= h:
            h_stroke, h_lx, h_ldepth, h_flight_s = history[-h]
            feat.extend([
                h_stroke / denom,
                h_lx / singles_half_width,
                h_ldepth / court_half_length,
                min(h_flight_s / 1.5, 2.0),
                1.0,
            ])
        else:
            feat.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    return feat


# ---------------------------------------------------------------------------
# Core Stage-1 Rally & Match Simulator
# ---------------------------------------------------------------------------

class RallySimulator:
    """Stage-1 3D Badminton Rally & Match Simulator."""

    def __init__(
        self,
        player_a: str = "lin_dan_2012",
        player_b: str = "wang_shixian_2014",
        physics: ShuttlePhysicsParams = ShuttlePhysicsParams(),
        court: BWFSinglesCourt = BWFSinglesCourt(),
        seed: int = 42,
        fps: int = 30,
        max_shots_per_rally: int = 50,
        profile_a: Optional[PlayerProfile] = None,
        profile_b: Optional[PlayerProfile] = None,
        profile_a_json: Optional[str | Path] = None,
        profile_b_json: Optional[str | Path] = None,
        policy_checkpoint: Optional[str | Path] = None,
        policy_weight: float = 0.5,
        attach_skeleton: bool = False,
    ) -> None:
        if profile_a is not None:
            self.profile_a = profile_a
        elif profile_a_json is not None:
            self.profile_a = load_player_profile_from_json(profile_a_json, era_id=player_a)
        else:
            if player_a not in PLAYER_PROFILES:
                raise ValueError(f"Unknown player_a '{player_a}'. Available: {sorted(PLAYER_PROFILES)}")
            self.profile_a = PLAYER_PROFILES[player_a]

        if profile_b is not None:
            self.profile_b = profile_b
        elif profile_b_json is not None:
            self.profile_b = load_player_profile_from_json(profile_b_json, era_id=player_b)
        else:
            if player_b not in PLAYER_PROFILES:
                raise ValueError(f"Unknown player_b '{player_b}'. Available: {sorted(PLAYER_PROFILES)}")
            self.profile_b = PLAYER_PROFILES[player_b]

        self.physics = physics
        self.court = court
        self.rng = random.Random(seed)
        self.seed = seed
        self.fps = fps
        self.max_shots_per_rally = max_shots_per_rally
        if not (0.0 <= float(policy_weight) <= 1.0):
            raise ValueError(f"policy_weight must be in [0.0, 1.0], got {policy_weight}")
        self.policy_weight = float(policy_weight)
        self.policy_checkpoint_path: Optional[str] = None
        self.policy_inference: Any = None
        self._policy_stroke_to_idx: Dict[str, int] = {}
        self._policy_num_classes: int = 18
        self._policy_history_len: int = 4
        self.attach_skeleton = bool(attach_skeleton)

        if policy_checkpoint is not None:
            ckpt_path = Path(policy_checkpoint)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")
            try:
                from pipelines.tactics.train_policy_bc import (
                    HISTORY_LEN as _POL_HIST_LEN,
                    NUM_CLASSES as _POL_NUM_CLASSES,
                    PortablePolicyInference,
                    STROKE_TO_IDX as _POL_STROKE_TO_IDX,
                )
            except ImportError:
                _root = Path(__file__).resolve().parents[2]
                if str(_root) not in sys.path:
                    sys.path.insert(0, str(_root))
                from pipelines.tactics.train_policy_bc import (
                    HISTORY_LEN as _POL_HIST_LEN,
                    NUM_CLASSES as _POL_NUM_CLASSES,
                    PortablePolicyInference,
                    STROKE_TO_IDX as _POL_STROKE_TO_IDX,
                )
            self.policy_inference = PortablePolicyInference.from_file(
                ckpt_path, policy_id=self.profile_a.policy_id
            )
            self.policy_checkpoint_path = str(ckpt_path)
            self._policy_stroke_to_idx = dict(_POL_STROKE_TO_IDX)
            self._policy_num_classes = int(_POL_NUM_CLASSES)
            self._policy_history_len = int(_POL_HIST_LEN)

    # ------------------------------------------------------------------
    # Interception & Movement
    # ------------------------------------------------------------------

    def _find_interception(
        self,
        receiver: PlayerState,
        traj: TrajectoryResult,
    ) -> Optional[InterceptionChoice]:
        """Evaluate whether `receiver` can intercept the shuttle before ground contact."""
        if traj.hit_net:
            return None

        # If shuttle will clearly land out of singles bounds by > 0.16m, elite players leave it
        if traj.landing_pos is not None:
            lx, ly, _ = traj.landing_pos
            out_x = abs(lx) - self.court.singles_half_width
            out_y = abs(ly) - self.court.half_length
            out_margin = max(out_x, out_y)
            if out_margin > 0.16 and self.rng.random() < 0.90:
                return None

        s_sign = receiver.side_sign
        v_max = receiver.effective_v_max()
        a_max = receiver.effective_a_max()
        react = receiver.effective_react()
        prof = receiver.profile

        best_choice: Optional[InterceptionChoice] = None
        best_score = -1e9

        # Sample trajectory points (~every 8 ms if dt=2ms)
        step = max(1, len(traj.points) // 160)
        for idx in range(0, len(traj.points), step):
            pt = traj.points[idx]
            sx, sy, sz = pt.pos
            # Must be on receiver's half and clear of net tape
            if sy * s_sign < 0.22:
                continue
            # Must be within playable vertical envelope
            if sz < 0.22 or sz > prof.max_hit_z:
                continue
            # Don't chase far outside singles sidelines
            if abs(sx) > self.court.singles_half_width + 0.55 or abs(sy) > self.court.half_length + 0.55:
                continue

            dist = math.hypot(sx - receiver.pos[0], sy - receiver.pos[1])
            eff_dist_normal = max(0.0, dist - prof.reach_radius)
            eff_dist_lunge = max(0.0, dist - prof.lunge_reach)

            t_needed_normal = react + sprint_lunge_time(eff_dist_normal, v_max, a_max)
            t_needed_lunge = react + sprint_lunge_time(eff_dist_lunge, v_max, a_max)

            if pt.t < t_needed_lunge:
                continue

            if pt.t >= t_needed_normal:
                margin = pt.t - t_needed_normal
                reach_pen = 0.0
                stand_offset = min(prof.reach_radius * 0.42, dist)
            else:
                margin = pt.t - t_needed_lunge
                reach_pen = 0.32
                stand_offset = min(prof.lunge_reach * 0.68, dist)

            # Player CoM stops slightly behind/beside the exact shuttle contact point
            if dist > 1e-4:
                ux = (sx - receiver.pos[0]) / dist
                uy = (sy - receiver.pos[1]) / dist
                px = sx - ux * stand_offset
                py = sy - uy * stand_offset
            else:
                px, py = sx, sy

            px = max(-self.court.doubles_width * 0.52, min(self.court.doubles_width * 0.52, px))
            py = s_sign * max(0.35, min(self.court.half_length + 0.35, abs(py)))

            # Prefer higher contact point with healthy time margin
            height_bonus = 0.58 * min(sz, 2.80)
            low_pen = 0.72 * max(0.0, 0.90 - sz)
            vz_bonus = 0.15 if pt.vel[2] <= 1.8 else -0.22
            utility = height_bonus + 0.85 * min(margin, 0.45) - reach_pen - low_pen + vz_bonus

            if utility > best_score:
                best_score = utility
                bal = 0.44 + 0.54 * min(margin / 0.36, 1.0) - reach_pen
                if sz < 0.72:
                    bal -= 0.16
                bal = max(0.14, min(0.98, bal))

                is_jump = (sz >= prof.height_m + 0.78) and (bal >= 0.62) and (abs(sy) >= 2.2)
                split_offset_ms = round((react - 0.175) * 1000.0 + self.rng.uniform(-20.0, 20.0), 1)

                best_choice = InterceptionChoice(
                    point_idx=idx,
                    t_flight=pt.t,
                    hit_pos=pt.pos,
                    player_target_xy=(px, py),
                    time_margin=margin,
                    balance_score=bal,
                    is_jump_stroke=is_jump,
                    split_step_offset_ms=split_offset_ms,
                )

        return best_choice

    # ------------------------------------------------------------------
    # Era-Conditioned Shot Selection Policy
    # ------------------------------------------------------------------

    def _select_shot_type(
        self,
        hitter: PlayerState,
        opponent: PlayerState,
        hit_pos: Vec3,
        balance: float,
        ball_round: int,
        clutch_index: float,
        score_a: int = 0,
        score_b: int = 0,
        set_id: int = 1,
        rally_history: Optional[Sequence[Tuple[int, float, float, float]]] = None,
    ) -> str:
        """Sample a tactically realistic ShuttleSet-3D stroke type given state, era profile & optional BC policy."""
        prof = hitter.profile
        _, sy, sz = hit_pos
        depth = abs(sy)

        policy_probs: Optional[Dict[str, float]] = None
        if self.policy_inference is not None and self.policy_weight > 0.0:
            feats = _build_policy_features(
                hitter=hitter,
                opponent=opponent,
                hit_pos=hit_pos,
                balance=balance,
                score_a=score_a,
                score_b=score_b,
                clutch_index=clutch_index,
                set_id=set_id,
                ball_round=ball_round,
                history=rally_history or (),
                num_classes=self._policy_num_classes,
                history_len=self._policy_history_len,
                singles_half_width=self.court.singles_half_width,
                court_half_length=self.court.half_length,
            )
            policy_probs, _ = self.policy_inference.predict_distribution(
                feats, era_id=prof.policy_id
            )

        if ball_round == 1:
            if prof.long_service_prob is not None:
                p_long = max(0.03, min(0.55, prof.long_service_prob - 0.03 * clutch_index))
            else:
                p_long = max(0.12, min(0.38, 0.24 + 0.08 * (prof.rally_control - 1.0) - 0.05 * clutch_index))
            if policy_probs is not None:
                p_pol_long = max(0.0, float(policy_probs.get("long_service", 0.0)))
                p_pol_short = max(0.0, float(policy_probs.get("short_service", 0.0)))
                p_pol_sum = p_pol_long + p_pol_short
                if p_pol_sum > 1e-9:
                    w = self.policy_weight
                    p_long = (1.0 - w) * p_long + w * (p_pol_long / p_pol_sum)
            return "long_service" if self.rng.random() < p_long else "short_service"

        candidates: Dict[str, float] = {}

        if balance < 0.42 or sz < 0.95:
            candidates["defensive_return_lob"] = 1.65 * prof.rally_control
            candidates["defensive_return_drive"] = 1.05 * prof.aggression
            candidates["block"] = 1.25 * prof.net_craft
            candidates["lob"] = 1.10 * prof.rally_control
            if depth < 2.6:
                candidates["return_net"] = 0.90 * prof.net_craft
            else:
                candidates["passive_drop"] = 0.75 * prof.net_craft
        elif depth < 2.45:
            if sz >= 1.55:
                candidates["rush"] = 1.35 * prof.aggression
                candidates["net_shot"] = 1.35 * prof.net_craft
                candidates["cross_court_net_shot"] = 1.15 * prof.net_craft
                candidates["push"] = 1.10 * prof.rally_control
                candidates["lob"] = 1.00 * prof.rally_control
            else:
                candidates["net_shot"] = 1.55 * prof.net_craft
                candidates["cross_court_net_shot"] = 1.20 * prof.net_craft
                candidates["lob"] = 1.55 * prof.rally_control
                candidates["push"] = 0.90 * prof.aggression
        elif sz >= 2.00:
            smash_boost = 1.25 if depth < 4.9 else 0.85
            fatigue_ctrl = 1.0 + 0.35 * hitter.fatigue
            clutch_ctrl = 1.0 + 0.25 * clutch_index * prof.clutch_composure
            candidates["smash"] = 1.50 * prof.aggression * smash_boost * (1.0 - 0.20 * hitter.fatigue)
            candidates["wrist_smash"] = 0.95 * prof.aggression * (0.9 + 0.2 * prof.net_craft)
            candidates["drop"] = 1.48 * prof.net_craft * clutch_ctrl
            candidates["clear"] = 1.40 * prof.rally_control * fatigue_ctrl * clutch_ctrl
            if depth > 4.6:
                candidates["passive_drop"] = 0.45 * prof.net_craft
        else:
            candidates["drive"] = 1.45 * prof.aggression
            candidates["push"] = 1.15 * prof.rally_control
            candidates["drop"] = 1.10 * prof.net_craft
            candidates["block"] = 0.85 * prof.net_craft
            candidates["clear"] = 1.10 * prof.rally_control

        # Tactical awareness of opponent depth
        opp_depth = abs(opponent.pos[1])
        if opp_depth > 4.6:
            for k in ("drop", "net_shot", "cross_court_net_shot", "block"):
                if k in candidates:
                    candidates[k] *= 1.35
        elif opp_depth < 2.2:
            for k in ("clear", "lob", "push", "drive"):
                if k in candidates:
                    candidates[k] *= 1.35

        if prof.shot_weights:
            sw_map = dict(prof.shot_weights)
            matched_vals = [sw_map[k] for k in candidates if k in sw_map and sw_map[k] > 0.0]
            if matched_vals:
                mean_w = sum(matched_vals) / len(matched_vals)
                if mean_w > 1e-9:
                    for k in list(candidates.keys()):
                        if k in sw_map:
                            rel = sw_map[k] / mean_w
                            mod = max(0.45, min(2.20, 0.55 + 0.45 * rel))
                            candidates[k] *= mod

        if policy_probs is not None:
            h_raw = {k: max(0.05, candidates[k]) for k in candidates}
            h_total = sum(h_raw.values())
            p_raw = {k: max(0.0, float(policy_probs.get(k, 0.0))) for k in candidates}
            p_total = sum(p_raw.values())
            w = self.policy_weight
            if p_total > 1e-9 and h_total > 1e-9:
                names = list(candidates.keys())
                weights = [
                    max(1e-6, (1.0 - w) * (h_raw[k] / h_total) + w * (p_raw[k] / p_total))
                    for k in names
                ]
                return self.rng.choices(names, weights=weights, k=1)[0]
            if w >= 1.0:
                valid_non_srv = [k for k in SHOT_SPECS if k not in ("short_service", "long_service")]
                p_all = [max(0.0, float(policy_probs.get(k, 0.0))) for k in valid_non_srv]
                if sum(p_all) > 1e-9:
                    return self.rng.choices(valid_non_srv, weights=p_all, k=1)[0]

        names = list(candidates.keys())
        weights = [max(0.05, candidates[k]) for k in names]
        return self.rng.choices(names, weights=weights, k=1)[0]

    def _choose_target_landing(
        self,
        hitter: PlayerState,
        opponent: PlayerState,
        hit_pos: Vec3,
        spec: ShotSpec,
        balance: float,
        clutch_index: float,
    ) -> Tuple[float, float]:
        """Choose a tactical target (x, y) on the opponent's half-court with realistic noise."""
        opp_sign = opponent.side_sign
        prof = hitter.profile

        target_depth = self.rng.uniform(spec.y_depth_range[0], spec.y_depth_range[1])
        mag_x = self.rng.uniform(spec.x_spread[0], spec.x_spread[1])

        if spec.stroke_type in ("cross_court_net_shot", "short_service"):
            x_sign = -1.0 if hit_pos[0] >= 0.0 else 1.0
        else:
            away_sign = -1.0 if opponent.pos[0] >= 0.0 else 1.0
            x_sign = away_sign if self.rng.random() < 0.72 else -away_sign

        tx = x_sign * mag_x
        ty = opp_sign * target_depth

        off_balance = 1.0 - balance
        clutch_scale = 1.0 - 0.18 * clutch_index * prof.clutch_composure
        sigma = prof.base_aim_sigma * (0.60 + 1.35 * off_balance) * (1.0 + 0.25 * hitter.fatigue) * clutch_scale
        if spec.stroke_type in ("short_service", "long_service"):
            sigma *= 0.40

        tx += self.rng.gauss(0.0, sigma)
        ty += self.rng.gauss(0.0, sigma * 0.85)

        max_x = self.court.singles_half_width + (0.28 if off_balance > 0.45 else 0.08)
        max_y = self.court.half_length + (0.32 if off_balance > 0.45 else 0.10)
        tx = max(-max_x, min(max_x, tx))
        ty = opp_sign * max(0.45, min(max_y, abs(ty)))
        return (tx, ty)

    def _solve_shot_trajectory(
        self,
        hitter: PlayerState,
        hit_pos: Vec3,
        target_xy: Tuple[float, float],
        spec: ShotSpec,
        balance: float,
    ) -> Tuple[Vec3, TrajectoryResult, float]:
        """Compute physical initial velocity and RK4 trajectory for the chosen shot."""
        elev = self.rng.uniform(spec.elev_range[0], spec.elev_range[1])
        if elev < 0.0 and hit_pos[2] < 2.15:
            elev = max(elev, 3.0 + (2.15 - hit_pos[2]) * 10.0)

        target_pos: Vec3 = (target_xy[0], target_xy[1], 0.0)
        off_balance = 1.0 - balance
        allow_net_fault_prob = 0.015 + 0.08 * off_balance + (0.02 if spec.is_net_play else 0.0)

        vel0: Vec3 = (0.0, 0.0, 0.0)
        traj: Optional[TrajectoryResult] = None

        # Fast inverse solve with progressive elevation lift if unintended net clip occurs
        for attempt in range(4):
            cand_elev = elev + attempt * 7.0
            inv: InverseSolveResult = solve_initial_velocity_for_angle(
                pos0=hit_pos,
                landing_pos=target_pos,
                elevation_deg=cand_elev,
                params=self.physics,
                court=self.court,
                dt=0.006,
                tol=4e-2,
                max_iter=20,
            )
            vel0 = inv.initial_velocity
            elev_used = inv.elevation_deg

            # Enforce realistic player speed cap
            speed = vec_norm(vel0)
            max_allowed = hitter.profile.max_smash_speed * spec.speed_cap_ratio
            if speed > max_allowed and speed > 1e-6:
                scale = max_allowed / speed
                vel0 = (vel0[0] * scale, vel0[1] * scale, vel0[2] * scale)

            traj = simulate_trajectory(
                pos0=hit_pos,
                vel0=vel0,
                params=self.physics,
                court=self.court,
                dt=0.002,
                max_time=4.5,
                stop_on_net=True,
                stop_on_ground=True,
            )

            if not traj.hit_net:
                return vel0, traj, elev_used
            if attempt == 0 and self.rng.random() < allow_net_fault_prob:
                return vel0, traj, elev_used

        assert traj is not None
        return vel0, traj, elev

    # ------------------------------------------------------------------
    # Single Rally Simulation
    # ------------------------------------------------------------------

    def simulate_rally(
        self,
        rally_id: int,
        server_key: str,
        score_a: int,
        score_b: int,
        target_points: int,
        match_id: str,
        set_id: int = 1,
        fatigue_a: float = 0.0,
        fatigue_b: float = 0.0,
        frame_offset: int = 0,
        include_frames: bool = True,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, float]:
        """Simulate one complete rally and return (rally_dict, shuttleset_3d_records, fatigue_a, fatigue_b)."""
        clutch_index = compute_clutch_index(score_a, score_b, target_points)

        server_score = score_a if server_key == "A" else score_b
        right_box = (server_score % 2 == 0)

        srv_x_a = 0.72 if right_box else -0.72
        srv_x_b = -0.72 if right_box else 0.72

        if server_key == "A":
            init_a = (srv_x_a, -2.18)
            init_b = (-srv_x_a * 0.85, 2.85)
        else:
            init_b = (srv_x_b, 2.18)
            init_a = (-srv_x_b * 0.85, -2.85)

        state_a = PlayerState("A", "near", self.profile_a, init_a, fatigue=fatigue_a, balance=0.96)
        state_b = PlayerState("B", "far", self.profile_b, init_b, fatigue=fatigue_b, balance=0.96)
        players = {"A": state_a, "B": state_b}

        hitter_key = server_key
        receiver_key = "B" if server_key == "A" else "A"

        rally_time = 0.0
        shots_out: List[Dict[str, Any]] = []
        records_out: List[Dict[str, Any]] = []
        segments: List[Dict[str, Any]] = []
        rally_history: List[Tuple[int, float, float, float]] = []

        winner_key: Optional[str] = None
        lose_reason: str = "in_court_winner"

        srv_state = players[hitter_key]
        next_hit_pos: Vec3 = (
            srv_state.pos[0] + (0.18 if srv_state.profile.handedness == "right" else -0.18),
            srv_state.pos[1] + srv_state.side_sign * -0.15,
            1.08,
        )
        next_balance = 0.96
        next_is_jump = False
        next_split_ms = 0.0

        for ball_round in range(1, self.max_shots_per_rally + 1):
            hitter = players[hitter_key]
            receiver = players[receiver_key]

            shot_type = self._select_shot_type(
                hitter,
                receiver,
                next_hit_pos,
                next_balance,
                ball_round,
                clutch_index,
                score_a=score_a,
                score_b=score_b,
                set_id=set_id,
                rally_history=rally_history,
            )
            spec = SHOT_SPECS[shot_type]
            target_xy = self._choose_target_landing(
                hitter, receiver, next_hit_pos, spec, next_balance, clutch_index
            )
            vel0, traj, elev_deg = self._solve_shot_trajectory(
                hitter, next_hit_pos, target_xy, spec, next_balance
            )

            init_speed = vec_norm(vel0)
            net_clearance = traj.net_crossing.clearance if traj.net_crossing is not None else None

            rel_x = (next_hit_pos[0] - hitter.pos[0]) * (-hitter.side_sign)
            is_forehand_side = (rel_x >= -0.05) if hitter.profile.handedness == "right" else (rel_x <= 0.05)
            aroundhead = (not is_forehand_side) and (next_hit_pos[2] >= 2.05) and (next_balance >= 0.55)
            backhand = (not is_forehand_side) and (not aroundhead)

            interception = self._find_interception(receiver, traj)

            hitter_start_xy = hitter.pos
            receiver_start_xy = receiver.pos

            if interception is not None and ball_round < self.max_shots_per_rally:
                seg_dur = interception.t_flight
                end_pos = interception.hit_pos
                hitter_end_xy = hitter.base_pos(end_pos[0], shot_type)
                receiver_end_xy = interception.player_target_xy
                shot_ends_rally = False
            else:
                seg_dur = (
                    traj.landing_time
                    if traj.landing_time is not None
                    else (traj.points[-1].t if traj.points else 0.5)
                )
                end_pos = traj.landing_pos if traj.landing_pos is not None else traj.points[-1].pos
                hitter_end_xy = hitter.base_pos(end_pos[0], shot_type)
                rx_dir_x = end_pos[0] - receiver.pos[0]
                rx_dir_y = end_pos[1] - receiver.pos[1]
                rx_dist = math.hypot(rx_dir_x, rx_dir_y)
                max_chase = min(rx_dist * 0.65, receiver.effective_v_max() * max(0.0, seg_dur - receiver.effective_react()))
                if rx_dist > 1e-4:
                    receiver_end_xy = (
                        receiver.pos[0] + rx_dir_x / rx_dist * max_chase,
                        receiver.pos[1] + rx_dir_y / rx_dist * max_chase,
                    )
                else:
                    receiver_end_xy = receiver.pos

                shot_ends_rally = True
                if traj.hit_net:
                    winner_key = receiver_key
                    lose_reason = "net_fault"
                elif traj.in_singles_bounds and traj.crossed_to_opponent_court:
                    winner_key = hitter_key
                    lose_reason = "in_court_winner"
                else:
                    winner_key = receiver_key
                    lose_reason = "out_of_bounds"

            dist_h = math.hypot(hitter_end_xy[0] - hitter_start_xy[0], hitter_end_xy[1] - hitter_start_xy[1])
            dist_r = math.hypot(receiver_end_xy[0] - receiver_start_xy[0], receiver_end_xy[1] - receiver_start_xy[1])
            jump_cost = 0.012 if next_is_jump else 0.0
            hitter.fatigue = min(0.95, hitter.fatigue + (0.004 * dist_h + jump_cost) / hitter.profile.stamina)
            receiver.fatigue = min(0.95, receiver.fatigue + (0.005 * dist_r) / receiver.profile.stamina)

            hit_height_cls = 1 if next_hit_pos[2] >= self.court.net_height_center else 2
            hold_ms = round(
                max(
                    20.0,
                    hitter.profile.deception_hold_ms * (0.55 + 0.55 * next_balance) + self.rng.uniform(-25.0, 25.0),
                ),
                1,
            )

            shot_entry: Dict[str, Any] = {
                "round": ball_round,
                "player": hitter_key,
                "player_id": hitter.profile.player_id,
                "policy_id": hitter.profile.policy_id,
                "shot_type": shot_type,
                "hit_time": round(rally_time, 4),
                "flight_duration_s": round(seg_dur, 4),
                "hit_pos": [round(c, 4) for c in next_hit_pos],
                "init_vel": [round(c, 4) for c in vel0],
                "init_speed_mps": round(init_speed, 2),
                "init_speed_kmh": round(init_speed * 3.6, 1),
                "launch_angle_deg": round(elev_deg, 2),
                "landing_pos": [round(c, 4) for c in end_pos],
                "apex_height_m": round(traj.apex_pos[2], 3),
                "net_clearance": round(net_clearance, 3) if net_clearance is not None else None,
                "hit_net": traj.hit_net,
                "in_bounds": traj.in_singles_bounds,
                "balance_score": round(next_balance, 3),
                "is_jump_stroke": next_is_jump,
                "aroundhead": aroundhead,
                "backhand": backhand,
                "hit_height": hit_height_cls,
            }
            shots_out.append(shot_entry)

            frame_num = frame_offset + int(round(rally_time * self.fps))
            com_z_hitter = round(0.94 + (0.42 if next_is_jump else 0.0), 3)
            com_z_opp = 0.92
            ss3d_record: Dict[str, Any] = {
                "schema_version": "1.0.0",
                "source_dataset": (
                    "custom_lin_dan" if hitter.profile.player_id == "lin_dan"
                    else ("custom_wang_shixian" if hitter.profile.player_id == "wang_shixian" else "custom_other")
                ),
                "match_id": match_id,
                "video_id": None,
                "set_id": set_id,
                "rally_id": rally_id,
                "ball_round": ball_round,
                "frame_num": frame_num,
                "time_sec": round(rally_time, 4),
                "player_id": hitter.profile.player_id,
                "opponent_id": receiver.profile.player_id,
                "player_side": hitter.side,
                "roundscore_a": score_a,
                "roundscore_b": score_b,
                "stroke_type": shot_type,
                "stroke_type_confidence": 1.0,
                "aroundhead": aroundhead,
                "backhand": backhand,
                "hit_height": hit_height_cls,
                "hit_area": court_grid_area(next_hit_pos[0], next_hit_pos[1], self.court),
                "landing_area": court_grid_area(end_pos[0], end_pos[1], self.court),
                "hit_pos_2d_px": None,
                "landing_pos_2d_px": None,
                "getpoint_player": players[winner_key].profile.player_id if (shot_ends_rally and winner_key) else None,
                "lose_reason": lose_reason if shot_ends_rally else None,
                "shuttle_physics_3d": {
                    "hit_pos_3d": [round(c, 4) for c in next_hit_pos],
                    "landing_pos_3d": [round(c, 4) for c in end_pos],
                    "init_vel_3d": [round(c, 4) for c in vel0],
                    "init_speed_mps": round(init_speed, 3),
                    "launch_angle_deg": round(elev_deg, 2),
                    "drag_residual_m": 0.0,
                    "apex_height_m": round(traj.apex_pos[2], 3),
                    "flight_duration_ms": round(seg_dur * 1000.0, 1),
                    "drag_length_m": round(self.physics.characteristic_length, 3),
                },
                "player_kinematics_3d": {
                    "smpl_frame_ref": None,
                    "com_pos_3d": [round(hitter_start_xy[0], 4), round(hitter_start_xy[1], 4), com_z_hitter],
                    "opponent_com_pos_3d": [round(receiver_start_xy[0], 4), round(receiver_start_xy[1], 4), com_z_opp],
                    "split_step_offset_ms": next_split_ms,
                    "hold_duration_ms": hold_ms,
                    "balance_score": round(next_balance, 3),
                    "is_jump_stroke": next_is_jump,
                },
                "era_tags": list(hitter.profile.era_tags),
                "qa_flags": {
                    "review_status": "auto_accepted",
                    "anomaly_score": 0.0,
                    "flags": [],
                    "reviewer_note": f"stage1_sim:{hitter.profile.policy_id}",
                },
            }
            records_out.append(ss3d_record)

            segments.append({
                "t_start": rally_time,
                "t_end": rally_time + seg_dur,
                "duration": seg_dur,
                "shot_idx": ball_round - 1,
                "hitter": hitter_key,
                "traj_points": traj.points,
                "a_start": state_a.pos,
                "a_end": hitter_end_xy if hitter_key == "A" else receiver_end_xy,
                "b_start": state_b.pos,
                "b_end": hitter_end_xy if hitter_key == "B" else receiver_end_xy,
                "a_bal": state_a.balance,
                "b_bal": state_b.balance,
                "a_fat": state_a.fatigue,
                "b_fat": state_b.fatigue,
                "hitter_jump": next_is_jump,
                "react": receiver.effective_react(),
            })

            if self._policy_stroke_to_idx:
                s_idx = self._policy_stroke_to_idx.get(
                    shot_type, self._policy_stroke_to_idx.get("unknown", self._policy_num_classes - 1)
                )
                rally_history.append((s_idx, end_pos[0] * (-hitter.side_sign), abs(end_pos[1]), seg_dur))

            hitter.pos = hitter_end_xy
            hitter.balance = min(0.96, hitter.balance + 0.12)
            receiver.pos = receiver_end_xy
            rally_time += seg_dur

            if shot_ends_rally:
                break

            assert interception is not None
            receiver.balance = interception.balance_score
            next_hit_pos = interception.hit_pos
            next_balance = interception.balance_score
            next_is_jump = interception.is_jump_stroke
            next_split_ms = interception.split_step_offset_ms
            hitter_key, receiver_key = receiver_key, hitter_key

        if winner_key is None:
            winner_key = hitter_key

        frames = self._sample_rally_frames(segments, rally_time) if include_frames else []

        new_score_a = score_a + (1 if winner_key == "A" else 0)
        new_score_b = score_b + (1 if winner_key == "B" else 0)

        next_fatigue_a = max(0.0, state_a.fatigue * 0.82)
        next_fatigue_b = max(0.0, state_b.fatigue * 0.82)

        rally_dict: Dict[str, Any] = {
            "rally_id": rally_id,
            "server": server_key,
            "winner": winner_key,
            "lose_reason": lose_reason,
            "score_before": [score_a, score_b],
            "score_after": [new_score_a, new_score_b],
            "clutch_index": clutch_index,
            "duration_sec": round(rally_time, 3),
            "num_shots": len(shots_out),
            "shots": shots_out,
            "frames": frames,
        }
        return rally_dict, records_out, next_fatigue_a, next_fatigue_b

    def _interp_trajectory(self, points: Sequence[TrajectoryPoint], t_local: float) -> Tuple[Vec3, float]:
        """Binary-search and linearly interpolate shuttle (pos, speed) at local flight time."""
        if not points:
            return (0.0, 0.0, 0.0), 0.0
        if t_local <= points[0].t:
            return points[0].pos, vec_norm(points[0].vel)
        if t_local >= points[-1].t:
            return points[-1].pos, vec_norm(points[-1].vel)

        lo, hi = 0, len(points) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if points[mid].t <= t_local:
                lo = mid
            else:
                hi = mid

        p0, p1 = points[lo], points[hi]
        dt = p1.t - p0.t
        alpha = (t_local - p0.t) / dt if dt > 1e-12 else 0.0
        pos = (
            p0.pos[0] + alpha * (p1.pos[0] - p0.pos[0]),
            p0.pos[1] + alpha * (p1.pos[1] - p0.pos[1]),
            p0.pos[2] + alpha * (p1.pos[2] - p0.pos[2]),
        )
        v0 = vec_norm(p0.vel)
        v1 = vec_norm(p1.vel)
        return pos, v0 + alpha * (v1 - v0)

    def _sample_rally_frames(
        self,
        segments: List[Dict[str, Any]],
        total_duration: float,
    ) -> List[Dict[str, Any]]:
        """Sample uniform-timestep 3D frames across all segments of a rally."""
        if not segments:
            return []
        dt = 1.0 / float(self.fps)
        n_frames = max(2, int(math.ceil(total_duration * self.fps)) + 1)
        frames: List[Dict[str, Any]] = []

        seg_idx = 0
        for fi in range(n_frames):
            t = min(fi * dt, total_duration)
            while seg_idx + 1 < len(segments) and t > segments[seg_idx]["t_end"]:
                seg_idx += 1
            seg = segments[seg_idx]
            t_local = max(0.0, t - seg["t_start"])
            dur = max(seg["duration"], 1e-6)

            shuttle_pos, shuttle_speed = self._interp_trajectory(seg["traj_points"], t_local)

            if seg["hitter"] == "A":
                u_a = smoothstep(t_local / dur)
                u_b = smoothstep(max(0.0, t_local - seg["react"]) / max(dur - seg["react"], 0.08))
            else:
                u_b = smoothstep(t_local / dur)
                u_a = smoothstep(max(0.0, t_local - seg["react"]) / max(dur - seg["react"], 0.08))

            ax = seg["a_start"][0] + u_a * (seg["a_end"][0] - seg["a_start"][0])
            ay = seg["a_start"][1] + u_a * (seg["a_end"][1] - seg["a_start"][1])
            bx = seg["b_start"][0] + u_b * (seg["b_end"][0] - seg["b_start"][0])
            by = seg["b_start"][1] + u_b * (seg["b_end"][1] - seg["b_start"][1])

            az = 0.0
            bz = 0.0
            if seg["hitter_jump"] and t_local < 0.24:
                jump_h = 0.42 * math.sin(math.pi * (1.0 - t_local / 0.24))
                if seg["hitter"] == "A":
                    az = max(0.0, jump_h)
                else:
                    bz = max(0.0, jump_h)

            frames.append({
                "t": round(t, 4),
                "shot_idx": seg["shot_idx"],
                "shuttle": [round(shuttle_pos[0], 4), round(shuttle_pos[1], 4), round(shuttle_pos[2], 4)],
                "speed_kmh": round(shuttle_speed * 3.6, 1),
                "player_A": {
                    "pos": [round(ax, 4), round(ay, 4), round(az, 4)],
                    "balance": round(seg["a_bal"], 3),
                    "fatigue": round(seg["a_fat"], 3),
                },
                "player_B": {
                    "pos": [round(bx, 4), round(by, 4), round(bz, 4)],
                    "balance": round(seg["b_bal"], 3),
                    "fatigue": round(seg["b_fat"], 3),
                },
            })
        return frames

    # ------------------------------------------------------------------
    # Full Match / Multi-Rally Simulation
    # ------------------------------------------------------------------

    def simulate_match(
        self,
        target_points: int = 21,
        max_rallies: Optional[int] = None,
        match_id: Optional[str] = None,
        set_id: int = 1,
        include_frames: bool = True,
        attach_skeleton: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Simulate a badminton game to `target_points` (or exact `max_rallies`)."""
        if target_points < 1:
            raise ValueError("target_points must be >= 1.")

        if match_id is None:
            match_id = f"sim_{self.profile_a.policy_id}_vs_{self.profile_b.policy_id}_s{self.seed}"

        score_a = 0
        score_b = 0
        server_key = "A"
        fatigue_a = 0.0
        fatigue_b = 0.0
        rallies: List[Dict[str, Any]] = []
        all_records: List[Dict[str, Any]] = []
        frame_offset = 0
        rally_id = 0

        use_bwf_deuce = target_points >= 21
        cap_points = 30 if use_bwf_deuce else target_points

        while True:
            if max_rallies is not None:
                if rally_id >= max_rallies:
                    break
            else:
                if use_bwf_deuce:
                    if (score_a >= target_points or score_b >= target_points) and abs(score_a - score_b) >= 2:
                        break
                    if score_a >= cap_points or score_b >= cap_points:
                        break
                else:
                    if score_a >= target_points or score_b >= target_points:
                        break

            rally_id += 1
            rally_dict, recs, fatigue_a, fatigue_b = self.simulate_rally(
                rally_id=rally_id,
                server_key=server_key,
                score_a=score_a,
                score_b=score_b,
                target_points=target_points,
                match_id=match_id,
                set_id=set_id,
                fatigue_a=fatigue_a,
                fatigue_b=fatigue_b,
                frame_offset=frame_offset,
                include_frames=include_frames or (self.attach_skeleton if attach_skeleton is None else bool(attach_skeleton)),
            )
            rallies.append(rally_dict)
            all_records.extend(recs)
            score_a, score_b = rally_dict["score_after"]
            server_key = rally_dict["winner"]
            frame_offset += len(rally_dict["frames"]) + 15

        total_shots = sum(r["num_shots"] for r in rallies)
        max_speed_kmh = max(
            (s["init_speed_kmh"] for r in rallies for s in r["shots"]),
            default=0.0,
        )
        winner = "A" if score_a >= score_b else "B"

        replay: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "stage": 1,
            "match_id": match_id,
            "fps": self.fps,
            "target_points": target_points,
            "physics": {
                "terminal_velocity": self.physics.terminal_velocity,
                "gravity": self.physics.gravity,
                "wind": list(self.physics.wind),
            },
            "court": {
                "length": self.court.length,
                "singles_width": self.court.singles_width,
                "doubles_width": self.court.doubles_width,
                "net_height_center": self.court.net_height_center,
                "net_height_post": self.court.net_height_post,
            },
            "players": {
                "A": {
                    "policy_id": self.profile_a.policy_id,
                    "player_id": self.profile_a.player_id,
                    "display_name": self.profile_a.display_name,
                    "era_label": self.profile_a.era_label,
                    "handedness": self.profile_a.handedness,
                    "height_m": self.profile_a.height_m,
                    "side": "near",
                    "jersey_color": self.profile_a.jersey_color,
                    "profile_source": self.profile_a.profile_source,
                },
                "B": {
                    "policy_id": self.profile_b.policy_id,
                    "player_id": self.profile_b.player_id,
                    "display_name": self.profile_b.display_name,
                    "era_label": self.profile_b.era_label,
                    "handedness": self.profile_b.handedness,
                    "height_m": self.profile_b.height_m,
                    "side": "far",
                    "jersey_color": self.profile_b.jersey_color,
                    "profile_source": self.profile_b.profile_source,
                },
            },
            "summary": {
                "winner": winner,
                "winner_name": self.profile_a.display_name if winner == "A" else self.profile_b.display_name,
                "final_score": [score_a, score_b],
                "total_rallies": len(rallies),
                "total_shots": total_shots,
                "avg_shots_per_rally": round(total_shots / max(len(rallies), 1), 2),
                "max_shot_speed_kmh": round(max_speed_kmh, 1),
            },
            "rallies": rallies,
            "shuttleset_3d_records": all_records,
        }
        if self.policy_checkpoint_path is not None:
            replay["policy_checkpoint"] = self.policy_checkpoint_path
            replay["policy_weight"] = self.policy_weight

        do_attach = self.attach_skeleton if attach_skeleton is None else bool(attach_skeleton)
        if do_attach:
            try:
                from sim.motion.smpl_motion_library import MotionMatcher
            except ImportError:
                _root = Path(__file__).resolve().parents[2]
                if str(_root) not in sys.path:
                    sys.path.insert(0, str(_root))
                from sim.motion.smpl_motion_library import MotionMatcher
            replay = MotionMatcher().attach_to_replay(replay)

        return replay


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage-1 3D Badminton Rally & Match Simulator (ShuttleSet-3D compatible)"
    )
    parser.add_argument(
        "--player-a",
        default="lin_dan_2012",
        help=(
            "Policy profile or era_policy_id for Player A (near court, y < 0). "
            f"Built-in: {', '.join(sorted(PLAYER_PROFILES.keys()))}."
        ),
    )
    parser.add_argument(
        "--player-b",
        default="wang_shixian_2014",
        help=(
            "Policy profile or era_policy_id for Player B (far court, y > 0). "
            f"Built-in: {', '.join(sorted(PLAYER_PROFILES.keys()))}."
        ),
    )
    parser.add_argument(
        "--profile-a-json",
        type=str,
        default=None,
        help="Optional path to era_parameters_prior.json or era_parameters_posterior.json for Player A.",
    )
    parser.add_argument(
        "--profile-b-json",
        type=str,
        default=None,
        help="Optional path to era_parameters_prior.json or era_parameters_posterior.json for Player B.",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=21,
        help="Target points to win the game (default: 21; uses BWF deuce rules when >= 21).",
    )
    parser.add_argument(
        "--rallies",
        type=int,
        default=None,
        help="Optional exact number of rallies to simulate (overrides --points termination).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible match simulation.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frame sampling rate in Hz for 3D viewer playback (default: 30).",
    )
    parser.add_argument(
        "--terminal-velocity",
        type=float,
        default=6.8,
        help="Shuttlecock terminal velocity v_T in m/s (default: 6.8).",
    )
    parser.add_argument(
        "--match-id",
        type=str,
        default=None,
        help="Optional custom match_id for exported ShuttleSet-3D records.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=str,
        default=None,
        help="Optional path to policy_checkpoint.json from train_policy_bc.py (PortablePolicyInference).",
    )
    parser.add_argument(
        "--policy-weight",
        type=float,
        default=0.5,
        help="Blend weight in [0.0, 1.0] for policy_checkpoint shot selection vs heuristics (default: 0.5).",
    )
    parser.add_argument(
        "--attach-skeleton",
        action="store_true",
        help="Attach Stage-2 SMPL-24 skeleton_a/skeleton_b frames via MotionMatcher in one step.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="replay.json",
        help="Output path for ShuttleSet-3D-compatible replay JSON (use '-' for stdout).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    physics = ShuttlePhysicsParams(terminal_velocity=args.terminal_velocity)
    sim = RallySimulator(
        player_a=args.player_a,
        player_b=args.player_b,
        physics=physics,
        seed=args.seed,
        fps=args.fps,
        profile_a_json=args.profile_a_json,
        profile_b_json=args.profile_b_json,
        policy_checkpoint=args.policy_checkpoint,
        policy_weight=args.policy_weight,
        attach_skeleton=args.attach_skeleton,
    )
    replay = sim.simulate_match(
        target_points=args.points,
        max_rallies=args.rallies,
        match_id=args.match_id,
    )

    payload = json.dumps(replay, indent=2)
    if args.out == "-":
        sys.stdout.write(payload + "\n")
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        s = replay["summary"]
        print(
            f"Simulated {s['total_rallies']} rallies ({s['total_shots']} shots, "
            f"avg {s['avg_shots_per_rally']:.1f}/rally, peak {s['max_shot_speed_kmh']:.1f} km/h)"
        )
        print(
            f"Result: {replay['players']['A']['display_name']} {s['final_score'][0]} - "
            f"{s['final_score'][1]} {replay['players']['B']['display_name']} "
            f"(Winner: {s['winner_name']})"
        )
        print(f"Saved ShuttleSet-3D replay JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
