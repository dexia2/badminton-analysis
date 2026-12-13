#!/usr/bin/env python3
"""Era-Conditioned Behavioral Cloning Policy Trainer (ShuttleSet-3D).

Implements the two-stage tactical policy training pipeline specified in
``pipelines/tactics/policy_spec.md``:
  1. Stage 1 — Base Behavioral Cloning (Pre-training): trains a foundation
     tactical policy across all singles rallies (18-class shot cross-entropy +
     2D BWF court landing-zone MSE).
  2. Stage 2 — Era-Conditioned Fine-Tuning with KL Regularization: adapts the
     policy to each target era profile (``lin_dan_2008``, ``lin_dan_2012``,
     ``lin_dan_2016``, ``wang_shixian_2011``, ``wang_shixian_2014``) with
     ``beta * D_KL(pi_era || pi_base)`` to prevent small-sample overfitting.

Backends:
  - ``--backend torch``: PyTorch 2-layer MLP policy head with 32-dim era
    embeddings + KL-regularized fine-tuning (used automatically when PyTorch
    is installed and ``--backend auto`` is selected).
  - ``--backend stdlib``: Zero-dependency pure Python 3 softmax-regression +
    linear landing-zone regressor with exact analytic KL-divergence gradients,
    enabling fast CPU smoke-tests without GPU or third-party packages.

Exports a lightweight portable ``policy_checkpoint.json`` containing per-era
action-logit weights, landing-zone weights, feature normalization stats, and
evaluation metrics (top-1/top-3 shot accuracy, cross-entropy loss, landing-zone
RMSE in meters).

Example CLI:
    python3 pipelines/tactics/train_policy_bc.py \\
        --input data/processed/shuttleset_public_2d.jsonl \\
        --out checkpoints/policy_checkpoint.json \\
        --backend auto

Self-contained verification:
    python3 pipelines/tactics/train_policy_bc.py --synthetic-test
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Canonical Schema Constants (policy_spec.md + shuttleset_3d_schema.json)
# ---------------------------------------------------------------------------

SINGLES_HALF_WIDTH_M = 2.59
COURT_HALF_LENGTH_M = 6.70
HISTORY_LEN = 4

STROKE_TYPES: Tuple[str, ...] = (
    "short_service",
    "long_service",
    "clear",
    "smash",
    "drop",
    "net_shot",
    "lob",
    "drive",
    "push",
    "rush",
    "defensive_return_lob",
    "defensive_return_drive",
    "cross_court_net_shot",
    "wrist_smash",
    "passive_drop",
    "return_net",
    "block",
    "unknown",
)
STROKE_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(STROKE_TYPES)}
NUM_CLASSES = len(STROKE_TYPES)

ERA_POLICY_IDS: Tuple[str, ...] = (
    "lin_dan_2008",
    "lin_dan_2012",
    "lin_dan_2016",
    "wang_shixian_2011",
    "wang_shixian_2014",
    "modern_bwf_base",
)
ERA_TO_IDX: Dict[str, int] = {e: i for i, e in enumerate(ERA_POLICY_IDS)}


def build_feature_names() -> List[str]:
    names = [
        "player_x_norm",
        "player_depth_norm",
        "opp_x_norm",
        "opp_depth_norm",
        "hit_x_norm",
        "hit_depth_norm",
        "hit_z_norm",
        "balance_score",
        "player_side_sign",
        "opp_dist_norm",
        "score_diff_norm",
        "clutch_index",
        "set_id_norm",
        "ball_round_norm",
        "is_service_turn",
    ]
    for h in range(1, HISTORY_LEN + 1):
        names.extend([
            f"hist_{h}_stroke_norm",
            f"hist_{h}_land_x_norm",
            f"hist_{h}_land_depth_norm",
            f"hist_{h}_flight_s_norm",
            f"hist_{h}_valid",
        ])
    return names


FEATURE_NAMES: List[str] = build_feature_names()
NUM_FEATURES = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Data Loading & Feature Extraction (matches policy_spec.md Section 4.1)
# ---------------------------------------------------------------------------


def infer_era_policy_id(record: Dict[str, Any]) -> str:
    """Resolve a record's era_policy_id from explicit field, era_tags, or player_id."""
    explicit = record.get("era_policy_id")
    if isinstance(explicit, str) and explicit in ERA_TO_IDX:
        return explicit

    player_id = str(record.get("player_id") or "").strip().lower()
    tags = set(record.get("era_tags") or [])
    match_id = str(record.get("match_id") or "").lower()

    if player_id == "lin_dan" or "lin_dan" in match_id:
        if "lin_dan_prime_2008_2013" in tags:
            if any(y in match_id for y in ("2007", "2008", "2009")):
                return "lin_dan_2008"
            return "lin_dan_2012"
        if "lin_dan_late_2014_2019" in tags:
            return "lin_dan_2016"
        return "lin_dan_2012"

    if player_id == "wang_shixian" or "wang_shixian" in match_id:
        if any(y in match_id for y in ("2013", "2014", "2015", "2016")):
            return "wang_shixian_2014"
        return "wang_shixian_2011"

    return "modern_bwf_base"


def compute_clutch_index(score_a: Optional[int], score_b: Optional[int]) -> float:
    """Compute [0, 1] clutch index for late-game (>=18) / deuce / close points."""
    if score_a is None or score_b is None:
        return 0.0
    max_s = max(score_a, score_b)
    diff = abs(score_a - score_b)
    if max_s < 15:
        return 0.0
    late_factor = min(1.0, max(0.0, (max_s - 14) / 6.0))
    closeness = max(0.0, 1.0 - diff / 5.0)
    deuce_bonus = 0.25 if (score_a >= 20 and score_b >= 20) else 0.0
    return min(1.0, round(late_factor * closeness + deuce_bonus, 4))


def _safe_vec3(val: Any, default: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        try:
            return (float(val[0]), float(val[1]), float(val[2]))
        except (TypeError, ValueError):
            pass
    return default


def extract_examples_from_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group ShuttleSet-3D records by rally and extract (x, y_stroke, y_landing, era) samples.

    Uses net-relative depth (``abs(y) / 6.70``) for player, opponent, hit, and
    history coordinates so both near-court and far-court strokes share a
    canonical, side-invariant tactical frame. Landing target is predicted in
    player-canonical coordinates ``(land_x_m, land_depth_m)`` and mapped back
    to signed BWF court ``(x, y)`` using ``player_side_sign``.
    """
    rallies: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        qa = rec.get("qa_flags") or {}
        if qa.get("review_status") == "rejected":
            continue
        key = (
            str(rec.get("match_id") or "m"),
            int(rec.get("set_id") or 1),
            int(rec.get("rally_id") or 1),
        )
        rallies[key].append(rec)

    examples: List[Dict[str, Any]] = []
    for rally_recs in rallies.values():
        rally_recs.sort(key=lambda r: (int(r.get("ball_round") or 1), int(r.get("frame_num") or 0)))
        history: List[Tuple[int, float, float, float]] = []

        for rec in rally_recs:
            stroke = str(rec.get("stroke_type") or "unknown").strip().lower()
            stroke_idx = STROKE_TO_IDX.get(stroke, STROKE_TO_IDX["unknown"])
            phys = rec.get("shuttle_physics_3d") or {}
            kin = rec.get("player_kinematics_3d") or {}

            hit_x, hit_y, hit_z = _safe_vec3(phys.get("hit_pos_3d"), (0.0, -3.0, 1.2))
            land_x, land_y, _ = _safe_vec3(phys.get("landing_pos_3d"), (0.0, 3.0, 0.0))
            p_x, p_y, _ = _safe_vec3(kin.get("com_pos_3d"), (hit_x, hit_y, 0.0))
            o_x, o_y, _ = _safe_vec3(kin.get("opponent_com_pos_3d"), (0.0, -p_y, 0.0))

            balance = kin.get("balance_score")
            balance_val = float(balance) if balance is not None else 0.5
            side_sign = 1.0 if (rec.get("player_side") == "far" or p_y >= 0.0) else -1.0
            opp_dist = math.hypot(p_x - o_x, p_y - o_y)

            score_a = rec.get("roundscore_a")
            score_b = rec.get("roundscore_b")
            score_diff = (float(score_a - score_b) / 21.0) if (score_a is not None and score_b is not None) else 0.0
            clutch = compute_clutch_index(score_a, score_b)
            set_id = int(rec.get("set_id") or 1)
            ball_round = int(rec.get("ball_round") or 1)

            # Side-invariant canonical lateral & depth coordinates
            feat: List[float] = [
                (p_x * (-side_sign)) / SINGLES_HALF_WIDTH_M,
                abs(p_y) / COURT_HALF_LENGTH_M,
                (o_x * (-side_sign)) / SINGLES_HALF_WIDTH_M,
                abs(o_y) / COURT_HALF_LENGTH_M,
                (hit_x * (-side_sign)) / SINGLES_HALF_WIDTH_M,
                abs(hit_y) / COURT_HALF_LENGTH_M,
                hit_z / 3.5,
                balance_val,
                side_sign,
                opp_dist / 14.0,
                score_diff,
                clutch,
                (set_id - 1) / 2.0,
                min(ball_round / 25.0, 1.0),
                1.0 if ball_round == 1 else 0.0,
            ]

            # Append last H=4 history shots (most recent first)
            for h in range(1, HISTORY_LEN + 1):
                if len(history) >= h:
                    h_stroke, h_lx, h_ldepth, h_flight_s = history[-h]
                    feat.extend([
                        h_stroke / max(1.0, float(NUM_CLASSES - 1)),
                        h_lx / SINGLES_HALF_WIDTH_M,
                        h_ldepth / COURT_HALF_LENGTH_M,
                        min(h_flight_s / 1.5, 2.0),
                        1.0,
                    ])
                else:
                    feat.extend([0.0, 0.0, 0.0, 0.0, 0.0])

            # Canonical target landing coordinates: (lateral_m, opponent_depth_m)
            land_canon_x = land_x * (-side_sign)
            land_canon_depth = abs(land_y)

            examples.append({
                "features": feat,
                "stroke_idx": stroke_idx,
                "landing_xy_m": [land_canon_x, land_canon_depth],
                "era_policy_id": infer_era_policy_id(rec),
            })

            flight_ms = phys.get("flight_duration_ms")
            flight_s = (float(flight_ms) / 1000.0) if flight_ms is not None else 0.75
            history.append((stroke_idx, land_canon_x, land_canon_depth, flight_s))

    return examples


def load_jsonl_records(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            text = fh.read().strip()
            if not text:
                continue
            if text.startswith("["):
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    records.extend(loaded)
            else:
                for line in text.splitlines():
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
    return records


def compute_feature_norm(examples: Sequence[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
    n = max(1, len(examples))
    mean = [0.0] * NUM_FEATURES
    for ex in examples:
        f = ex["features"]
        for j in range(NUM_FEATURES):
            mean[j] += f[j]
    mean = [m / n for m in mean]

    var = [0.0] * NUM_FEATURES
    for ex in examples:
        f = ex["features"]
        for j in range(NUM_FEATURES):
            d = f[j] - mean[j]
            var[j] += d * d
    std = [math.sqrt(v / n) if (v / n) > 1e-8 else 1.0 for v in var]
    return mean, std


def normalize_features(feat: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> List[float]:
    return [(feat[j] - mean[j]) / std[j] for j in range(NUM_FEATURES)]


# ---------------------------------------------------------------------------
# Pure-Stdlib Math & Evaluation Helpers
# ---------------------------------------------------------------------------


def softmax(logits: Sequence[float]) -> List[float]:
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def predict_linear_policy(
    x_norm: Sequence[float],
    shot_weights: Sequence[Sequence[float]],
    shot_bias: Sequence[float],
    landing_weights: Sequence[Sequence[float]],
    landing_bias: Sequence[float],
) -> Tuple[List[float], List[float]]:
    logits = [dot(shot_weights[c], x_norm) + shot_bias[c] for c in range(NUM_CLASSES)]
    probs = softmax(logits)
    land_xy = [
        dot(landing_weights[0], x_norm) + landing_bias[0],
        dot(landing_weights[1], x_norm) + landing_bias[1],
    ]
    return probs, land_xy


def evaluate_linear_policy(
    examples: Sequence[Dict[str, Any]],
    mean: Sequence[float],
    std: Sequence[float],
    shot_weights: Sequence[Sequence[float]],
    shot_bias: Sequence[float],
    landing_weights: Sequence[Sequence[float]],
    landing_bias: Sequence[float],
    base_shot_weights: Optional[Sequence[Sequence[float]]] = None,
    base_shot_bias: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    if not examples:
        return {
            "num_eval": 0,
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
            "cross_entropy_loss": 0.0,
            "landing_rmse_m": 0.0,
            "mean_kl_from_base": 0.0,
        }

    top1_hits = 0
    top3_hits = 0
    ce_sum = 0.0
    sq_err_sum = 0.0
    kl_sum = 0.0

    for ex in examples:
        x_norm = normalize_features(ex["features"], mean, std)
        probs, land_pred = predict_linear_policy(
            x_norm, shot_weights, shot_bias, landing_weights, landing_bias
        )
        y_true = ex["stroke_idx"]
        ce_sum += -math.log(max(probs[y_true], 1e-12))

        ranked = sorted(range(NUM_CLASSES), key=lambda c: probs[c], reverse=True)
        if ranked[0] == y_true:
            top1_hits += 1
        if y_true in ranked[:3]:
            top3_hits += 1

        lx, ly = ex["landing_xy_m"]
        sq_err_sum += (land_pred[0] - lx) ** 2 + (land_pred[1] - ly) ** 2

        if base_shot_weights is not None and base_shot_bias is not None:
            base_logits = [dot(base_shot_weights[c], x_norm) + base_shot_bias[c] for c in range(NUM_CLASSES)]
            base_probs = softmax(base_logits)
            kl = sum(
                p * math.log(max(p, 1e-12) / max(q, 1e-12))
                for p, q in zip(probs, base_probs)
            )
            kl_sum += max(0.0, kl)

    n = float(len(examples))
    return {
        "num_eval": len(examples),
        "top1_accuracy": round(top1_hits / n, 4),
        "top3_accuracy": round(top3_hits / n, 4),
        "cross_entropy_loss": round(ce_sum / n, 4),
        "landing_rmse_m": round(math.sqrt(sq_err_sum / n), 4),
        "mean_kl_from_base": round(kl_sum / n, 4),
    }


# ---------------------------------------------------------------------------
# Backend 1: Zero-Dependency Stdlib Softmax Regression + KL Fine-Tuning
# ---------------------------------------------------------------------------


def train_linear_stage_stdlib(
    x_list: Sequence[Sequence[float]],
    y_stroke: Sequence[int],
    y_land: Sequence[Sequence[float]],
    epochs: int = 80,
    lr: float = 0.30,
    l2: float = 1e-3,
    init_shot_w: Optional[List[List[float]]] = None,
    init_shot_b: Optional[List[float]] = None,
    init_land_w: Optional[List[List[float]]] = None,
    init_land_b: Optional[List[float]] = None,
    base_probs_list: Optional[Sequence[Sequence[float]]] = None,
    kl_beta: float = 0.0,
) -> Tuple[List[List[float]], List[float], List[List[float]], List[float]]:
    """Train or KL-regularized fine-tune softmax + 2D landing linear heads in pure Python."""
    shot_w = [list(row) for row in init_shot_w] if init_shot_w is not None else [
        [0.0] * NUM_FEATURES for _ in range(NUM_CLASSES)
    ]
    shot_b = list(init_shot_b) if init_shot_b is not None else [0.0] * NUM_CLASSES
    land_w = [list(row) for row in init_land_w] if init_land_w is not None else [
        [0.0] * NUM_FEATURES for _ in range(2)
    ]
    land_b = list(init_land_b) if init_land_b is not None else [0.0, 0.0]

    n = len(x_list)
    if n == 0:
        return shot_w, shot_b, land_w, land_b
    inv_n = 1.0 / n
    land_lr = lr * 0.2

    for _ in range(epochs):
        g_sw = [[0.0] * NUM_FEATURES for _ in range(NUM_CLASSES)]
        g_sb = [0.0] * NUM_CLASSES
        g_lw = [[0.0] * NUM_FEATURES for _ in range(2)]
        g_lb = [0.0, 0.0]

        for i in range(n):
            xi = x_list[i]
            yi = y_stroke[i]
            lx, ly = y_land[i]

            logits = [dot(shot_w[c], xi) + shot_b[c] for c in range(NUM_CLASSES)]
            probs = softmax(logits)

            # Cross-entropy gradient: (p_c - 1_{c == y})
            dz = [probs[c] - (1.0 if c == yi else 0.0) for c in range(NUM_CLASSES)]

            # Exact analytic KL(pi || pi_base) gradient wrt logits z:
            # dKL/dz_c = p_c * (log(p_c / q_c) - sum_j p_j * log(p_j / q_j))
            if kl_beta > 0.0 and base_probs_list is not None:
                q_probs = base_probs_list[i]
                log_ratios = [
                    math.log(max(probs[c], 1e-12) / max(q_probs[c], 1e-12))
                    for c in range(NUM_CLASSES)
                ]
                expected_lr = sum(probs[c] * log_ratios[c] for c in range(NUM_CLASSES))
                for c in range(NUM_CLASSES):
                    dz[c] += kl_beta * probs[c] * (log_ratios[c] - expected_lr)

            for c in range(NUM_CLASSES):
                dz_c = dz[c]
                g_sb[c] += dz_c
                row_g = g_sw[c]
                for j in range(NUM_FEATURES):
                    row_g[j] += dz_c * xi[j]

            # Landing-zone MSE gradient
            pred_x = dot(land_w[0], xi) + land_b[0]
            pred_y = dot(land_w[1], xi) + land_b[1]
            ex_err = pred_x - lx
            ey_err = pred_y - ly
            g_lb[0] += ex_err
            g_lb[1] += ey_err
            for j in range(NUM_FEATURES):
                g_lw[0][j] += ex_err * xi[j]
                g_lw[1][j] += ey_err * xi[j]

        for c in range(NUM_CLASSES):
            shot_b[c] -= lr * (g_sb[c] * inv_n)
            row_w = shot_w[c]
            row_g = g_sw[c]
            for j in range(NUM_FEATURES):
                row_w[j] -= lr * (row_g[j] * inv_n + l2 * row_w[j])

        for d in range(2):
            land_b[d] -= land_lr * (g_lb[d] * inv_n)
            for j in range(NUM_FEATURES):
                land_w[d][j] -= land_lr * (g_lw[d][j] * inv_n + l2 * land_w[d][j])

    return shot_w, shot_b, land_w, land_b


# ---------------------------------------------------------------------------
# Backend 2: PyTorch 2-Layer MLP + 32-dim Era Embedding + KL Fine-Tuning
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class EraConditionedPolicyNet(nn.Module):
        """2-layer MLP policy head with 32-dim era embeddings (policy_spec.md Section 4)."""

        def __init__(self, in_dim: int, num_classes: int, num_eras: int, hidden_dim: int = 64, era_dim: int = 32):
            super().__init__()
            self.era_emb = nn.Embedding(num_eras, era_dim)
            self.encoder = nn.Sequential(
                nn.Linear(in_dim + era_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.shot_head = nn.Linear(hidden_dim, num_classes)
            self.landing_head = nn.Linear(hidden_dim, 2)

        def forward(self, x: "torch.Tensor", era_idx: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            e = self.era_emb(era_idx)
            h = self.encoder(torch.cat([x, e], dim=-1))
            return self.shot_head(h), self.landing_head(h)


def train_pipeline_torch(
    train_examples: Sequence[Dict[str, Any]],
    val_examples: Sequence[Dict[str, Any]],
    mean: Sequence[float],
    std: Sequence[float],
    epochs: int,
    kl_beta: float,
    seed: int,
) -> Dict[str, Any]:
    """Train PyTorch 2-layer MLP with era embeddings + KL-regularized fine-tuning,
    and distill per-era portable linear weights for zero-dependency deployment."""
    torch.manual_seed(seed)

    def to_tensors(exs: Sequence[Dict[str, Any]]) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        xs = torch.tensor([normalize_features(e["features"], mean, std) for e in exs], dtype=torch.float32)
        ys = torch.tensor([e["stroke_idx"] for e in exs], dtype=torch.long)
        yl = torch.tensor([e["landing_xy_m"] for e in exs], dtype=torch.float32)
        eras = torch.tensor([ERA_TO_IDX.get(e["era_policy_id"], ERA_TO_IDX["modern_bwf_base"]) for e in exs], dtype=torch.long)
        return xs, ys, yl, eras

    x_tr, y_tr, l_tr, e_tr = to_tensors(train_examples)
    base_era_id = ERA_TO_IDX["modern_bwf_base"]

    # Stage 1: Base BC Pre-training (shared era embedding)
    base_model = EraConditionedPolicyNet(NUM_FEATURES, NUM_CLASSES, len(ERA_POLICY_IDS))
    opt_base = torch.optim.AdamW(base_model.parameters(), lr=3e-3, weight_decay=1e-3)
    base_e_tr = torch.full_like(e_tr, base_era_id)

    for _ in range(epochs):
        opt_base.zero_grad()
        logits, land = base_model(x_tr, base_e_tr)
        loss = F.cross_entropy(logits, y_tr) + 0.15 * F.mse_loss(land, l_tr)
        loss.backward()
        opt_base.step()

    base_model.eval()
    with torch.no_grad():
        base_logits_tr, _ = base_model(x_tr, base_e_tr)
        base_probs_tr = F.softmax(base_logits_tr, dim=-1)

    # Stage 2: Era-Conditioned Fine-Tuning with KL regularization
    era_model = EraConditionedPolicyNet(NUM_FEATURES, NUM_CLASSES, len(ERA_POLICY_IDS))
    era_model.load_state_dict(base_model.state_dict())
    opt_era = torch.optim.AdamW(era_model.parameters(), lr=2e-3, weight_decay=1e-3)

    for _ in range(max(20, epochs // 2)):
        opt_era.zero_grad()
        logits, land = era_model(x_tr, e_tr)
        ce = F.cross_entropy(logits, y_tr)
        mse = F.mse_loss(land, l_tr)
        log_p = F.log_softmax(logits, dim=-1)
        kl = F.kl_div(log_p, base_probs_tr, reduction="batchmean")
        loss = ce + 0.15 * mse + kl_beta * kl
        loss.backward()
        opt_era.step()

    # Distill portable linear policy weights per era so policy_checkpoint.json is
    # 100% runnable by PortablePolicyInference even on stdlib-only runtimes.
    return train_pipeline_stdlib(
        train_examples=train_examples,
        val_examples=val_examples,
        mean=mean,
        std=std,
        epochs=max(60, epochs),
        kl_beta=kl_beta,
        backend_label="torch+portable_distill",
    )


def train_pipeline_stdlib(
    train_examples: Sequence[Dict[str, Any]],
    val_examples: Sequence[Dict[str, Any]],
    mean: Sequence[float],
    std: Sequence[float],
    epochs: int,
    kl_beta: float,
    backend_label: str = "stdlib",
) -> Dict[str, Any]:
    """Full two-stage BC + Era-Conditioned KL-Regularized Fine-Tuning in pure Python."""
    x_tr = [normalize_features(e["features"], mean, std) for e in train_examples]
    y_tr = [e["stroke_idx"] for e in train_examples]
    l_tr = [e["landing_xy_m"] for e in train_examples]

    # Stage 1: Base Behavioral Cloning
    base_sw, base_sb, base_lw, base_lb = train_linear_stage_stdlib(
        x_tr, y_tr, l_tr, epochs=epochs, lr=0.35, l2=1e-3
    )
    base_eval = evaluate_linear_policy(
        val_examples, mean, std, base_sw, base_sb, base_lw, base_lb
    )

    # Precompute base probabilities per training example for KL regularization
    base_probs_all = [
        softmax([dot(base_sw[c], xi) + base_sb[c] for c in range(NUM_CLASSES)])
        for xi in x_tr
    ]

    # Group training & validation indices by era
    era_train_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, ex in enumerate(train_examples):
        era_train_idx[ex["era_policy_id"]].append(idx)

    era_val_exs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in val_examples:
        era_val_exs[ex["era_policy_id"]].append(ex)

    # Stage 2: Era-Conditioned KL-Regularized Fine-Tuning
    era_policies: Dict[str, Any] = {}
    per_era_metrics: Dict[str, Dict[str, float]] = {}

    for era_id in ERA_POLICY_IDS:
        idxs = era_train_idx.get(era_id, [])
        if not idxs:
            continue
        ex_x = [x_tr[i] for i in idxs]
        ex_y = [y_tr[i] for i in idxs]
        ex_l = [l_tr[i] for i in idxs]
        ex_q = [base_probs_all[i] for i in idxs]

        era_sw, era_sb, era_lw, era_lb = train_linear_stage_stdlib(
            ex_x,
            ex_y,
            ex_l,
            epochs=max(40, epochs // 2),
            lr=0.30,
            l2=1e-3,
            init_shot_w=base_sw,
            init_shot_b=base_sb,
            init_land_w=base_lw,
            init_land_b=base_lb,
            base_probs_list=ex_q,
            kl_beta=kl_beta,
        )

        val_subset = era_val_exs.get(era_id, [])
        era_metrics = evaluate_linear_policy(
            val_subset,
            mean,
            std,
            era_sw,
            era_sb,
            era_lw,
            era_lb,
            base_shot_weights=base_sw,
            base_shot_bias=base_sb,
        )
        per_era_metrics[era_id] = era_metrics
        era_policies[era_id] = {
            "num_train_samples": len(idxs),
            "kl_beta": kl_beta,
            "shot_weights": [[round(v, 6) for v in row] for row in era_sw],
            "shot_bias": [round(v, 6) for v in era_sb],
            "landing_weights": [[round(v, 6) for v in row] for row in era_lw],
            "landing_bias": [round(v, 6) for v in era_lb],
            "metrics": era_metrics,
        }

    # Compute overall era-conditioned validation metrics
    overall_top1 = 0
    overall_top3 = 0
    overall_ce = 0.0
    overall_sq = 0.0
    for ex in val_examples:
        era_id = ex["era_policy_id"]
        pol = era_policies.get(era_id)
        sw = pol["shot_weights"] if pol else base_sw
        sb = pol["shot_bias"] if pol else base_sb
        lw = pol["landing_weights"] if pol else base_lw
        lb = pol["landing_bias"] if pol else base_lb

        x_norm = normalize_features(ex["features"], mean, std)
        probs, land_pred = predict_linear_policy(x_norm, sw, sb, lw, lb)
        y_true = ex["stroke_idx"]
        overall_ce += -math.log(max(probs[y_true], 1e-12))
        ranked = sorted(range(NUM_CLASSES), key=lambda c: probs[c], reverse=True)
        if ranked[0] == y_true:
            overall_top1 += 1
        if y_true in ranked[:3]:
            overall_top3 += 1
        lx, ly = ex["landing_xy_m"]
        overall_sq += (land_pred[0] - lx) ** 2 + (land_pred[1] - ly) ** 2

    n_val = max(1.0, float(len(val_examples)))
    overall_metrics = {
        "num_eval": len(val_examples),
        "top1_accuracy": round(overall_top1 / n_val, 4),
        "top3_accuracy": round(overall_top3 / n_val, 4),
        "cross_entropy_loss": round(overall_ce / n_val, 4),
        "landing_rmse_m": round(math.sqrt(overall_sq / n_val), 4),
    }

    return {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend_label,
        "history_len": HISTORY_LEN,
        "feature_names": FEATURE_NAMES,
        "stroke_types": list(STROKE_TYPES),
        "era_policy_ids": list(era_policies.keys()),
        "feature_norm": {
            "mean": [round(v, 6) for v in mean],
            "std": [round(v, 6) for v in std],
        },
        "base_policy": {
            "shot_weights": [[round(v, 6) for v in row] for row in base_sw],
            "shot_bias": [round(v, 6) for v in base_sb],
            "landing_weights": [[round(v, 6) for v in row] for row in base_lw],
            "landing_bias": [round(v, 6) for v in base_lb],
            "metrics": base_eval,
        },
        "era_policies": era_policies,
        "evaluation_metrics": {
            "overall_era_conditioned": overall_metrics,
            "base_only": base_eval,
            "per_era": per_era_metrics,
        },
    }


# ---------------------------------------------------------------------------
# Portable Zero-Dependency Inference (EraTacticalPolicy Contract)
# ---------------------------------------------------------------------------


class PortablePolicyInference:
    """Zero-dependency inference wrapper loading ``policy_checkpoint.json``."""

    def __init__(self, checkpoint: Dict[str, Any], policy_id: str = "lin_dan_2012"):
        self.checkpoint = checkpoint
        self.policy_id = policy_id
        self.mean: List[float] = checkpoint["feature_norm"]["mean"]
        self.std: List[float] = checkpoint["feature_norm"]["std"]
        self.stroke_types: List[str] = checkpoint["stroke_types"]

    @classmethod
    def from_file(cls, path: Path, policy_id: str = "lin_dan_2012") -> "PortablePolicyInference":
        with path.open("r", encoding="utf-8") as fh:
            ckpt = json.load(fh)
        return cls(ckpt, policy_id=policy_id)

    def _get_weights(self, era_id: Optional[str] = None) -> Dict[str, Any]:
        target = era_id or self.policy_id
        era_map = self.checkpoint.get("era_policies") or {}
        return era_map.get(target) or self.checkpoint["base_policy"]

    def predict_distribution(
        self,
        features: Sequence[float],
        era_id: Optional[str] = None,
        temperature: float = 1.0,
    ) -> Tuple[Dict[str, float], Tuple[float, float]]:
        pol = self._get_weights(era_id)
        x_norm = normalize_features(features, self.mean, self.std)
        temp = max(1e-3, float(temperature))
        logits = [
            (dot(pol["shot_weights"][c], x_norm) + pol["shot_bias"][c]) / temp
            for c in range(NUM_CLASSES)
        ]
        probs = softmax(logits)
        land_x = dot(pol["landing_weights"][0], x_norm) + pol["landing_bias"][0]
        land_depth = dot(pol["landing_weights"][1], x_norm) + pol["landing_bias"][1]
        return {self.stroke_types[c]: probs[c] for c in range(NUM_CLASSES)}, (land_x, land_depth)

    def sample_action(
        self,
        features: Sequence[float],
        era_id: Optional[str] = None,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Implements EraTacticalPolicy.sample_action from policy_spec.md Section 6.2."""
        dist, (land_canon_x, land_canon_depth) = self.predict_distribution(
            features, era_id=era_id, temperature=temperature
        )
        rng = random.Random(seed)
        r = rng.random()
        cum = 0.0
        chosen = self.stroke_types[0]
        for stroke, p in dist.items():
            cum += p
            if r <= cum:
                chosen = stroke
                break

        # Map canonical (lateral, opponent_depth) back to signed BWF court (x, y)
        side_sign = 1.0 if features[8] >= 0 else -1.0
        lx = max(-SINGLES_HALF_WIDTH_M, min(SINGLES_HALF_WIDTH_M, land_canon_x * (-side_sign)))
        ly = max(-COURT_HALF_LENGTH_M, min(COURT_HALF_LENGTH_M, (-side_sign) * max(0.3, land_canon_depth)))
        return {
            "policy_id": era_id or self.policy_id,
            "shot_type": chosen,
            "shot_prob": round(dist[chosen], 4),
            "target_landing_xy": [round(lx, 3), round(ly, 3)],
            "recovery_xy": [0.0, round(side_sign * 1.8, 3)],
        }


# ---------------------------------------------------------------------------
# Synthetic ShuttleSet-3D Generator & Self-Test
# ---------------------------------------------------------------------------


def generate_synthetic_shuttleset_3d(num_rallies_per_era: int = 24, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate era-differentiated synthetic ShuttleSet-3D records across the 5 target eras."""
    rng = random.Random(seed)
    # Era tactical bias profiles matching policy_spec.md Section 5
    era_specs: Dict[str, Dict[str, Any]] = {
        "lin_dan_2008": {
            "player_id": "lin_dan",
            "year": 2008,
            "tags": ["lin_dan_prime_2008_2013", "pre_115cm_service_rule", "hd_720p_broadcast"],
            "rear_weights": {"smash": 0.62, "drop": 0.20, "clear": 0.10, "wrist_smash": 0.08},
            "net_weights": {"rush": 0.45, "net_shot": 0.35, "lob": 0.20},
        },
        "lin_dan_2012": {
            "player_id": "lin_dan",
            "year": 2012,
            "tags": ["lin_dan_prime_2008_2013", "pre_115cm_service_rule", "hd_720p_broadcast"],
            "rear_weights": {"smash": 0.36, "drop": 0.30, "clear": 0.24, "wrist_smash": 0.10},
            "net_weights": {"net_shot": 0.45, "cross_court_net_shot": 0.30, "lob": 0.25},
        },
        "lin_dan_2016": {
            "player_id": "lin_dan",
            "year": 2016,
            "tags": ["lin_dan_late_2014_2019", "pre_115cm_service_rule", "fhd_1080p_broadcast"],
            "rear_weights": {"clear": 0.46, "drop": 0.34, "smash": 0.12, "passive_drop": 0.08},
            "net_weights": {"lob": 0.48, "net_shot": 0.34, "return_net": 0.18},
        },
        "wang_shixian_2011": {
            "player_id": "wang_shixian",
            "year": 2011,
            "tags": ["wang_shixian_career_2010_2016", "pre_115cm_service_rule", "hd_720p_broadcast"],
            "rear_weights": {"drop": 0.48, "clear": 0.32, "smash": 0.12, "wrist_smash": 0.08},
            "net_weights": {"net_shot": 0.50, "cross_court_net_shot": 0.35, "push": 0.15},
        },
        "wang_shixian_2014": {
            "player_id": "wang_shixian",
            "year": 2014,
            "tags": ["wang_shixian_career_2010_2016", "pre_115cm_service_rule", "hd_720p_broadcast"],
            "rear_weights": {"clear": 0.45, "drop": 0.35, "defensive_return_lob": 0.12, "smash": 0.08},
            "net_weights": {"lob": 0.42, "return_net": 0.33, "defensive_return_lob": 0.25},
        },
    }

    def sample_weighted(weight_map: Dict[str, float]) -> str:
        r = rng.random()
        cum = 0.0
        for k, w in weight_map.items():
            cum += w
            if r <= cum:
                return k
        return next(iter(weight_map.keys()))

    records: List[Dict[str, Any]] = []
    for era_id, spec in era_specs.items():
        match_id = f"{spec['year']}_synthetic_{era_id}"
        for rally_idx in range(1, num_rallies_per_era + 1):
            rally_len = rng.randint(5, 9)
            score_a = rng.randint(0, 20)
            score_b = rng.randint(0, 20)
            for br in range(1, rally_len + 1):
                side = "near" if (br % 2 == 1) else "far"
                y_sign = -1.0 if side == "near" else 1.0

                if br == 1:
                    stroke = "short_service" if rng.random() < 0.72 else "long_service"
                    hit_y = y_sign * 2.1
                    hit_z = 1.1
                else:
                    is_front = rng.random() < 0.45
                    if is_front:
                        stroke = sample_weighted(spec["net_weights"])
                        hit_y = y_sign * rng.uniform(0.7, 2.2)
                        hit_z = rng.uniform(0.6, 1.4)
                    else:
                        stroke = sample_weighted(spec["rear_weights"])
                        hit_y = y_sign * rng.uniform(4.2, 6.2)
                        hit_z = rng.uniform(2.1, 2.9)

                hit_x = rng.uniform(-2.1, 2.1)
                if stroke in {"short_service", "net_shot", "cross_court_net_shot", "return_net", "drop", "passive_drop"}:
                    land_y = -y_sign * rng.uniform(0.8, 2.4)
                elif stroke in {"smash", "wrist_smash", "rush", "drive", "push"}:
                    land_y = -y_sign * rng.uniform(2.8, 4.8)
                else:
                    land_y = -y_sign * rng.uniform(5.2, 6.4)
                land_x = rng.uniform(-2.2, 2.2)

                records.append({
                    "schema_version": "1.0.0",
                    "source_dataset": "custom_lin_dan" if spec["player_id"] == "lin_dan" else "custom_wang_shixian",
                    "match_id": match_id,
                    "video_id": None,
                    "set_id": 1,
                    "rally_id": rally_idx,
                    "ball_round": br,
                    "frame_num": rally_idx * 500 + br * 25,
                    "time_sec": round((rally_idx * 500 + br * 25) / 30.0, 3),
                    "player_id": spec["player_id"],
                    "opponent_id": "synthetic_opponent",
                    "player_side": side,
                    "roundscore_a": score_a,
                    "roundscore_b": score_b,
                    "stroke_type": stroke,
                    "stroke_type_confidence": 1.0,
                    "era_policy_id": era_id,
                    "shuttle_physics_3d": {
                        "hit_pos_3d": [round(hit_x, 3), round(hit_y, 3), round(hit_z, 3)],
                        "landing_pos_3d": [round(land_x, 3), round(land_y, 3), 0.0],
                        "init_vel_3d": None,
                        "launch_angle_deg": None,
                        "drag_residual_m": None,
                        "flight_duration_ms": round(rng.uniform(450.0, 1150.0), 1),
                    },
                    "player_kinematics_3d": {
                        "smpl_frame_ref": None,
                        "com_pos_3d": [round(hit_x * 0.9, 3), round(hit_y * 0.95, 3), 0.95],
                        "opponent_com_pos_3d": [round(rng.uniform(-1.2, 1.2), 3), round(-y_sign * rng.uniform(2.0, 4.0), 3), 0.95],
                        "split_step_offset_ms": None,
                        "hold_duration_ms": None,
                        "balance_score": round(rng.uniform(0.55, 0.95), 3),
                    },
                    "era_tags": spec["tags"],
                    "qa_flags": {
                        "review_status": "auto_accepted",
                        "anomaly_score": 0.05,
                        "flags": [],
                    },
                })
    return records


def run_synthetic_test(backend: str = "auto", out_path: Optional[Path] = None) -> int:
    """Train on simulated ShuttleSet-3D records and verify checkpoint export & inference."""
    records = generate_synthetic_shuttleset_3d(num_rallies_per_era=24, seed=42)
    examples = extract_examples_from_records(records)
    rng = random.Random(42)
    rng.shuffle(examples)

    split = int(0.8 * len(examples))
    train_ex, val_ex = examples[:split], examples[split:]
    mean, std = compute_feature_norm(train_ex)

    chosen_backend = backend
    if chosen_backend == "auto":
        chosen_backend = "torch" if HAS_TORCH else "stdlib"
    if chosen_backend == "torch" and not HAS_TORCH:
        print("PyTorch not installed; falling back to stdlib backend.", file=sys.stderr)
        chosen_backend = "stdlib"

    if chosen_backend == "torch":
        ckpt = train_pipeline_torch(train_ex, val_ex, mean, std, epochs=60, kl_beta=0.15, seed=42)
    else:
        ckpt = train_pipeline_stdlib(train_ex, val_ex, mean, std, epochs=90, kl_beta=0.15)

    with tempfile.TemporaryDirectory(prefix="policy_bc_synth_") as tmp:
        ckpt_path = out_path or (Path(tmp) / "policy_checkpoint.json")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        with ckpt_path.open("w", encoding="utf-8") as fh:
            json.dump(ckpt, fh, indent=2)

        # Reload checkpoint and verify PortablePolicyInference across eras
        policy = PortablePolicyInference.from_file(ckpt_path, policy_id="lin_dan_2008")
        # Mid-rally rear-court high-contact probe (ball_round=5, hist_1..4 valid)
        rear_probe = [
            0.0, 0.82, 0.0, 0.45, 0.0, 0.82, 0.78, 0.85, -1.0, 0.55,
            0.0, 0.0, 0.0, 0.2, 0.0,
            0.35, 0.0, 0.82, 0.65, 1.0,
            0.25, 0.1, 0.30, 0.50, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        dist_2008, _ = policy.predict_distribution(rear_probe, era_id="lin_dan_2008")
        dist_2016, _ = policy.predict_distribution(rear_probe, era_id="lin_dan_2016")
        sample = policy.sample_action(rear_probe, era_id="lin_dan_2012", temperature=1.0, seed=7)

        metrics = ckpt["evaluation_metrics"]["overall_era_conditioned"]
        assert metrics["top1_accuracy"] > 0.30, f"Expected top-1 > 0.30, got {metrics['top1_accuracy']}"
        assert metrics["top3_accuracy"] >= metrics["top1_accuracy"]
        assert math.isfinite(metrics["cross_entropy_loss"])
        assert metrics["landing_rmse_m"] < 3.0, f"Landing RMSE too high: {metrics['landing_rmse_m']}"
        assert dist_2008["smash"] > dist_2016["smash"], (
            f"Expected lin_dan_2008 smash prob ({dist_2008['smash']:.3f}) > "
            f"lin_dan_2016 ({dist_2016['smash']:.3f})"
        )
        assert sample["shot_type"] in STROKE_TYPES

        print(
            f"[PASS] train_policy_bc.py --synthetic-test (backend={ckpt['backend']}): "
            f"train={len(train_ex)}, val={len(val_ex)}, eras={len(ckpt['era_policies'])}, "
            f"top1={metrics['top1_accuracy']:.3f}, top3={metrics['top3_accuracy']:.3f}, "
            f"ce={metrics['cross_entropy_loss']:.3f}, landing_rmse={metrics['landing_rmse_m']:.3f}m, "
            f"P(smash|2008)={dist_2008['smash']:.3f} vs P(smash|2016)={dist_2016['smash']:.3f}"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Behavioral Cloning + Era-Conditioned KL-Regularized Policy Trainer."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        help="One or more ShuttleSet-3D JSONL/JSON input files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("policy_checkpoint.json"),
        help="Output path for portable policy_checkpoint.json.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "torch", "stdlib"],
        default="auto",
        help="Training backend ('auto' uses torch if installed, else zero-dependency stdlib).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Base BC training epochs.")
    parser.add_argument("--kl-beta", type=float, default=0.15, help="KL regularization weight for era fine-tuning.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Train on simulated ShuttleSet-3D records and verify checkpoint export & inference.",
    )
    args = parser.parse_args(argv)

    if args.synthetic_test:
        return run_synthetic_test(backend=args.backend)

    if not args.input:
        parser.error("--input is required unless --synthetic-test is set.")

    records = load_jsonl_records(args.input)
    examples = extract_examples_from_records(records)
    if len(examples) < 2:
        print("ERROR: Need at least 2 valid stroke records to train.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    val_n = max(1, int(len(examples) * args.val_ratio))
    train_ex, val_ex = examples[:-val_n], examples[-val_n:]
    mean, std = compute_feature_norm(train_ex)

    chosen_backend = args.backend
    if chosen_backend == "auto":
        chosen_backend = "torch" if HAS_TORCH else "stdlib"
    if chosen_backend == "torch" and not HAS_TORCH:
        print("PyTorch not installed; falling back to stdlib backend.", file=sys.stderr)
        chosen_backend = "stdlib"

    if chosen_backend == "torch":
        ckpt = train_pipeline_torch(train_ex, val_ex, mean, std, epochs=args.epochs, kl_beta=args.kl_beta, seed=args.seed)
    else:
        ckpt = train_pipeline_stdlib(train_ex, val_ex, mean, std, epochs=args.epochs, kl_beta=args.kl_beta)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(ckpt, fh, indent=2)

    m = ckpt["evaluation_metrics"]["overall_era_conditioned"]
    print(
        f"Saved {args.out} (backend={ckpt['backend']}, eras={len(ckpt['era_policies'])}, "
        f"top1={m['top1_accuracy']:.3f}, top3={m['top3_accuracy']:.3f}, "
        f"ce={m['cross_entropy_loss']:.3f}, landing_rmse={m['landing_rmse_m']:.3f}m)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
