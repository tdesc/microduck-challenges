#!/usr/bin/env python3
"""Single source of truth for the walk-to-point task audit (ladder stage 1).

Mirrors mount_protocol.py: constants mirror the training reward geometry,
verdict gates are prereg-owned, diagnosis maps a measured failure to the
next curriculum delta.
"""
from __future__ import annotations

PROTOCOL_VERSION = 1

# ── mirrors of env.py MICRODUCK_WALK reward geometry (world == local) ───
TARGET_XY = (1.2, 0.0)
ARRIVE_M = 0.15                # env.py _walk_arrive zone

# ── audit-only thresholds ────────────────────────────────────────────────
NEAR_M = 0.30                  # within this => approach phase
FAR_M = 0.80                   # beyond this => far phase

# ── prereg walk_to_point verdict gates (frozen 2026-12-02) ───────────────
CONFIRM = {"median_min_dist_max": 0.20, "arrive_frac_min": 0.30}
REFUTE = {"median_min_dist_min": 0.45, "arrive_frac_max": 0.10}

# Deterministic diagnosis: first firing rule wins.
DIAGNOSIS_RULES = [
    {
        "code": "WALKS_AND_HOLDS",
        "when": lambda a: a["metrics"]["median_min_dist_m"] <= CONFIRM["median_min_dist_max"]
                          and a["metrics"]["arrive_frac"] >= CONFIRM["arrive_frac_min"],
        "finding": "ходит к цели и удерживается в зоне — примитив ходьбы сформирован",
        "delta": "не менять; экзамен на втором seed/машине и выпуск чемпиона ступени",
    },
    {
        "code": "WALKS_NOT_ARRIVING",
        "when": lambda a: a["metrics"]["median_min_dist_m"] <= 0.30
                          and a["metrics"]["arrive_frac"] < CONFIRM["arrive_frac_min"],
        "finding": "подходит вплотную, но зону 0.15 м не держит",
        "delta": "усилить arrive-бонус w6.0→8.0 или расширить зону 0.15→0.25 м (walk_v2)",
    },
    {
        "code": "DRIFTS_ONLY",
        "when": lambda a: a["metrics"]["median_min_dist_m"] <= REFUTE["median_min_dist_min"],
        "finding": "сносится к цели, но целенаправленной ходьбы нет",
        "delta": "walk_dist w2.0→4.0 или curriculum дистанций 0.5→1.5 м",
    },
    {
        "code": "NO_WALK",
        "when": lambda a: True,
        "finding": "локомоции к цели нет вовсе",
        "delta": "ставить curriculum дистанций (0.3→1.5 м по стадиям) и дообучать дольше",
    },
]


def verdict_for(median_min_dist: float, arrive_frac: float) -> str:
    if (median_min_dist <= CONFIRM["median_min_dist_max"]
            and arrive_frac >= CONFIRM["arrive_frac_min"]):
        return "confirm"
    if (median_min_dist > REFUTE["median_min_dist_min"]
            or arrive_frac < REFUTE["arrive_frac_max"]):
        return "refute"
    return "partial"


def phase_of(x: float, y: float, z: float) -> str:
    d = ((x - TARGET_XY[0]) ** 2 + (y - TARGET_XY[1]) ** 2) ** 0.5
    if d <= ARRIVE_M:
        return "at_target"
    if d <= NEAR_M:
        return "approach"
    return "far"
