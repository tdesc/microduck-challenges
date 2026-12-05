#!/usr/bin/env python3
"""Deterministic trajectory audit for walk-to-point (ladder stage 1).

Same contract as mount_audit.py: npz in (positions T×N×3 env-local +
origins), JSON out; every number from physical state with walk_protocol
constants. Same npz -> byte-identical audit. No frames, no RNG.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import walk_protocol as P


def analyze(positions: np.ndarray, origins: np.ndarray, dt: float) -> dict:
    """positions: (T, N, 3) trunk positions in env-local frame."""
    T, N, _ = positions.shape
    pos = positions + origins[None, :, :]  # world (single physical target)
    x, y = pos[..., 0], pos[..., 1]

    d = np.sqrt((x - P.TARGET_XY[0]) ** 2 + (y - P.TARGET_XY[1]) ** 2)
    at_m = d <= P.ARRIVE_M
    near_m = (d <= P.NEAR_M) & ~at_m
    far_m = ~(at_m | near_m)

    dmin_per_env = d.min(axis=0)
    arrive_frac = float(at_m.mean())
    hold_streaks = []
    for n in range(N):
        col = at_m[:, n].astype(int)
        best = cur = 0
        for v in col:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        hold_streaks.append(best)

    t_first_near = int(np.argmax(near_m.any(axis=1))) if near_m.any() else None
    evidence_env = int(np.argmin(dmin_per_env))

    audit = {
        "schema": "colony.duck.walk_audit.v1",
        "protocol_version": P.PROTOCOL_VERSION,
        "frame": "world (single physical target; world = local + env_origins)",
        "dt_s": dt,
        "steps": T,
        "envs": N,
        "metrics": {
            "median_min_dist_m": round(float(np.median(dmin_per_env)), 3),
            "arrive_frac": round(arrive_frac, 4),
            "arrive_hold_s": round(float(np.median(hold_streaks)) * dt, 2),
            "envs_arrived": int((dmin_per_env <= P.ARRIVE_M).sum()),
            "approach_frac": round(float(near_m.mean()), 4),
            "far_frac": round(float(far_m.mean()), 4),
            "final_dist_median": round(float(np.median(d[-1])), 3),
        },
        "events": {
            "t_first_near_s": round(t_first_near * dt, 2) if t_first_near is not None else None,
            "min_dist_global": round(float(d.min()), 3),
        },
        "phases": {
            "at_target_frac": round(float(at_m.mean()), 4),
            "approach_frac": round(float(near_m.mean()), 4),
            "far_frac": round(float(far_m.mean()), 4),
            "evidence": {
                "env": evidence_env,
                "min_dist_m": round(float(dmin_per_env[evidence_env]), 3),
            },
        },
    }
    audit["verdict"] = P.verdict_for(
        audit["metrics"]["median_min_dist_m"], audit["metrics"]["arrive_frac"]
    )
    audit["diagnosis"] = []
    for rule in P.DIAGNOSIS_RULES:
        try:
            if rule["when"](audit):
                audit["diagnosis"].append({
                    "code": rule["code"],
                    "finding": rule["finding"],
                    "curriculum_delta": rule["delta"],
                })
                break
        except Exception:
            continue
    idx = {T - 1}
    if t_first_near is not None:
        idx.add(t_first_near)
    audit["evidence_steps"] = sorted(i for i in idx if 0 <= i < T)
    return audit


def main(npz_path: str) -> dict:
    data = np.load(npz_path, allow_pickle=False)
    positions = data["positions"]
    origins = data["origins"] if "origins" in data else np.zeros((positions.shape[1], 3), dtype=np.float32)
    dt = float(data["dt"]) if "dt" in data else 0.02
    audit = analyze(positions, origins, dt)
    out = Path(npz_path).with_name(Path(npz_path).stem + "_audit.json")
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({"verdict": audit["verdict"],
                      "metrics": audit["metrics"],
                      "diagnosis": audit["diagnosis"]}, ensure_ascii=False, indent=1))
    return audit


if __name__ == "__main__":
    main(sys_arg := __import__("sys").argv[1])
