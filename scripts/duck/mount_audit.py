#!/usr/bin/env python3
"""Deterministic trajectory audit for the mount task.

Input : npz saved by mount_exam.py
        positions (T, N, 3) env-local trunk positions, plus meta json
Output: audit dict (returned + written as JSON alongside the npz)

Everything is computed from physical state with mount_protocol constants.
Same npz -> byte-identical audit. No frames, no model, no RNG.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import mount_protocol as P


def analyze(positions_local: np.ndarray, origins: np.ndarray, dt: float,
            tracked_env: int | None = None) -> dict:
    """positions_local: (T, N, 3) trunk positions in env-local frame.
    origins: (N, 3) env origins.

    Phases/engagement are measured in WORLD frame because the physical box
    exists once at world BOX_CENTER (a batched sim shares one model; for
    grid-spaced origins a per-env 'local box' does not exist). z is origin
    independent, x/y are reconstructed: world = local + origin.
    """
    T, N, _ = positions_local.shape
    pos = positions_local + origins[None, :, :]
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]

    # ── phase labels per (t, env) ────────────────────────────────────────
    d_box = np.sqrt((x - P.BOX_CENTER_XY[0]) ** 2 + (y - P.BOX_CENTER_XY[1]) ** 2)
    on_box_m = (x > P.ON_BOX_X[0]) & (x < P.ON_BOX_X[1]) & \
               (z >= P.ON_BOX_Z[0]) & (z <= P.ON_BOX_Z[1])
    at_box_m = (d_box <= P.NEAR_M) & ~on_box_m
    approach_m = (d_box <= P.FAR_M) & ~on_box_m & ~at_box_m
    down_m = (z < P.DOWN_Z) & ~on_box_m & ~at_box_m & ~approach_m
    far_m = ~(on_box_m | at_box_m | approach_m | down_m)

    phases = {}
    for name, m in (("on_box", on_box_m), ("at_box", at_box_m),
                    ("approach", approach_m), ("down", down_m), ("far", far_m)):
        first = int(np.argmax(m.any(axis=1))) if m.any() else None
        phases[name] = {
            "frac": round(float(m.mean()), 4),
            "first_step": first,
            "first_s": round(first * dt, 2) if first is not None else None,
        }

    # ── events ───────────────────────────────────────────────────────────
    # z-events count ONLY near the box: standing tall anywhere else is not
    # a mount attempt (global z_max produced a false diagnosis once).
    near_m = d_box <= P.NEAR_M
    if near_m.any():
        z_near = np.where(near_m, z, -np.inf)
        z_max_i = int(np.unravel_index(np.argmax(z_near), z.shape)[0])
        z_max_near = float(z_near.max())
    else:
        z_max_i = T - 1
        z_max_near = float("nan")
    events = {
        "t_reach_near_s": round(float(np.argmax(near_m.any(axis=1))) * dt, 2)
                          if near_m.any() else None,
        "z_max_near_box": round(z_max_near, 4) if near_m.any() else None,
        "t_z_max_near_s": round(z_max_i * dt, 2) if near_m.any() else None,
        "z_over_box_top_max_near": round(z_max_near - P.BOX_TOP_Z, 4) if near_m.any() else None,
        "z_max_anywhere": round(float(z.max()), 4),
    }

    # longest continuous on-box streak per env -> median over envs
    streaks = []
    for n in range(N):
        col = on_box_m[:, n].astype(int)
        best = cur = 0
        for v in col:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        streaks.append(best)
    on_box_hold_s = float(np.median(streaks)) * dt

    metrics = {
        "on_box_frac": phases["on_box"]["frac"],
        "at_box_frac": phases["at_box"]["frac"],
        "near_frac": phases["approach"]["frac"],
        "approach_x_frac": round(float(((x > P.APPROACH_X_MIN)).mean()), 4),
        "on_box_hold_s": round(on_box_hold_s, 2),
        "median_min_dist_m": round(float(np.median(d_box.min(axis=0))), 3),
        "envs_within_near": int((d_box.min(axis=0) <= P.NEAR_M).sum()),
        "final_z_median": round(float(np.median(z[-1]))  , 3),
    }

    audit = {
        "schema": "colony.duck.mount_audit.v2",
        "protocol_version": P.PROTOCOL_VERSION,
        "frame": "world (physical box frame; world = local + env_origins)",
        "dt_s": dt,
        "steps": T,
        "envs": N,
        "metrics": metrics,
        "phases": phases,
        "events": events,
    }

    # ── verdict (prereg gates, protocol-owned) ───────────────────────────
    audit["verdict"] = P.verdict_for(metrics["on_box_frac"], metrics["approach_x_frac"])

    # ── diagnosis -> curriculum delta (first firing rule wins) ───────────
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

    # ── evidence env + frames (deterministic) ────────────────────────────
    # The video must show the env that actually created the engagement:
    # argmin over envs of min distance to box (tie -> lowest env index).
    dmin_per_env = d_box.min(axis=0)
    evidence_env = int(np.argmin(dmin_per_env))
    idx = set()
    ex, ey, ez = x[:, evidence_env], y[:, evidence_env], z[:, evidence_env]
    ed = d_box[:, evidence_env]
    eon = (ex > P.ON_BOX_X[0]) & (ex < P.ON_BOX_X[1]) & (ez >= P.ON_BOX_Z[0]) & (ez <= P.ON_BOX_Z[1])
    eat = (ed <= P.NEAR_M) & ~eon
    eap = (ed <= P.FAR_M) & ~eon & ~eat
    phases["evidence"] = {
        "env": evidence_env,
        "min_dist_m": round(float(dmin_per_env[evidence_env]), 3),
        "on_box_frac": round(float(eon.mean()), 4),
        "at_box_frac": round(float(eat.mean()), 4),
        "approach_frac": round(float(eap.mean()), 4),
    }
    for m in (eon, eat, eap):
        if m.any():
            idx.add(int(np.argmax(m)))
    if near_m[:, evidence_env].any():
        ecol = np.where(near_m[:, evidence_env], ez, -np.inf)
        idx.add(int(np.argmax(ecol)))
    idx.add(z_max_i if near_m.any() else T - 1)
    idx.add(T - 1)
    audit["evidence_env"] = evidence_env
    audit["evidence_steps"] = sorted(i for i in idx if 0 <= i < T)

    return audit


def main(npz_path: str) -> dict:
    data = np.load(npz_path, allow_pickle=False)
    positions = data["positions"]
    origins = data["origins"] if "origins" in data else np.zeros((positions.shape[1], 3), dtype=np.float32)
    dt = float(data["dt"]) if "dt" in data else 0.02
    tracked_env = int(data["tracked_env"]) if "tracked_env" in data else None
    audit = analyze(positions, origins, dt, tracked_env=tracked_env)
    out = Path(npz_path).with_name(Path(npz_path).stem + "_audit.json")
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({"verdict": audit["verdict"],
                      "phases": {k: v.get("frac", "tracked-env") for k, v in audit["phases"].items()},
                      "diagnosis": audit["diagnosis"],
                      "evidence_steps": audit["evidence_steps"]}, ensure_ascii=False, indent=1))
    return audit


if __name__ == "__main__":
    main(sys_arg := __import__("sys").argv[1])
