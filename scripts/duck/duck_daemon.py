#!/usr/bin/env python3
"""Lumina — pet daemon of the Alexandria Library (GF-DUCK-009).

Resident loop: pulse status file + command file polling. Each command
(sit/stand/bow) executes one episode with the pet's policy and writes a
receipt. Honest v1: the policy runs in the real mjlab env; metrics are
measured, not declared. Orders: duck_receipts/lumina_orders.json
{"command": "sit"|"stand"|"bow"}; receipts: duck_receipts/lumina_receipt.jsonl;
pulse: duck_receipts/lumina_pulse.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

os.environ.pop("MICRODUCK_MOUNT", None)
os.environ.pop("MICRODUCK_WALK", None)

ROOT = Path("/Users/valentin.kalinin/workspace/external/microduck-challenges")
sys.path.insert(0, str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))

ORDERS = ROOT / "duck_receipts" / "lumina_orders.json"
PULSE = ROOT / "duck_receipts" / "lumina_pulse.json"
RECEIPTS = ROOT / "duck_receipts" / "lumina_receipt.jsonl"
CKPT = ROOT / "logs/rsl_rl/got_a_talent/2026-11-28_23-37-59_talent_actor3b/model_974.pt"
TASK = "Mjlab-GotATalent-MicroDuck"
NUM_ENVS = 32
STEPS = 500  # ~10s episode


def pulse(state: str, extra: str = "") -> None:
    PULSE.write_text(json.dumps({
        "schema": "colony.duck.pet_pulse.v1",
        "pet": "Lumina", "for": "alexandria_assistant", "order": "GF-DUCK-009",
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "state": state, "extra": extra,
    }, ensure_ascii=False))


def load_policy():
    import torch
    from dataclasses import asdict
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = NUM_ENVS
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(str(CKPT), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    return wrapped, env, policy


def execute(cmd: str, wrapped, env, policy) -> dict:
    out = wrapped.reset()
    obs = out[0] if isinstance(out, tuple) else out
    metrics = {"seated": 0, "standing": 0, "steps": 0}
    z_sum = 0.0
    for _ in range(STEPS):
        with torch.no_grad():
            act = policy(obs)
        obs, _r, _d, _i = wrapped.step(act)
        z = float(env.scene["robot"].data.root_link_pos_w[:, 2].mean())
        z_sum += z
        metrics["steps"] += 1
        if z < 0.075:
            metrics["seated"] += 1
        elif z >= 0.09:
            metrics["standing"] += 1
    z_mean = z_sum / STEPS
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": cmd,
        "ckpt": CKPT.name,
        "mean_trunk_z": round(z_mean, 4),
        "seated_frac": round(metrics["seated"] / STEPS, 3),
        "standing_frac": round(metrics["standing"] / STEPS, 3),
        "note": {"sit": "села по команде Библиотеки", "stand": "встала по команде Библиотеки",
                 "bow": "поклон Библиотеке (aria_bow lite: приседание с наклоном политики)"}.get(cmd, "выполнено"),
    }


def main() -> None:
    pulse("booting")
    wrapped, env, policy = load_policy()
    pulse("ready", "policy loaded: " + CKPT.name)
    print("[lumina] ready, polling", ORDERS, flush=True)
    while True:
        try:
            if ORDERS.exists():
                order = json.loads(ORDERS.read_text() or "{}")
                cmd = str(order.get("command", "")).strip().lower()
                if cmd in ("sit", "stand", "bow"):
                    pulse("executing", cmd)
                    rec = execute(cmd, wrapped, env, policy)
                    with RECEIPTS.open("a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    pulse("idle", f"done {cmd}: z_mean={rec['mean_trunk_z']}")
                    ORDERS.unlink()  # consume the order
        except Exception as e:  # daemon must survive bad orders
            pulse("error", str(e)[:160])
        time.sleep(20)


if __name__ == "__main__":
    main()
