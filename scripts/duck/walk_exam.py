#!/usr/bin/env python3
"""walk_to_point exam: deterministic rollout -> npz -> audit -> receipt.

Walk-audit protocol v1: STAND forced (walk is defined standing), push
cadence at training rate, 600 steps = one 12s episode, seed 0.
Same ckpt -> same npz -> same audit -> same receipt bytes.
"""
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MICRODUCK_WALK", "1")
os.environ.setdefault("MICRODUCK_MOUNT", "")  # exclusive blocks
os.environ.pop("MICRODUCK_MOUNT", None)
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import torch

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import walk_audit

TASK = "Mjlab-GotATalent-MicroDuck"
NUM_ENVS = 64
STEPS = 600  # one 12s episode at 50 Hz


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if ckpt is None or not ckpt.exists():
        raise SystemExit(f"usage: walk_exam.py <model_XXX.pt> (got {ckpt})")
    stamp = time.strftime("%Y%m%d_%H%M%S")

    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = NUM_ENVS
    episode_s = getattr(env_cfg, "episode_length_s", "?")

    # protocol v1: push cadence at training rate
    if "push_robot" in getattr(env_cfg, "events", {}):
        env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    print(f"[walk-exam] ckpt={ckpt.name} envs={NUM_ENVS} episode={episode_s}s seed={SEED}")

    out = wrapped.reset()
    obs = out[0] if isinstance(out, tuple) else out
    origins = env.scene.env_origins.detach().cpu().numpy()

    # STAND forced every step (double-lock with sit_prob=0 in the WALK cfg)
    twist_term = None
    cm = getattr(env, "command_manager", None)
    if cm is not None:
        getter = getattr(cm, "get_term", None)
        if getter is not None:
            try:
                twist_term = getter("twist")
            except Exception:
                twist_term = None
        if twist_term is None:
            for name in dir(cm):
                obj = getattr(cm, name, None)
                if obj is not None and hasattr(obj, "vel_command_b"):
                    twist_term = obj
                    break
    assert twist_term is not None and hasattr(twist_term, "vel_command_b"), \
        "twist command term not found — cannot pin STAND (protocol v1)"

    positions = np.empty((STEPS, NUM_ENVS, 3), dtype=np.float32)
    t0 = time.time()
    for t in range(STEPS):
        with torch.no_grad():
            act = policy(obs)
        obs, _rew, _dones, _infos = wrapped.step(act)
        twist_term.vel_command_b[:, 0] = 0.0  # STAND always
        pos_w = env.scene["robot"].data.root_link_pos_w.detach().cpu()
        positions[t] = (pos_w - torch.as_tensor(origins)).numpy()
    wall = time.time() - t0
    dt = 0.02

    npz = ROOT / "out" / f"{stamp}_walk_exam.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, positions=positions, dt=dt, seed=SEED,
             origins=origins.astype(np.float32))
    print(f"[walk-exam] npz={npz.name} wall={wall:.0f}s")

    audit = walk_audit.analyze(positions, origins, dt)
    audit_path = npz.with_name(npz.stem + "_audit.json")
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=1))

    receipt = {
        "schema": "colony.duck.walk_exam.v1",
        "run": ckpt.parent.name.split("_", 1)[-1] if ckpt.parent.name else "unknown",
        "ckpt": ckpt.name,
        "task": TASK,
        "num_envs": NUM_ENVS,
        "steps": STEPS,
        "seed": SEED,
        "deterministic": True,
        "protocol_version": audit["protocol_version"],
        "push_interval_s": [3.0, 6.0],
        "command": "stand_forced (walk protocol v1)",
        "audit": audit,
        "artifacts": {"npz": npz.name, "audit": audit_path.name},
    }
    rpath = ROOT / "duck_receipts" / "prereg" / f"{stamp}-{receipt['run']}-walk-exam.json"
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(receipt, ensure_ascii=False, indent=1))
    print(json.dumps({"verdict": audit["verdict"],
                      "median_min_dist_m": audit["metrics"]["median_min_dist_m"],
                      "arrive_frac": audit["metrics"]["arrive_frac"],
                      "arrive_hold_s": audit["metrics"]["arrive_hold_s"],
                      "diagnosis": audit["diagnosis"]}, ensure_ascii=False, indent=1))
    print(f"[walk-exam] receipt={rpath}")


if __name__ == "__main__":
    main()
