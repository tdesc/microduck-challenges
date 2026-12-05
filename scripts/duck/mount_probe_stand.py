#!/usr/bin/env python3
"""Diagnostic probe: does the mount policy climb when ALLOWED to stand?

Rollout A: natural commands (seed 0) — replica of the v3 exam.
Rollout B: sit_flag forced to 0 (STAND) for every env, every step.
Same checkpoint, same envs, same steps. Differences are command-driven.
"""
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MICRODUCK_MOUNT", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import torch

torch.manual_seed(0)
np.random.seed(0)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import mount_protocol as P
import mount_audit

TASK = "Mjlab-GotATalent-MicroDuck"
NUM_ENVS = 64
STEPS = 600


def rollout(wrapped, env, policy, origins, force_stand: bool):
    out = wrapped.reset()
    obs = out[0] if isinstance(out, tuple) else out
    # find the twist command term
    term = None
    cm = getattr(env, "command_manager", None)
    if cm is not None:
        for getter in ("get_term", "get_command_term"):
            fn = getattr(cm, getter, None)
            if fn is not None:
                try:
                    term = fn("twist")
                    break
                except Exception:
                    term = None
    if term is None and cm is not None:
        for name in dir(cm):
            obj = getattr(cm, name, None)
            if obj is not None and hasattr(obj, "vel_command_b"):
                term = obj
                break
    assert term is not None and hasattr(term, "vel_command_b"), "twist term not found"

    positions = np.empty((STEPS, NUM_ENVS, 3), dtype=np.float32)
    sit_frac_sum = 0.0
    n_forced = 0
    for t in range(STEPS):
        with torch.no_grad():
            act = policy(obs)
        obs, _r, _d, _i = wrapped.step(act)
        if force_stand:
            term.vel_command_b[:, 0] = 0.0
            n_forced += 1
        sit_frac_sum += float(term.vel_command_b[:, 0].mean())
        pos_w = env.scene["robot"].data.root_link_pos_w.detach().cpu()
        positions[t] = (pos_w - origins).numpy()
    return positions, sit_frac_sum / STEPS


def main() -> None:
    import glob

    ckpt = sorted(glob.glob(str(ROOT / "logs/rsl_rl/got_a_talent/*mount_cur4*/model_799.pt")))[-1]
    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = NUM_ENVS
    if "push_robot" in getattr(env_cfg, "events", {}):
        env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)  # v3: training cadence

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    origins = env.scene.env_origins.detach().cpu().numpy()

    t0 = time.time()
    posA, sitA = rollout(wrapped, env, policy, origins, force_stand=False)
    a = mount_audit.analyze(posA, origins, 0.02)
    print("[A natural]  sit_frac=%.2f on_box=%.4f approach=%.4f hold=%.1fs min_d=%.2f" % (
        sitA, a["metrics"]["on_box_frac"], a["metrics"]["approach_x_frac"],
        a["metrics"]["on_box_hold_s"], a["metrics"]["median_min_dist_m"]))

    posB, sitB = rollout(wrapped, env, policy, origins, force_stand=True)
    b = mount_audit.analyze(posB, origins, 0.02)
    print("[B stand]    sit_frac=%.2f (forced) on_box=%.4f approach=%.4f hold=%.1fs min_d=%.2f" % (
        sitB, b["metrics"]["on_box_frac"], b["metrics"]["approach_x_frac"],
        b["metrics"]["on_box_hold_s"], b["metrics"]["median_min_dist_m"]))

    print("[probe] wall=%.0fs" % (time.time() - t0))
    print("[verdicts] A=%s B=%s" % (a["verdict"], b["verdict"]))


if __name__ == "__main__":
    main()
