#!/usr/bin/env python3
"""mount exam: deterministic rollout -> trajectory npz -> audit -> receipt.

Determinism contract: fixed seed, play cfg, eval policy, fixed steps.
Same ckpt -> same npz -> same audit -> same receipt bytes.
Metrics/verdict/diagnosis live in mount_protocol.py (single source).
"""
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MICRODUCK_MOUNT", "1")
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

import mount_audit

TASK = "Mjlab-GotATalent-MicroDuck"
NUM_ENVS = 64
STEPS = 600  # exactly one 12s episode at 50Hz — a longer window mixes the
             # post-reset episode into the fractions (v2 lesson)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if ckpt is None or not ckpt.exists():
        raise SystemExit(f"usage: mount_exam.py <model_XXX.pt> (got {ckpt})")
    stamp = time.strftime("%Y%m%d_%H%M%S")

    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = NUM_ENVS
    episode_s = getattr(env_cfg, "episode_length_s", "?")

    # Protocol v3: exam at TRAINING push cadence. play_env_cfg tightens
    # push_robot to (0.5, 1.0)s — a 4–6x shove rate policies never saw in
    # training, which flattens any skill into near-spawn survival. Prereg
    # thresholds were written against the training distribution; mirror it.
    if "push_robot" in getattr(env_cfg, "events", {}):
        env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)  # == VELOCITY_PUSH_INTERVAL_S (env.py)

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    print(f"[exam] ckpt={ckpt.name} envs={NUM_ENVS} episode={episode_s}s seed={SEED}")

    out = wrapped.reset()
    obs = out[0] if isinstance(out, tuple) else out
    origins = env.scene.env_origins.detach().cpu()

    # Protocol v4: command STAND for every env, every step. The twist term
    # resamples sit_flag with sit_prob=0.8; a sitting duck cannot mount by
    # definition, so the exam pins the posture the skill is defined on.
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
        "twist command term not found — cannot pin STAND (protocol v4)"

    # tracked env for the evidence video: spawn nearest the box
    best = int(torch.argmin((origins[:, 0] - 0.55) ** 2 + origins[:, 1] ** 2))

    positions = np.empty((STEPS, NUM_ENVS, 3), dtype=np.float32)  # env-local
    nq = int(env.sim.data.qpos.shape[1])
    nv = int(env.sim.data.qvel.shape[1])
    qpos_all = np.empty((STEPS, NUM_ENVS, nq), dtype=np.float32)
    qvel_all = np.empty((STEPS, NUM_ENVS, nv), dtype=np.float32)
    tracked = []
    t0 = time.time()
    for t in range(STEPS):
        with torch.no_grad():
            act = policy(obs)
        obs, _rew, _dones, _infos = wrapped.step(act)
        twist_term.vel_command_b[:, 0] = 0.0  # v4: STAND, never SIT
        pos_w = env.scene["robot"].data.root_link_pos_w.detach().cpu()
        positions[t] = (pos_w - origins).numpy()
        qpos_all[t] = env.sim.data.qpos.detach().cpu().numpy()
        qvel_all[t] = env.sim.data.qvel.detach().cpu().numpy()
        tracked.append(np.concatenate([
            env.sim.data.qpos[best].detach().cpu().numpy(),
            env.sim.data.qvel[best].detach().cpu().numpy(),
            positions[t][best],
        ]))
    wall = time.time() - t0
    dt = float(episode_s * (STEPS / STEPS)) if False else None  # dt resolved below

    # physics dt: policy step period = episode_length_s / steps_per_episode;
    # fall back to measuring from cfg decimation is overkill — audit only
    # needs seconds, and mjlab play episodes run at 50 Hz for this task.
    dt = 0.02

    npz = ROOT / "out" / f"{stamp}_mount_exam.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        npz,
        positions=positions,
        qpos_all=qpos_all,
        qvel_all=qvel_all,
        tracked=np.asarray(tracked, dtype=np.float32),
        dt=dt,
        seed=SEED,
        origins=origins.numpy().astype(np.float32),
        tracked_env=best,
    )
    print(f"[exam] npz={npz.name} wall={wall:.0f}s")

    audit = mount_audit.analyze(positions, origins.numpy().astype(np.float32), dt, tracked_env=best)
    audit_path = npz.with_name(npz.stem + "_audit.json")
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=1))

    receipt = {
        "schema": "colony.duck.exam.v2",
        "run": ckpt.parent.name.split("_", 1)[-1] if ckpt.parent.name else "unknown",
        "ckpt": ckpt.name,
        "task": TASK,
        "num_envs": NUM_ENVS,
        "steps": STEPS,
        "seed": SEED,
        "deterministic": True,
        "protocol_version": audit["protocol_version"],
        "push_interval_s": [3.0, 6.0],
        "command": "stand_forced (protocol v4)",
        "audit": audit,
        "artifacts": {
            "npz": npz.name,
            "audit": audit_path.name,
        },
    }
    rpath = ROOT / "duck_receipts" / "prereg" / f"{stamp}-mount_cur1-exam-v2.json"
    rpath.write_text(json.dumps(receipt, ensure_ascii=False, indent=1))
    print(json.dumps({"verdict": audit["verdict"],
                      "on_box_frac": audit["metrics"]["on_box_frac"],
                      "approach_x_frac": audit["metrics"]["approach_x_frac"],
                      "on_box_hold_s": audit["metrics"]["on_box_hold_s"],
                      "diagnosis": audit["diagnosis"]}, ensure_ascii=False, indent=1))
    print(f"[exam] receipt={rpath}")


if __name__ == "__main__":
    main()
