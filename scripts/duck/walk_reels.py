#!/usr/bin/env python3
"""Render a vertical (9:16) reels-style clip of a walk_to_point attempt.

Deterministic rollout (seed 0) of the tracked env (spawn nearest the
target), vertical frames, honest fun captions burned in. Same npz pipeline
as the exams; the clip is the story of what the numbers said.
"""
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ["MICRODUCK_WALK"] = "1"
os.environ.pop("MICRODUCK_MOUNT", None)

import numpy as np
import torch

torch.manual_seed(0)
np.random.seed(0)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-GotATalent-MicroDuck"
NUM_ENVS = 64
STEPS = 600
W, H = 540, 960

# (step_from, caption) — the honest comedy
CAPTIONS = [
    (0,   "ЗАДАЧА: дойти до красной точки\nв 1.2 метрах"),
    (90,  "Утка (600 итераций обучения):\n«Я подумал, и я решила остаться»"),
    (240, "Награда за шаг: −2.4/с\nНаграда за стойку: +5/с"),
    (420, "Утка не дурак, кря"),
    (540, "ВЕРДИКТ ЭКЗАМЕНА: REFUTE\nv2 с фиксом уже на Air"),
]


def _font(size: int):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    import imageio

    import glob
    ckpt = sorted(glob.glob(str(ROOT / "logs/rsl_rl/got_a_talent/*walk_to_point/model_599.pt")))[-1]
    stamp = time.strftime("%Y%m%d_%H%M%S")

    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    env_cfg.scene.num_envs = NUM_ENVS
    if "push_robot" in getattr(env_cfg, "events", {}):
        env_cfg.events["push_robot"].interval_range_s = (3.0, 6.0)

    env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent_cfg), device="cpu")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")

    out = wrapped.reset()
    obs = out[0] if isinstance(out, tuple) else out
    origins = env.scene.env_origins.detach().cpu().numpy()
    tgt = np.array([1.2, 0.0])
    best = int(np.argmin(
        ((origins[:, 0] + 0.0 - tgt[0]) ** 2 + (origins[:, 1] - tgt[1]) ** 2)
    ))

    mj_model = env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)
    r = mujoco.Renderer(mj_model, height=H, width=W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 90
    cam.elevation = -12
    cam.distance = 1.6

    cap_font = _font(30)
    title_font = _font(44)
    fps = 24
    every = 2  # render every 2nd physics step -> 12s at 24fps
    out_path = ROOT / "out" / f"{stamp}_walk_reels.mp4"
    wtr = imageio.get_writer(out_path, fps=fps, macro_block_size=1)

    frame_i = 0
    for t in range(STEPS):
        with torch.no_grad():
            act = policy(obs)
        obs, _r, _d, _i = wrapped.step(act)
        if t % every:
            continue
        mj_data.qpos[:] = env.sim.data.qpos[best].detach().cpu().numpy()
        mj_data.qvel[:] = env.sim.data.qvel[best].detach().cpu().numpy()
        mujoco.mj_forward(mj_model, mj_data)
        xy = mj_data.qpos[:2]
        cam.lookat[:] = np.array([xy[0] * 0.5 + tgt[0] * 0.5, xy[1] * 0.5, 0.09])
        span = float(np.hypot(xy[0] - tgt[0], xy[1] - tgt[1]))
        cam.distance = float(np.clip(1.15 + 1.1 * span, 1.3, 2.4))
        cam.elevation = -22
        r.update_scene(mj_data, camera=cam)
        img = Image.fromarray(r.render())
        d = ImageDraw.Draw(img)
        # caption by timeline
        cap = None
        for cs, c in CAPTIONS:
            if t >= cs:
                cap = c
        if frame_i < 36:  # title card ~1.5s
            d.rectangle([0, H // 2 - 90, W, H // 2 + 90], fill=(10, 10, 14))
            d.text((W // 2, H // 2 - 40), "Утка против точки", font=title_font,
                   fill=(255, 210, 70), anchor="mm")
            d.text((W // 2, H // 2 + 30), "MicroDuck · walk_to_point v1",
                   font=cap_font, fill=(230, 230, 230), anchor="mm")
        elif cap is not None:
            lines = cap.split("\n")
            y = H - 60 - 40 * len(lines)
            d.rectangle([0, y - 14, W, H], fill=(10, 10, 14))
            for ln in lines:
                d.text((W // 2, y), ln, font=cap_font, fill=(255, 230, 120), anchor="mm")
                y += 44
        d.text((W - 14, H - 40), "кря.", font=cap_font, fill=(255, 255, 255), anchor="rm")
        wtr.append_data(np.asarray(img))
        frame_i += 1
    wtr.close()
    print("[reels]", out_path, f"({frame_i} frames, {frame_i / fps:.1f}s)")


if __name__ == "__main__":
    main()
