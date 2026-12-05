#!/usr/bin/env python3
"""Render deterministic evidence sheets for a mount exam.

Reads the exam npz + audit json, renders ONLY the audit's evidence_steps
(event frames chosen by analysis, not by taste) from two cameras
(side + top) into two labeled contact sheets. Same npz+audit -> same PNGs.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".venv" / "lib" / "python3.12" / "site-packages"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("MICRODUCK_MOUNT", "1")

import mujoco
from PIL import Image, ImageDraw

from mount_protocol import phase_of


def main(npz_path: str) -> None:
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise SystemExit(f"usage: mount_exam_render.py <exam.npz> (got {npz_path})")
    data = np.load(npz_path, allow_pickle=False)
    audit = json.loads(npz_path.with_name(npz_path.stem + "_audit.json").read_text())
    dt = float(data["dt"])
    steps = audit["evidence_steps"]
    best = int(audit.get("evidence_env", int(data["tracked_env"])))
    qpos_all = data["qpos_all"]
    qvel_all = data["qvel_all"]
    nq = qpos_all.shape[2]
    nv = qvel_all.shape[2]
    tracked_pos = data["positions"][:, best, :]  # env-local trunk pos

    # the model (box included via spec_fn) comes from a bare env build
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    cfg = load_env_cfg("Mjlab-GotATalent-MicroDuck", play=True)
    cfg.scene.num_envs = int(audit["envs"])
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    mj_model = env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)

    side_r = mujoco.Renderer(mj_model, height=360, width=640)
    top_r = mujoco.Renderer(mj_model, height=360, width=640)

    cam_side = mujoco.MjvCamera(); cam_side.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_side.azimuth = 90; cam_side.elevation = -5; cam_side.distance = 1.1
    cam_top = mujoco.MjvCamera(); cam_top.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_top.azimuth = 90; cam_top.elevation = -89; cam_top.distance = 1.3

    cells_side, cells_top = [], []
    for t in steps:
        mj_data.qpos[:] = qpos_all[t, best]
        mj_data.qvel[:] = qvel_all[t, best]
        mujoco.mj_forward(mj_model, mj_data)
        lookat = np.array([mj_data.qpos[0], mj_data.qpos[1], 0.07])
        cam_side.lookat[:] = lookat
        cam_top.lookat[:] = lookat
        side_r.update_scene(mj_data, camera=cam_side)
        top_r.update_scene(mj_data, camera=cam_top)
        px, py, pz = tracked_pos[t]
        ph = phase_of(px, py, pz)
        dmin = audit["phases"]["evidence"]["min_dist_m"]
        for cells, r in ((cells_side, side_r), (cells_top, top_r)):
            img = Image.fromarray(r.render())
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, 240, 36], fill=(0, 0, 0))
            d.text((6, 4), f"t={t * dt:.2f}s  phase={ph}", fill=(255, 255, 80))
            d.text((6, 20), f"step {t}  env {best}  z={pz:.3f}  min_d={dmin:.2f}m", fill=(200, 200, 200))
            cells.append(img)

    out_s = npz_path.with_name(npz_path.stem + "_sheet_side.png")
    out_t = npz_path.with_name(npz_path.stem + "_sheet_top.png")
    _hstack(cells_side).save(out_s)
    _hstack(cells_top).save(out_t)
    print("[render]", out_s.name, f"({len(cells_side)} evidence frames)")
    print("[render]", out_t.name)


def _hstack(cells: list, pad: int = 6) -> Image.Image:
    w = sum(c.width for c in cells) + pad * (len(cells) + 1)
    h = max(c.height for c in cells) + 2 * pad
    sheet = Image.new("RGB", (w, h), (18, 18, 18))
    x = pad
    for c in cells:
        sheet.paste(c, (x, pad))
        x += c.width + pad
    return sheet


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
