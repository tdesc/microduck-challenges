#!/usr/bin/env python3
"""Train microduck latent dynamics v1 (prereg 20261205_170946-latent_v1).

Architecture follows the ask + prereg hypothesis: observation window H=8 x 61
-> hidden latent 32 tanh -> linear heads [delta_progress (MSE), p_fall_A and
p_fall_B (BCE)]. Optimizer, forward pass, episode_weights and Adam constants
are replicated verbatim from the seed duck_network.py (microduck_causal_network).
All randomness uses seed 0 (ask: "Детерминизм: seed 0 везде").

Data: the prereg's `parent` field names BOTH pair sets of out/latent_v1
(sprint gentle1/749 = pairs.npz and got-a-talent actor3b/974 =
pairs_gat_actor3b_974.npz); the sibling pairs_manifest.json documents both.
This script therefore trains on the union resolved from pairs_manifest.json,
anchored on pairs.npz. The prereg fall AUC is only computable because the
stage (got-a-talent) collector stores the fixed post-hoc fall predicate
`fell_gravity` (manifest qa_per_kit_readme_38: sprint status falls are 0/80
on both arms; on a Stage a gravity fall does not end the run, so `fell_gravity`
records arena.stage.fell_at per arm). Fall label rule, applied identically to
every file: any recorded predicate = fell OR fell_gravity (when present).

Split: held-out 20% of unique episode seeds, rng np.random.default_rng(0),
train/held disjoint by seed. Data windows are H=4; they are edge-padded to
H=8 by repeating the oldest frame so the model input matches the prereg's
H=8 x 61 (identical rule in eval_latent.py).
"""
import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from pathlib import Path

import numpy as np

SEED = 0
HISTORY = 8
HIDDEN = 32
HELD_FRACTION = 0.2
STEPS = 1000
BATCH = 96
LR = 0.002

OUT_DIR = Path(__file__).resolve().parent
PAIRS_PRIMARY = OUT_DIR / "pairs.npz"
MANIFEST = OUT_DIR / "pairs_manifest.json"
MODEL_PATH = OUT_DIR / "latent_model.npz"
LOG_PATH = OUT_DIR / "train_log.txt"

LOG_LINES = []


def log(msg):
    LOG_LINES.append(str(msg))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def pad_history(obs, history=HISTORY):
    """Edge-pad the window to `history` frames by repeating the oldest frame;
    crop from the end if longer. Identical rule in eval_latent.py."""
    if obs.shape[1] >= history:
        return obs[:, -history:, :].copy()
    pad = np.repeat(obs[:, :1, :], history - obs.shape[1], axis=1)
    return np.concatenate([pad, obs], axis=1)


def load_pairs(path):
    with np.load(path, allow_pickle=False) as d:
        obs = pad_history(np.asarray(d["obs"], dtype=np.float64))
        seeds = np.asarray(d["episode_seed"]).astype(np.int64)
        progress = np.asarray(d["progress_m"], dtype=np.float64)
        fell = np.asarray(d["fell"]).astype(np.float64)
        if obs.ndim != 3 or obs.shape[-1] != 61 or obs.shape[1] != HISTORY:
            raise ValueError(f"{path}: bad obs shape {obs.shape}")
        if seeds.shape != (len(obs),) or progress.shape != (len(obs), 2):
            raise ValueError(f"{path}: seed/progress shape mismatch")
        if not np.isfinite(obs).all() or not np.isfinite(progress).all():
            raise ValueError(f"{path}: non-finite values")
        if not np.isin(np.asarray(d["fell"]), [0, 1]).all():
            raise ValueError(f"{path}: fell must be binary")
        if "fell_gravity" in d.files:
            fg = np.asarray(d["fell_gravity"]).astype(np.float64)
            if fg.shape != fell.shape or not np.isin(np.asarray(d["fell_gravity"]), [0, 1]).all():
                raise ValueError(f"{path}: fell_gravity must be binary [N,2]")
            predicate = "fell|fell_gravity"
        else:
            fg = np.zeros_like(fell)
            predicate = "fell"
    fall = np.maximum(fell, fg)  # any recorded fall predicate
    delta = progress[:, 1] - progress[:, 0]  # B - A, as in seed unpack()
    return dict(path=str(path), obs=obs, seeds=seeds, delta=delta, fall=fall,
                fall_predicate=predicate, n=int(len(seeds)))


def resolve_collection(primary, manifest_path):
    """Primary pairs file + the secondary set declared in the sibling manifest."""
    files = [load_pairs(primary)]
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        sec = man.get("secondary_output", {}).get("path")
        if sec:
            candidates = [manifest_path.parent / sec,
                          Path(str(man.get("workspace", ""))) / sec]
            for cand in candidates:
                try:
                    cand = cand.resolve()
                except OSError:
                    continue
                if cand != primary.resolve() and cand.exists():
                    files.append(load_pairs(cand))
                    break
    return files


def episode_weights(groups):
    """Verbatim logic from seed duck_network.py episode_weights()."""
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[index]
    return weights / weights.sum()


def split_by_seed(all_seeds, fraction=HELD_FRACTION, seed=SEED):
    unique = np.unique(all_seeds)  # sorted ascending
    rng = np.random.default_rng(seed)
    n_held = int(round(fraction * len(unique)))
    held = np.sort(rng.permutation(unique)[:n_held])
    held_mask = np.isin(all_seeds, held)
    train_mask = ~held_mask
    assert not (set(all_seeds[train_mask]) & set(all_seeds[held_mask]))
    return train_mask, held_mask, held


def forward(x, model):
    """Seed duck_network.py forward(): delta linear, falls sigmoid."""
    z = np.tanh(x @ model["w1"] + model["b1"])
    out = z @ model["w2"] + model["b2"]
    out[:, 1:] = sigmoid(out[:, 1:])
    return z, out


def predict(model, flat):
    x = (flat - model["mean"]) / model["scale"]
    _, out = forward(x, model)
    out = out.copy()
    out[:, 0] = out[:, 0] * model["target_scale"] + model["target_mean"]
    return out


def train_network(x, y_delta, y_fall, weights, rng):
    """Seed duck_network.py train_network() loop; fall heads use true BCE
    gradients (p - y) with class-balanced positive weights; delta head uses
    the half-squared-error gradient (p - y). All randomness from `rng`."""
    hidden = HIDDEN
    model = dict(w1=rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], hidden)),
                 b1=np.zeros(hidden), w2=rng.normal(0, 0.1, (hidden, 3)), b2=np.zeros(3))
    means = {k: np.zeros_like(v) for k, v in model.items()}
    squares = {k: np.zeros_like(v) for k, v in model.items()}
    # Class-balanced BCE positive weights per fall column (a priori choice for
    # the extreme rare-fall imbalance documented in pairs_manifest.json).
    pos_w = []
    for col in range(2):
        p = float(weights @ y_fall[:, col])
        pos_w.append(max((weights.sum() - p) / p, 1.0) if p > 0 else 1.0)
    pos_w = np.asarray(pos_w)
    log(f"pos_weight (A, B) = {pos_w.tolist()}")
    curve = []
    for step in range(1, STEPS + 1):
        idx = rng.choice(len(x), BATCH, replace=True, p=weights)
        z, out = forward(x[idx], model)
        err = np.empty_like(out)
        err[:, 0] = weights[idx] * (out[:, 0] - y_delta[idx])
        err[:, 1:] = weights[idx][:, None] * pos_w[None, :] * (out[:, 1:] - y_fall[idx])
        err /= len(idx)
        dh = (err @ model["w2"].T) * (1 - z * z)
        grad = dict(w1=x[idx].T @ dh, b1=dh.sum(axis=0),
                    w2=z.T @ err, b2=err.sum(axis=0))
        for key in model:
            means[key] = 0.9 * means[key] + 0.1 * grad[key]
            squares[key] = 0.999 * squares[key] + 0.001 * grad[key] ** 2
            mean = means[key] / (1 - 0.9 ** step)
            square = squares[key] / (1 - 0.999 ** step)
            model[key] -= LR * mean / (np.sqrt(square) + 1e-8)
        if step % 100 == 0 or step == 1:
            curve.append((step, float((err ** 2).sum())))
    return model, curve


def main():
    log(f"train_latent.py — latent dynamics v1, seed {SEED}")
    log(f"numpy {np.__version__}")
    files = resolve_collection(PAIRS_PRIMARY, MANIFEST)
    for f in files:
        log(f"pair set: {f['path']}  n={f['n']}  seeds "
            f"{int(f['seeds'].min())}..{int(f['seeds'].max())}  fall predicate: {f['fall_predicate']}  "
            f"falls A={int(f['fall'][:, 0].sum())} B={int(f['fall'][:, 1].sum())}")
    obs = np.concatenate([f["obs"] for f in files])
    seeds = np.concatenate([f["seeds"] for f in files])
    delta = np.concatenate([f["delta"] for f in files])
    fall = np.concatenate([f["fall"] for f in files])
    n = len(seeds)
    log(f"total pairs: {n}, unique seeds: {len(np.unique(seeds))}, "
        f"delta mean={delta.mean():+.4f} m, |delta| min/max={np.abs(delta).min():.4f}/{np.abs(delta).max():.4f}")

    train_mask, held_mask, held_seeds = split_by_seed(seeds)
    log(f"split: held-out {int(held_mask.sum())}/{n} pairs over {len(held_seeds)} seeds "
        f"(fraction {int(held_mask.sum()) / n:.3f}); held seeds {held_seeds.tolist()}")
    log(f"held-out falls A={int(fall[held_mask, 0].sum())} B={int(fall[held_mask, 1].sum())}; "
        f"train falls A={int(fall[train_mask, 0].sum())} B={int(fall[train_mask, 1].sum())}")

    w = episode_weights(seeds[train_mask])  # seed logic; one pair per seed -> uniform
    log(f"episode weights: min={w.min():.6f} max={w.max():.6f} (one pair per seed)")

    flat = obs.reshape(n, -1)
    mean = w @ flat[train_mask]
    scale = np.sqrt(w @ ((flat[train_mask] - mean) ** 2))
    scale = np.where(scale > 1e-8, scale, 1.0)
    x = (flat - mean) / scale
    y_mean = w @ delta[train_mask]
    spread = np.sqrt(w @ ((delta[train_mask] - y_mean) ** 2))
    target_scale = spread if spread > 1e-8 else 1.0
    y_delta_std = (delta - y_mean) / target_scale
    log(f"target: delta_mean={y_mean:+.5f} m, target_scale={target_scale:.5f} m")

    rng = np.random.default_rng(SEED)
    model, curve = train_network(x[train_mask], y_delta_std[train_mask], fall[train_mask], w, rng)
    log("loss curve (step, weighted sq err incl. pos-weighted BCE): " +
        ", ".join(f"{s}:{v:.4f}" for s, v in curve))
    if not all(np.isfinite(model[k]).all() for k in model):
        log("FAIL: non-finite weights after training")
        print("\n".join(LOG_LINES))
        sys.exit(2)

    model.update(mean=mean, scale=scale, target_mean=y_mean, target_scale=target_scale,
                 history=np.int64(HISTORY), seed=np.int64(SEED),
                 held_fraction=np.float64(HELD_FRACTION),
                 train_episode_seed=np.unique(seeds[train_mask]),
                 heldout_episode_seed=held_seeds,
                 fall_predicate_rule="any recorded predicate: fell OR fell_gravity (when present)",
                 training_pair_files=json.dumps([f["path"] for f in files]),
                 prereg="duck_receipts/prereg/20261205_170946-latent_v1.json",
                 training_source="latent dynamics v1 trained on microduck counterfactual pair union (sprint gentle1/749 + got-a-talent actor3b/974), seed duck_network.py")
    np.savez_compressed(MODEL_PATH, **model)
    log(f"saved model: {MODEL_PATH}")

    # Held-out sanity readout (eval_latent.py recomputes this independently).
    pred = predict(model, flat[held_mask])
    mae = float(np.abs(pred[:, 0] - delta[held_mask]).mean())
    null_mae = float(np.abs(np.tile(y_mean, (int(held_mask.sum()),)) - delta[held_mask]).mean())
    log(f"held-out delta MAE = {mae:.4f} m (train-mean baseline {null_mae:.4f} m)")
    log(f"held-out p_fall ranges A=[{pred[:, 1].min():.4f},{pred[:, 1].max():.4f}] "
        f"B=[{pred[:, 2].min():.4f},{pred[:, 2].max():.4f}]")

    LOG_PATH.write_text("\n".join(LOG_LINES) + "\n")
    print("\n".join(LOG_LINES))


if __name__ == "__main__":
    main()
