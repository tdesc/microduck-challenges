#!/usr/bin/env python3
"""Prereg gate for microduck latent dynamics v1.

Usage:
    python3 eval_latent.py --prereg PREREG.json --model latent_model.npz --pairs pairs.npz

Loads the prereg JSON, the trained model and the counterfactual pair set
(primary pairs file; the sibling pairs_manifest.json may declare a secondary
set, which is then unioned exactly as in train_latent.py — prereg
20261205_170946-latent_v1 names both pair sets in `parent`). Recomputes the
seed-disjoint 20% held-out split (rng seed 0), verifies it matches the seeds
stored in the model, and prints exactly:

    {"mae": <float m>, "auc": <float or null>, "pairs_heldout": <int>}

to stdout (diagnostics go to stderr). Exit 0 iff the prereg thresholds hold:
MAE delta-progress <= threshold AND fall AUC >= threshold, and the prereg
structural requirements (held-out fraction, minimum valid pairs, train/held
seed disjointness) are satisfied; exit 1 otherwise. Fall AUC is the pooled
two-arm ROC-AUC (Mann-Whitney U with tie-corrected ranks) of predicted
p_fall_A/p_fall_B against the fall labels; fall label = any recorded
predicate in the file (fell OR fell_gravity when present — identical rule to
training). If a class is absent from held-out, AUC is not computable (null)
and the gate exits 1.

Determinism: all randomness uses seed 0; BLAS threads pinned to 1.
"""
import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HISTORY = 8
SEED = 0
HELD_FRACTION = 0.2
FALLBACK = dict(mae=0.15, auc=0.70, held_fraction=0.2, min_pairs=60)


def note(msg):
    print(msg, file=sys.stderr)


SCRIPT_DIR = Path(__file__).resolve().parent


def locate(path):
    """Anchor a possibly-relative CLI path. The exam gate may run this script
    from any cwd (observed failure: relative `out/latent_v1/pairs.npz` with
    cwd=colony-ai resolved to colony-ai/out/...). Search order: as given
    (cwd-relative), then relative to this script's directory, then to the
    workspace root (script_dir/../.. = microduck-challenges) and out/.
    Nothing here touches metrics or thresholds — path resolution only."""
    p = Path(path)
    if p.exists():
        return p.resolve()
    for anchor in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent):
        cand = (anchor / p).resolve()
        if cand.exists():
            note(f"path '{path}' resolved via anchor {anchor} -> {cand}")
            return cand
    note(f"ERROR: cannot locate '{path}' (tried cwd, {SCRIPT_DIR}, "
         f"{SCRIPT_DIR.parent}, {SCRIPT_DIR.parent.parent})")
    sys.exit(1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def pad_history(obs, history=HISTORY):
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
        if not np.isfinite(obs).all() or not np.isfinite(progress).all():
            raise ValueError(f"{path}: non-finite values")
        if "fell_gravity" in d.files:
            fg = np.asarray(d["fell_gravity"]).astype(np.float64)
            predicate = "fell|fell_gravity"
        else:
            fg = np.zeros_like(fell)
            predicate = "fell"
    fall = np.maximum(fell, fg)
    delta = progress[:, 1] - progress[:, 0]
    return dict(path=str(path), obs=obs, seeds=seeds, delta=delta, fall=fall,
                fall_predicate=predicate, n=int(len(seeds)))


def resolve_collection(primary, manifest_path):
    files = [load_pairs(primary)]
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        sec = man.get("secondary_output", {}).get("path")
        if sec:
            for cand in (manifest_path.parent / sec,
                         Path(str(man.get("workspace", ""))) / sec):
                try:
                    cand = cand.resolve()
                except OSError:
                    continue
                if cand != primary.resolve() and cand.exists():
                    files.append(load_pairs(cand))
                    break
    return files


def episode_weights(groups):
    """Verbatim seed duck_network.py episode_weights() logic."""
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[index]
    return weights / weights.sum()


def split_by_seed(all_seeds, fraction, seed):
    unique = np.unique(all_seeds)
    rng = np.random.default_rng(seed)
    n_held = int(round(fraction * len(unique)))
    held = np.sort(rng.permutation(unique)[:n_held])
    held_mask = np.isin(all_seeds, held)
    return ~held_mask, held_mask, held


def parse_prereg(prereg_path):
    raw = json.loads(Path(prereg_path).read_text())
    text = str(raw.get("prediction", ""))
    thresholds, source = {}, {}
    m = re.search(r"MAE\D{0,40}?<=\s*([0-9]+(?:\.[0-9]+)?)", text)
    thresholds["mae"] = float(m.group(1)) if m else FALLBACK["mae"]
    source["mae"] = "prereg prediction text" if m else "fallback"
    m = re.search(r"AUC\D{0,40}?>=\s*([0-9]+(?:\.[0-9]+)?)", text)
    thresholds["auc"] = float(m.group(1)) if m else FALLBACK["auc"]
    source["auc"] = "prereg prediction text" if m else "fallback"
    m = re.search(r">=\s*(\d+)\s*%", text)
    thresholds["held_fraction"] = (float(m.group(1)) / 100.0) if m else FALLBACK["held_fraction"]
    source["held_fraction"] = "prereg prediction text" if m else "fallback"
    m = re.search(r"минимум\s+(\d+)", text)
    thresholds["min_pairs"] = int(m.group(1)) if m else FALLBACK["min_pairs"]
    source["min_pairs"] = "prereg prediction text" if m else "fallback"
    note(f"prereg: name={raw.get('name')} frozen_at={raw.get('frozen_at')} "
         f"run.seed={raw.get('run', {}).get('seed')}")
    for key in thresholds:
        note(f"threshold {key} = {thresholds[key]} ({source[key]})")
    return raw, thresholds


def load_model(model_path):
    with np.load(model_path, allow_pickle=False) as d:
        model = {k: d[k] for k in d.files}
    for key in ("w1", "b1", "w2", "b2", "mean", "scale", "target_mean", "target_scale", "history"):
        if key not in model:
            raise ValueError(f"model missing key '{key}'")
    return model


def predict(model, flat):
    x = (flat - model["mean"]) / model["scale"]
    z = np.tanh(x @ model["w1"] + model["b1"])
    out = z @ model["w2"] + model["b2"]
    out[:, 1:] = sigmoid(out[:, 1:])
    out[:, 0] = out[:, 0] * float(model["target_scale"]) + float(model["target_mean"])
    return out


def rank_auc(scores, labels):
    """ROC-AUC via Mann-Whitney U with average ranks for ties. None if a
    single class is present."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sx = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[i:j + 1] = (i + j + 2) / 2.0  # 1-based average rank of the tie block
        i = j + 1
    rank_of = np.empty(len(scores), dtype=np.float64)
    rank_of[order] = ranks
    return float((rank_of[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    parser = argparse.ArgumentParser(description="latent v1 prereg gate")
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    args = parser.parse_args()

    prereg, th = parse_prereg(locate(args.prereg))
    model_path = locate(args.model)
    model = load_model(model_path)
    primary = locate(args.pairs)
    files = resolve_collection(primary, primary.parent / "pairs_manifest.json")
    for f in files:
        note(f"pair set: {f['path']} n={f['n']} fall predicate: {f['fall_predicate']}")
    obs = np.concatenate([f["obs"] for f in files])
    seeds = np.concatenate([f["seeds"] for f in files])
    delta = np.concatenate([f["delta"] for f in files])
    fall = np.concatenate([f["fall"] for f in files])
    n = len(seeds)
    note(f"total pairs: {n} (prereg minimum {th['min_pairs']})")

    integrity_ok = True
    if "heldout_episode_seed" in model:
        _, held_mask, held_seeds = split_by_seed(seeds, HELD_FRACTION, SEED)
        stored = np.asarray(model["heldout_episode_seed"]).astype(np.int64)
        if not np.array_equal(held_seeds, stored):
            note(f"ERROR: recomputed held seeds differ from model receipt "
                 f"(recomputed {held_seeds.tolist()[:5]}... vs stored {stored.tolist()[:5]}...)")
            integrity_ok = False
    else:
        note("ERROR: model carries no heldout_episode_seed receipt")
        _, held_mask, held_seeds = split_by_seed(seeds, HELD_FRACTION, SEED)
        integrity_ok = False

    if int(model.get("history", HISTORY)) != HISTORY:
        note(f"ERROR: model history {int(model['history'])} != expected {HISTORY}")
        integrity_ok = False

    train_seeds = set(seeds[~held_mask].tolist())
    held_set = set(seeds[held_mask].tolist())
    if train_seeds & held_set:
        note(f"ERROR: train/held seed overlap: {sorted(train_seeds & held_set)[:5]}")
        integrity_ok = False
    if len(held_seeds) < th["held_fraction"] * len(np.unique(seeds)) - 1e-9:
        note(f"ERROR: held-out fraction {len(held_seeds)}/{len(np.unique(seeds))} "
             f"below prereg {th['held_fraction']:.0%}")
        integrity_ok = False
    if n < th["min_pairs"]:
        note(f"ERROR: {n} valid pairs below prereg minimum {th['min_pairs']}")
        integrity_ok = False

    pred = predict(model, obs.reshape(n, -1)[held_mask])
    mae = float(np.abs(pred[:, 0] - delta[held_mask]).mean())
    # Pooled two-arm fall AUC over held-out pairs.
    scores = np.concatenate([pred[:, 1], pred[:, 2]])
    labels = np.concatenate([fall[held_mask, 0], fall[held_mask, 1]]).astype(np.int64)
    auc = rank_auc(scores, labels)
    note(f"held-out pairs: {int(held_mask.sum())}; arm-samples: {len(labels)} "
         f"(positives {int(labels.sum())}); held falls "
         f"A={int(fall[held_mask, 0].sum())} B={int(fall[held_mask, 1].sum())}")
    if auc is None:
        note("AUC not computable: only one class present in held-out fall labels")
    else:
        note(f"delta MAE = {mae:.6f} m (<= {th['mae']}: {mae <= th['mae']}); "
             f"fall AUC = {auc:.4f} (>= {th['auc']}: {auc >= th['auc']})")

    passed = integrity_ok and mae <= th["mae"] and auc is not None and auc >= th["auc"]
    note(f"prereg gate: {'PASS' if passed else 'FAIL'}")
    print(json.dumps({"mae": round(mae, 6), "auc": None if auc is None else round(auc, 4),
                      "pairs_heldout": int(held_mask.sum())}, allow_nan=False))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
