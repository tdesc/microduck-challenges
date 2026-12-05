#!/usr/bin/env python3
"""Single source of truth for the mount task audit.

Every constant here mirrors a constant in the training reward code
(src/microduck_challenges/got_a_talent/env.py, MICRODUCK_MOUNT block).
The audit refuses to run against a checkpoint whose protocol version it
does not know, so reward edits force protocol edits — the analysis can
never silently drift from what training optimises.
"""
from __future__ import annotations

PROTOCOL_VERSION = 4  # v4: mount exam commands STAND for every env, every
# step. The mount skill is defined on a standing duck; the task's twist
# command samples SIT with sit_prob=0.8 (dwell 3.5–6.5s), so a natural
# rollout measures "can a sitting duck mount" — the stand-forced probe
# lifted on_box 1.16% -> 7.51% (6.5x) on the same checkpoint. Still below
# the confirm gate: the base repertoire lacks walk-to-point locomotion
# (see WALK_MISSING). v3 pinned push cadence to training (3–6s); v2 fixed
# the frame (world = local + origins, one physical box); v1 measured a
# world-frame artifact of grid-spaced origins.

# ── mirrors of env.py reward geometry (env-local frame) ─────────────────
BOX_CENTER_XY = (0.55, 0.0)     # env.py: box pos=[0.55, 0.0, 0.035]
BOX_HALF_X, BOX_HALF_Y = 0.14, 0.10
BOX_TOP_Z = 0.07                # 0.035 + half 0.035 (env.py geometry)
ON_BOX_X = (0.41, 0.69)         # env.py _mount_climb: on_box x window
ON_BOX_Z = (0.075, 0.13)        # env.py _mount_climb: trunk z window
APPROACH_X_MIN = 0.40           # prereg approach threshold (x > 0.40)
PROGRESS_X0, PROGRESS_X1 = 0.30, 0.55   # env.py _mount_progress ramp

# ── audit-only thresholds (analysis vocabulary, not rewards) ────────────
NEAR_M = 0.15    # horizontal dist to box center => AT_BOX phase
FAR_M = 0.60     # beyond this => FAR phase
DOWN_Z = 0.055   # below standing equilibrium, near sitting trunk height
FALL_Z = 0.045   # unambiguous collapse

# ── prereg 20261129_171926-mount_cur1 verdict gates ─────────────────────
CONFIRM = {"on_box_min": 0.40, "approach_min": 0.80}
REFUTE = {"on_box_max": 0.10, "approach_max": 0.50}

PHASE_ORDER = ("far", "approach", "at_box", "on_box", "down")

# Deterministic diagnosis: first rule whose predicate fires wins.
# Each rule maps the audit to (a) what the policy actually did and
# (b) the concrete curriculum delta to try next — this is the pipeline's
# "changes training" contract. z-events are near-box only (see audit).
DIAGNOSIS_RULES = [
    {
        "code": "MOUNTS_STABLE",
        "when": lambda a: a["metrics"]["on_box_frac"] >= CONFIRM["on_box_min"],
        "finding": "залезает и держится — поведение сформировано",
        "delta": "не менять награды; экзамен на новых seeds и выпуск чемпиона",
    },
    {
        "code": "MOUNTS_UNSTABLE",
        "when": lambda a: a["metrics"]["on_box_frac"] >= REFUTE["on_box_max"],
        "finding": "на боксе 10–40% — поведение есть, но не закреплено",
        "delta": "не менять геометрию; увеличить hold-вес и дообучить от этого чекпойнта",
    },
    {
        "code": "RISES_BUT_FALLS",
        "when": lambda a: a["events"].get("z_max_near_box") is not None
                          and a["events"]["z_max_near_box"] >= ON_BOX_Z[0]
                          and a["metrics"]["on_box_hold_s"] < 1.0,
        "finding": "у бокса поднимался до кромки, но удержания нет",
        "delta": "добавить hold-награду (trunk над боксом, dt-бонус) и штраф схода",
    },
    {
        "code": "REACHES_NEVER_RISES",
        "when": lambda a: a["events"].get("z_max_near_box") is not None
                          and a["events"]["z_max_near_box"] < ON_BOX_Z[0],
        "finding": "доходит до зоны бокса, но trunk у кромки ни разу не поднимал",
        "delta": "усилить climb-shaping: w_climb 4.0→6.0 или снизить бокс 7см→5см (cur1b)",
    },
    {
        "code": "WALK_MISSING",
        "when": lambda a: a["metrics"]["approach_x_frac"] < 0.15,
        "finding": "даже при STAND-команде подход не растёт — в репертуаре базы нет ходьбы к точке",
        "delta": "адаптер walk_to_point до mount (ступень 1 лестницы GF-DUCK-006), потом mount_cur5 от него",
    },
    {
        "code": "NO_BOX_ENGAGEMENT",
        "when": lambda a: True,
        "finding": "к боксу не подходит вовсе — направляющего сигнала нет",
        "delta": "исправить frame наград (env-local, env_spacing=0) и переучить",
    },
]


def verdict_for(on_box_frac: float, approach_frac: float) -> str:
    if on_box_frac >= CONFIRM["on_box_min"] and approach_frac >= CONFIRM["approach_min"]:
        return "confirm"
    if on_box_frac < REFUTE["on_box_max"] or approach_frac < REFUTE["approach_max"]:
        return "refute"
    return "partial"


def phase_of(x: float, y: float, z: float) -> str:
    """Deterministic phase label for one (env-local) trunk sample."""
    d = ((x - BOX_CENTER_XY[0]) ** 2 + (y - BOX_CENTER_XY[1]) ** 2) ** 0.5
    if ON_BOX_X[0] < x < ON_BOX_X[1] and ON_BOX_Z[0] <= z <= ON_BOX_Z[1]:
        return "on_box"
    if d <= NEAR_M:
        return "at_box"
    if d <= FAR_M:
        return "approach"
    if z < DOWN_Z:
        return "down"
    return "far"
