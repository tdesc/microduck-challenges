"""Collect counterfactual response pairs from the installed Pollen MicroDuck arena.

Stage-adapted copy of microduck_causal_network/collect_pairs.py for got-a-talent
on the flat stage. The lane original is untouched; this copy deviates in three
minimal, reviewed ways (all listed in out/latent_v1/pairs_manifest.json):

1. Guard: accepts got-a-talent / stage instead of sprint-2m / lane. A Stage
   course (arena/manifest.py:60) has no slope_deg to check; got-a-talent.toml
   declares neither steering nor lights.
2. Run path: run_once is lane-only (arena/runner.py run_once reads
   course.slope_deg and course.length_m), so each arm plays through
   arena.runner.run_stage with arena.timeline.constant_timeline: the stage
   equivalent of the original's constant command=manifest.command_at(0.55)
   fed to run_once. run_stage takes the episode length from the timeline
   duration, so the copy builds a constant timeline of exactly the same
   (prefix + horizon) * CTRL_DT seconds the original put into time_limit_s.
   The settle plays the same constant command, as on the lane.
3. Falls: on a stage a gravity fall does not end the performance (run_stage
   stops only on a solver reset and then reports 'fall'), so the status fall
   flag alone would undercount falls. The copy additionally records
   arena.stage.fell_at(trace, termination) per arm in the extra 'fell_gravity'
   column; 'fell' keeps the arm-status fall flag, as in the original.

Everything else is inherited unchanged: one independent start seed per row,
reset and replay A, A, B from scratch, B replaces only the forward command at
the policy boundary (obs[48]) for up to 20 steps, exact A/A and A/B-prefix
replay checks, abort when post-fork traces are identical, absorbing terminal
states, no leaderboard scores or submissions. Research use with got-a-talent
on the stage.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path

import numpy as np

CONTROL = 0.55
PULSE = 0.75
PULSE_TICKS = 20
HORIZON_TICKS = 50


class CommandProbe:
    def __init__(self, policy, split, pulse):
        self.policy, self.split, self.pulse = policy, split, pulse
        self.raw_obs = []

    def act(self, obs):
        if obs.shape != (61,) or not np.all(np.isfinite(obs)):
            raise ValueError('Invalid upstream policy observation')
        if abs(float(obs[48]) - CONTROL) > 1e-6:
            raise ValueError('Unexpected upstream forward command in got-a-talent')
        tick = len(self.raw_obs)
        self.raw_obs.append(obs.copy())
        if self.pulse and self.split <= tick < self.split + PULSE_TICKS:
            obs = obs.copy()
            obs[48] = PULSE
        return self.policy.act(obs)


def run_arm(run_stage, performer_of, manifest, seed, split, pulse, duration_s):
    tap = CommandProbe(performer_of.policy, split, pulse)
    performer = replace(performer_of, policy=tap, timeline=constant_timeline(
        manifest.command_at(CONTROL), duration_s))
    outcome = run_stage(manifest, [performer], seed)
    # run_stage keeps the troupe dimension ((n_ducks, frames, width) trace and
    # settle) that run_once does not; a solo cast squeezes its single duck so the
    # inherited indexing check and downstream slicing see run_once's shapes.
    outcome = replace(outcome, trace=outcome.trace[0], settle=outcome.settle[0])
    obs = np.asarray(tap.raw_obs)
    if len(obs) != len(outcome.settle) - 1 + len(outcome.trace):
        raise ValueError('Unexpected runner control-step indexing')
    if outcome.status not in ('timeout', 'finish', 'fall'):
        raise ValueError(f'Unexpected stage outcome: {outcome.status}')
    if not np.isfinite(outcome.trace).all():
        raise ValueError(f'Non-finite trajectory (seed {seed}); investigate solver')
    return outcome, obs


def exact(left, right, seed, field):
    if not np.array_equal(left, right):
        raise ValueError(f'Replay mismatch for seed {seed}, field {field}')


def collect_pair(run_stage, load_policy, policy_path, original, seed, prefix, history, dt, expected_hash):
    duration_s = (prefix + HORIZON_TICKS) * dt
    manifest = replace(original, time_limit_s=duration_s)
    settle_ticks = round(manifest.start.settle_s / dt)
    split = settle_ticks + prefix
    arms = []
    for pulse in (False, False, True):
        policy = load_policy(policy_path)
        if policy.sha256 != expected_hash:
            raise RuntimeError('Policy changed between runs')
        # Performer.start is the troupe placement (arena/timeline.py Start: x, y, yaw_deg),
        # as cast_of builds it for solo(); the event's own start rules (keyframe, settle)
        # are read by run_stage's _start from the manifest directly.
        performer = Performer(policy=policy, rig=manifest.rig, start=StageStart(),
                              timeline=constant_timeline(manifest.command_at(CONTROL), duration_s))
        arms.append(run_arm(run_stage, performer, manifest, seed, split, pulse, duration_s))
    (a, obs_a), (aa, obs_aa), (b, obs_b) = arms
    exact(a.settle, aa.settle, seed, 'A/A settle')
    exact(a.settle, b.settle, seed, 'A/B settle')
    exact(obs_a, obs_aa, seed, 'A/A observations')
    exact(a.trace, aa.trace, seed, 'A/A trajectory')
    exact(a.status, aa.status, seed, 'A/A terminal')
    exact(a.trace[:prefix], b.trace[:prefix], seed, 'A/B trajectory prefix')
    exact(obs_a[:split + 1], obs_b[:split + 1], seed, 'A/B observations through fork, before override')
    if len(a.trace) <= prefix:
        exact(a.status, b.status, seed, 'pre-fork terminal')
        return None, a.status
    n_common = min(len(a.trace), len(b.trace))
    if n_common > prefix and np.array_equal(a.trace[prefix:n_common], b.trace[prefix:n_common]):
        raise ValueError(
            f'Seed {seed}: post-fork traces are identical — the policy ignored the '
            'forward-command override, so no causal contrast exists; aborting collection')
    origin = float(a.trace[prefix - 1, 0])
    progress = [float(arm.trace[-1, 0]) - origin for arm in (a, b)]
    falls = [arm.status == 'fall' for arm in (a, b)]
    gravity_falls = [fell_at(arm.trace, original.termination) is not None for arm in (a, b)]
    row = (obs_a[split - history:split], seed, progress, falls, gravity_falls, prefix,
           [len(arm.trace) - prefix for arm in (a, b)], [a.status, b.status])
    return row, ''


def installed_arena_revision():
    for dist_name in metadata.packages_distributions().get('arena', []):
        dist = metadata.distribution(dist_name)
        provenance = json.loads(dist.read_text('direct_url.json') or '{}')
        commit = provenance.get('vcs_info', {}).get('commit_id')
        if commit:
            return commit
    return 'unknown'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path, help='path to fixed got-a-talent policy ONNX')
    parser.add_argument('output', type=Path, help='new output .npz file')
    parser.add_argument('--seeds', type=int, default=64, help='number of independent initial states')
    parser.add_argument('--first-seed', type=int, default=1100)
    parser.add_argument('--history', type=int, default=4)
    parser.add_argument('--onset-tick', type=int, help='fixed tick after settle, overrides min/max-prefix')
    parser.add_argument('--min-prefix', type=int, default=15, help='timed control steps after settle')
    parser.add_argument('--max-prefix', type=int, default=40, help='inclusive; sampled before the trial')
    args = parser.parse_args()
    if args.onset_tick is not None:
        args.min_prefix = args.max_prefix = args.onset_tick
    if not (args.seeds > 0 and args.first_seed >= 0 and 0 < args.history <= args.min_prefix <= args.max_prefix):
        parser.error('Require positive seed count and 0 < history <= min-prefix <= max-prefix')
    if args.output.suffix.lower() != '.npz' or args.output.exists():
        parser.error('Choose a new .npz path')

    import arena.runner as runner
    from arena.constants import CTRL_DT, RUNNER_VERSION
    from arena.manifest import EVENTS_DIR, load_manifest
    from arena.policy import load_policy
    from arena.runner import Performer, run_stage
    from arena.stage import fell_at
    from arena.timeline import Start as StageStart
    from arena.timeline import constant_timeline
    import mujoco
    import onnxruntime

    globals()['Performer'] = Performer
    globals()['StageStart'] = StageStart
    globals()['constant_timeline'] = constant_timeline
    globals()['fell_at'] = fell_at

    manifest_path = EVENTS_DIR / 'got-a-talent.toml'
    manifest = load_manifest(manifest_path)
    if (manifest.id != 'got-a-talent' or manifest.course.kind != 'stage'
            or manifest.steering is not None or manifest.lights is not None
            or abs(CTRL_DT - 0.02) > 1e-10 or RUNNER_VERSION != 5):
        raise ValueError('Stage collector requires upstream runner v5 and unsteered got-a-talent stage')
    if args.max_prefix + HORIZON_TICKS > round(manifest.time_limit_s / CTRL_DT):
        parser.error('The requested prefix and horizon exceed the got-a-talent time limit')
    policy_hash = sha256(args.policy.read_bytes()).hexdigest()
    rows, excluded_seeds, excluded_status = [], [], []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        # Separate deterministic stream selects replay time independently of the outcomes.
        rng = np.random.default_rng([20261121, seed])
        prefix = int(rng.integers(args.min_prefix, args.max_prefix + 1))
        row, reason = collect_pair(run_stage, load_policy, args.policy, manifest, seed,
                                   prefix, args.history, CTRL_DT, policy_hash)
        if row is None:
            excluded_seeds.append(seed)
            excluded_status.append(reason)
        else:
            rows.append(row)
    if not rows:
        raise ValueError(f'All {args.seeds} episodes terminated before the fork: {excluded_status}')
    keys = ('obs', 'episode_seed', 'progress_m', 'fell', 'fell_gravity', 'onset_tick',
            'ticks_observed', 'terminal_status')
    data = {key: np.asarray(column) for key, column in zip(keys, zip(*rows))}
    with args.output.open('xb') as out:
        np.savez_compressed(out, **data, policy_sha256=policy_hash, control_vx=CONTROL, pulse_vx=PULSE,
                            pulse_s=PULSE_TICKS * CTRL_DT, horizon_s=HORIZON_TICKS * CTRL_DT,
                            excluded_seeds=np.array(excluded_seeds, dtype=np.int64),
                            excluded_status=np.array(excluded_status, dtype='U12'), runner_version=RUNNER_VERSION,
                            runner_sha256=sha256(Path(runner.__file__).read_bytes()).hexdigest(),
                            arena_revision=installed_arena_revision(), aa_verified=True,
                            event_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                            mujoco_version=mujoco.__version__, ort_version=onnxruntime.__version__,
                            source_kind='microduck-arena',
                            data_source='microduck-arena/got-a-talent paired local research rollouts (stage arms)')
    print(f'{len(rows)} paired starts saved; {len(excluded_seeds)} pre-fork terminal starts in metadata')


if __name__ == '__main__':
    main()
