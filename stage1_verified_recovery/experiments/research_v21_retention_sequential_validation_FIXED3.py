r"""
experiments/research_v21_retention_sequential_validation.py

V21 RESEARCH: Full retention + sequential consolidation validation.

Purpose
-------
V20 showed that 5 physically validated V19 LLM recoveries could be distilled
into the Adaptive XGB:
    repeated-no-progress actuator jam
        old Adaptive -> SEARCH_AND_REOBSERVE
        V20 Adaptive -> RETRY_MOTION
        residual LLM rate -> 0%

V21 asks a stricter question:

    Can the adaptive memory be updated AGAIN using a second, independently
    collected batch of physically validated outcome-recovery experiences
    while preserving the behavior learned before?

V21 therefore tests:
A) historical/replay retention,
B) fresh physical retention across all V16 failure mechanisms,
C) sequential consolidation from a new physical batch,
D) matched V20-vs-V21 physical evaluation after the second update.

Important scope note
--------------------
The second batch is a NEW PHYSICAL EPISODE BATCH of the already learned
outcome-novelty mechanism (transient actuator jam). It is not claimed to be a
new failure mechanism. That stronger test should be a later experiment with a
distinct held-out physical failure.

No LLM is called in V21. Successful V20 distilled-memory actions are physically
validated and used as the second teaching batch. This isolates whether repeated
lightweight-policy updates preserve competence.

Architecture
------------
V13 Adaptive
  -> V19 validated LLM teaching
  -> V20 Adaptive
  -> NEW physically validated V20 recovery batch
  -> V21 Adaptive
  -> retention + fresh matched evaluation

Recommended run
---------------
py experiments\research_v21_retention_sequential_validation.py --collect-jam-episodes 40 --eval-episodes-per-type 80 --seed 23027

Faster pilot
------------
py experiments\research_v21_retention_sequential_validation.py --collect-jam-episodes 20 --eval-episodes-per-type 40 --seed 23027

Outputs
-------
models/open_world_v21_sequential_adaptive_xgb.joblib

data/research_v21_second_batch_validated.csv
data/research_v21_training.csv
data/research_v21_eval_episodes.csv
data/research_v21_eval_steps.csv

results/research_v21_retention_summary.csv
results/research_v21_by_type.csv
results/research_v21_matched_v20_v21.csv
results/research_v21_action_shift.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V20_SCRIPT = EXP / "research_v20_distill_validated_llm_to_adaptive_xgb.py"

V13_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"
V20_MODEL_PATH = MOD / "open_world_v20_distilled_adaptive_xgb.joblib"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"

MODEL_OUT = MOD / "open_world_v21_sequential_adaptive_xgb.joblib"

SECOND_BATCH_OUT = DATA / "research_v21_second_batch_validated.csv"
TRAINING_OUT = DATA / "research_v21_training.csv"
EPISODES_OUT = DATA / "research_v21_eval_episodes.csv"
STEPS_OUT = DATA / "research_v21_eval_steps.csv"

SUMMARY_OUT = RES / "research_v21_retention_summary.csv"
BY_TYPE_OUT = RES / "research_v21_by_type.csv"
MATCHED_OUT = RES / "research_v21_matched_v20_v21.csv"
ACTION_SHIFT_OUT = RES / "research_v21_action_shift.csv"


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--collect-jam-episodes", type=int, default=40)
    ap.add_argument("--eval-episodes-per-type", type=int, default=80)
    ap.add_argument("--seed", type=int, default=23027)

    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)

    ap.add_argument("--second-batch-augment", type=int, default=10)
    ap.add_argument("--second-batch-weight", type=float, default=6.0)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--max-replay-rows", type=int, default=5000)

    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def int_to_action_mapping(bundle):
    return {int(v): str(k) for k, v in bundle["action_mapping"].items()}


def action_to_int_mapping(bundle):
    return {str(k): int(v) for k, v in bundle["action_mapping"].items()}


def feature_state(state, features):
    return {
        f: float(state.get(f, v20.HISTORY_DEFAULTS.get(f, 0.0)))
        for f in features
    }


def deterministic_seed(base_seed, block, idx):
    return int(base_seed + block * 100_000 + idx * 1009)


def predict_action(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, v20.HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])
    return inv[pred]


def collect_second_physical_batch(
    n_episodes,
    base_seed,
    v16,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    v13_model,
    v20_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
    args,
):
    """
    Collect a SECOND independent physical batch.

    IMPORTANT FIX FROM THE FIRST V21 ATTEMPT:
    `n_episodes` is treated as the TARGET number of validated teaching cases,
    not merely the number of simulator episodes attempted.

    Many transient jams resolve locally before the no-progress threshold.
    Therefore, stopping after exactly 20 attempted episodes can yield too few
    or even zero eligible teaching rows for some deterministic seed streams.

    We keep sampling fresh physical jam episodes until either:
      - n_episodes validated outcome-memory recoveries have been collected, or
      - max_attempts is reached.

    Pre-threshold recovery deliberately uses V13 Adaptive, matching V20's
    original evaluation architecture. If V20 were used before the threshold,
    its learned RETRY_MOTION behavior could resolve the jam early and prevent
    outcome-novelty states from ever being observed.

    A row becomes teaching data ONLY if:
      - repeated no-progress reaches patience,
      - V20 Adaptive chooses a recovery,
      - that action is executed physically,
      - re-sensing confirms physical resolution.
    """
    rows = []
    fault_type = "TRANSIENT_ACTUATOR_JAM"

    target = int(n_episodes)
    max_attempts = max(200, target * 20)

    # Use one continuous RNG stream, matching the style of the successful
    # V15-V20 experiments rather than constructing a new RNG for every episode.
    rng = np.random.default_rng(base_seed)

    attempted = 0
    reached_patience = 0
    v20_retry_motion = 0
    physically_validated = 0
    resolved_before_patience = 0

    while len(rows) < target and attempted < max_attempts:
        attempted += 1
        seed_i = int(base_seed + attempted)
        world_episode_id = attempted

        world = v16.clean_world(v3, env, world_episode_id)
        ctx = v16.inject_fault(v3, env, world, fault_type, rng)

        previous_action = ""
        prev_vec = None
        no_progress_count = 0

        for step in range(1, args.max_steps + 1):
            raw = v16.sense(v3, env, world, ctx)
            cur_vec = v16.progress_vector(raw)

            if prev_vec is None:
                changed = 1
                delta = 1.0
            else:
                delta = float(np.linalg.norm(cur_vec - prev_vec))
                changed = int(delta > args.progress_epsilon)

            if previous_action:
                if changed:
                    no_progress_count = 0
                else:
                    no_progress_count += 1

            state = v16.enrich_history(
                raw,
                previous_action,
                no_progress_count,
                changed,
                delta,
            )

            if v16.resolved(state, ctx):
                resolved_before_patience += 1
                break

            if no_progress_count >= args.progress_patience:
                reached_patience += 1

                action = predict_action(
                    v20_model,
                    adaptive_features,
                    adaptive_inv,
                    state,
                )

                if action == "RETRY_MOTION":
                    v20_retry_motion += 1

                before = dict(state)

                ok = v16.execute_recovery(
                    v5,
                    v3,
                    env,
                    world,
                    ctx,
                    action,
                )

                after_raw = v16.sense(v3, env, world, ctx)
                after_vec = v16.progress_vector(after_raw)
                after_delta = float(np.linalg.norm(after_vec - cur_vec))
                after_changed = int(after_delta > args.progress_epsilon)

                after_state = v16.enrich_history(
                    after_raw,
                    action,
                    0 if after_changed else no_progress_count + 1,
                    after_changed,
                    after_delta,
                )

                physically_resolved = int(v16.resolved(after_state, ctx))

                if physically_resolved:
                    physically_validated += 1
                    row = feature_state(before, adaptive_features)
                    row.update({
                        "episode": world_episode_id,
                        "episode_seed": seed_i,
                        "fault_type_for_evaluation_only": fault_type,
                        "step": step,
                        "validated_action": action,
                        "execution_ok": int(ok),
                        "validated_success": 1,
                        "post_action_state_change_magnitude": after_delta,
                        "training_source": "V21_SECOND_PHYSICAL_BATCH",
                    })
                    rows.append(row)

                break

            route, _ = v16.route(router_bundle, state)

            if route == "LLM":
                # Collection is deliberately LLM-free.
                break

            if route == "CORE":
                action = v16.predict(
                    core_model,
                    core_features,
                    core_inv,
                    state,
                )
            else:
                # IMPORTANT: preserve the V17/V20 evaluation architecture.
                # Before outcome novelty is detected, use the pre-distillation
                # V13 Adaptive policy. V20 is consulted ONLY after repeated
                # no-progress reaches the calibrated threshold.
                action = v16.predict(
                    v13_model,
                    adaptive_features,
                    adaptive_inv,
                    state,
                )

            v16.execute_recovery(
                v5,
                v3,
                env,
                world,
                ctx,
                action,
            )

            previous_action = action
            prev_vec = cur_vec

    print()
    print("V21 SECOND-BATCH COLLECTION DIAGNOSTICS")
    print("-" * 150)
    print(f"Target validated cases:             {target}")
    print(f"Physical episodes attempted:        {attempted}")
    print(f"Resolved before patience threshold (V13 path): {resolved_before_patience}")
    print(f"Reached no-progress patience:        {reached_patience}")
    print(f"V20 predicted RETRY_MOTION:         {v20_retry_motion}")
    print(f"Physically validated teaching rows: {physically_validated}")

    if len(rows) < target:
        print(
            f"WARNING: collected only {len(rows)} validated cases "
            f"after {attempted} attempts; continuing with available cases."
        )

    return pd.DataFrame(rows)


def augment_second_batch(
    second_batch,
    replay,
    features,
    action_map,
    rng,
    n_aug,
    weight,
):
    if len(second_batch) == 0:
        raise RuntimeError(
            "The second physical batch produced zero validated teaching examples. "
            "Increase --collect-jam-episodes or inspect the physical jam behavior."
        )

    base = pd.DataFrame()

    for f in features:
        base[f] = pd.to_numeric(
            second_batch.get(f, 0.0),
            errors="coerce",
        ).fillna(v20.HISTORY_DEFAULTS.get(f, 0.0))

    base["target_action"] = second_batch["validated_action"].astype(str).values
    base["target_int"] = [action_map[a] for a in base["target_action"]]
    base["source_episode"] = second_batch["episode"].values

    # Reuse V20's controlled local augmentation routine, but label this batch
    # distinctly after generation.
    aug = v20.augment_teaching(
        base,
        replay,
        features,
        action_map,
        rng,
        n_aug,
        weight,
    )

    aug["training_source"] = np.where(
        aug["training_source"].eq("V19_VALIDATED_ORIGINAL"),
        "V21_SECOND_BATCH_ORIGINAL",
        "V21_SECOND_BATCH_LOCAL_AUGMENT",
    )

    return aug


def train_v21(
    v20_bundle,
    replay,
    second_aug,
    features,
    replay_weight,
):
    current_model = v20_bundle["model"]

    train = pd.concat(
        [replay.copy(), second_aug.copy()],
        ignore_index=True,
        sort=False,
    )

    train.loc[
        train["training_source"] == "V20_REPLAY_PSEUDOLABEL",
        "sample_weight",
    ] = float(replay_weight)

    X = train[features].astype(float)
    y = train["target_int"].astype(int)
    w = train["sample_weight"].astype(float)

    params = current_model.get_params(deep=False).copy()
    model_cls = type(current_model)

    new_model = model_cls(**params)
    new_model.fit(X, y, sample_weight=w)

    return new_model, train


def make_v20_replay_pool(
    v20_model,
    features,
    inv,
    rng,
    max_rows,
):
    """
    Use the same historical state sources as V20, but pseudo-label with V20.
    This preserves the complete V20 surface during the second update.
    """
    replay = v20.build_replay_pool(
        v20_model,
        features,
        inv,
        rng,
        max_rows,
    )

    replay["training_source"] = "V20_REPLAY_PSEUDOLABEL"
    return replay


def agreement(model_a, model_b, df, features):
    X = df[features].astype(float)
    a = model_a.predict(X).astype(int)
    b = model_b.predict(X).astype(int)
    return float(np.mean(a == b))


def run_physical_policy(
    policy_name,
    outcome_model,
    world_episode_id,
    fault_type,
    seed_i,
    v16,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    normal_adaptive_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
    args,
):
    """
    Evaluate one architecture on one physically matched episode.

    normal_adaptive_model:
        the pre-distillation V13 Adaptive model used by the standard ADAPTIVE
        router branch. This must remain fixed for both V20 and V21 so the
        matched test changes only the post-patience outcome-memory model.

    outcome_model:
        the model consulted after repeated no-progress x patience.

    If outcome_model fails once, the episode is counted as residual-LLM-needed.
    """
    rng = np.random.default_rng(seed_i)

    world = v16.clean_world(v3, env, world_episode_id)
    ctx = v16.inject_fault(v3, env, world, fault_type, rng)

    previous_action = ""
    prev_vec = None
    no_progress_count = 0
    steps = []
    outcome_action = ""
    outcome_used = False
    residual_llm = False

    for step in range(1, args.max_steps + 1):
        raw = v16.sense(v3, env, world, ctx)
        cur_vec = v16.progress_vector(raw)

        if prev_vec is None:
            changed = 1
            delta = 1.0
        else:
            delta = float(np.linalg.norm(cur_vec - prev_vec))
            changed = int(delta > args.progress_epsilon)

        if previous_action:
            if changed:
                no_progress_count = 0
            else:
                no_progress_count += 1

        state = v16.enrich_history(
            raw,
            previous_action,
            no_progress_count,
            changed,
            delta,
        )

        if v16.resolved(state, ctx):
            return {
                "policy": policy_name,
                "fault_type": fault_type,
                "episode": world_episode_id,
                "episode_seed": seed_i,
                "resolved_lightweight": 1,
                "outcome_memory_used": int(outcome_used),
                "outcome_action": outcome_action,
                "residual_llm_required": int(residual_llm),
                "steps": len(steps),
            }, steps

        if no_progress_count >= args.progress_patience:
            outcome_used = True
            action = predict_action(
                outcome_model,
                adaptive_features,
                adaptive_inv,
                state,
            )
            outcome_action = action

            v16.execute_recovery(
                v5,
                v3,
                env,
                world,
                ctx,
                action,
            )

            after_raw = v16.sense(v3, env, world, ctx)
            after_vec = v16.progress_vector(after_raw)
            after_delta = float(np.linalg.norm(after_vec - cur_vec))
            after_changed = int(after_delta > args.progress_epsilon)

            after_state = v16.enrich_history(
                after_raw,
                action,
                0 if after_changed else no_progress_count + 1,
                after_changed,
                after_delta,
            )

            resolved_after = int(v16.resolved(after_state, ctx))

            steps.append({
                "policy": policy_name,
                "fault_type": fault_type,
                "episode": world_episode_id,
                "episode_seed": seed_i,
                "step": step,
                "phase": "OUTCOME_MEMORY",
                "action": action,
                "resolved_after_action": resolved_after,
                "no_progress_count": no_progress_count,
                "state_change_magnitude": after_delta,
            })

            if resolved_after:
                return {
                    "policy": policy_name,
                    "fault_type": fault_type,
                    "episode": world_episode_id,
                    "episode_seed": seed_i,
                    "resolved_lightweight": 1,
                    "outcome_memory_used": 1,
                    "outcome_action": action,
                    "residual_llm_required": 0,
                    "steps": len(steps),
                }, steps

            residual_llm = True
            break

        route, _ = v16.route(router_bundle, state)

        if route == "LLM":
            residual_llm = True
            break

        if route == "CORE":
            action = v16.predict(
                core_model,
                core_features,
                core_inv,
                state,
            )
        else:
            action = v16.predict(
                normal_adaptive_model,
                adaptive_features,
                adaptive_inv,
                state,
            )

        v16.execute_recovery(
            v5,
            v3,
            env,
            world,
            ctx,
            action,
        )

        steps.append({
            "policy": policy_name,
            "fault_type": fault_type,
            "episode": world_episode_id,
            "episode_seed": seed_i,
            "step": step,
            "phase": route,
            "action": action,
            "resolved_after_action": 0,
            "no_progress_count": no_progress_count,
            "state_change_magnitude": delta,
        })

        previous_action = action
        prev_vec = cur_vec

    final_raw = v16.sense(v3, env, world, ctx)
    final_state = v16.enrich_history(
        final_raw,
        previous_action,
        no_progress_count,
        1,
        0.0,
    )

    return {
        "policy": policy_name,
        "fault_type": fault_type,
        "episode": world_episode_id,
        "episode_seed": seed_i,
        "resolved_lightweight": int(v16.resolved(final_state, ctx)),
        "outcome_memory_used": int(outcome_used),
        "outcome_action": outcome_action,
        "residual_llm_required": int(residual_llm),
        "steps": len(steps),
    }, steps


def main():
    global v20
    args = parse_args()

    v20 = load_module(
        V20_SCRIPT,
        "research_v21_v20",
    )

    v16 = load_module(
        v20.V16_PATH,
        "research_v21_v16",
    )
    v5 = load_module(
        v16.V5_PATH,
        "research_v21_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v21_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v21_env",
    )

    if not V20_MODEL_PATH.exists():
        raise FileNotFoundError(
            "V20 model is missing:\n"
            f"  {V20_MODEL_PATH}\n\n"
            "Run V20 successfully before V21."
        )

    v13_bundle = joblib.load(V13_MODEL_PATH)
    v20_bundle = joblib.load(V20_MODEL_PATH)
    core_bundle = joblib.load(CORE_MODEL_PATH)
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    v13_model = v13_bundle["model"]
    v20_model = v20_bundle["model"]

    adaptive_features = list(v20_bundle["features"])
    adaptive_inv = int_to_action_mapping(v20_bundle)
    adaptive_action_map = action_to_int_mapping(v20_bundle)

    core_model = core_bundle["model"]
    core_features = list(core_bundle["features"])
    core_inv = int_to_action_mapping(core_bundle)

    rng = np.random.default_rng(args.seed)

    # ============================================================
    # PHASE 1: Build V20 replay retention pool
    # ============================================================
    replay = make_v20_replay_pool(
        v20_model,
        adaptive_features,
        adaptive_inv,
        rng,
        args.max_replay_rows,
    )
    replay["sample_weight"] = float(args.replay_weight)

    # ============================================================
    # PHASE 2: Collect SECOND physically validated batch
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        second_batch = collect_second_physical_batch(
            args.collect_jam_episodes,
            args.seed + 20_000,
            v16,
            v5,
            v3,
            env,
            core_model,
            core_features,
            core_inv,
            v13_model,
            v20_model,
            adaptive_features,
            adaptive_inv,
            router_bundle,
            args,
        )
    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    second_batch.to_csv(
        SECOND_BATCH_OUT,
        index=False,
    )

    if len(second_batch) == 0:
        raise RuntimeError(
            "No physically validated second-batch examples were collected even "
            "after the expanded sampling loop. Inspect the printed collection "
            "diagnostics, especially whether patience was reached and which "
            "action V20 predicted."
        )

    second_aug = augment_second_batch(
        second_batch,
        replay,
        adaptive_features,
        adaptive_action_map,
        rng,
        args.second_batch_augment,
        args.second_batch_weight,
    )

    # ============================================================
    # PHASE 3: Train V21 sequential Adaptive model
    # ============================================================
    v21_model, training = train_v21(
        v20_bundle,
        replay,
        second_aug,
        adaptive_features,
        args.replay_weight,
    )

    training.to_csv(
        TRAINING_OUT,
        index=False,
    )

    v20_v21_replay_agreement = agreement(
        v20_model,
        v21_model,
        replay,
        adaptive_features,
    )

    v13_v21_replay_agreement = agreement(
        v13_model,
        v21_model,
        replay,
        adaptive_features,
    )

    v21_bundle = dict(v20_bundle)
    v21_bundle["model"] = v21_model
    v21_bundle["v21_method"] = (
        "Sequential update of V20 Adaptive XGB using a second independently "
        "collected physically validated outcome-recovery batch with V20 replay "
        "preservation."
    )
    v21_bundle["v21_second_batch_independent_examples"] = int(len(second_batch))
    v21_bundle["v21_second_batch_augmented_rows"] = int(len(second_aug))
    v21_bundle["v21_replay_rows"] = int(len(replay))
    v21_bundle["v21_v20_replay_agreement"] = float(v20_v21_replay_agreement)

    joblib.dump(
        v21_bundle,
        MODEL_OUT,
    )

    print("=" * 150)
    print("V21 SEQUENTIAL TRAINING")
    print("=" * 150)
    print(f"Replay states:                              {len(replay)}")
    print(f"Second-batch independent validated cases:   {len(second_batch)}")
    print(f"Second-batch rows incl. augmentation:        {len(second_aug)}")
    print(f"V20 -> V21 replay agreement:                {v20_v21_replay_agreement*100:.2f}%")
    print(f"V13 -> V21 replay agreement:                {v13_v21_replay_agreement*100:.2f}%")
    print(f"Saved model: {MODEL_OUT}")

    # ============================================================
    # PHASE 4: Matched fresh physical V20 vs V21 evaluation
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    eval_rows = []
    step_rows = []

    try:
        for fault_index, fault_type in enumerate(v16.FAULT_TYPES):
            for i in range(args.eval_episodes_per_type):
                seed_i = deterministic_seed(
                    args.seed + 50_000,
                    10 + fault_index,
                    i,
                )

                # Same episode id and same RNG seed for each policy.
                # PyBullet world is rebuilt between policy runs.
                world_episode_id = (
                    900_000
                    + fault_index * 10_000
                    + i
                    + 1
                )

                row20, steps20 = run_physical_policy(
                    "V20",
                    v20_model,
                    world_episode_id,
                    fault_type,
                    seed_i,
                    v16,
                    v5,
                    v3,
                    env,
                    core_model,
                    core_features,
                    core_inv,
                    v13_model,
                    adaptive_features,
                    adaptive_inv,
                    router_bundle,
                    args,
                )

                row21, steps21 = run_physical_policy(
                    "V21",
                    v21_model,
                    world_episode_id,
                    fault_type,
                    seed_i,
                    v16,
                    v5,
                    v3,
                    env,
                    core_model,
                    core_features,
                    core_inv,
                    v13_model,
                    adaptive_features,
                    adaptive_inv,
                    router_bundle,
                    args,
                )

                eval_rows.extend([row20, row21])
                step_rows.extend(steps20)
                step_rows.extend(steps21)

    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    episodes = pd.DataFrame(eval_rows)
    steps = pd.DataFrame(step_rows)

    episodes.to_csv(
        EPISODES_OUT,
        index=False,
    )
    steps.to_csv(
        STEPS_OUT,
        index=False,
    )

    # ============================================================
    # PHASE 5: Summaries
    # ============================================================
    by_type = (
        episodes.groupby(["policy", "fault_type"])
        .agg(
            n=("episode", "size"),
            lightweight_resolution_rate=("resolved_lightweight", "mean"),
            outcome_memory_rate=("outcome_memory_used", "mean"),
            residual_llm_rate=("residual_llm_required", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    by_type.to_csv(
        BY_TYPE_OUT,
        index=False,
    )

    overall = (
        episodes.groupby("policy")
        .agg(
            n=("episode", "size"),
            lightweight_resolution_rate=("resolved_lightweight", "mean"),
            outcome_memory_rate=("outcome_memory_used", "mean"),
            residual_llm_rate=("residual_llm_required", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    summary_df = pd.DataFrame([{
        "second_batch_independent_validated_examples": len(second_batch),
        "second_batch_augmented_rows": len(second_aug),
        "v20_v21_replay_agreement": v20_v21_replay_agreement,
        "v13_v21_replay_agreement": v13_v21_replay_agreement,
        "v20_overall_lightweight_resolution": float(
            overall.loc[
                overall["policy"].eq("V20"),
                "lightweight_resolution_rate",
            ].iloc[0]
        ),
        "v21_overall_lightweight_resolution": float(
            overall.loc[
                overall["policy"].eq("V21"),
                "lightweight_resolution_rate",
            ].iloc[0]
        ),
        "v20_residual_llm_rate": float(
            overall.loc[
                overall["policy"].eq("V20"),
                "residual_llm_rate",
            ].iloc[0]
        ),
        "v21_residual_llm_rate": float(
            overall.loc[
                overall["policy"].eq("V21"),
                "residual_llm_rate",
            ].iloc[0]
        ),
    }])

    summary_df.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    # Matched policy comparison by physical episode.
    wide = episodes.pivot_table(
        index=["fault_type", "episode", "episode_seed"],
        columns="policy",
        values=[
            "resolved_lightweight",
            "residual_llm_required",
            "outcome_memory_used",
            "steps",
        ],
        aggfunc="first",
    )

    wide.columns = [
        f"{metric}_{policy}"
        for metric, policy in wide.columns
    ]
    wide = wide.reset_index()
    wide.to_csv(
        MATCHED_OUT,
        index=False,
    )

    # Outcome action changes.
    outcome_only = episodes[
        episodes["outcome_memory_used"] == 1
    ].copy()

    if len(outcome_only):
        action_shift = (
            outcome_only.groupby(
                ["policy", "fault_type", "outcome_action"]
            )
            .size()
            .reset_index(name="n")
        )
    else:
        action_shift = pd.DataFrame(
            columns=["policy", "fault_type", "outcome_action", "n"]
        )

    action_shift.to_csv(
        ACTION_SHIFT_OUT,
        index=False,
    )

    print()
    print("=" * 150)
    print("V21 FULL RETENTION + SEQUENTIAL VALIDATION SUMMARY")
    print("=" * 150)
    print(summary_df.to_string(index=False))

    print()
    print("OVERALL MATCHED PHYSICAL EVALUATION")
    print("-" * 150)
    print(overall.to_string(index=False))

    print()
    print("BY FAILURE TYPE")
    print("-" * 150)
    print(by_type.to_string(index=False))

    print()
    print("OUTCOME-MEMORY ACTIONS")
    print("-" * 150)
    if len(action_shift):
        print(action_shift.to_string(index=False))
    else:
        print("No outcome-memory actions were required.")

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "A strong V21 result has four properties: "
        "(1) V20->V21 replay agreement remains near 100%; "
        "(2) V21 preserves 100% or near-100% physical sensor-failure recovery; "
        "(3) V21 preserves the learned RETRY_MOTION actuator-jam behavior; and "
        "(4) residual LLM use does not increase after the second update. "
        "This demonstrates sequential consolidation without obvious forgetting. "
        "It does NOT yet demonstrate acquisition of a distinct second novel failure mechanism."
    )

    print()
    print("Saved:")
    print(f"  {MODEL_OUT}")
    print(f"  {SECOND_BATCH_OUT}")
    print(f"  {TRAINING_OUT}")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")
    print(f"  {MATCHED_OUT}")
    print(f"  {ACTION_SHIFT_OUT}")


if __name__ == "__main__":
    main()
