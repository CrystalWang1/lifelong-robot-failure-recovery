r"""
experiments/research_v20_distill_validated_llm_to_adaptive_xgb.py

V20 RESEARCH: Distill validated V19 LLM recoveries into Adaptive XGB.

Research question
-----------------
After the LLM successfully resolves a physically grounded failure, can the
validated recovery be converted into reusable lightweight competence so that
future similar failures are handled locally without calling the LLM?

V19 produced validated teaching examples:
    data/research_v19_validated_llm_teaching.csv

In the V19 pilot, successful actuator-jam escalations selected RETRY_MOTION.

V20 performs knowledge-preserving distillation:
1) Load the frozen V13 history-aware Adaptive XGB.
2) Build a replay set from prior known/open-world state files.
3) Pseudo-label replay states with the V13 Adaptive XGB. This preserves its
   previously learned decision surface without needing to reconstruct every
   historical augmentation detail.
4) Add only physically validated V19 LLM successes as new supervised labels.
5) Create controlled local augmentation around those few validated successes.
6) Train a new V20 Adaptive XGB.
7) Test it on NEW physically grounded failure episodes.

Important architecture change
-----------------------------
V17/V19:
    no progress x3 -> LLM

V20:
    no progress x3
       -> consult DISTILLED ADAPTIVE MEMORY first
       -> execute its learned recovery
       -> re-sense
       -> if still unresolved, LLM is required

This is how validated LLM knowledge is turned into lower-latency reusable
lightweight competence.

The LLM is NOT called in V20 evaluation. We measure whether it would still be
required after the distilled Adaptive XGB gets one learned recovery attempt.

Recommended run
---------------
py experiments\research_v20_distill_validated_llm_to_adaptive_xgb.py --episodes-per-type 80 --seed 22027

Faster pilot
------------
py experiments\research_v20_distill_validated_llm_to_adaptive_xgb.py --episodes-per-type 40 --seed 22027

Outputs
-------
models/open_world_v20_distilled_adaptive_xgb.joblib
data/research_v20_distillation_training.csv
data/research_v20_distillation_eval_episodes.csv
data/research_v20_distillation_eval_steps.csv
results/research_v20_distillation_summary.csv
results/research_v20_distillation_by_type.csv
results/research_v20_outcome_state_predictions.csv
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

V16_PATH = EXP / "research_v16_progress_aware_escalation.py"

CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
CURRENT_ADAPTIVE_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"

V19_TEACHING_PATH = DATA / "research_v19_validated_llm_teaching.csv"

# Replay sources. The script uses whichever are available.
REPLAY_CANDIDATES = [
    DATA / "emergent_v6_augmented_training.csv",
    DATA / "open_world_v8_test_states.csv",
    DATA / "open_world_v8_validated_llm_teaching.csv",
]

MODEL_OUT = MOD / "open_world_v20_distilled_adaptive_xgb.joblib"
TRAINING_OUT = DATA / "research_v20_distillation_training.csv"
EPISODES_OUT = DATA / "research_v20_distillation_eval_episodes.csv"
STEPS_OUT = DATA / "research_v20_distillation_eval_steps.csv"

SUMMARY_OUT = RES / "research_v20_distillation_summary.csv"
BY_TYPE_OUT = RES / "research_v20_distillation_by_type.csv"
OUTCOME_PRED_OUT = RES / "research_v20_outcome_state_predictions.csv"


HISTORY_DEFAULTS = {
    "no_progress_count": 0.0,
    "same_action_count": 0.0,
    "last_action_changed_state": 1.0,
    "state_change_magnitude": 0.10,
    "repeated_no_progress_flag": 0.0,
}

PROBABILITY_LIKE = {
    "front_blockage_fraction",
    "lidar_confidence",
    "visibility_fraction",
    "valid_depth_fraction",
    "perception_confidence",
}

BINARY_LIKE = {
    "lidar_est_traversable",
    "object_detected",
    "movement_known",
    "ik_failed",
    "last_action_changed_state",
    "repeated_no_progress_flag",
}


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
    ap.add_argument("--episodes-per-type", type=int, default=80)
    ap.add_argument("--seed", type=int, default=22027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)

    # Only 5 independent V19 examples may exist. Augmentation creates local
    # variants; it does NOT create additional independent LLM successes.
    ap.add_argument("--teaching-augment", type=int, default=20)
    ap.add_argument("--teaching-weight", type=float, default=8.0)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--max-replay-rows", type=int, default=4000)

    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model bundle:\n  {path}")
    return joblib.load(path)


def action_to_int_mapping(bundle):
    mapping = bundle["action_mapping"]
    # Existing project bundles store action -> integer.
    return {str(k): int(v) for k, v in mapping.items()}


def int_to_action_mapping(bundle):
    return {int(v): str(k) for k, v in bundle["action_mapping"].items()}


def predict_action(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    return inv[int(model.predict(X)[0])]


def predict_proba_action(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    probs = model.predict_proba(X)[0]
    cls = int(np.argmax(probs))
    # XGBoost sklearn multiclass classes are normally 0..K-1 in this project.
    return inv[cls], float(np.max(probs))


def coerce_feature_frame(df: pd.DataFrame, features):
    out = pd.DataFrame(index=df.index)

    for f in features:
        if f in df.columns:
            out[f] = pd.to_numeric(df[f], errors="coerce")
        else:
            out[f] = HISTORY_DEFAULTS.get(f, 0.0)

    out = out.fillna({
        f: HISTORY_DEFAULTS.get(f, 0.0)
        for f in features
    }).fillna(0.0)

    return out.astype(float)


def build_replay_pool(
    current_model,
    features,
    inv,
    rng,
    max_rows,
):
    frames = []

    for path in REPLAY_CANDIDATES:
        if not path.exists():
            continue

        try:
            raw = pd.read_csv(path)
        except Exception:
            continue

        if len(raw) == 0:
            continue

        X = coerce_feature_frame(raw, features)
        X["source_file"] = path.name
        frames.append(X)

    if not frames:
        raise RuntimeError(
            "No replay-state files were found. Expected at least one of:\n"
            + "\n".join(f"  {p}" for p in REPLAY_CANDIDATES)
        )

    replay = pd.concat(frames, ignore_index=True)
    replay = replay.drop_duplicates(subset=features).reset_index(drop=True)

    if len(replay) > max_rows:
        idx = rng.choice(len(replay), size=max_rows, replace=False)
        replay = replay.iloc[np.sort(idx)].reset_index(drop=True)

    X = replay[features].astype(float)
    pred_int = current_model.predict(X).astype(int)

    replay["target_int"] = pred_int
    replay["target_action"] = [inv[int(v)] for v in pred_int]
    replay["training_source"] = "V13_REPLAY_PSEUDOLABEL"
    replay["sample_weight"] = 1.0

    return replay


def load_validated_v19_teaching(features, action_map):
    if not V19_TEACHING_PATH.exists():
        raise FileNotFoundError(
            "V19 validated teaching file not found:\n"
            f"  {V19_TEACHING_PATH}\n\n"
            "Run V19 successfully first."
        )

    raw = pd.read_csv(V19_TEACHING_PATH)

    if len(raw) == 0:
        raise RuntimeError(
            "V19 teaching file exists but contains zero validated examples."
        )

    if "validated_success" in raw.columns:
        raw = raw[
            pd.to_numeric(raw["validated_success"], errors="coerce").fillna(0) == 1
        ].copy()

    if "llm_action" not in raw.columns:
        raise RuntimeError(
            "Expected column 'llm_action' in V19 teaching file."
        )

    raw["llm_action"] = raw["llm_action"].astype(str).str.strip().str.upper()

    unknown = sorted(set(raw["llm_action"]) - set(action_map))
    if unknown:
        raise RuntimeError(
            f"V19 teaching contains actions not present in Adaptive XGB mapping: {unknown}"
        )

    X = coerce_feature_frame(raw, features)
    X["target_action"] = raw["llm_action"].values
    X["target_int"] = [action_map[a] for a in X["target_action"]]
    X["training_source"] = "V19_VALIDATED_ORIGINAL"
    X["sample_weight"] = 1.0

    # Preserve evaluation metadata when available.
    if "episode" in raw.columns:
        X["source_episode"] = raw["episode"].values
    else:
        X["source_episode"] = np.arange(1, len(X) + 1)

    return X.reset_index(drop=True)


def feature_scales(replay, features):
    scales = {}

    for f in features:
        vals = pd.to_numeric(replay[f], errors="coerce").fillna(0.0).to_numpy()
        s = float(np.std(vals))

        if not np.isfinite(s) or s <= 1e-8:
            s = max(0.01, abs(float(np.mean(vals))) * 0.05)

        scales[f] = s

    return scales


def augment_teaching(
    teaching,
    replay,
    features,
    action_map,
    rng,
    n_aug,
    teaching_weight,
):
    """
    Controlled LOCAL augmentation around physically validated V19 states.

    These are not independent demonstrations. They are neighborhood variants
    used to help a tree model carve out the learned outcome-novelty region.
    """
    scales = feature_scales(replay, features)
    rows = []

    for _, base in teaching.iterrows():
        # Original physically validated example gets highest trust.
        orig = {f: float(base[f]) for f in features}
        orig.update({
            "target_action": str(base["target_action"]),
            "target_int": int(base["target_int"]),
            "training_source": "V19_VALIDATED_ORIGINAL",
            "sample_weight": float(teaching_weight),
            "source_episode": base.get("source_episode", np.nan),
        })
        rows.append(orig)

        for _ in range(n_aug):
            r = {}

            for f in features:
                v = float(base[f])

                if f in BINARY_LIKE:
                    nv = v

                elif f == "no_progress_count":
                    nv = float(rng.integers(2, 6))

                elif f == "same_action_count":
                    nv = float(rng.integers(2, 6))

                elif f == "state_change_magnitude":
                    # Outcome-novelty examples should remain near zero progress.
                    nv = max(0.0, float(rng.normal(loc=min(v, 0.01), scale=0.005)))

                else:
                    noise = rng.normal(0.0, 0.06 * scales[f])
                    nv = v + float(noise)

                if f in PROBABILITY_LIKE:
                    nv = float(np.clip(nv, 0.0, 1.0))

                r[f] = float(nv)

            # Preserve the defining outcome-novelty pattern.
            if "last_action_changed_state" in r:
                r["last_action_changed_state"] = 0.0
            if "repeated_no_progress_flag" in r:
                r["repeated_no_progress_flag"] = 1.0
            if "no_progress_count" in r:
                r["no_progress_count"] = max(3.0, r["no_progress_count"])

            r.update({
                "target_action": str(base["target_action"]),
                "target_int": int(base["target_int"]),
                "training_source": "V19_VALIDATED_LOCAL_AUGMENT",
                "sample_weight": float(teaching_weight),
                "source_episode": base.get("source_episode", np.nan),
            })
            rows.append(r)

    return pd.DataFrame(rows)


def train_distilled_model(
    current_bundle,
    replay,
    teaching_aug,
    features,
    args,
):
    current_model = current_bundle["model"]

    train = pd.concat(
        [
            replay.copy(),
            teaching_aug.copy(),
        ],
        ignore_index=True,
        sort=False,
    )

    # Apply requested replay weight.
    train.loc[
        train["training_source"] == "V13_REPLAY_PSEUDOLABEL",
        "sample_weight",
    ] = float(args.replay_weight)

    X = train[features].astype(float)
    y = train["target_int"].astype(int)
    w = train["sample_weight"].astype(float)

    params = current_model.get_params(deep=False).copy()

    # Reuse the V13 Adaptive XGB configuration but fit a fresh model on replay
    # plus validated new teaching.
    model_cls = type(current_model)
    new_model = model_cls(**params)
    new_model.fit(
        X,
        y,
        sample_weight=w,
    )

    return new_model, train


def evaluate_replay_retention(
    current_model,
    new_model,
    replay,
    features,
):
    X = replay[features].astype(float)

    old_pred = current_model.predict(X).astype(int)
    new_pred = new_model.predict(X).astype(int)

    return float(np.mean(old_pred == new_pred))


def deterministic_episode_seed(base_seed, fault_index, episode_index):
    return int(base_seed + fault_index * 100_000 + episode_index * 997)


def run_eval_episode(
    episode,
    fault_type,
    rng,
    v16,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    current_adaptive,
    current_adaptive_features,
    current_adaptive_inv,
    distilled_adaptive,
    distilled_features,
    distilled_inv,
    router_bundle,
    args,
):
    world = v16.clean_world(v3, env, episode)
    ctx = v16.inject_fault(v3, env, world, fault_type, rng)

    step_rows = []
    outcome_prediction_rows = []

    previous_action = ""
    prev_vec = None
    no_progress_count = 0
    distilled_attempted = False
    residual_llm_required = False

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

        sig = v16.signature(state, ctx)

        if v16.resolved(state, ctx):
            return {
                "episode": episode,
                "fault_type": fault_type,
                "resolved": 1,
                "distilled_attempted": int(distilled_attempted),
                "residual_llm_required": int(residual_llm_required),
                "steps": len(step_rows),
            }, step_rows, outcome_prediction_rows

        # ---------------------------------------------------------
        # V20 learned outcome memory:
        # Before sending repeated no-progress to the LLM, consult the
        # newly distilled Adaptive XGB.
        # ---------------------------------------------------------
        if no_progress_count >= args.progress_patience:
            distilled_attempted = True

            old_action, old_conf = predict_proba_action(
                current_adaptive,
                current_adaptive_features,
                current_adaptive_inv,
                state,
            )
            new_action, new_conf = predict_proba_action(
                distilled_adaptive,
                distilled_features,
                distilled_inv,
                state,
            )

            outcome_prediction_rows.append({
                "episode": episode,
                "fault_type": fault_type,
                "step": step,
                "no_progress_count": no_progress_count,
                "old_adaptive_action": old_action,
                "old_adaptive_confidence": old_conf,
                "distilled_adaptive_action": new_action,
                "distilled_adaptive_confidence": new_conf,
            })

            ok = v16.execute_recovery(
                v5,
                v3,
                env,
                world,
                ctx,
                new_action,
            )

            after_raw = v16.sense(v3, env, world, ctx)
            after_vec = v16.progress_vector(after_raw)
            after_delta = float(np.linalg.norm(after_vec - cur_vec))
            after_changed = int(after_delta > args.progress_epsilon)

            after_state = v16.enrich_history(
                after_raw,
                new_action,
                0 if after_changed else no_progress_count + 1,
                after_changed,
                after_delta,
            )

            resolved_after = int(v16.resolved(after_state, ctx))

            step_rows.append({
                "episode": episode,
                "fault_type": fault_type,
                "step": step,
                "phase": "DISTILLED_ADAPTIVE_OUTCOME_MEMORY",
                "signature": sig,
                "route": "ADAPTIVE_MEMORY",
                "action": new_action,
                "action_confidence": new_conf,
                "execution_ok": int(ok),
                "resolved_after_action": resolved_after,
                "no_progress_count": no_progress_count,
                "state_change_magnitude": after_delta,
            })

            if resolved_after:
                return {
                    "episode": episode,
                    "fault_type": fault_type,
                    "resolved": 1,
                    "distilled_attempted": 1,
                    "residual_llm_required": 0,
                    "steps": len(step_rows),
                }, step_rows, outcome_prediction_rows

            # Distilled memory did not solve it. In the full architecture this
            # episode would now proceed to V19 LLM recovery.
            residual_llm_required = True
            break

        # Normal learned router.
        chosen_route, p_ad = v16.route(router_bundle, state)

        if chosen_route == "LLM":
            # Epistemic novelty remains an LLM case. V20 is specifically
            # testing whether previously learned OUTCOME novelty can move back
            # into the lightweight adaptive layer.
            residual_llm_required = True
            break

        if chosen_route == "CORE":
            action = v16.predict(
                core_model,
                core_features,
                core_inv,
                state,
            )
        else:
            action = v16.predict(
                current_adaptive,
                current_adaptive_features,
                current_adaptive_inv,
                state,
            )

        ok = v16.execute_recovery(
            v5,
            v3,
            env,
            world,
            ctx,
            action,
        )

        step_rows.append({
            "episode": episode,
            "fault_type": fault_type,
            "step": step,
            "phase": "NORMAL_LIGHTWEIGHT",
            "signature": sig,
            "route": chosen_route,
            "action": action,
            "action_confidence": np.nan,
            "execution_ok": int(ok),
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
        "episode": episode,
        "fault_type": fault_type,
        "resolved": int(v16.resolved(final_state, ctx)),
        "distilled_attempted": int(distilled_attempted),
        "residual_llm_required": int(residual_llm_required),
        "steps": len(step_rows),
    }, step_rows, outcome_prediction_rows


def main():
    args = parse_args()

    rng = np.random.default_rng(args.seed)

    v16 = load_module(
        V16_PATH,
        "research_v20_v16",
    )
    v5 = load_module(
        v16.V5_PATH,
        "research_v20_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v20_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v20_env",
    )

    core_bundle = load_bundle(CORE_MODEL_PATH)
    router_bundle = load_bundle(ROUTER_MODEL_PATH)
    current_bundle = load_bundle(CURRENT_ADAPTIVE_PATH)

    core_model = core_bundle["model"]
    core_features = list(core_bundle["features"])
    core_inv = int_to_action_mapping(core_bundle)

    current_model = current_bundle["model"]
    adaptive_features = list(current_bundle["features"])
    adaptive_action_map = action_to_int_mapping(current_bundle)
    adaptive_inv = int_to_action_mapping(current_bundle)

    # ------------------------------------------------------------
    # 1. Build old-knowledge replay
    # ------------------------------------------------------------
    replay = build_replay_pool(
        current_model,
        adaptive_features,
        adaptive_inv,
        rng,
        args.max_replay_rows,
    )
    replay["sample_weight"] = float(args.replay_weight)

    # ------------------------------------------------------------
    # 2. Load physically validated V19 successes
    # ------------------------------------------------------------
    teaching = load_validated_v19_teaching(
        adaptive_features,
        adaptive_action_map,
    )

    # ------------------------------------------------------------
    # 3. Controlled local augmentation around the validated cases
    # ------------------------------------------------------------
    teaching_aug = augment_teaching(
        teaching,
        replay,
        adaptive_features,
        adaptive_action_map,
        rng,
        args.teaching_augment,
        args.teaching_weight,
    )

    # ------------------------------------------------------------
    # 4. Train distilled Adaptive XGB
    # ------------------------------------------------------------
    distilled_model, training = train_distilled_model(
        current_bundle,
        replay,
        teaching_aug,
        adaptive_features,
        args,
    )

    training.to_csv(
        TRAINING_OUT,
        index=False,
    )

    replay_agreement = evaluate_replay_retention(
        current_model,
        distilled_model,
        replay,
        adaptive_features,
    )

    distilled_bundle = dict(current_bundle)
    distilled_bundle["model"] = distilled_model
    distilled_bundle["v20_method"] = (
        "V13 replay pseudo-label preservation + physically validated "
        "V19 LLM teaching + controlled local augmentation"
    )
    distilled_bundle["v20_validated_independent_examples"] = int(len(teaching))
    distilled_bundle["v20_augmented_teaching_rows"] = int(len(teaching_aug))
    distilled_bundle["v20_replay_rows"] = int(len(replay))
    distilled_bundle["v20_replay_agreement"] = float(replay_agreement)

    joblib.dump(
        distilled_bundle,
        MODEL_OUT,
    )

    print("=" * 150)
    print("V20 TRAINING")
    print("=" * 150)
    print(f"Replay states:                         {len(replay)}")
    print(f"Independent validated V19 examples:   {len(teaching)}")
    print(f"Teaching rows incl. local augmentation:{len(teaching_aug)}")
    print(f"Replay agreement V13 vs V20:          {replay_agreement*100:.2f}%")
    print(f"Saved model: {MODEL_OUT}")

    # ------------------------------------------------------------
    # 5. Fresh physically grounded evaluation
    # ------------------------------------------------------------
    p.connect(p.GUI if args.gui else p.DIRECT)

    episode_rows = []
    step_rows = []
    outcome_rows = []

    try:
        ep = 0

        for fault_index, fault_type in enumerate(v16.FAULT_TYPES):
            for episode_index in range(args.episodes_per_type):
                ep += 1

                seed_i = deterministic_episode_seed(
                    args.seed + 10_000,
                    fault_index,
                    episode_index,
                )
                ep_rng = np.random.default_rng(seed_i)

                world_episode_id = (
                    fault_index * 100_000
                    + episode_index
                    + 1
                )

                summary, steps, outcome_pred = run_eval_episode(
                    world_episode_id,
                    fault_type,
                    ep_rng,
                    v16,
                    v5,
                    v3,
                    env,
                    core_model,
                    core_features,
                    core_inv,
                    current_model,
                    adaptive_features,
                    adaptive_inv,
                    distilled_model,
                    adaptive_features,
                    adaptive_inv,
                    router_bundle,
                    args,
                )

                summary["episode_seed"] = seed_i
                episode_rows.append(summary)

                for row in steps:
                    row["episode_seed"] = seed_i
                    step_rows.append(row)

                for row in outcome_pred:
                    row["episode_seed"] = seed_i
                    outcome_rows.append(row)

                print(
                    f"[{ep:4d}] "
                    f"{fault_type:<27} | "
                    f"resolved={summary['resolved']} | "
                    f"distilled={summary['distilled_attempted']} | "
                    f"LLM_needed={summary['residual_llm_required']} | "
                    f"steps={summary['steps']}"
                )

    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)
    outcome_pred = pd.DataFrame(outcome_rows)

    episodes.to_csv(EPISODES_OUT, index=False)
    steps.to_csv(STEPS_OUT, index=False)
    outcome_pred.to_csv(OUTCOME_PRED_OUT, index=False)

    summary_df = pd.DataFrame([{
        "n": len(episodes),
        "overall_lightweight_resolution_rate": episodes["resolved"].mean(),
        "distilled_outcome_memory_episode_rate": episodes["distilled_attempted"].mean(),
        "residual_llm_episode_rate": episodes["residual_llm_required"].mean(),
        "replay_agreement_v13_vs_v20": replay_agreement,
        "independent_validated_v19_examples": len(teaching),
        "augmented_teaching_rows": len(teaching_aug),
    }])

    summary_df.to_csv(SUMMARY_OUT, index=False)

    by_type = (
        episodes.groupby("fault_type")
        .agg(
            n=("episode", "size"),
            lightweight_resolution_rate=("resolved", "mean"),
            distilled_outcome_memory_rate=("distilled_attempted", "mean"),
            residual_llm_rate=("residual_llm_required", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    by_type.to_csv(BY_TYPE_OUT, index=False)

    print()
    print("=" * 150)
    print("V20 LLM-TO-ADAPTIVE DISTILLATION SUMMARY")
    print("=" * 150)
    print(summary_df.to_string(index=False))

    print()
    print("BY PHYSICAL FAILURE MECHANISM")
    print("-" * 150)
    print(by_type.to_string(index=False))

    if len(outcome_pred):
        print()
        print("OUTCOME-NOVELTY PREDICTIONS")
        print("-" * 150)
        action_compare = (
            outcome_pred.groupby(
                ["fault_type", "old_adaptive_action", "distilled_adaptive_action"]
            )
            .size()
            .reset_index(name="n")
        )
        print(action_compare.to_string(index=False))

    print()
    print("INTERPRETATION")
    print("-" * 150)
    print(
        "The central V20 test is whether fresh repeated-no-progress actuator-jam "
        "episodes are resolved by the distilled Adaptive XGB before an LLM call "
        "is required, while replay agreement remains high enough to indicate "
        "retention of prior Adaptive behavior."
    )

    print()
    print("Saved:")
    print(f"  {MODEL_OUT}")
    print(f"  {TRAINING_OUT}")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")
    print(f"  {OUTCOME_PRED_OUT}")


if __name__ == "__main__":
    main()
