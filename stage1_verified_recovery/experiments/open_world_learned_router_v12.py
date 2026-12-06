r"""
experiments/open_world_learned_router_v12.py

V12: Learned CORE-vs-ADAPTIVE router with an LLM reject option.

Why this experiment
-------------------
V11 showed that keeping a stable Core XGB plus a separate Adaptive/Transfer XGB
can preserve access to both kinds of competence, but the hand-built/OOD gate
misrouted too many familiar states.

V12 replaces that gate with a supervised lightweight router:

    state
      -> learned router
          CORE       -> Original Transition XGB
          ADAPTIVE   -> Transfer XGB
          uncertain  -> ESCALATE_TO_LLM

The router is trained on SEPARATE fresh data:
- CORE examples: ordinary sensor-grounded states from randomized PyBullet worlds
- ADAPTIVE examples: the four previously learned open-world mechanisms from V8

The LLM is NOT called in this experiment. Low-confidence routing decisions are
counted as escalations. In familiar closed-loop evaluation, an escalation STOPS
the episode rather than substituting an oracle action. Thus autonomous success
is not artificially inflated.

Thresholds are calibrated on a separate validation set. The calibration searches
for CORE and ADAPTIVE probability thresholds that keep cross-routing errors low
while maximizing autonomous coverage; states between thresholds are rejected to
the LLM.

Run
---
py experiments\open_world_learned_router_v12.py --router-train-per-class 800 --router-val-per-class 300 --familiar-test 500 --novel-per-type 50 --seed 13027

Requires
--------
experiments/open_world_selective_llm_pilot_v8.py
models/emergent_v6_transition_xgb.joblib
models/open_world_v9_transfer_xgb.joblib

Outputs
-------
models/open_world_v12_router_xgb.joblib
data/open_world_v12_router_training.csv
data/open_world_v12_router_validation.csv
results/open_world_v12_summary.csv
results/open_world_v12_by_type.csv
results/open_world_v12_familiar_closed_loop.csv
results/open_world_v12_mixed_predictions.csv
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
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V8_PATH = EXP / "open_world_selective_llm_pilot_v8.py"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ADAPTIVE_MODEL_PATH = MOD / "open_world_v9_transfer_xgb.joblib"

ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
ROUTER_TRAIN_PATH = DATA / "open_world_v12_router_training.csv"
ROUTER_VAL_PATH = DATA / "open_world_v12_router_validation.csv"
SUMMARY_PATH = RES / "open_world_v12_summary.csv"
BY_TYPE_PATH = RES / "open_world_v12_by_type.csv"
FAMILIAR_PATH = RES / "open_world_v12_familiar_closed_loop.csv"
MIXED_PATH = RES / "open_world_v12_mixed_predictions.csv"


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
    ap.add_argument("--router-train-per-class", type=int, default=800)
    ap.add_argument("--router-val-per-class", type=int, default=300)
    ap.add_argument("--familiar-test", type=int, default=500)
    ap.add_argument("--novel-per-type", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-cross-route-error", type=float, default=0.01)
    return ap.parse_args()


def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model:\n  {path}")
    b = joblib.load(path)
    return (
        b["model"],
        list(b["features"]),
        {int(v): k for k, v in b["action_mapping"].items()},
    )


def policy_predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    return inv[int(model.predict(X)[0])]


def router_features_from_state(state, policy_features):
    """
    Use original policy features plus lightweight health/history diagnostics.
    These are all observable; no failure-family label is included.
    """
    x = {f: float(state[f]) for f in policy_features}

    x["no_progress_count"] = float(state.get("no_progress_count", 0))
    x["last_action_changed_state"] = float(
        state.get("last_action_changed_state", 1)
    )

    x["low_lidar_confidence"] = float(
        float(state["lidar_confidence"]) < 0.20
    )

    x["low_rgbd_confidence"] = float(
        float(state["valid_depth_fraction"]) < 0.20
        or float(state["perception_confidence"]) < 0.25
    )

    x["sensor_contradiction"] = float(
        int(state["lidar_est_traversable"]) == 1
        and (
            float(state["front_min_clearance_m"]) < 0.35
            or float(state["front_blockage_fraction"]) > 0.70
        )
    )

    return x


def generate_base_states(v5, v3, env, n, seed):
    specs = v5.sample_specs(max(n * 2, n + 100), seed)
    states = []

    for spec in specs:
        world, _ = v5.build_randomized_world(v3, env, spec)
        s = dict(v3.sense(env, world))
        s["oracle_action"] = v5.oracle_action(s)
        s["object_detected"] = int(s["object_detected"])
        s["movement_known"] = int(s["movement_known"])
        s["lidar_est_traversable"] = int(s["lidar_est_traversable"])
        s["no_progress_count"] = 0
        s["last_action"] = ""
        s["last_action_changed_state"] = 1
        states.append(s)
        if len(states) >= n:
            break

    if len(states) < n:
        raise RuntimeError(f"Generated {len(states)} states; need {n}.")
    return states


def make_router_dataset(
    v8,
    v5,
    v3,
    env,
    policy_features,
    per_class,
    seed,
):
    rng = np.random.default_rng(seed)

    # CORE examples.
    core_states = generate_base_states(
        v5, v3, env, per_class, seed
    )

    rows = []
    for s in core_states:
        r = router_features_from_state(s, policy_features)
        r["router_label"] = "CORE"
        r["source_type"] = "FAMILIAR"
        rows.append(r)

    # ADAPTIVE examples distributed equally across the four learned mechanisms.
    counts = {
        t: per_class // len(v8.NOVEL_TYPES)
        for t in v8.NOVEL_TYPES
    }
    for t in v8.NOVEL_TYPES[: per_class % len(v8.NOVEL_TYPES)]:
        counts[t] += 1

    adaptive_base = generate_base_states(
        v5, v3, env, per_class, seed + 101
    )

    k = 0
    for novel_type in v8.NOVEL_TYPES:
        for _ in range(counts[novel_type]):
            s, _, _ = v8.make_novel_state(
                adaptive_base[k], novel_type, rng
            )
            k += 1
            r = router_features_from_state(s, policy_features)
            r["router_label"] = "ADAPTIVE"
            r["source_type"] = novel_type
            rows.append(r)

    return pd.DataFrame(rows).sample(
        frac=1.0, random_state=seed
    ).reset_index(drop=True)


def train_router(train_df, router_features, seed):
    label_map = {"CORE": 0, "ADAPTIVE": 1}
    X = train_df[router_features].astype(float)
    y = train_df["router_label"].map(label_map).astype(int)

    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.90,
        colsample_bytree=0.90,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )
    model.fit(X, y)
    return model


def adaptive_probability(router, router_features, state, policy_features):
    row = router_features_from_state(state, policy_features)
    X = pd.DataFrame(
        [[row[f] for f in router_features]],
        columns=router_features,
    ).astype(float)
    return float(router.predict_proba(X)[0, 1])


def calibrate_thresholds(
    router,
    val_df,
    router_features,
    max_cross_route_error,
):
    X = val_df[router_features].astype(float)
    p_ad = router.predict_proba(X)[:, 1]
    labels = val_df["router_label"].to_numpy()

    best = None

    core_grid = np.arange(0.05, 0.50, 0.01)
    adaptive_grid = np.arange(0.51, 0.96, 0.01)

    for cthr in core_grid:
        for athr in adaptive_grid:
            if cthr >= athr:
                continue

            routes = np.where(
                p_ad <= cthr,
                "CORE",
                np.where(p_ad >= athr, "ADAPTIVE", "LLM"),
            )

            core_mask = labels == "CORE"
            ad_mask = labels == "ADAPTIVE"

            core_cross = np.mean(routes[core_mask] == "ADAPTIVE")
            ad_cross = np.mean(routes[ad_mask] == "CORE")

            cross_error = (
                np.sum(routes[core_mask] == "ADAPTIVE")
                + np.sum(routes[ad_mask] == "CORE")
            ) / len(routes)

            coverage = np.mean(routes != "LLM")
            correct_route = np.mean(routes == labels)

            feasible = (
                core_cross <= max_cross_route_error
                and ad_cross <= max_cross_route_error
            )

            candidate = {
                "core_threshold": float(cthr),
                "adaptive_threshold": float(athr),
                "coverage": float(coverage),
                "correct_route": float(correct_route),
                "cross_error": float(cross_error),
                "core_cross": float(core_cross),
                "adaptive_cross": float(ad_cross),
                "feasible": feasible,
            }

            if best is None:
                best = candidate
                continue

            if candidate["feasible"] and not best["feasible"]:
                best = candidate
            elif candidate["feasible"] == best["feasible"]:
                # First minimize harmful cross-routing, then maximize coverage.
                key_new = (
                    -candidate["cross_error"],
                    candidate["coverage"],
                    candidate["correct_route"],
                )
                key_old = (
                    -best["cross_error"],
                    best["coverage"],
                    best["correct_route"],
                )
                if key_new > key_old:
                    best = candidate

    return best


def route_from_probability(p_adaptive, core_threshold, adaptive_threshold):
    if p_adaptive <= core_threshold:
        return "CORE"
    if p_adaptive >= adaptive_threshold:
        return "ADAPTIVE"
    return "LLM"


def run_familiar_closed_loop(
    name,
    specs,
    v5,
    v3,
    env,
    core_model,
    adaptive_model,
    policy_features,
    core_inv,
    adaptive_inv,
    router,
    router_features,
    core_threshold,
    adaptive_threshold,
    max_steps,
):
    rows = []

    for spec in specs:
        world, occ = v5.build_randomized_world(v3, env, spec)
        initial = v3.sense(env, world)

        actions = []
        routes = []
        escalated = 0

        for _ in range(max_steps):
            s = dict(v3.sense(env, world))

            if v5.task_complete(s):
                break

            s["no_progress_count"] = 0
            s["last_action"] = actions[-1] if actions else ""
            s["last_action_changed_state"] = 1

            if name == "Core_Only":
                route = "CORE"
                action = policy_predict(
                    core_model, policy_features, core_inv, s
                )

            elif name == "Adaptive_Only":
                route = "ADAPTIVE"
                action = policy_predict(
                    adaptive_model, policy_features, adaptive_inv, s
                )

            else:
                prob = adaptive_probability(
                    router, router_features, s, policy_features
                )
                route = route_from_probability(
                    prob, core_threshold, adaptive_threshold
                )

                if route == "CORE":
                    action = policy_predict(
                        core_model, policy_features, core_inv, s
                    )
                elif route == "ADAPTIVE":
                    action = policy_predict(
                        adaptive_model, policy_features, adaptive_inv, s
                    )
                else:
                    # No oracle substitution. This episode requires LLM help
                    # and is therefore not autonomously completed.
                    escalated = 1
                    routes.append("LLM")
                    break

            routes.append(route)
            actions.append(action)

            _, occ = v5.execute_action(
                v3, env, world, occ, action
            )

        final = v3.sense(env, world)

        rows.append({
            "policy": name,
            "episode": spec.episode,
            "autonomous_success": int(
                (not escalated) and v5.task_complete(final)
            ),
            "requires_llm": escalated,
            "steps": len(actions),
            "initial_emergent_failure": v5.emergent_failure_signature(initial),
            "final_emergent_failure": v5.emergent_failure_signature(final),
            "route_sequence": " -> ".join(routes),
            "action_sequence": " -> ".join(actions),
        })

    return pd.DataFrame(rows)


def build_mixed_test(
    v8,
    v5,
    v3,
    env,
    familiar_n,
    novel_per_type,
    seed,
):
    rng = np.random.default_rng(seed)

    familiar_states = generate_base_states(
        v5, v3, env, familiar_n, seed
    )

    rows = []

    for s in familiar_states:
        x = dict(s)
        x["case_type"] = "FAMILIAR"
        x["novel_type"] = ""
        x["expected_route"] = "CORE"
        x["admissible_actions"] = x["oracle_action"]
        rows.append(x)

    total_novel = novel_per_type * len(v8.NOVEL_TYPES)
    adaptive_base = generate_base_states(
        v5, v3, env, total_novel, seed + 101
    )

    k = 0
    for novel_type in v8.NOVEL_TYPES:
        for _ in range(novel_per_type):
            s, _, admissible = v8.make_novel_state(
                adaptive_base[k], novel_type, rng
            )
            k += 1

            s["case_type"] = "LEARNED_OPEN_WORLD"
            s["novel_type"] = novel_type
            s["expected_route"] = "ADAPTIVE"
            s["admissible_actions"] = "|".join(sorted(admissible))
            rows.append(s)

    return pd.DataFrame(rows).sample(
        frac=1.0, random_state=seed
    ).reset_index(drop=True)


def main():
    args = parse_args()

    v8 = load_module(V8_PATH, "v12_v8")
    v5 = load_module(v8.V5_PATH, "v12_v5")
    v3 = load_module(v5.V3_PATH, "v12_v3")
    env = load_module(v3.ENV_PATH, "v12_env")

    core_model, policy_features, core_inv = load_bundle(
        CORE_MODEL_PATH
    )
    adaptive_model, adaptive_features, adaptive_inv = load_bundle(
        ADAPTIVE_MODEL_PATH
    )

    if policy_features != adaptive_features:
        raise ValueError(
            "Core and adaptive XGB models use different policy features."
        )

    p.connect(p.DIRECT)

    try:
        router_train = make_router_dataset(
            v8,
            v5,
            v3,
            env,
            policy_features,
            args.router_train_per_class,
            args.seed,
        )

        router_val = make_router_dataset(
            v8,
            v5,
            v3,
            env,
            policy_features,
            args.router_val_per_class,
            args.seed + 1000,
        )

        router_features = [
            c
            for c in router_train.columns
            if c not in {"router_label", "source_type"}
        ]

        router = train_router(
            router_train,
            router_features,
            args.seed,
        )

        calibration = calibrate_thresholds(
            router,
            router_val,
            router_features,
            args.max_cross_route_error,
        )

        familiar_specs = v5.sample_specs(
            args.familiar_test,
            args.seed + 2000,
        )

        familiar_parts = []

        for name in [
            "Core_Only",
            "Adaptive_Only",
            "Learned_Gated",
        ]:
            familiar_parts.append(
                run_familiar_closed_loop(
                    name,
                    familiar_specs,
                    v5,
                    v3,
                    env,
                    core_model,
                    adaptive_model,
                    policy_features,
                    core_inv,
                    adaptive_inv,
                    router,
                    router_features,
                    calibration["core_threshold"],
                    calibration["adaptive_threshold"],
                    args.max_steps,
                )
            )

        familiar = pd.concat(
            familiar_parts,
            ignore_index=True,
        )

        mixed = build_mixed_test(
            v8,
            v5,
            v3,
            env,
            args.familiar_test,
            args.novel_per_type,
            args.seed + 3000,
        )

    finally:
        p.disconnect()

    router_train.to_csv(
        ROUTER_TRAIN_PATH,
        index=False,
    )

    router_val.to_csv(
        ROUTER_VAL_PATH,
        index=False,
    )

    joblib.dump(
        {
            "model": router,
            "router_features": router_features,
            "policy_features": policy_features,
            "core_threshold": calibration["core_threshold"],
            "adaptive_threshold": calibration["adaptive_threshold"],
            "calibration": calibration,
            "labels": {0: "CORE", 1: "ADAPTIVE"},
        },
        ROUTER_MODEL_PATH,
    )

    familiar.to_csv(
        FAMILIAR_PATH,
        index=False,
    )

    pred_rows = []

    for idx, row in mixed.iterrows():
        s = row.to_dict()

        p_ad = adaptive_probability(
            router, router_features, s, policy_features
        )

        route = route_from_probability(
            p_ad,
            calibration["core_threshold"],
            calibration["adaptive_threshold"],
        )

        core_action = policy_predict(
            core_model, policy_features, core_inv, s
        )
        adaptive_action = policy_predict(
            adaptive_model, policy_features, adaptive_inv, s
        )

        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        if route == "CORE":
            selected_action = core_action
            selected_ok = int(selected_action in allowed)
        elif route == "ADAPTIVE":
            selected_action = adaptive_action
            selected_ok = int(selected_action in allowed)
        else:
            selected_action = "ESCALATE_TO_LLM"
            selected_ok = np.nan

        pred_rows.append({
            "case_id": idx + 1,
            "case_type": row["case_type"],
            "novel_type": row["novel_type"],
            "expected_route": row["expected_route"],
            "p_adaptive": p_ad,
            "route": route,
            "route_correct": int(route == row["expected_route"]),
            "escalated": int(route == "LLM"),
            "core_action": core_action,
            "core_admissible": int(core_action in allowed),
            "adaptive_action": adaptive_action,
            "adaptive_admissible": int(adaptive_action in allowed),
            "selected_action": selected_action,
            "selected_admissible": selected_ok,
            "admissible_actions": row["admissible_actions"],
        })

    pred = pd.DataFrame(pred_rows)
    pred.to_csv(MIXED_PATH, index=False)

    fam_sum = (
        familiar.groupby("policy")
        .agg(
            n=("episode", "size"),
            autonomous_success=("autonomous_success", "mean"),
            llm_episode_rate=("requires_llm", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    learned = pred[
        pred["case_type"] == "LEARNED_OPEN_WORLD"
    ]
    familiar_one = pred[
        pred["case_type"] == "FAMILIAR"
    ]

    gated_non_escalated = pred[
        pred["route"] != "LLM"
    ]

    summary = pd.DataFrame([
        {
            "metric": "router_core_threshold",
            "value": calibration["core_threshold"],
        },
        {
            "metric": "router_adaptive_threshold",
            "value": calibration["adaptive_threshold"],
        },
        {
            "metric": "router_validation_coverage",
            "value": calibration["coverage"],
        },
        {
            "metric": "router_validation_cross_error",
            "value": calibration["cross_error"],
        },
        {
            "metric": "familiar_one_step_core_route_rate",
            "value": np.mean(familiar_one["route"] == "CORE"),
        },
        {
            "metric": "familiar_one_step_llm_rate",
            "value": np.mean(familiar_one["route"] == "LLM"),
        },
        {
            "metric": "learned_open_world_adaptive_route_rate",
            "value": np.mean(learned["route"] == "ADAPTIVE"),
        },
        {
            "metric": "learned_open_world_llm_rate",
            "value": np.mean(learned["route"] == "LLM"),
        },
        {
            "metric": "mixed_routing_accuracy_strict",
            "value": pred["route_correct"].mean(),
        },
        {
            "metric": "mixed_escalation_rate",
            "value": pred["escalated"].mean(),
        },
        {
            "metric": "non_escalated_selected_admissible",
            "value": gated_non_escalated["selected_admissible"].mean(),
        },
    ])

    for _, r in fam_sum.iterrows():
        summary = pd.concat(
            [
                summary,
                pd.DataFrame([
                    {
                        "metric": f"{r['policy']}_familiar_autonomous_success",
                        "value": r["autonomous_success"],
                    },
                    {
                        "metric": f"{r['policy']}_familiar_llm_episode_rate",
                        "value": r["llm_episode_rate"],
                    },
                    {
                        "metric": f"{r['policy']}_familiar_mean_steps",
                        "value": r["mean_steps"],
                    },
                ]),
            ],
            ignore_index=True,
        )

    summary.to_csv(SUMMARY_PATH, index=False)

    by_rows = []
    for (case_type, novel_type), d in pred.groupby(
        ["case_type", "novel_type"],
        dropna=False,
    ):
        covered = d[d["route"] != "LLM"]

        by_rows.append({
            "case_type": case_type,
            "novel_type": novel_type,
            "n": len(d),
            "correct_route_rate": d["route_correct"].mean(),
            "core_route_rate": np.mean(d["route"] == "CORE"),
            "adaptive_route_rate": np.mean(d["route"] == "ADAPTIVE"),
            "llm_rate": np.mean(d["route"] == "LLM"),
            "core_admissible": d["core_admissible"].mean(),
            "adaptive_admissible": d["adaptive_admissible"].mean(),
            "selected_admissible_when_not_escalated": (
                covered["selected_admissible"].mean()
                if len(covered)
                else np.nan
            ),
        })

    by_type = pd.DataFrame(by_rows)
    by_type.to_csv(BY_TYPE_PATH, index=False)

    print()
    print("=" * 136)
    print("OPEN-WORLD V12: LEARNED ROUTER WITH LLM REJECT OPTION")
    print("=" * 136)

    print(
        f"Router training: {len(router_train)} states | "
        f"validation: {len(router_val)} states"
    )
    print(
        f"Calibrated thresholds: CORE <= {calibration['core_threshold']:.2f} | "
        f"ADAPTIVE >= {calibration['adaptive_threshold']:.2f} | "
        f"otherwise LLM"
    )
    print(
        f"Validation coverage={calibration['coverage']*100:.2f}% | "
        f"cross-route error={calibration['cross_error']*100:.2f}%"
    )

    print()
    print("FAMILIAR CLOSED-LOOP — NO ORACLE SUBSTITUTION")
    print("-" * 136)

    for _, r in fam_sum.iterrows():
        print(
            f"{r['policy']:<16} | "
            f"autonomous_success={r['autonomous_success']*100:6.2f}% | "
            f"LLM_episode_rate={r['llm_episode_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f}"
        )

    print()
    print("ONE-STEP ROUTING / POLICY SELECTION")
    print("-" * 136)
    print(
        f"Familiar -> CORE: "
        f"{np.mean(familiar_one['route']=='CORE')*100:.2f}% | "
        f"Familiar -> LLM: "
        f"{np.mean(familiar_one['route']=='LLM')*100:.2f}%"
    )
    print(
        f"Learned open-world -> ADAPTIVE: "
        f"{np.mean(learned['route']=='ADAPTIVE')*100:.2f}% | "
        f"Learned open-world -> LLM: "
        f"{np.mean(learned['route']=='LLM')*100:.2f}%"
    )
    print(
        f"Strict routing accuracy: {pred['route_correct'].mean()*100:.2f}% | "
        f"overall escalation: {pred['escalated'].mean()*100:.2f}%"
    )
    print(
        f"Selected-action admissibility when not escalated: "
        f"{gated_non_escalated['selected_admissible'].mean()*100:.2f}%"
    )

    print()
    print("BY TYPE")
    print("-" * 136)
    print(by_type.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {ROUTER_MODEL_PATH}")
    print(f"  {ROUTER_TRAIN_PATH}")
    print(f"  {ROUTER_VAL_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_TYPE_PATH}")
    print(f"  {FAMILIAR_PATH}")
    print(f"  {MIXED_PATH}")


if __name__ == "__main__":
    main()
