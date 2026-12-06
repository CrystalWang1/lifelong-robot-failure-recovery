r"""
experiments/open_world_integrated_system_v14.py

V14: Integrated stable-core + learned-router + history-aware adaptive expert.

Purpose
-------
Evaluate the complete lightweight recovery architecture after V12 and V13:

    observed state
        -> learned router
            CORE      -> stable Transition_XGB
            ADAPTIVE  -> history-aware Adaptive_XGB
            uncertain -> ESCALATE_TO_LLM

This experiment does NOT call the LLM. Escalations are counted explicitly.

Important
---------
- Core XGB is unchanged.
- V12 router is reused exactly as trained.
- V13 history-aware adaptive XGB is reused exactly as trained.
- No oracle substitution is used for LLM escalations.
- Learned open-world cases use the same four failure mechanisms as V8/V13,
  but all test instances are freshly generated from new randomized worlds.

Evaluation
----------
A) Familiar closed-loop:
   500 fresh randomized physical worlds.
   Measures autonomous success and LLM escalation rate.

B) Learned open-world one-step:
   50 fresh cases per learned novel mechanism.
   Measures routing, selected-action admissibility, and escalation.

C) Mixed stream:
   Combines familiar and learned-open-world states.
   Reports overall lightweight coverage and correctness.

Run
---
py experiments\open_world_integrated_system_v14.py --familiar-test 500 --novel-per-type 50 --seed 15027

Requires
--------
models/emergent_v6_transition_xgb.joblib
models/open_world_v12_router_xgb.joblib
models/open_world_v13_history_adaptive_xgb.joblib
experiments/open_world_selective_llm_pilot_v8.py

Outputs
-------
results/open_world_v14_summary.csv
results/open_world_v14_by_type.csv
results/open_world_v14_familiar_closed_loop.csv
results/open_world_v14_mixed_predictions.csv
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
RES = ROOT / "results"
MOD = ROOT / "models"

V8_PATH = EXP / "open_world_selective_llm_pilot_v8.py"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
ADAPTIVE_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"

SUMMARY_PATH = RES / "open_world_v14_summary.csv"
BY_TYPE_PATH = RES / "open_world_v14_by_type.csv"
FAMILIAR_PATH = RES / "open_world_v14_familiar_closed_loop.csv"
MIXED_PATH = RES / "open_world_v14_mixed_predictions.csv"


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
    ap.add_argument("--familiar-test", type=int, default=500)
    ap.add_argument("--novel-per-type", type=int, default=50)
    ap.add_argument("--seed", type=int, default=15027)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def load_policy_bundle(path: Path):
    b = joblib.load(path)
    return (
        b["model"],
        list(b["features"]),
        {int(v): k for k, v in b["action_mapping"].items()},
    )


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    return inv[int(model.predict(X)[0])]


def router_probability(router_bundle, state):
    model = router_bundle["model"]
    rfeatures = router_bundle["router_features"]
    pfeatures = router_bundle["policy_features"]

    x = {f: float(state[f]) for f in pfeatures}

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

    X = pd.DataFrame(
        [[x[f] for f in rfeatures]],
        columns=rfeatures,
    ).astype(float)

    return float(model.predict_proba(X)[0, 1])


def route(router_bundle, state):
    p_ad = router_probability(router_bundle, state)
    cthr = float(router_bundle["core_threshold"])
    athr = float(router_bundle["adaptive_threshold"])

    if p_ad <= cthr:
        return "CORE", p_ad
    if p_ad >= athr:
        return "ADAPTIVE", p_ad
    return "LLM", p_ad


def enrich_history_for_adaptive(state, previous_action="", repeated_count=0, changed=1):
    s = dict(state)

    s["no_progress_count"] = float(repeated_count)
    s["same_action_count"] = float(repeated_count)
    s["last_action_changed_state"] = float(changed)

    if repeated_count >= 2 and not changed:
        s["state_change_magnitude"] = 0.0
        s["repeated_no_progress_flag"] = 1.0
    else:
        s["state_change_magnitude"] = 0.10
        s["repeated_no_progress_flag"] = 0.0

    s["last_action"] = previous_action
    return s


def state_signature_for_progress(s):
    keys = [
        "front_min_clearance_m",
        "front_blockage_fraction",
        "perception_confidence",
        "estimated_shift_m_filled",
        "observed_base_error_m",
        "ik_failed",
    ]
    vals = []
    for k in keys:
        try:
            vals.append(float(s[k]))
        except Exception:
            vals.append(0.0)
    return np.array(vals, dtype=float)


def changed_enough(prev, cur):
    if prev is None:
        return True, 1.0
    delta = np.linalg.norm(cur - prev)
    return bool(delta > 1e-4), float(delta)


def run_familiar_closed_loop(
    specs,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    adaptive_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
    max_steps,
):
    rows = []

    for spec in specs:
        world, occ = v5.build_randomized_world(v3, env, spec)
        initial = v3.sense(env, world)

        actions = []
        routes = []
        escalated = 0
        repeated_count = 0
        previous_action = ""
        prev_sig = None

        for _ in range(max_steps):
            raw = dict(v3.sense(env, world))

            if v5.task_complete(raw):
                break

            cur_sig = state_signature_for_progress(raw)
            changed, delta = changed_enough(prev_sig, cur_sig)

            if previous_action and not changed:
                repeated_count += 1
            else:
                repeated_count = 0

            state = enrich_history_for_adaptive(
                raw,
                previous_action=previous_action,
                repeated_count=repeated_count,
                changed=int(changed),
            )
            state["state_change_magnitude"] = float(delta)

            chosen_route, p_ad = route(router_bundle, state)

            if chosen_route == "CORE":
                action = predict(
                    core_model, core_features, core_inv, state
                )

            elif chosen_route == "ADAPTIVE":
                action = predict(
                    adaptive_model, adaptive_features, adaptive_inv, state
                )

            else:
                escalated = 1
                routes.append("LLM")
                break

            routes.append(chosen_route)
            actions.append(action)

            _, occ = v5.execute_action(
                v3, env, world, occ, action
            )

            previous_action = action
            prev_sig = cur_sig

        final = v3.sense(env, world)

        rows.append({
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
        states.append(s)

        if len(states) >= n:
            break

    if len(states) < n:
        raise RuntimeError(f"Generated {len(states)} states; need {n}.")
    return states


def build_mixed_test(v8, v5, v3, env, familiar_n, novel_per_type, seed):
    rng = np.random.default_rng(seed)

    rows = []

    familiar = generate_base_states(
        v5, v3, env, familiar_n, seed
    )

    for s in familiar:
        x = enrich_history_for_adaptive(
            s,
            previous_action="",
            repeated_count=0,
            changed=1,
        )
        x["case_type"] = "FAMILIAR"
        x["novel_type"] = ""
        x["expected_route"] = "CORE"
        x["admissible_actions"] = x["oracle_action"]
        rows.append(x)

    total_novel = novel_per_type * len(v8.NOVEL_TYPES)
    bases = generate_base_states(
        v5, v3, env, total_novel, seed + 101
    )

    k = 0
    for novel_type in v8.NOVEL_TYPES:
        for _ in range(novel_per_type):
            s, _, admissible = v8.make_novel_state(
                bases[k], novel_type, rng
            )
            k += 1

            if novel_type == "REPEATED_NO_PROGRESS":
                n = int(rng.integers(2, 6))
                x = enrich_history_for_adaptive(
                    s,
                    previous_action="RETRY_MOTION",
                    repeated_count=n,
                    changed=0,
                )
                x["state_change_magnitude"] = float(
                    rng.uniform(0.0, 0.01)
                )
            else:
                x = enrich_history_for_adaptive(
                    s,
                    previous_action="",
                    repeated_count=0,
                    changed=1,
                )
                x["state_change_magnitude"] = float(
                    rng.uniform(0.03, 0.18)
                )

            x["case_type"] = "LEARNED_OPEN_WORLD"
            x["novel_type"] = novel_type
            x["expected_route"] = "ADAPTIVE"
            x["admissible_actions"] = "|".join(sorted(admissible))
            rows.append(x)

    return pd.DataFrame(rows).sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)


def main():
    args = parse_args()

    v8 = load_module(V8_PATH, "v14_v8")
    v5 = load_module(v8.V5_PATH, "v14_v5")
    v3 = load_module(v5.V3_PATH, "v14_v3")
    env = load_module(v3.ENV_PATH, "v14_env")

    core_model, core_features, core_inv = load_policy_bundle(
        CORE_MODEL_PATH
    )
    adaptive_model, adaptive_features, adaptive_inv = load_policy_bundle(
        ADAPTIVE_MODEL_PATH
    )
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    p.connect(p.DIRECT)

    try:
        familiar_specs = v5.sample_specs(
            args.familiar_test,
            args.seed + 1,
        )

        familiar = run_familiar_closed_loop(
            familiar_specs,
            v5,
            v3,
            env,
            core_model,
            core_features,
            core_inv,
            adaptive_model,
            adaptive_features,
            adaptive_inv,
            router_bundle,
            args.max_steps,
        )

        mixed = build_mixed_test(
            v8,
            v5,
            v3,
            env,
            args.familiar_test,
            args.novel_per_type,
            args.seed + 1000,
        )

    finally:
        p.disconnect()

    familiar.to_csv(FAMILIAR_PATH, index=False)

    pred_rows = []

    for idx, row in mixed.iterrows():
        s = row.to_dict()
        chosen_route, p_ad = route(router_bundle, s)

        core_action = predict(
            core_model, core_features, core_inv, s
        )
        adaptive_action = predict(
            adaptive_model, adaptive_features, adaptive_inv, s
        )

        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        if chosen_route == "CORE":
            selected_action = core_action
            selected_ok = int(core_action in allowed)
        elif chosen_route == "ADAPTIVE":
            selected_action = adaptive_action
            selected_ok = int(adaptive_action in allowed)
        else:
            selected_action = "ESCALATE_TO_LLM"
            selected_ok = np.nan

        pred_rows.append({
            "case_id": idx + 1,
            "case_type": row["case_type"],
            "novel_type": row["novel_type"],
            "expected_route": row["expected_route"],
            "p_adaptive": p_ad,
            "route": chosen_route,
            "route_correct": int(chosen_route == row["expected_route"]),
            "escalated": int(chosen_route == "LLM"),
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

    familiar_stream = pred[
        pred["case_type"] == "FAMILIAR"
    ]
    open_stream = pred[
        pred["case_type"] == "LEARNED_OPEN_WORLD"
    ]
    covered = pred[
        pred["route"] != "LLM"
    ]

    summary = pd.DataFrame([
        {
            "metric": "familiar_closed_loop_autonomous_success",
            "value": familiar["autonomous_success"].mean(),
        },
        {
            "metric": "familiar_closed_loop_llm_episode_rate",
            "value": familiar["requires_llm"].mean(),
        },
        {
            "metric": "familiar_closed_loop_mean_steps",
            "value": familiar["steps"].mean(),
        },
        {
            "metric": "familiar_one_step_core_route_rate",
            "value": np.mean(familiar_stream["route"] == "CORE"),
        },
        {
            "metric": "learned_open_world_adaptive_route_rate",
            "value": np.mean(open_stream["route"] == "ADAPTIVE"),
        },
        {
            "metric": "learned_open_world_selected_admissible_non_escalated",
            "value": open_stream.loc[
                open_stream["route"] != "LLM",
                "selected_admissible",
            ].mean(),
        },
        {
            "metric": "mixed_strict_routing_accuracy",
            "value": pred["route_correct"].mean(),
        },
        {
            "metric": "mixed_escalation_rate",
            "value": pred["escalated"].mean(),
        },
        {
            "metric": "mixed_selected_admissible_non_escalated",
            "value": covered["selected_admissible"].mean(),
        },
        {
            "metric": "mixed_lightweight_coverage",
            "value": np.mean(pred["route"] != "LLM"),
        },
    ])

    summary.to_csv(SUMMARY_PATH, index=False)

    by_rows = []

    for (case_type, novel_type), d in pred.groupby(
        ["case_type", "novel_type"],
        dropna=False,
    ):
        dd = d[d["route"] != "LLM"]

        by_rows.append({
            "case_type": case_type,
            "novel_type": novel_type,
            "n": len(d),
            "route_correct_rate": d["route_correct"].mean(),
            "core_route_rate": np.mean(d["route"] == "CORE"),
            "adaptive_route_rate": np.mean(d["route"] == "ADAPTIVE"),
            "llm_rate": np.mean(d["route"] == "LLM"),
            "core_admissible": d["core_admissible"].mean(),
            "adaptive_admissible": d["adaptive_admissible"].mean(),
            "selected_admissible_when_not_escalated": (
                dd["selected_admissible"].mean()
                if len(dd)
                else np.nan
            ),
        })

    by_type = pd.DataFrame(by_rows)
    by_type.to_csv(BY_TYPE_PATH, index=False)

    print()
    print("=" * 138)
    print("OPEN-WORLD V14: INTEGRATED CORE + ROUTER + HISTORY-ADAPTIVE SYSTEM")
    print("=" * 138)

    print()
    print("FAMILIAR CLOSED-LOOP — NO ORACLE SUBSTITUTION")
    print("-" * 138)
    print(
        f"Autonomous success: "
        f"{familiar['autonomous_success'].mean()*100:.2f}%"
    )
    print(
        f"LLM episode rate: "
        f"{familiar['requires_llm'].mean()*100:.2f}%"
    )
    print(
        f"Mean recovery steps: "
        f"{familiar['steps'].mean():.2f}"
    )

    print()
    print("MIXED STREAM")
    print("-" * 138)
    print(
        f"Familiar -> CORE: "
        f"{np.mean(familiar_stream['route']=='CORE')*100:.2f}%"
    )
    print(
        f"Learned open-world -> ADAPTIVE: "
        f"{np.mean(open_stream['route']=='ADAPTIVE')*100:.2f}%"
    )
    print(
        f"Strict routing accuracy: "
        f"{pred['route_correct'].mean()*100:.2f}%"
    )
    print(
        f"LLM escalation rate: "
        f"{pred['escalated'].mean()*100:.2f}%"
    )
    print(
        f"Lightweight coverage: "
        f"{np.mean(pred['route']!='LLM')*100:.2f}%"
    )
    print(
        f"Selected-action admissibility when not escalated: "
        f"{covered['selected_admissible'].mean()*100:.2f}%"
    )
    print(
        f"Learned open-world selected-action admissibility: "
        f"{open_stream.loc[open_stream['route']!='LLM','selected_admissible'].mean()*100:.2f}%"
    )

    print()
    print("BY TYPE")
    print("-" * 138)
    print(by_type.to_string(index=False))

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_TYPE_PATH}")
    print(f"  {FAMILIAR_PATH}")
    print(f"  {MIXED_PATH}")


if __name__ == "__main__":
    main()
