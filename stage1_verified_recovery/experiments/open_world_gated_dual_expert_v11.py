r"""
experiments/open_world_gated_dual_expert_v11.py

V11: Gated dual-expert recovery architecture.

Goal
----
Avoid catastrophic forgetting by keeping the original high-performing
Transition_XGB intact while using a separate transfer expert for failure
patterns learned from validated LLM demonstrations.

Architecture
------------
Incoming state
    -> familiarity / open-world gate

Familiar
    -> Original Transition_XGB

Recognized transferred open-world pattern
    -> Transfer XGB

Still unknown / ambiguous
    -> ESCALATE_TO_LLM

This script DOES NOT call the LLM. It evaluates whether the routing/gating
architecture can preserve familiar performance while exploiting the
LLM-derived transfer expert on known open-world patterns.

Models
------
Original expert:
    models/emergent_v6_transition_xgb.joblib

Transfer expert:
    models/open_world_v9_transfer_xgb.joblib

Gate
----
Uses:
1) sensor-health / contradiction / no-progress checks from V8
2) IsolationForest OOD score fitted on familiar V6 training data

Routing:
- no anomaly and not OOD -> original expert
- anomaly or OOD and state matches one of the four transferred failure
  signatures -> transfer expert
- otherwise -> ESCALATE_TO_LLM

Evaluation
----------
A) Familiar closed-loop:
   500 fresh randomized worlds

B) Learned open-world:
   50 fresh cases per transferred novel type

C) Mixed stream:
   familiar + learned-open-world shuffled together

The script reports:
- original-only performance
- transfer-only performance
- gated dual-expert performance
- escalation rate
- routing accuracy

Run
---
py experiments\open_world_gated_dual_expert_v11.py --familiar-test 500 --novel-per-type 50 --seed 12027

Outputs
-------
results/open_world_v11_summary.csv
results/open_world_v11_by_type.csv
results/open_world_v11_mixed_predictions.csv
results/open_world_v11_familiar_closed_loop.csv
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
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V8_PATH = EXP / "open_world_selective_llm_pilot_v8.py"
TRAIN_PATH = DATA / "emergent_v6_augmented_training.csv"

ORIGINAL_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
TRANSFER_MODEL_PATH = MOD / "open_world_v9_transfer_xgb.joblib"

SUMMARY_PATH = RES / "open_world_v11_summary.csv"
BY_TYPE_PATH = RES / "open_world_v11_by_type.csv"
MIXED_PATH = RES / "open_world_v11_mixed_predictions.csv"
FAMILIAR_PATH = RES / "open_world_v11_familiar_closed_loop.csv"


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
    ap.add_argument("--seed", type=int, default=12027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--ood-contamination", type=float, default=0.05)
    return ap.parse_args()


def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model:\n  {path}")
    b = joblib.load(path)
    model = b["model"]
    features = b["features"]
    inv = {int(v): k for k, v in b["action_mapping"].items()}
    return model, features, inv


def fit_ood(features, contamination):
    train = pd.read_csv(TRAIN_PATH)
    X = train[features].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    scaler = StandardScaler()
    Z = scaler.fit_transform(X)

    detector = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=2027,
    )
    detector.fit(Z)

    return scaler, detector


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    pred = int(model.predict(X)[0])
    return inv[pred]


def ood_flag(scaler, detector, features, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    Z = scaler.transform(X)
    pred = int(detector.predict(Z)[0])
    score = float(detector.decision_function(Z)[0])
    return int(pred == -1), score


def classify_known_open_world(state):
    """
    Recognize transferred open-world mechanism from available supervisor evidence.
    This is a gate, not a recovery policy.
    """
    if int(state.get("no_progress_count", 0)) >= 2:
        return "REPEATED_NO_PROGRESS"

    if (
        int(state["lidar_est_traversable"]) == 1
        and (
            float(state["front_min_clearance_m"]) < 0.35
            or float(state["front_blockage_fraction"]) > 0.70
        )
        and float(state["lidar_confidence"]) >= 0.60
    ):
        return "SENSOR_CONTRADICTION"

    if float(state["lidar_confidence"]) < 0.20:
        return "LIDAR_DEGRADED"

    if (
        float(state["valid_depth_fraction"]) < 0.20
        or float(state["perception_confidence"]) < 0.25
    ):
        return "RGBD_DEGRADED"

    return ""


def route_state(v8, scaler, detector, features, state):
    health, reason = v8.health_anomaly(state)
    ood, score = ood_flag(
        scaler,
        detector,
        features,
        state,
    )

    known_open = classify_known_open_world(state)

    if not health and not ood:
        return "ORIGINAL", "", ood, score, reason

    if known_open:
        return "TRANSFER", known_open, ood, score, reason

    return "LLM", "", ood, score, reason


def run_familiar_closed_loop(
    name,
    specs,
    v5,
    v3,
    env,
    original,
    transfer,
    features,
    orig_inv,
    trans_inv,
    scaler,
    detector,
    v8,
    max_steps,
):
    rows = []

    for spec in specs:
        world, occ = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        initial = v3.sense(env, world)
        actions = []
        escalations = 0

        for _ in range(max_steps):
            s = v3.sense(env, world)
            if v5.task_complete(s):
                break

            s = dict(s)
            s["no_progress_count"] = 0
            s["last_action"] = ""
            s["last_action_changed_state"] = 1

            if name == "Original_Only":
                action = predict(
                    original,
                    features,
                    orig_inv,
                    s,
                )

            elif name == "Transfer_Only":
                action = predict(
                    transfer,
                    features,
                    trans_inv,
                    s,
                )

            else:
                route, _, _, _, _ = route_state(
                    v8,
                    scaler,
                    detector,
                    features,
                    s,
                )

                if route == "ORIGINAL":
                    action = predict(
                        original,
                        features,
                        orig_inv,
                        s,
                    )
                elif route == "TRANSFER":
                    action = predict(
                        transfer,
                        features,
                        trans_inv,
                        s,
                    )
                else:
                    # In familiar closed-loop evaluation, an LLM escalation
                    # is counted as a miss in autonomy; use the safe oracle
                    # action only to keep the simulation executable.
                    escalations += 1
                    action = v5.oracle_action(s)

            actions.append(action)

            _, occ = v5.execute_action(
                v3,
                env,
                world,
                occ,
                action,
            )

        final = v3.sense(env, world)

        rows.append({
            "policy": name,
            "episode": spec.episode,
            "task_success": int(v5.task_complete(final)),
            "steps": len(actions),
            "llm_escalations": escalations,
            "initial_emergent_failure": v5.emergent_failure_signature(initial),
            "final_emergent_failure": v5.emergent_failure_signature(final),
            "action_sequence": " -> ".join(actions),
        })

    return pd.DataFrame(rows)


def build_mixed_states(v8, v5, v3, env, familiar_n, novel_per_type, seed):
    rng = np.random.default_rng(seed)

    total_novel = novel_per_type * len(v8.NOVEL_TYPES)
    needed = familiar_n + total_novel

    specs = v5.sample_specs(
        max(needed * 2, needed + 100),
        seed,
    )

    base_states = []

    for spec in specs:
        world, _ = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        s = dict(v3.sense(env, world))
        s["oracle_action"] = v5.oracle_action(s)
        s["object_detected"] = int(s["object_detected"])
        s["movement_known"] = int(s["movement_known"])
        s["lidar_est_traversable"] = int(s["lidar_est_traversable"])

        base_states.append(s)

        if len(base_states) >= needed:
            break

    rows = []

    # Familiar
    for i in range(familiar_n):
        s = dict(base_states[i])
        s["case_type"] = "FAMILIAR"
        s["novel_type"] = ""
        s["no_progress_count"] = 0
        s["last_action"] = ""
        s["last_action_changed_state"] = 1
        s["admissible_actions"] = s["oracle_action"]
        rows.append(s)

    # Learned open-world
    k = familiar_n

    for t in v8.NOVEL_TYPES:
        for _ in range(novel_per_type):
            s, expected, admissible = v8.make_novel_state(
                base_states[k],
                t,
                rng,
            )
            k += 1
            s["case_type"] = "LEARNED_OPEN_WORLD"
            s["novel_type"] = t
            s["admissible_actions"] = "|".join(sorted(admissible))
            rows.append(s)

    return pd.DataFrame(rows).sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)


def main():
    args = parse_args()

    for path in [
        V8_PATH,
        TRAIN_PATH,
        ORIGINAL_MODEL_PATH,
        TRANSFER_MODEL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file:\n  {path}"
            )

    v8 = load_module(
        V8_PATH,
        "v11_v8",
    )

    v5 = load_module(
        v8.V5_PATH,
        "v11_v5",
    )

    v3 = load_module(
        v5.V3_PATH,
        "v11_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "v11_env",
    )

    original, features, orig_inv = load_bundle(
        ORIGINAL_MODEL_PATH
    )

    transfer, features2, trans_inv = load_bundle(
        TRANSFER_MODEL_PATH
    )

    if features != features2:
        raise ValueError(
            "Original and transfer models use different features."
        )

    scaler, detector = fit_ood(
        features,
        args.ood_contamination,
    )

    p.connect(p.DIRECT)

    try:
        familiar_specs = v5.sample_specs(
            args.familiar_test,
            args.seed + 1,
        )

        fam_parts = []

        for name in [
            "Original_Only",
            "Transfer_Only",
            "Gated_Dual_Expert",
        ]:
            fam_parts.append(
                run_familiar_closed_loop(
                    name,
                    familiar_specs,
                    v5,
                    v3,
                    env,
                    original,
                    transfer,
                    features,
                    orig_inv,
                    trans_inv,
                    scaler,
                    detector,
                    v8,
                    args.max_steps,
                )
            )

        familiar = pd.concat(
            fam_parts,
            ignore_index=True,
        )

        mixed = build_mixed_states(
            v8,
            v5,
            v3,
            env,
            args.familiar_test,
            args.novel_per_type,
            args.seed,
        )

    finally:
        p.disconnect()

    familiar.to_csv(
        FAMILIAR_PATH,
        index=False,
    )

    pred_rows = []

    for idx, row in mixed.iterrows():
        s = row.to_dict()
        allowed = set(
            str(row["admissible_actions"]).split("|")
        )

        orig_action = predict(
            original,
            features,
            orig_inv,
            s,
        )

        trans_action = predict(
            transfer,
            features,
            trans_inv,
            s,
        )

        route, known_open, ood, score, reason = route_state(
            v8,
            scaler,
            detector,
            features,
            s,
        )

        if route == "ORIGINAL":
            gated_action = orig_action
            source = "ORIGINAL"
        elif route == "TRANSFER":
            gated_action = trans_action
            source = "TRANSFER"
        else:
            gated_action = "ESCALATE_TO_LLM"
            source = "LLM"

        orig_ok = int(orig_action in allowed)
        trans_ok = int(trans_action in allowed)

        gated_ok = (
            np.nan
            if gated_action == "ESCALATE_TO_LLM"
            else int(gated_action in allowed)
        )

        expected_route = (
            "ORIGINAL"
            if row["case_type"] == "FAMILIAR"
            else "TRANSFER"
        )

        pred_rows.append({
            "case_id": idx + 1,
            "case_type": row["case_type"],
            "novel_type": row["novel_type"],
            "expected_route": expected_route,
            "gate_route": route,
            "known_open_world_type": known_open,
            "route_correct": int(route == expected_route),
            "ood_flag": ood,
            "ood_score": score,
            "health_reason": reason,
            "original_action": orig_action,
            "original_admissible": orig_ok,
            "transfer_action": trans_action,
            "transfer_admissible": trans_ok,
            "gated_action": gated_action,
            "gated_admissible": gated_ok,
            "gated_source": source,
            "admissible_actions": row["admissible_actions"],
        })

    pred = pd.DataFrame(
        pred_rows
    )

    pred.to_csv(
        MIXED_PATH,
        index=False,
    )

    fam_sum = (
        familiar.groupby("policy")
        .agg(
            familiar_n=("task_success", "size"),
            familiar_success=("task_success", "mean"),
            familiar_mean_steps=("steps", "mean"),
            familiar_llm_escalations=("llm_escalations", "sum"),
        )
        .reset_index()
    )

    summary_rows = []

    for policy in [
        "Original_Only",
        "Transfer_Only",
        "Gated_Dual_Expert",
    ]:
        f = fam_sum[
            fam_sum["policy"] == policy
        ].iloc[0]

        if policy == "Original_Only":
            novel_rate = pred.loc[
                pred["case_type"] == "LEARNED_OPEN_WORLD",
                "original_admissible",
            ].mean()
            mixed_known_rate = pred["original_admissible"].mean()
            escalation_rate = 0.0

        elif policy == "Transfer_Only":
            novel_rate = pred.loc[
                pred["case_type"] == "LEARNED_OPEN_WORLD",
                "transfer_admissible",
            ].mean()
            mixed_known_rate = pred["transfer_admissible"].mean()
            escalation_rate = 0.0

        else:
            novel_part = pred[
                pred["case_type"] == "LEARNED_OPEN_WORLD"
            ]
            novel_rate = novel_part[
                "gated_admissible"
            ].dropna().mean()

            known_part = pred[
                pred["gated_action"] != "ESCALATE_TO_LLM"
            ]
            mixed_known_rate = known_part[
                "gated_admissible"
            ].mean()

            escalation_rate = (
                pred["gated_action"] == "ESCALATE_TO_LLM"
            ).mean()

        summary_rows.append({
            "policy": policy,
            "familiar_success": float(f["familiar_success"]),
            "familiar_mean_steps": float(f["familiar_mean_steps"]),
            "learned_open_world_admissible": float(novel_rate),
            "mixed_non_escalated_admissible": float(mixed_known_rate),
            "escalation_rate": float(escalation_rate),
            "routing_accuracy": (
                np.nan
                if policy != "Gated_Dual_Expert"
                else pred["route_correct"].mean()
            ),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    by_rows = []

    for t, d in pred.groupby(
        ["case_type", "novel_type"],
        dropna=False,
    ):
        by_rows.append({
            "case_type": t[0],
            "novel_type": t[1],
            "n": len(d),
            "route_correct": d["route_correct"].mean(),
            "original_admissible": d["original_admissible"].mean(),
            "transfer_admissible": d["transfer_admissible"].mean(),
            "gated_admissible_non_escalated": d[
                "gated_admissible"
            ].dropna().mean(),
            "escalation_rate": (
                d["gated_action"] == "ESCALATE_TO_LLM"
            ).mean(),
        })

    by_type = pd.DataFrame(
        by_rows
    )

    by_type.to_csv(
        BY_TYPE_PATH,
        index=False,
    )

    print()
    print("=" * 132)
    print("OPEN-WORLD V11: GATED DUAL-EXPERT ARCHITECTURE")
    print("=" * 132)

    print()
    print("FAMILIAR CLOSED-LOOP")
    print("-" * 132)

    for _, r in fam_sum.iterrows():
        print(
            f"{r['policy']:<20} | "
            f"success={r['familiar_success']*100:6.2f}% | "
            f"mean_steps={r['familiar_mean_steps']:.2f} | "
            f"LLM_escalations={int(r['familiar_llm_escalations'])}"
        )

    print()
    print("MIXED / LEARNED OPEN-WORLD")
    print("-" * 132)

    for _, r in summary.iterrows():
        route_acc = (
            f"{r['routing_accuracy']*100:6.2f}%"
            if pd.notna(r["routing_accuracy"])
            else "   n/a"
        )

        print(
            f"{r['policy']:<20} | "
            f"familiar={r['familiar_success']*100:6.2f}% | "
            f"open_world={r['learned_open_world_admissible']*100:6.2f}% | "
            f"non_escalated_adm={r['mixed_non_escalated_admissible']*100:6.2f}% | "
            f"escalation={r['escalation_rate']*100:6.2f}% | "
            f"routing_acc={route_acc}"
        )

    print()
    print("BY TYPE")
    print("-" * 132)
    print(
        by_type.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_TYPE_PATH}")
    print(f"  {MIXED_PATH}")
    print(f"  {FAMILIAR_PATH}")


if __name__ == "__main__":
    main()
