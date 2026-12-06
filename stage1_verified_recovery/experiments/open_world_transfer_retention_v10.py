r"""
experiments/open_world_transfer_retention_v10.py

V10: Continual-learning retention study for LLM -> XGBoost transfer.

Question
--------
Can validated LLM knowledge improve open-world recovery WITHOUT degrading
the lightweight policy's familiar closed-loop competence?

This script compares:
1) Original_Transition_XGB
2) Naive_Transfer_XGB       : ordinary retraining with validated LLM examples
3) Rehearsal2_XGB           : familiar/base examples weighted 2x
4) Rehearsal4_XGB           : familiar/base examples weighted 4x
5) Rehearsal8_XGB           : familiar/base examples weighted 8x

All transfer models use exactly the same validated OPEN_WORLD LLM examples.
Only the retention weight assigned to the existing V6 training data changes.

Evaluation
----------
A) Familiar closed-loop preservation:
   300 fresh randomized worlds, NEW seed.

B) Held-out open-world generalization:
   50 NEW cases per novel failure type, NEW seed.
   No LLM calls during testing.

This gives a retention/plasticity tradeoff rather than optimizing only one side.

Run
---
py experiments\open_world_transfer_retention_v10.py --familiar-test 300 --novel-per-type 50 --seed 11027

Requires
--------
data/emergent_v6_augmented_training.csv
data/open_world_v8_validated_llm_teaching.csv
models/emergent_v6_transition_xgb.joblib
experiments/open_world_selective_llm_pilot_v8.py

Outputs
-------
results/open_world_v10_retention_summary.csv
results/open_world_v10_by_novel_type.csv
results/open_world_v10_familiar_results.csv
results/open_world_v10_novel_results.csv
models/open_world_v10_rehearsal2_xgb.joblib
models/open_world_v10_rehearsal4_xgb.joblib
models/open_world_v10_rehearsal8_xgb.joblib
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
BASE_TRAIN_PATH = DATA / "emergent_v6_augmented_training.csv"
TEACH_PATH = DATA / "open_world_v8_validated_llm_teaching.csv"
ORIG_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"

SUMMARY_PATH = RES / "open_world_v10_retention_summary.csv"
BY_TYPE_PATH = RES / "open_world_v10_by_novel_type.csv"
FAMILIAR_PATH = RES / "open_world_v10_familiar_results.csv"
NOVEL_PATH = RES / "open_world_v10_novel_results.csv"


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
    ap.add_argument("--familiar-test", type=int, default=300)
    ap.add_argument("--novel-per-type", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11027)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
    pred = int(model.predict(X)[0])
    return inv[pred]


def train_weighted_xgb(
    base,
    teaching,
    features,
    actions,
    seed,
    base_weight,
):
    mapping = {a: i for i, a in enumerate(actions)}
    inv = {i: a for a, i in mapping.items()}

    train = pd.concat(
        [base, teaching],
        ignore_index=True,
    )

    X = train[features].astype(float)
    y = np.array(
        [mapping[a] for a in train["expert_action"].astype(str)],
        dtype=int,
    )

    weights = np.concatenate(
        [
            np.full(len(base), float(base_weight)),
            np.ones(len(teaching), dtype=float),
        ]
    )

    model = XGBClassifier(
        n_estimators=280,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.90,
        colsample_bytree=0.90,
        objective="multi:softprob",
        num_class=len(actions),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
    )

    model.fit(
        X,
        y,
        sample_weight=weights,
    )

    return model, mapping, inv


def run_closed_loop(
    policy,
    specs,
    v5,
    v3,
    env,
    model,
    features,
    inv,
    max_steps,
):
    rows = []

    for spec in specs:
        world, occ = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        initial = v3.sense(
            env,
            world,
        )

        actions = []

        for _ in range(max_steps):
            s = v3.sense(
                env,
                world,
            )

            if v5.task_complete(s):
                break

            action = predict(
                model,
                features,
                inv,
                s,
            )

            actions.append(action)

            _, occ = v5.execute_action(
                v3,
                env,
                world,
                occ,
                action,
            )

        final = v3.sense(
            env,
            world,
        )

        rows.append({
            "policy": policy,
            "episode": spec.episode,
            "initial_emergent_failure": v5.emergent_failure_signature(initial),
            "task_success": int(v5.task_complete(final)),
            "steps": len(actions),
            "final_emergent_failure": v5.emergent_failure_signature(final),
            "action_sequence": " -> ".join(actions),
        })

    return pd.DataFrame(rows)


def build_novel_test(
    v8,
    v5,
    v3,
    env,
    novel_per_type,
    seed,
):
    rng = np.random.default_rng(seed)

    total = novel_per_type * len(v8.NOVEL_TYPES)

    specs = v5.sample_specs(
        max(total * 2, total + 100),
        seed,
    )

    states = []

    for spec in specs:
        world, _ = v5.build_randomized_world(
            v3,
            env,
            spec,
        )

        s = dict(
            v3.sense(
                env,
                world,
            )
        )

        s["oracle_action"] = v5.oracle_action(s)
        s["object_detected"] = int(s["object_detected"])
        s["movement_known"] = int(s["movement_known"])
        s["lidar_est_traversable"] = int(s["lidar_est_traversable"])

        states.append(s)

        if len(states) >= total:
            break

    rows = []
    k = 0

    for novel_type in v8.NOVEL_TYPES:
        for _ in range(novel_per_type):
            s, expected, admissible = v8.make_novel_state(
                states[k],
                novel_type,
                rng,
            )

            k += 1

            s["case_type"] = "OPEN_WORLD"
            s["novel_type"] = novel_type
            s["expected_action"] = expected
            s["admissible_actions"] = "|".join(
                sorted(admissible)
            )

            rows.append(s)

    return pd.DataFrame(rows).sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)


def main():
    args = parse_args()

    for path in [
        V8_PATH,
        BASE_TRAIN_PATH,
        TEACH_PATH,
        ORIG_MODEL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file:\n  {path}"
            )

    v8 = load_module(
        V8_PATH,
        "v10_v8",
    )

    v5 = load_module(
        v8.V5_PATH,
        "v10_v5",
    )

    v3 = load_module(
        v5.V3_PATH,
        "v10_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "v10_env",
    )

    orig_bundle = joblib.load(
        ORIG_MODEL_PATH
    )

    orig_model = orig_bundle["model"]
    features = orig_bundle["features"]
    orig_mapping = orig_bundle["action_mapping"]
    orig_inv = {
        int(v): k
        for k, v in orig_mapping.items()
    }

    base = pd.read_csv(
        BASE_TRAIN_PATH
    )[features + ["expert_action"]].copy()

    teaching = pd.read_csv(
        TEACH_PATH
    )

    teaching = teaching[
        teaching["case_type"] == "OPEN_WORLD"
    ].copy()

    if len(teaching) == 0:
        raise RuntimeError(
            "No validated OPEN_WORLD LLM teaching rows found."
        )

    teaching = teaching[
        features + ["validated_action"]
    ].rename(
        columns={
            "validated_action": "expert_action"
        }
    )

    policies = {
        "Original_Transition_XGB": (
            orig_model,
            orig_inv,
        )
    }

    for w in [1, 2, 4, 8]:
        model, mapping, inv = train_weighted_xgb(
            base,
            teaching,
            features,
            v8.ACTIONS,
            args.seed,
            base_weight=w,
        )

        name = (
            "Naive_Transfer_XGB"
            if w == 1
            else f"Rehearsal{w}_XGB"
        )

        policies[name] = (
            model,
            inv,
        )

        if w in [2, 4, 8]:
            joblib.dump(
                {
                    "model": model,
                    "features": features,
                    "action_mapping": mapping,
                    "base_rehearsal_weight": w,
                    "n_llm_teaching_rows": len(teaching),
                },
                MOD / f"open_world_v10_rehearsal{w}_xgb.joblib",
            )

    p.connect(
        p.DIRECT
    )

    try:
        familiar_specs = v5.sample_specs(
            args.familiar_test,
            args.seed + 1,
        )

        familiar_parts = []

        for name, (model, inv) in policies.items():
            familiar_parts.append(
                run_closed_loop(
                    name,
                    familiar_specs,
                    v5,
                    v3,
                    env,
                    model,
                    features,
                    inv,
                    args.max_steps,
                )
            )

        familiar = pd.concat(
            familiar_parts,
            ignore_index=True,
        )

        novel = build_novel_test(
            v8,
            v5,
            v3,
            env,
            args.novel_per_type,
            args.seed,
        )

    finally:
        p.disconnect()

    familiar.to_csv(
        FAMILIAR_PATH,
        index=False,
    )

    # Novel one-step evaluation.
    for name, (model, inv) in policies.items():
        actions = []
        admissible = []

        for _, row in novel.iterrows():
            s = row.to_dict()

            action = predict(
                model,
                features,
                inv,
                s,
            )

            allowed = set(
                str(row["admissible_actions"]).split("|")
            )

            actions.append(action)
            admissible.append(
                int(action in allowed)
            )

        novel[f"{name}_action"] = actions
        novel[f"{name}_admissible"] = admissible

    novel.to_csv(
        NOVEL_PATH,
        index=False,
    )

    familiar_summary = (
        familiar.groupby("policy")
        .agg(
            familiar_n=("task_success", "size"),
            familiar_success=("task_success", "mean"),
            familiar_mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    summary_rows = []

    for name in policies:
        d = familiar_summary[
            familiar_summary["policy"] == name
        ].iloc[0]

        summary_rows.append({
            "policy": name,
            "familiar_n": int(d["familiar_n"]),
            "familiar_success": float(d["familiar_success"]),
            "familiar_mean_steps": float(d["familiar_mean_steps"]),
            "novel_n": len(novel),
            "novel_admissible": novel[
                f"{name}_admissible"
            ].mean(),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    # Simple harmonic balance between retention and plasticity.
    summary["harmonic_balance"] = (
        2
        * summary["familiar_success"]
        * summary["novel_admissible"]
        / (
            summary["familiar_success"]
            + summary["novel_admissible"]
            + 1e-12
        )
    )

    summary = summary.sort_values(
        "harmonic_balance",
        ascending=False,
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    by_type_rows = []

    for novel_type, d in novel.groupby(
        "novel_type"
    ):
        row = {
            "novel_type": novel_type,
            "n": len(d),
        }

        for name in policies:
            row[f"{name}_admissible"] = d[
                f"{name}_admissible"
            ].mean()

        by_type_rows.append(row)

    by_type = pd.DataFrame(
        by_type_rows
    )

    by_type.to_csv(
        BY_TYPE_PATH,
        index=False,
    )

    print()
    print("=" * 132)
    print("OPEN-WORLD V10: TRANSFER RETENTION / PLASTICITY STUDY")
    print("=" * 132)
    print(f"Existing familiar training rows: {len(base)}")
    print(f"Validated open-world LLM teaching rows: {len(teaching)}")
    print(
        f"Fresh familiar test worlds: {args.familiar_test} | "
        f"fresh open-world test states: {len(novel)}"
    )

    print()
    print("OVERALL RETENTION / PLASTICITY")
    print("-" * 132)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<24} | "
            f"familiar_success={r['familiar_success']*100:6.2f}% | "
            f"mean_steps={r['familiar_mean_steps']:.2f} | "
            f"open_world_adm={r['novel_admissible']*100:6.2f}% | "
            f"balance={r['harmonic_balance']*100:6.2f}%"
        )

    print()
    print("BY NOVEL FAILURE TYPE")
    print("-" * 132)
    print(
        by_type.to_string(
            index=False
        )
    )

    best = summary.iloc[0]

    print()
    print(
        f"Best retention/plasticity balance: {best['policy']} | "
        f"familiar={best['familiar_success']*100:.2f}% | "
        f"open-world={best['novel_admissible']*100:.2f}%"
    )

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_TYPE_PATH}")
    print(f"  {FAMILIAR_PATH}")
    print(f"  {NOVEL_PATH}")
    print(f"  {MOD / 'open_world_v10_rehearsal2_xgb.joblib'}")
    print(f"  {MOD / 'open_world_v10_rehearsal4_xgb.joblib'}")
    print(f"  {MOD / 'open_world_v10_rehearsal8_xgb.joblib'}")


if __name__ == "__main__":
    main()
