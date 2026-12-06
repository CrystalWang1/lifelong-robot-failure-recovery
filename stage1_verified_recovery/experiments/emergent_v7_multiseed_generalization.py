r"""
experiments/emergent_v7_multiseed_generalization.py

Multi-seed generalization test for the transition-trained recovery policy.

Purpose
-------
Test whether the V6 improvement generalizes beyond the original V5 held-out worlds.

Policies:
    1) Original_Atomic_XGB
    2) Transition_XGB
    3) Transition_Hybrid_XGB
    4) ORACLE

Evaluation:
    - multiple NEW randomized-world seeds
    - same number of episodes per seed
    - no retraining
    - no LLM calls
    - no use of original V5 test seed 2027

Recommended:
    py experiments\emergent_v7_multiseed_generalization.py --episodes-per-seed 200 --seeds 4027 5027 6027 7027 8027 --max-steps 8

Outputs:
    results/emergent_v7_multiseed_summary.csv
    results/emergent_v7_by_seed.csv
    results/emergent_v7_by_failure.csv
    results/emergent_v7_episode_results.csv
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

V5_PATH = EXPERIMENTS_DIR / "emergent_failure_randomized_world_study_v5.py"

ORIGINAL_MODEL_PATH = MODELS_DIR / "integrated_v4_atomic_xgb.joblib"
TRANSITION_MODEL_PATH = MODELS_DIR / "emergent_v6_transition_xgb.joblib"

SUMMARY_PATH = RESULTS_DIR / "emergent_v7_multiseed_summary.csv"
BY_SEED_PATH = RESULTS_DIR / "emergent_v7_by_seed.csv"
BY_FAILURE_PATH = RESULTS_DIR / "emergent_v7_by_failure.csv"
EPISODE_PATH = RESULTS_DIR / "emergent_v7_episode_results.csv"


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

    ap.add_argument(
        "--episodes-per-seed",
        type=int,
        default=200,
    )

    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[4027, 5027, 6027, 7027, 8027],
    )

    ap.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return ap.parse_args()


def load_bundle(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing model:\n  {path}"
        )

    bundle = joblib.load(path)

    model = bundle["model"]
    features = bundle["features"]
    mapping = bundle["action_mapping"]
    inv = {int(v): k for k, v in mapping.items()}

    return model, features, inv


def predict_action(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)

    pred = int(
        model.predict(X)[0]
    )

    return inv[pred]


def run_episode(
    policy,
    spec,
    v5,
    v3,
    env,
    model,
    features,
    inv,
    max_steps,
):
    world, occluder_id = v5.build_randomized_world(
        v3,
        env,
        spec,
    )

    initial = v3.sense(
        env,
        world,
    )

    initial_sig = v5.emergent_failure_signature(
        initial
    )

    overrides = 0
    actions = []

    for step in range(1, max_steps + 1):
        s = v3.sense(
            env,
            world,
        )

        if v5.task_complete(s):
            break

        if policy == "ORACLE":
            raw_action = v5.oracle_action(
                s
            )
            action = raw_action

        else:
            raw_action = predict_action(
                model,
                features,
                inv,
                s,
            )

            action = raw_action

            if policy == "Transition_Hybrid_XGB":
                action, reason = v5.apply_minimal_shell(
                    s,
                    raw_action,
                )

                if reason:
                    overrides += 1

        actions.append(
            action
        )

        _, occluder_id = v5.execute_action(
            v3,
            env,
            world,
            occluder_id,
            action,
        )

    final = v3.sense(
        env,
        world,
    )

    return {
        "episode": spec.episode,
        "initial_emergent_failure": initial_sig,
        "task_success": int(
            v5.task_complete(final)
        ),
        "steps": len(actions),
        "overrides": overrides,
        "final_emergent_failure": v5.emergent_failure_signature(
            final
        ),
        "action_sequence": " -> ".join(actions),
    }


def main():
    args = parse_args()

    if 2027 in args.seeds:
        raise ValueError(
            "Do not use seed 2027 here; it was used in the original V5 test."
        )

    v5 = load_module(
        V5_PATH,
        "emergent_v7_v5",
    )

    v3 = load_module(
        v5.V3_PATH,
        "emergent_v7_v3",
    )

    env = load_module(
        v3.ENV_PATH,
        "emergent_v7_env",
    )

    orig_model, orig_features, orig_inv = load_bundle(
        ORIGINAL_MODEL_PATH
    )

    trans_model, trans_features, trans_inv = load_bundle(
        TRANSITION_MODEL_PATH
    )

    if orig_features != trans_features:
        raise ValueError(
            "Feature mismatch between original and transition models."
        )

    features = orig_features

    print()
    print("=" * 132)
    print("EMERGENT V7 MULTI-SEED GENERALIZATION")
    print("=" * 132)
    print(
        f"seeds={args.seeds} | "
        f"episodes/seed={args.episodes_per_seed} | "
        f"total worlds={len(args.seeds) * args.episodes_per_seed}"
    )
    print(
        "All seeds are NEW. No retraining is performed."
    )

    all_rows = []

    p.connect(
        p.DIRECT
    )

    try:
        for seed in args.seeds:
            specs = v5.sample_specs(
                args.episodes_per_seed,
                seed,
            )

            print()
            print("-" * 132)
            print(f"SEED {seed}")
            print("-" * 132)

            policy_defs = [
                (
                    "Original_Atomic_XGB",
                    orig_model,
                    orig_inv,
                ),
                (
                    "Transition_XGB",
                    trans_model,
                    trans_inv,
                ),
                (
                    "Transition_Hybrid_XGB",
                    trans_model,
                    trans_inv,
                ),
                (
                    "ORACLE",
                    None,
                    None,
                ),
            ]

            for policy, model, inv in policy_defs:
                successes = 0
                total_steps = 0
                total_overrides = 0

                for spec in specs:
                    result = run_episode(
                        policy,
                        spec,
                        v5,
                        v3,
                        env,
                        model,
                        features,
                        inv,
                        args.max_steps,
                    )

                    row = {
                        "seed": seed,
                        "policy": policy,
                        **result,
                    }

                    all_rows.append(
                        row
                    )

                    successes += result[
                        "task_success"
                    ]
                    total_steps += result[
                        "steps"
                    ]
                    total_overrides += result[
                        "overrides"
                    ]

                print(
                    f"{policy:<23} | "
                    f"success={successes / len(specs) * 100:6.2f}% | "
                    f"mean_steps={total_steps / len(specs):.2f} | "
                    f"overrides/ep={total_overrides / len(specs):.3f}"
                )

    finally:
        p.disconnect()

    results = pd.DataFrame(
        all_rows
    )

    results.to_csv(
        EPISODE_PATH,
        index=False,
    )

    by_seed_rows = []

    for (
        seed,
        policy,
    ), d in results.groupby(
        [
            "seed",
            "policy",
        ]
    ):
        by_seed_rows.append({
            "seed": seed,
            "policy": policy,
            "episodes": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
            "failures": int(
                (d["task_success"] == 0).sum()
            ),
        })

    by_seed = pd.DataFrame(
        by_seed_rows
    )

    by_seed.to_csv(
        BY_SEED_PATH,
        index=False,
    )

    summary_rows = []

    for policy, d in results.groupby(
        "policy"
    ):
        seed_success = (
            d.groupby("seed")[
                "task_success"
            ].mean()
        )

        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
            "n_seeds": d["seed"].nunique(),
            "overall_success_rate": d[
                "task_success"
            ].mean(),
            "mean_seed_success_rate": seed_success.mean(),
            "sd_seed_success_rate": seed_success.std(
                ddof=1
            ),
            "min_seed_success_rate": seed_success.min(),
            "max_seed_success_rate": seed_success.max(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
            "total_failures": int(
                (d["task_success"] == 0).sum()
            ),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    family_rows = []

    for (
        policy,
        signature,
    ), d in results.groupby(
        [
            "policy",
            "initial_emergent_failure",
        ]
    ):
        family_rows.append({
            "policy": policy,
            "initial_emergent_failure": signature,
            "n": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
        })

    by_failure = pd.DataFrame(
        family_rows
    ).sort_values(
        [
            "n",
            "initial_emergent_failure",
        ],
        ascending=[
            False,
            True,
        ],
    )

    by_failure.to_csv(
        BY_FAILURE_PATH,
        index=False,
    )

    print()
    print("=" * 132)
    print("AGGREGATE MULTI-SEED RESULTS")
    print("=" * 132)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<23} | "
            f"overall={r['overall_success_rate']*100:6.2f}% | "
            f"seed_mean={r['mean_seed_success_rate']*100:6.2f}% | "
            f"seed_sd={r['sd_seed_success_rate']*100:5.2f} pp | "
            f"min={r['min_seed_success_rate']*100:6.2f}% | "
            f"max={r['max_seed_success_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f} | "
            f"failures={int(r['total_failures'])}"
        )

    print()
    print("Per-seed results:")
    print(
        by_seed.to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_SEED_PATH}")
    print(f"  {BY_FAILURE_PATH}")
    print(f"  {EPISODE_PATH}")


if __name__ == "__main__":
    main()
