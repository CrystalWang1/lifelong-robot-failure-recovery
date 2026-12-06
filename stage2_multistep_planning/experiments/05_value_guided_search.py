"""
Stage 2 Experiment 05 — Zero-Shot Two-Step Recovery Composition with Value-Guided Search

Purpose
-------
Test whether the Stage 2 value function can COMPOSE already learned recovery
skills into two-step plans for compound failures that were never used to train
the value model.

This is deliberately a compositional benchmark, not yet a new contact-rich
compound-failure PyBullet experiment.

Evidence source
---------------
Experiment 04 produced held-out PyBullet worlds for each single failure family.
For every held-out world, the mechanism-correct primitive recovery was actually
executed and verified successfully.

Experiment 05 pairs two DIFFERENT held-out failure worlds into an ordered
two-stage recovery problem. The required plan is therefore:

    [correct recovery for stage 1, correct recovery for stage 2]

No compound sequence is used for training.

We compare:
    1. Stage 2 value-guided exhaustive depth-2 search
    2. Stage 2 value-guided sequential greedy
    3. KB 1-NN sequential composition
    4. KB weighted-top-k sequential composition
    5. Frozen Stage 1 XGB sequential composition
    6. random two-step policy (expected 1/16 exact sequence accuracy)

Primary outcome
---------------
execution_supported_compound_success = 1 only when:
    - both selected actions match the required recovery mechanisms, AND
    - both constituent held-out primitive recoveries were execution-verified
      successful in Experiment 04.

Important limitation
--------------------
This is NOT a claim that the compound sequence itself was executed continuously
in one PyBullet episode. It is an execution-supported compositional test using
two independently validated held-out primitive states. A later experiment can
implement true sequential compound-failure execution.

Run:
    py experiments\\05_value_guided_search.py
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

WORLDS_PATH = DATA_DIR / "experiment04_validated_worlds.csv"
SPLIT_PATH = DATA_DIR / "experiment04_split_manifest.csv"
VALUE_MODEL_PATH = MODELS_DIR / "stage2_value_model_exp04.joblib"
STAGE2_KB = DATA_DIR / "validated_recovery_kb.csv"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
STAGE1_MODEL = (
    STAGE1_ROOT
    / "models"
    / "open_world_v26_18_four_skill_adaptive_xgb.joblib"
)

FAILURE_TO_ACTION = {
    "TRANSIENT_ACTUATOR_JAM": "RETRY_MOTION",
    "POST_PLAN_TARGET_DISPLACEMENT": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRANSIENT_IK_FAILURE": "RETRY_ARM_IK",
    "POST_GRASP_OBJECT_LOSS": "REACQUIRE_OBJECT",
}

CANDIDATE_ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tasks-per-ordered-pair",
        type=int,
        default=0,
        help=(
            "0 = use all pairable held-out worlds. "
            "Otherwise cap tasks for each ordered failure pair."
        ),
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=75027)
    return p.parse_args()


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)

    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / n
            + z * z / (4.0 * n * n)
        )
        / denom
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def load_inputs():
    missing = [
        p
        for p in [
            WORLDS_PATH,
            SPLIT_PATH,
            VALUE_MODEL_PATH,
            STAGE2_KB,
            STAGE1_MODEL,
        ]
        if not p.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing prerequisite file(s):\n"
            + "\n".join(f"  {p}" for p in missing)
        )

    worlds = pd.read_csv(WORLDS_PATH)
    split = pd.read_csv(SPLIT_PATH)

    required_world_cols = {
        "world_id",
        "failure_family",
        "matched_seed",
        "correct_recovery",
        "positive_execution_verified",
    }

    missing_cols = required_world_cols - set(worlds.columns)

    if missing_cols:
        raise RuntimeError(
            "Experiment 04 validated-world file is missing columns: "
            f"{sorted(missing_cols)}"
        )

    test_ids = set(
        split.loc[
            split["split"].astype(str).eq("test"),
            "world_id",
        ].astype(str)
    )

    test_worlds = worlds.loc[
        worlds["world_id"].astype(str).isin(test_ids)
    ].copy()

    if test_worlds.empty:
        raise RuntimeError(
            "No Experiment 04 held-out test worlds were found."
        )

    for failure in FAILURE_TO_ACTION:
        n = int(
            test_worlds["failure_family"]
            .astype(str)
            .eq(failure)
            .sum()
        )

        if n == 0:
            raise RuntimeError(
                f"No held-out worlds for failure family: {failure}"
            )

    value_bundle = joblib.load(VALUE_MODEL_PATH)

    if "pipeline" not in value_bundle:
        raise RuntimeError(
            "Experiment 04 value bundle does not contain 'pipeline'. "
            "Use the v2 Experiment 04 model."
        )

    value_pipeline = value_bundle["pipeline"]
    features = list(value_bundle["features"])

    xgb_bundle = joblib.load(STAGE1_MODEL)
    xgb_model = xgb_bundle["model"]

    xgb_features = list(xgb_bundle["features"])

    if features != xgb_features:
        raise RuntimeError(
            "Value-model and Stage 1 XGB feature lists differ."
        )

    mapping = dict(xgb_bundle["action_mapping"])

    if all(isinstance(k, str) for k in mapping):
        action_to_int = {
            str(k): int(v)
            for k, v in mapping.items()
        }
    else:
        action_to_int = {
            str(v): int(k)
            for k, v in mapping.items()
        }

    int_to_action = {
        int(v): str(k)
        for k, v in action_to_int.items()
    }

    return (
        test_worlds,
        value_pipeline,
        features,
        xgb_model,
        int_to_action,
    )


def load_retriever(features):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.knowledge_base import RecoveryKnowledgeBase
    from src.retrieval import RecoveryRetriever

    kb = RecoveryKnowledgeBase(STAGE2_KB)

    return RecoveryRetriever(
        kb,
        features=features,
    )


def state_from_world(world, features):
    return {
        f: float(world[f])
        for f in features
    }


def value_probabilities(pipeline, state, features):
    rows = []

    for action in CANDIDATE_ACTIONS:
        row = {
            f: float(state[f])
            for f in features
        }
        row["recovery_skill"] = action
        rows.append(row)

    frame = pd.DataFrame(rows)

    probs = pipeline.predict_proba(frame)

    if probs.shape[1] != 2:
        raise RuntimeError(
            f"Expected binary value model; predict_proba shape={probs.shape}"
        )

    positive_col = list(
        pipeline.classes_
    ).index(1)

    values = probs[:, positive_col]

    return {
        action: float(prob)
        for action, prob in zip(CANDIDATE_ACTIONS, values)
    }


def xgb_action(model, state, features, int_to_action):
    X = pd.DataFrame(
        [[float(state[f]) for f in features]],
        columns=features,
    )

    pred = int(model.predict(X)[0])

    return int_to_action[pred]


def kb_nn1_action(retriever, state):
    cases = retriever.retrieve_cases(
        state,
        top_k=1,
    )

    return (
        cases[0].recovery_skill
        if cases
        else None
    )


def kb_weighted_action(retriever, state, top_k):
    cases = retriever.retrieve_cases(
        state,
        top_k=top_k,
    )

    if not cases:
        return None

    grouped = defaultdict(list)

    for case in cases:
        grouped[case.recovery_skill].append(case)

    ranked = []

    for skill, xs in grouped.items():
        score = float(
            sum(x.similarity for x in xs)
        )
        best_distance = float(
            min(x.distance for x in xs)
        )

        ranked.append(
            (skill, score, best_distance)
        )

    ranked.sort(
        key=lambda z: (-z[1], z[2], z[0])
    )

    return ranked[0][0]


def value_search_depth2(
    pipeline,
    state1,
    state2,
    features,
):
    """
    Exhaustive depth-2 search over the 4x4 action space.

    Sequence score:
        log V(s1,a1) + log V(s2,a2)

    The stage states are the two ordered component states of the compound
    benchmark. No compound pair was present during value-model training.
    """
    v1 = value_probabilities(
        pipeline,
        state1,
        features,
    )
    v2 = value_probabilities(
        pipeline,
        state2,
        features,
    )

    scored = []

    eps = 1e-12

    for a1, a2 in itertools.product(
        CANDIDATE_ACTIONS,
        repeat=2,
    ):
        score = (
            math.log(max(v1[a1], eps))
            + math.log(max(v2[a2], eps))
        )

        scored.append(
            {
                "action1": a1,
                "action2": a2,
                "score": float(score),
                "v1": float(v1[a1]),
                "v2": float(v2[a2]),
            }
        )

    scored.sort(
        key=lambda r: (
            -r["score"],
            r["action1"],
            r["action2"],
        )
    )

    return scored[0], scored


def build_compound_tasks(
    test_worlds,
    tasks_per_pair,
    seed,
):
    rng = np.random.default_rng(seed)

    by_failure = {}

    for failure in FAILURE_TO_ACTION:
        g = (
            test_worlds.loc[
                test_worlds["failure_family"]
                .astype(str)
                .eq(failure)
            ]
            .sort_values("world_id")
            .reset_index(drop=True)
        )

        order = np.arange(len(g))
        rng.shuffle(order)

        by_failure[failure] = g.iloc[
            order
        ].reset_index(drop=True)

    tasks = []

    task_id = 0

    for failure1, failure2 in itertools.permutations(
        FAILURE_TO_ACTION.keys(),
        2,
    ):
        g1 = by_failure[failure1]
        g2 = by_failure[failure2]

        n = min(len(g1), len(g2))

        if tasks_per_pair > 0:
            n = min(n, tasks_per_pair)

        # rotate second list differently for each ordered pair so the
        # compound pairings are not all index-identical.
        rotation = (
            list(FAILURE_TO_ACTION).index(failure1)
            + 2 * list(FAILURE_TO_ACTION).index(failure2)
        ) % len(g2)

        for i in range(n):
            w1 = g1.iloc[i]
            w2 = g2.iloc[(i + rotation) % len(g2)]

            task_id += 1

            tasks.append(
                {
                    "task_id": task_id,
                    "ordered_pair": f"{failure1} -> {failure2}",
                    "failure1": failure1,
                    "failure2": failure2,
                    "world1_id": w1["world_id"],
                    "world2_id": w2["world_id"],
                    "expected_action1": FAILURE_TO_ACTION[failure1],
                    "expected_action2": FAILURE_TO_ACTION[failure2],
                    "world1_exec_verified": int(
                        w1["positive_execution_verified"]
                    ),
                    "world2_exec_verified": int(
                        w2["positive_execution_verified"]
                    ),
                }
            )

    return pd.DataFrame(tasks)


def evaluate_tasks(
    tasks,
    test_worlds,
    pipeline,
    features,
    xgb_model,
    int_to_action,
    retriever,
    top_k,
    seed,
):
    world_lookup = {
        str(row["world_id"]): row
        for _, row in test_worlds.iterrows()
    }

    rng = np.random.default_rng(seed + 991)
    results = []
    search_detail = []

    for _, task in tasks.iterrows():
        w1 = world_lookup[str(task["world1_id"])]
        w2 = world_lookup[str(task["world2_id"])]

        s1 = state_from_world(w1, features)
        s2 = state_from_world(w2, features)

        expected1 = str(task["expected_action1"])
        expected2 = str(task["expected_action2"])

        best, all_sequences = value_search_depth2(
            pipeline,
            s1,
            s2,
            features,
        )

        for rank, item in enumerate(
            all_sequences,
            start=1,
        ):
            search_detail.append(
                {
                    "task_id": int(task["task_id"]),
                    "ordered_pair": task["ordered_pair"],
                    "rank": rank,
                    **item,
                    "is_exact_required_sequence": int(
                        item["action1"] == expected1
                        and item["action2"] == expected2
                    ),
                }
            )

        v1 = value_probabilities(
            pipeline,
            s1,
            features,
        )
        v2 = value_probabilities(
            pipeline,
            s2,
            features,
        )

        greedy1 = max(
            CANDIDATE_ACTIONS,
            key=lambda a: (v1[a], a),
        )
        greedy2 = max(
            CANDIDATE_ACTIONS,
            key=lambda a: (v2[a], a),
        )

        selectors = {
            "stage2_value_search_depth2": (
                best["action1"],
                best["action2"],
            ),
            "stage2_value_sequential_greedy": (
                greedy1,
                greedy2,
            ),
            "kb_nn1_sequential": (
                kb_nn1_action(retriever, s1),
                kb_nn1_action(retriever, s2),
            ),
            "kb_weighted_topk_sequential": (
                kb_weighted_action(retriever, s1, top_k),
                kb_weighted_action(retriever, s2, top_k),
            ),
            "stage1_xgb_sequential": (
                xgb_action(
                    xgb_model,
                    s1,
                    features,
                    int_to_action,
                ),
                xgb_action(
                    xgb_model,
                    s2,
                    features,
                    int_to_action,
                ),
            ),
            "random_depth2": (
                str(rng.choice(CANDIDATE_ACTIONS)),
                str(rng.choice(CANDIDATE_ACTIONS)),
            ),
        }

        for selector, (a1, a2) in selectors.items():
            stage1_correct = int(a1 == expected1)
            stage2_correct = int(a2 == expected2)
            exact = int(
                stage1_correct == 1
                and stage2_correct == 1
            )

            execution_supported = int(
                exact == 1
                and int(task["world1_exec_verified"]) == 1
                and int(task["world2_exec_verified"]) == 1
            )

            results.append(
                {
                    "task_id": int(task["task_id"]),
                    "ordered_pair": task["ordered_pair"],
                    "failure1": task["failure1"],
                    "failure2": task["failure2"],
                    "selector": selector,
                    "selected_action1": a1,
                    "selected_action2": a2,
                    "expected_action1": expected1,
                    "expected_action2": expected2,
                    "stage1_correct": stage1_correct,
                    "stage2_correct": stage2_correct,
                    "exact_sequence_correct": exact,
                    "execution_supported_compound_success": execution_supported,
                }
            )

    return (
        pd.DataFrame(results),
        pd.DataFrame(search_detail),
    )


def summarize(results):
    rows = []

    for selector, g in results.groupby(
        "selector",
        sort=True,
    ):
        n = len(g)
        exact_successes = int(
            g["exact_sequence_correct"].sum()
        )
        compound_successes = int(
            g["execution_supported_compound_success"].sum()
        )

        lo, hi = wilson_interval(
            compound_successes,
            n,
        )

        rows.append(
            {
                "selector": selector,
                "ordered_pair": "OVERALL",
                "n": n,
                "stage1_accuracy": float(
                    g["stage1_correct"].mean()
                ),
                "stage2_accuracy": float(
                    g["stage2_correct"].mean()
                ),
                "exact_sequence_accuracy": (
                    exact_successes / n
                ),
                "execution_supported_compound_success": (
                    compound_successes / n
                ),
                "wilson95_low": lo,
                "wilson95_high": hi,
            }
        )

    overall = pd.DataFrame(rows)

    per_pair = (
        results.groupby(
            ["selector", "ordered_pair"],
            sort=True,
        )
        .agg(
            n=("task_id", "size"),
            stage1_accuracy=("stage1_correct", "mean"),
            stage2_accuracy=("stage2_correct", "mean"),
            exact_sequence_accuracy=(
                "exact_sequence_correct",
                "mean",
            ),
            execution_supported_compound_success=(
                "execution_supported_compound_success",
                "mean",
            ),
        )
        .reset_index()
    )

    per_pair["wilson95_low"] = np.nan
    per_pair["wilson95_high"] = np.nan

    return pd.concat(
        [overall, per_pair],
        ignore_index=True,
    )


def main():
    args = parse_args()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        test_worlds,
        pipeline,
        features,
        xgb_model,
        int_to_action,
    ) = load_inputs()

    retriever = load_retriever(features)

    tasks = build_compound_tasks(
        test_worlds,
        tasks_per_pair=args.tasks_per_ordered_pair,
        seed=args.seed,
    )

    if tasks.empty:
        raise RuntimeError(
            "No compound tasks could be constructed."
        )

    results, search_detail = evaluate_tasks(
        tasks=tasks,
        test_worlds=test_worlds,
        pipeline=pipeline,
        features=features,
        xgb_model=xgb_model,
        int_to_action=int_to_action,
        retriever=retriever,
        top_k=args.top_k,
        seed=args.seed,
    )

    summary = summarize(results)

    tasks_path = (
        RESULTS_DIR
        / "experiment05_compound_tasks.csv"
    )
    results_path = (
        RESULTS_DIR
        / "experiment05_sequence_predictions.csv"
    )
    detail_path = (
        RESULTS_DIR
        / "experiment05_search_detail.csv"
    )
    summary_path = (
        RESULTS_DIR
        / "experiment05_summary.csv"
    )

    tasks.to_csv(
        tasks_path,
        index=False,
    )
    results.to_csv(
        results_path,
        index=False,
    )
    search_detail.to_csv(
        detail_path,
        index=False,
    )
    summary.to_csv(
        summary_path,
        index=False,
    )

    overall = summary.loc[
        summary["ordered_pair"].eq("OVERALL")
    ].copy()

    preferred_order = [
        "stage2_value_search_depth2",
        "stage2_value_sequential_greedy",
        "stage1_xgb_sequential",
        "kb_nn1_sequential",
        "kb_weighted_topk_sequential",
        "random_depth2",
    ]

    overall["_order"] = overall[
        "selector"
    ].map(
        {
            name: i
            for i, name in enumerate(preferred_order)
        }
    )

    overall = overall.sort_values(
        ["_order", "selector"]
    ).drop(columns="_order")

    print("=" * 132)
    print("STAGE 2 — EXPERIMENT 05: ZERO-SHOT TWO-STEP RECOVERY COMPOSITION")
    print("=" * 132)
    print(
        f"Held-out primitive worlds available: {len(test_worlds)}"
    )
    print(
        f"Ordered failure-pair families: {tasks['ordered_pair'].nunique()}"
    )
    print(
        f"Compound tasks: {len(tasks)}"
    )
    print(
        "Compound sequences used for value-model training: 0"
    )
    print()

    print("OVERALL RESULTS")
    print(
        overall.to_string(index=False)
    )

    print()
    print("VALUE-SEARCH RESULTS BY ORDERED FAILURE PAIR")
    value_pair = summary.loc[
        summary["selector"].eq(
            "stage2_value_search_depth2"
        )
        & summary["ordered_pair"].ne("OVERALL")
    ]

    print(
        value_pair[
            [
                "ordered_pair",
                "n",
                "exact_sequence_accuracy",
                "execution_supported_compound_success",
            ]
        ].to_string(index=False)
    )

    print()
    print("Saved:")
    for path in [
        tasks_path,
        results_path,
        detail_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation: this is an execution-supported compositional "
        "benchmark. Each primitive recovery was independently verified in "
        "held-out PyBullet worlds, but the two-step compound sequence was not "
        "executed continuously in one PyBullet episode. Do not describe this "
        "as live compound-failure execution."
    )


if __name__ == "__main__":
    main()
