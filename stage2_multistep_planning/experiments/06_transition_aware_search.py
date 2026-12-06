"""
Stage 2 Experiment 06 — Transition-Aware Search vs Myopic Greedy Recovery

Purpose
-------
Experiment 05 showed that the learned value representation can be composed, but
its depth-2 score factorized across two fixed states. Therefore exhaustive
"search" and sequential greedy were mathematically equivalent.

Experiment 06 introduces an ACTION-DEPENDENT transition model:

    compound state --action--> next state

The benchmark uses ordered two-failure tasks constructed from held-out
Experiment 04 worlds. The initial compound observation is a controlled blend of
the two held-out 18-feature states. The symbolic transition model encodes the
known recovery ontology:

    RETRY_MOTION                       resolves TRANSIENT_ACTUATOR_JAM
    REPLAN_ARM_TO_OBSERVED_OBJECT      resolves POST_PLAN_TARGET_DISPLACEMENT
    RETRY_ARM_IK                       resolves TRANSIENT_IK_FAILURE
    REACQUIRE_OBJECT                   resolves POST_GRASP_OBJECT_LOSS

For an ordered compound task [failure_1, failure_2], the first failure must be
resolved before the second. A wrong first action leaves the active failure set
unchanged and consumes one planning step.

This makes search genuinely different from greedy:
    - Greedy selects the highest-value immediate action from the compound state.
    - Transition-aware search evaluates action consequences and terminal goal
      completion over a depth-2 tree.

IMPORTANT LIMITATION
--------------------
The initial compound observation is SYNTHETIC (featurewise mean of two
execution-validated held-out primitive states), and the transition model is
symbolic. This is a controlled planning benchmark, NOT live compound-failure
PyBullet execution.

Run:
    py experiments\\06_transition_aware_search.py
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

ACTION_TO_FAILURE = {
    action: failure
    for failure, action in FAILURE_TO_ACTION.items()
}

CANDIDATE_ACTIONS = list(ACTION_TO_FAILURE.keys())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tasks-per-ordered-pair",
        type=int,
        default=0,
        help="0 = use all pairable held-out worlds.",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=76027)
    return p.parse_args()


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan

    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(
            phat * (1.0 - phat) / n
            + z * z / (4.0 * n * n)
        )
        / denom
    )

    return max(0.0, centre - half), min(1.0, centre + half)


def load_inputs():
    for path in [
        WORLDS_PATH,
        SPLIT_PATH,
        VALUE_MODEL_PATH,
        STAGE2_KB,
        STAGE1_MODEL,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing prerequisite:\n  {path}")

    worlds = pd.read_csv(WORLDS_PATH)
    split = pd.read_csv(SPLIT_PATH)

    test_ids = set(
        split.loc[
            split["split"].astype(str).eq("test"),
            "world_id",
        ].astype(str)
    )

    test_worlds = worlds.loc[
        worlds["world_id"].astype(str).isin(test_ids)
    ].copy()

    value_bundle = joblib.load(VALUE_MODEL_PATH)
    pipeline = value_bundle["pipeline"]
    features = list(value_bundle["features"])

    xgb_bundle = joblib.load(STAGE1_MODEL)
    xgb_model = xgb_bundle["model"]

    if list(xgb_bundle["features"]) != features:
        raise RuntimeError("Value-model and Stage 1 feature lists differ.")

    mapping = dict(xgb_bundle["action_mapping"])

    if all(isinstance(k, str) for k in mapping):
        action_to_int = {str(k): int(v) for k, v in mapping.items()}
    else:
        action_to_int = {str(v): int(k) for k, v in mapping.items()}

    int_to_action = {int(v): str(k) for k, v in action_to_int.items()}

    return test_worlds, pipeline, features, xgb_model, int_to_action


def load_retriever(features):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.knowledge_base import RecoveryKnowledgeBase
    from src.retrieval import RecoveryRetriever

    kb = RecoveryKnowledgeBase(STAGE2_KB)
    return RecoveryRetriever(kb, features=features)


def state_from_world(world, features):
    return {f: float(world[f]) for f in features}


def blend_states(state1, state2, features):
    """
    Controlled synthetic compound observation.

    Featurewise mean is intentionally simple and transparent. We do not claim
    this reproduces the sensor distribution of a true physical compound fault.
    """
    return {
        f: 0.5 * (float(state1[f]) + float(state2[f]))
        for f in features
    }


def value_probs(pipeline, state, features):
    rows = []

    for action in CANDIDATE_ACTIONS:
        row = {f: float(state[f]) for f in features}
        row["recovery_skill"] = action
        rows.append(row)

    frame = pd.DataFrame(rows)
    probs = pipeline.predict_proba(frame)

    positive_col = list(pipeline.classes_).index(1)
    p = probs[:, positive_col]

    return {
        action: float(prob)
        for action, prob in zip(CANDIDATE_ACTIONS, p)
    }


def greedy_value_action(pipeline, state, features):
    probs = value_probs(pipeline, state, features)

    return max(
        CANDIDATE_ACTIONS,
        key=lambda a: (probs[a], a),
    ), probs


def xgb_action(model, state, features, inv):
    X = pd.DataFrame(
        [[float(state[f]) for f in features]],
        columns=features,
    )

    pred = int(model.predict(X)[0])
    return inv[pred]


def kb_nn1_action(retriever, state):
    cases = retriever.retrieve_cases(state, top_k=1)
    return cases[0].recovery_skill if cases else None


def kb_weighted_action(retriever, state, top_k):
    cases = retriever.retrieve_cases(state, top_k=top_k)

    if not cases:
        return None

    grouped = defaultdict(list)

    for case in cases:
        grouped[case.recovery_skill].append(case)

    ranked = []

    for skill, xs in grouped.items():
        ranked.append(
            (
                skill,
                float(sum(x.similarity for x in xs)),
                float(min(x.distance for x in xs)),
            )
        )

    ranked.sort(key=lambda z: (-z[1], z[2], z[0]))
    return ranked[0][0]


def symbolic_transition(
    active_failures,
    action,
    root_state,
    second_state,
):
    """
    Ordered recovery semantics.

    If the selected action resolves the first active failure, advance.
    Otherwise no failure is cleared and the observation remains unchanged.
    """
    active = tuple(active_failures)

    if not active:
        return active, second_state, True

    expected = FAILURE_TO_ACTION[active[0]]

    if action != expected:
        return active, root_state, False

    remaining = active[1:]

    if not remaining:
        return remaining, second_state, True

    return remaining, second_state, True


def transition_aware_depth2_search(
    pipeline,
    root_state,
    second_state,
    ordered_failures,
    features,
):
    """
    Enumerate all 16 two-action plans.

    Primary objective:
        terminal goal completion after two transitions

    Secondary objective:
        sum log learned values along the actually reached states

    Thus the value model is a heuristic/tie-breaker while the transition model
    makes the search consequence-aware.
    """
    eps = 1e-12
    scored = []

    root_values = value_probs(
        pipeline,
        root_state,
        features,
    )

    for a1 in CANDIDATE_ACTIONS:
        remaining1, state_after_1, advanced1 = symbolic_transition(
            ordered_failures,
            a1,
            root_state,
            second_state,
        )

        values2 = value_probs(
            pipeline,
            state_after_1,
            features,
        )

        for a2 in CANDIDATE_ACTIONS:
            remaining2, _, advanced2 = symbolic_transition(
                remaining1,
                a2,
                state_after_1,
                second_state,
            )

            terminal_success = int(len(remaining2) == 0)

            heuristic = (
                math.log(max(root_values[a1], eps))
                + math.log(max(values2[a2], eps))
            )

            scored.append(
                {
                    "action1": a1,
                    "action2": a2,
                    "terminal_success": terminal_success,
                    "heuristic_log_value": float(heuristic),
                    "root_value_a1": float(root_values[a1]),
                    "next_value_a2": float(values2[a2]),
                    "advanced_after_a1": int(advanced1),
                    "advanced_after_a2": int(advanced2),
                    "remaining_after_two": "|".join(remaining2),
                }
            )

    scored.sort(
        key=lambda r: (
            -r["terminal_success"],
            -r["heuristic_log_value"],
            r["action1"],
            r["action2"],
        )
    )

    return scored[0], scored


def build_tasks(test_worlds, tasks_per_pair, seed):
    rng = np.random.default_rng(seed)
    by_failure = {}

    for failure in FAILURE_TO_ACTION:
        g = (
            test_worlds.loc[
                test_worlds["failure_family"].astype(str).eq(failure)
            ]
            .sort_values("world_id")
            .reset_index(drop=True)
        )

        order = np.arange(len(g))
        rng.shuffle(order)
        by_failure[failure] = g.iloc[order].reset_index(drop=True)

    rows = []
    task_id = 0

    failures = list(FAILURE_TO_ACTION)

    for f1, f2 in itertools.permutations(failures, 2):
        g1 = by_failure[f1]
        g2 = by_failure[f2]

        n = min(len(g1), len(g2))

        if tasks_per_pair > 0:
            n = min(n, tasks_per_pair)

        rotation = (
            failures.index(f1)
            + 2 * failures.index(f2)
        ) % len(g2)

        for i in range(n):
            w1 = g1.iloc[i]
            w2 = g2.iloc[(i + rotation) % len(g2)]

            task_id += 1

            rows.append(
                {
                    "task_id": task_id,
                    "ordered_pair": f"{f1} -> {f2}",
                    "failure1": f1,
                    "failure2": f2,
                    "world1_id": str(w1["world_id"]),
                    "world2_id": str(w2["world_id"]),
                    "expected_action1": FAILURE_TO_ACTION[f1],
                    "expected_action2": FAILURE_TO_ACTION[f2],
                    "primitive1_verified": int(
                        w1["positive_execution_verified"]
                    ),
                    "primitive2_verified": int(
                        w2["positive_execution_verified"]
                    ),
                }
            )

    return pd.DataFrame(rows)


def run_policy_two_steps(
    first_action_fn,
    second_action_fn,
    ordered_failures,
    root_state,
    second_state,
):
    a1 = first_action_fn(root_state)

    remaining1, state1, _ = symbolic_transition(
        ordered_failures,
        a1,
        root_state,
        second_state,
    )

    a2 = second_action_fn(state1)

    remaining2, _, _ = symbolic_transition(
        remaining1,
        a2,
        state1,
        second_state,
    )

    return a1, a2, int(len(remaining2) == 0)


def evaluate(
    tasks,
    test_worlds,
    pipeline,
    features,
    xgb_model,
    inv,
    retriever,
    top_k,
    seed,
):
    lookup = {
        str(row["world_id"]): row
        for _, row in test_worlds.iterrows()
    }

    rng = np.random.default_rng(seed + 919)
    results = []
    search_rows = []

    for _, task in tasks.iterrows():
        w1 = lookup[str(task["world1_id"])]
        w2 = lookup[str(task["world2_id"])]

        s1 = state_from_world(w1, features)
        s2 = state_from_world(w2, features)
        root = blend_states(s1, s2, features)

        ordered_failures = (
            str(task["failure1"]),
            str(task["failure2"]),
        )

        best, detail = transition_aware_depth2_search(
            pipeline,
            root,
            s2,
            ordered_failures,
            features,
        )

        for rank, item in enumerate(detail, start=1):
            search_rows.append(
                {
                    "task_id": int(task["task_id"]),
                    "ordered_pair": task["ordered_pair"],
                    "rank": rank,
                    **item,
                }
            )

        search_plan = (
            best["action1"],
            best["action2"],
            int(best["terminal_success"]),
        )

        greedy_plan = run_policy_two_steps(
            first_action_fn=lambda state: greedy_value_action(
                pipeline, state, features
            )[0],
            second_action_fn=lambda state: greedy_value_action(
                pipeline, state, features
            )[0],
            ordered_failures=ordered_failures,
            root_state=root,
            second_state=s2,
        )

        xgb_plan = run_policy_two_steps(
            first_action_fn=lambda state: xgb_action(
                xgb_model, state, features, inv
            ),
            second_action_fn=lambda state: xgb_action(
                xgb_model, state, features, inv
            ),
            ordered_failures=ordered_failures,
            root_state=root,
            second_state=s2,
        )

        nn_plan = run_policy_two_steps(
            first_action_fn=lambda state: kb_nn1_action(
                retriever, state
            ),
            second_action_fn=lambda state: kb_nn1_action(
                retriever, state
            ),
            ordered_failures=ordered_failures,
            root_state=root,
            second_state=s2,
        )

        topk_plan = run_policy_two_steps(
            first_action_fn=lambda state: kb_weighted_action(
                retriever, state, top_k
            ),
            second_action_fn=lambda state: kb_weighted_action(
                retriever, state, top_k
            ),
            ordered_failures=ordered_failures,
            root_state=root,
            second_state=s2,
        )

        random_a1 = str(rng.choice(CANDIDATE_ACTIONS))
        remaining1, random_state1, _ = symbolic_transition(
            ordered_failures,
            random_a1,
            root,
            s2,
        )
        random_a2 = str(rng.choice(CANDIDATE_ACTIONS))
        remaining2, _, _ = symbolic_transition(
            remaining1,
            random_a2,
            random_state1,
            s2,
        )
        random_plan = (
            random_a1,
            random_a2,
            int(len(remaining2) == 0),
        )

        plans = {
            "stage2_transition_aware_search": search_plan,
            "stage2_myopic_value_greedy": greedy_plan,
            "stage1_xgb_greedy": xgb_plan,
            "kb_nn1_greedy": nn_plan,
            "kb_weighted_topk_greedy": topk_plan,
            "random_depth2": random_plan,
        }

        expected1 = str(task["expected_action1"])
        expected2 = str(task["expected_action2"])

        primitives_verified = int(
            int(task["primitive1_verified"]) == 1
            and int(task["primitive2_verified"]) == 1
        )

        for selector, (a1, a2, terminal) in plans.items():
            exact = int(
                a1 == expected1
                and a2 == expected2
            )

            supported_success = int(
                terminal == 1
                and primitives_verified == 1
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
                    "exact_sequence_correct": exact,
                    "terminal_goal_reached": int(terminal),
                    "execution_supported_planning_success": supported_success,
                }
            )

    return pd.DataFrame(results), pd.DataFrame(search_rows)


def summarize(results):
    overall_rows = []

    for selector, g in results.groupby("selector", sort=True):
        n = len(g)
        successes = int(
            g["execution_supported_planning_success"].sum()
        )

        lo, hi = wilson_interval(successes, n)

        overall_rows.append(
            {
                "selector": selector,
                "ordered_pair": "OVERALL",
                "n": n,
                "exact_sequence_accuracy": float(
                    g["exact_sequence_correct"].mean()
                ),
                "terminal_goal_rate": float(
                    g["terminal_goal_reached"].mean()
                ),
                "execution_supported_planning_success": (
                    successes / n
                ),
                "wilson95_low": lo,
                "wilson95_high": hi,
            }
        )

    overall = pd.DataFrame(overall_rows)

    pair = (
        results.groupby(
            ["selector", "ordered_pair"],
            sort=True,
        )
        .agg(
            n=("task_id", "size"),
            exact_sequence_accuracy=(
                "exact_sequence_correct",
                "mean",
            ),
            terminal_goal_rate=(
                "terminal_goal_reached",
                "mean",
            ),
            execution_supported_planning_success=(
                "execution_supported_planning_success",
                "mean",
            ),
        )
        .reset_index()
    )

    pair["wilson95_low"] = np.nan
    pair["wilson95_high"] = np.nan

    return pd.concat(
        [overall, pair],
        ignore_index=True,
    )


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (
        test_worlds,
        pipeline,
        features,
        xgb_model,
        inv,
    ) = load_inputs()

    retriever = load_retriever(features)

    tasks = build_tasks(
        test_worlds,
        args.tasks_per_ordered_pair,
        args.seed,
    )

    results, search_detail = evaluate(
        tasks,
        test_worlds,
        pipeline,
        features,
        xgb_model,
        inv,
        retriever,
        args.top_k,
        args.seed,
    )

    summary = summarize(results)

    tasks_path = RESULTS_DIR / "experiment06_transition_tasks.csv"
    pred_path = RESULTS_DIR / "experiment06_predictions.csv"
    detail_path = RESULTS_DIR / "experiment06_search_tree.csv"
    summary_path = RESULTS_DIR / "experiment06_summary.csv"

    tasks.to_csv(tasks_path, index=False)
    results.to_csv(pred_path, index=False)
    search_detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    overall = summary.loc[
        summary["ordered_pair"].eq("OVERALL")
    ].copy()

    preferred = [
        "stage2_transition_aware_search",
        "stage2_myopic_value_greedy",
        "stage1_xgb_greedy",
        "kb_nn1_greedy",
        "kb_weighted_topk_greedy",
        "random_depth2",
    ]

    order = {name: i for i, name in enumerate(preferred)}
    overall["_order"] = overall["selector"].map(order)
    overall = (
        overall.sort_values(["_order", "selector"])
        .drop(columns="_order")
    )

    print("=" * 136)
    print("STAGE 2 — EXPERIMENT 06: TRANSITION-AWARE SEARCH VS MYOPIC GREEDY")
    print("=" * 136)
    print(f"Held-out primitive worlds: {len(test_worlds)}")
    print(f"Ordered compound task families: {tasks['ordered_pair'].nunique()}")
    print(f"Compound planning tasks: {len(tasks)}")
    print("Search depth: 2")
    print("Branching factor: 4")
    print("Candidate plans per task: 16")
    print()

    print("OVERALL RESULTS")
    print(overall.to_string(index=False))

    print()
    print("SEARCH VS VALUE-GREEDY BY ORDERED FAILURE PAIR")
    pair = summary.loc[
        summary["selector"].isin(
            [
                "stage2_transition_aware_search",
                "stage2_myopic_value_greedy",
            ]
        )
        & summary["ordered_pair"].ne("OVERALL")
    ].copy()

    print(
        pair[
            [
                "selector",
                "ordered_pair",
                "n",
                "exact_sequence_accuracy",
                "terminal_goal_rate",
                "execution_supported_planning_success",
            ]
        ].to_string(index=False)
    )

    print()
    print("Saved:")
    for path in [
        tasks_path,
        pred_path,
        detail_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation boundary: Experiment 06 is a controlled transition "
        "benchmark. Primitive states/outcomes come from held-out PyBullet "
        "executions, but the compound initial observation is synthetic and the "
        "two-step transition model is symbolic. Use it to test planning logic, "
        "not to claim live compound-failure execution."
    )


if __name__ == "__main__":
    main()
