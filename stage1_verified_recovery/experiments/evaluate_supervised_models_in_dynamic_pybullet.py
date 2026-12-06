r"""
experiments/evaluate_supervised_models_in_dynamic_pybullet.py

Closed-loop deployment test for the trained supervised recovery policies.

Compares:
    RULE
    DecisionTree
    XGBoost

The policies are evaluated inside fresh randomized PyBullet episodes.

At each step:
    observe measured PyBullet state
        -> policy predicts ONE next action
        -> physically execute the action
        -> re-observe the resulting state
        -> repeat

This is different from offline classification accuracy: a wrong action can change
the subsequent robot state and affect the rest of the recovery episode.

Required files
--------------
experiments/mir250_ur5_dynamic_pybullet_recovery_v3.py
models/decision_tree_recovery.joblib
models/xgboost_recovery.joblib

Recommended run
---------------
    py experiments\evaluate_supervised_models_in_dynamic_pybullet.py --episodes 300 --seed 2027

Quick test
----------
    py experiments\evaluate_supervised_models_in_dynamic_pybullet.py --episodes 30 --seed 2027

Outputs
-------
results/dynamic_policy_evaluation_summary.csv
results/dynamic_policy_evaluation_episodes.csv
results/dynamic_policy_evaluation_steps.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
import pybullet as p


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v3.py"
DT_MODEL_PATH = MODELS_DIR / "decision_tree_recovery.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_recovery.joblib"

SUMMARY_PATH = RESULTS_DIR / "dynamic_policy_evaluation_summary.csv"
EPISODES_PATH = RESULTS_DIR / "dynamic_policy_evaluation_episodes.csv"
STEPS_PATH = RESULTS_DIR / "dynamic_policy_evaluation_steps.csv"


# =============================================================================
# LOAD ENVIRONMENT
# =============================================================================

def load_environment():
    if not ENV_PATH.exists():
        raise FileNotFoundError(
            f"\nDynamic environment not found:\n  {ENV_PATH}\n"
        )

    spec = importlib.util.spec_from_file_location(
        "mir250_dynamic_env_v3",
        ENV_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["mir250_dynamic_env_v3"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# EPISODE SPECIFICATIONS
# =============================================================================

def build_episode_specs(env, n_episodes: int, seed: int):
    """
    Pre-generate randomized scenario specifications so every policy receives
    the same episode conditions.
    """
    rng = random.Random(seed)
    scenarios = list(env.SCENARIOS)
    specs = []

    for i in range(n_episodes):
        scenario = scenarios[i % len(scenarios)]

        if scenario == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
            expected = (
                rng.uniform(0.98, 1.10),
                rng.uniform(0.08, 0.18),
                rng.uniform(0.49, 0.56),
            )
            actual = (
                expected[0] + rng.uniform(-0.05, 0.06),
                expected[1] + rng.uniform(0.09, 0.20),
                expected[2] + rng.uniform(-0.015, 0.015),
            )
            obstacle = (
                rng.uniform(0.31, 0.45),
                rng.uniform(-0.035, 0.035),
                0.22,
            )
            base_start = (
                rng.uniform(-0.03, 0.03),
                rng.uniform(-0.025, 0.025),
                env.BASE_START[2],
            )
            nav_complete = False

        elif scenario == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
            expected = (
                rng.uniform(0.98, 1.10),
                rng.uniform(0.08, 0.18),
                rng.uniform(0.49, 0.56),
            )
            actual = (
                rng.uniform(1.40, 1.58),
                rng.uniform(0.25, 0.42),
                rng.uniform(0.49, 0.56),
            )
            obstacle = None
            base_start = (
                env.BASE_GOAL[0] + rng.uniform(-0.02, 0.02),
                env.BASE_GOAL[1] + rng.uniform(-0.02, 0.02),
                env.BASE_GOAL[2],
            )
            nav_complete = True

        elif scenario == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
            expected = (
                rng.uniform(0.98, 1.10),
                rng.uniform(0.08, 0.18),
                rng.uniform(0.49, 0.56),
            )
            actual = (
                rng.uniform(1.42, 1.62),
                rng.uniform(0.26, 0.44),
                rng.uniform(0.49, 0.56),
            )
            obstacle = (
                rng.uniform(0.31, 0.45),
                rng.uniform(-0.035, 0.035),
                0.22,
            )
            base_start = (
                rng.uniform(-0.03, 0.03),
                rng.uniform(-0.025, 0.025),
                env.BASE_START[2],
            )
            nav_complete = False

        else:
            raise ValueError(scenario)

        specs.append({
            "episode_number": i + 1,
            "scenario": scenario,
            "expected_object_xyz": expected,
            "actual_object_xyz": actual,
            "obstacle_xyz": obstacle,
            "base_start_xyz": base_start,
            "navigation_complete": nav_complete,
            "retry_remaining": rng.choice([1, 1, 1, 2]),
        })

    return specs


def apply_episode_spec(env, world, spec):
    world.expected_object_xyz = tuple(spec["expected_object_xyz"])

    p.resetBasePositionAndOrientation(
        world.object_id,
        spec["actual_object_xyz"],
        [0.0, 0.0, 0.0, 1.0],
    )

    if world.obstacle_id is not None and spec["obstacle_xyz"] is not None:
        p.resetBasePositionAndOrientation(
            world.obstacle_id,
            spec["obstacle_xyz"],
            [0.0, 0.0, 0.0, 1.0],
        )

    env.move_robot_rigid(
        world,
        tuple(spec["base_start_xyz"]),
    )

    world.navigation_complete = bool(spec["navigation_complete"])
    world.active_route_goal = world.base_goal_xyz
    world.retry_remaining = int(spec["retry_remaining"])

    p.stepSimulation()


def initial_family_matches(env, scenario, state):
    failures = set(env.active_failures(state))

    if scenario == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        return (
            "PATH_BLOCKED" in failures
            and "OBJECT_MOVED" in failures
        )

    if scenario == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        return (
            "ARM_UNREACHABLE" in failures
            and "OBJECT_MOVED" in failures
        )

    if scenario == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        return (
            "PATH_BLOCKED" in failures
            and "ARM_UNREACHABLE" in failures
            and "OBJECT_MOVED" in failures
        )

    return False


# =============================================================================
# MODEL INPUT
# =============================================================================

def state_to_frame(state, features):
    row = {
        "base_at_pose": int(state.base_at_pose),
        "base_xy_error_m": float(state.base_xy_error_m),
        "base_yaw_error_deg": float(state.base_yaw_error_deg),

        "path_blocked": int(state.path_blocked),
        "alternate_path_available": int(state.alternate_path_available),

        "object_detected": int(state.object_detected),
        "perception_confident": int(state.perception_confident),
        "object_displaced": int(state.object_displaced),
        "object_displacement_m": float(state.object_displacement_m),

        "arm_reachable": int(state.arm_reachable),
        "ik_feasible": int(state.ik_feasible),

        "motion_blocked": int(state.motion_blocked),
        "motion_blocked_transient": int(state.motion_blocked_transient),
        "motion_blocked_persistent": int(state.motion_blocked_persistent),

        "retry_remaining": int(state.retry_remaining),
    }

    return pd.DataFrame(
        [[row[f] for f in features]],
        columns=features,
    )


# =============================================================================
# POLICIES
# =============================================================================

def predict_action(policy_name, state, env, dt_bundle, xgb_bundle):
    t0 = time.perf_counter()

    if policy_name == "RULE":
        action = env.choose_action(state)

    elif policy_name == "DecisionTree":
        X = state_to_frame(
            state,
            dt_bundle["features"],
        )
        action = str(
            dt_bundle["model"].predict(X)[0]
        )

    elif policy_name == "XGBoost":
        X = state_to_frame(
            state,
            xgb_bundle["features"],
        )
        pred_int = int(
            xgb_bundle["model"].predict(X)[0]
        )
        action = str(
            xgb_bundle["int_to_label"][pred_int]
        )

    else:
        raise ValueError(policy_name)

    latency = time.perf_counter() - t0

    return action, latency


# =============================================================================
# CLOSED-LOOP EPISODE
# =============================================================================

def run_policy_episode(
    env,
    policy_name,
    spec,
    dt_bundle,
    xgb_bundle,
    max_steps,
):
    world = env.make_world(
        spec["scenario"]
    )

    apply_episode_spec(
        env,
        world,
        spec,
    )

    initial_state = env.observe_state(world)

    if not initial_family_matches(
        env,
        spec["scenario"],
        initial_state,
    ):
        return {
            "episode_number": spec["episode_number"],
            "policy": policy_name,
            "scenario_family": spec["scenario"],
            "valid_initial_state": 0,
            "success": 0,
            "steps": 0,
            "first_action_correct": 0,
            "action_accuracy": 0.0,
            "execution_failures": 0,
            "total_decision_latency_s": 0.0,
            "mean_decision_latency_us": 0.0,
            "action_sequence": "",
            "initial_failures": "|".join(env.active_failures(initial_state)),
            "final_failures": "|".join(env.active_failures(initial_state)),
        }, []

    step_rows = []
    action_sequence = []

    total_decision_latency = 0.0
    correct_actions = 0
    execution_failures = 0
    first_action_correct = 0

    for step in range(1, max_steps + 1):
        state = env.observe_state(world)

        if env.task_complete(state):
            break

        oracle_action = env.choose_action(state)

        action, decision_latency = predict_action(
            policy_name,
            state,
            env,
            dt_bundle,
            xgb_bundle,
        )

        total_decision_latency += decision_latency
        action_sequence.append(action)

        action_correct = int(
            action == oracle_action
        )

        correct_actions += action_correct

        if step == 1:
            first_action_correct = action_correct

        before_failures = "|".join(
            env.active_failures(state)
        )

        t_exec = time.perf_counter()

        try:
            execution_success = bool(
                env.execute_action(
                    world,
                    action,
                    headless=True,
                )
            )
        except Exception:
            execution_success = False

        execution_latency = (
            time.perf_counter() - t_exec
        )

        if not execution_success:
            execution_failures += 1

        next_state = env.observe_state(world)

        step_rows.append({
            "episode_number": spec["episode_number"],
            "policy": policy_name,
            "scenario_family": spec["scenario"],
            "step": step,

            "oracle_action": oracle_action,
            "chosen_action": action,
            "action_correct": action_correct,

            "decision_latency_s": decision_latency,
            "execution_latency_s": execution_latency,
            "execution_success": int(execution_success),

            "before_failures": before_failures,
            "after_failures": "|".join(
                env.active_failures(next_state)
            ),

            "before_path_blocked": int(state.path_blocked),
            "before_arm_reachable": int(state.arm_reachable),
            "before_ik_feasible": int(state.ik_feasible),
            "before_object_displaced": int(state.object_displaced),

            "after_path_blocked": int(next_state.path_blocked),
            "after_arm_reachable": int(next_state.arm_reachable),
            "after_ik_feasible": int(next_state.ik_feasible),
            "after_object_displaced": int(next_state.object_displaced),
        })

        if not execution_success:
            break

    final_state = env.observe_state(world)
    success = int(
        env.task_complete(final_state)
    )

    n_steps = len(step_rows)

    action_accuracy = (
        correct_actions / n_steps
        if n_steps
        else 0.0
    )

    episode_row = {
        "episode_number": spec["episode_number"],
        "policy": policy_name,
        "scenario_family": spec["scenario"],
        "valid_initial_state": 1,

        "success": success,
        "steps": n_steps,

        "first_action_correct": first_action_correct,
        "action_accuracy": action_accuracy,

        "execution_failures": execution_failures,

        "total_decision_latency_s": total_decision_latency,
        "mean_decision_latency_us": (
            total_decision_latency
            / max(1, n_steps)
            * 1_000_000.0
        ),

        "action_sequence": " -> ".join(
            action_sequence
        ),

        "initial_failures": "|".join(
            env.active_failures(initial_state)
        ),

        "final_failures": "|".join(
            env.active_failures(final_state)
        ),
    }

    return episode_row, step_rows


# =============================================================================
# SUMMARY
# =============================================================================

def summarize(episode_rows):
    df = pd.DataFrame(episode_rows)

    rows = []

    for policy in [
        "RULE",
        "DecisionTree",
        "XGBoost",
    ]:
        p_df = df[
            df["policy"] == policy
        ].copy()

        valid = p_df[
            p_df["valid_initial_state"] == 1
        ].copy()

        rows.append({
            "group_type": "POLICY",
            "policy": policy,
            "scenario_family": "OVERALL",

            "episodes_requested": len(p_df),
            "valid_episodes": len(valid),

            "success_rate": (
                valid["success"].mean()
                if len(valid)
                else 0.0
            ),

            "first_action_accuracy": (
                valid["first_action_correct"].mean()
                if len(valid)
                else 0.0
            ),

            "mean_action_accuracy": (
                valid["action_accuracy"].mean()
                if len(valid)
                else 0.0
            ),

            "mean_steps": (
                valid["steps"].mean()
                if len(valid)
                else 0.0
            ),

            "mean_decision_latency_us": (
                valid["mean_decision_latency_us"].mean()
                if len(valid)
                else 0.0
            ),

            "execution_failures": int(
                valid["execution_failures"].sum()
                if len(valid)
                else 0
            ),
        })

        for family in sorted(
            valid["scenario_family"].unique()
        ):
            f = valid[
                valid["scenario_family"] == family
            ]

            rows.append({
                "group_type": "POLICY_FAMILY",
                "policy": policy,
                "scenario_family": family,

                "episodes_requested": len(f),
                "valid_episodes": len(f),

                "success_rate": f["success"].mean(),
                "first_action_accuracy": f["first_action_correct"].mean(),
                "mean_action_accuracy": f["action_accuracy"].mean(),
                "mean_steps": f["steps"].mean(),
                "mean_decision_latency_us": f["mean_decision_latency_us"].mean(),
                "execution_failures": int(
                    f["execution_failures"].sum()
                ),
            })

    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Fresh randomized episodes per policy comparison set.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
        help="Use a fresh seed different from training generation.",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=6,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    for required in [
        DT_MODEL_PATH,
        XGB_MODEL_PATH,
        ENV_PATH,
    ]:
        if not required.exists():
            raise FileNotFoundError(
                f"Required file not found:\n  {required}"
            )

    env = load_environment()

    dt_bundle = joblib.load(
        DT_MODEL_PATH
    )
    xgb_bundle = joblib.load(
        XGB_MODEL_PATH
    )

    specs = build_episode_specs(
        env,
        args.episodes,
        args.seed,
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet DIRECT mode."
        )

    policies = [
        "RULE",
        "DecisionTree",
        "XGBoost",
    ]

    episode_rows = []
    step_rows = []

    total_runs = (
        len(policies)
        * len(specs)
    )

    run_count = 0
    t_start = time.perf_counter()

    print()
    print("=" * 108)
    print("CLOSED-LOOP SUPERVISED POLICY EVALUATION IN DYNAMIC PYBULLET")
    print("=" * 108)
    print(f"Fresh episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print(
        "Policies: RULE, DecisionTree, XGBoost"
    )
    print()

    try:
        for policy in policies:
            print(
                f"Running {policy}..."
            )

            for spec in specs:
                run_count += 1

                ep, steps = run_policy_episode(
                    env=env,
                    policy_name=policy,
                    spec=spec,
                    dt_bundle=dt_bundle,
                    xgb_bundle=xgb_bundle,
                    max_steps=args.max_steps,
                )

                episode_rows.append(ep)
                step_rows.extend(steps)

                if (
                    run_count % 50 == 0
                    or run_count == 1
                    or run_count == total_runs
                ):
                    elapsed = (
                        time.perf_counter()
                        - t_start
                    )

                    completed = pd.DataFrame(
                        episode_rows
                    )

                    valid = completed[
                        completed["valid_initial_state"] == 1
                    ]

                    success_rate = (
                        valid["success"].mean()
                        if len(valid)
                        else 0.0
                    )

                    print(
                        f"[{run_count:>4}/{total_runs}] "
                        f"overall_success_so_far="
                        f"{success_rate * 100:.1f}% | "
                        f"elapsed={elapsed:.1f}s"
                    )

    finally:
        p.disconnect()

    episodes_df = pd.DataFrame(
        episode_rows
    )

    steps_df = pd.DataFrame(
        step_rows
    )

    summary_df = summarize(
        episode_rows
    )

    episodes_df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    steps_df.to_csv(
        STEPS_PATH,
        index=False,
    )

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    print()
    print("=" * 108)
    print("DYNAMIC CLOSED-LOOP RESULTS")
    print("=" * 108)

    overall = summary_df[
        summary_df["group_type"] == "POLICY"
    ]

    for _, r in overall.iterrows():
        print(
            f"{r['policy']:<13} | "
            f"success={r['success_rate'] * 100:6.2f}% | "
            f"first_action={r['first_action_accuracy'] * 100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy'] * 100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"decision={r['mean_decision_latency_us']:.2f} us | "
            f"execution_failures={int(r['execution_failures'])}"
        )

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print()


if __name__ == "__main__":
    main()
