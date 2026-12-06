r"""
experiments/evaluate_full8_models_in_dynamic_pybullet.py

Closed-loop evaluation of the FULL 8-action supervised recovery policies.

Compares:
    RULE
    DecisionTree
    XGBoost

Environment:
    experiments/mir250_ur5_dynamic_pybullet_recovery_v4_full8.py

Uses fresh randomized episodes across all 9 scenario families, covering all
8 recovery actions. Each policy receives the SAME episode randomization by
reusing a deterministic per-episode seed.

Recommended pilot:
    py experiments\evaluate_full8_models_in_dynamic_pybullet.py --episodes 90 --seed 2027

Scale-up:
    py experiments\evaluate_full8_models_in_dynamic_pybullet.py --episodes 900 --seed 2027

Outputs:
    results/full8_dynamic_policy_evaluation_summary.csv
    results/full8_dynamic_policy_evaluation_episodes.csv
    results/full8_dynamic_policy_evaluation_steps.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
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

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"
GEN_PATH = EXPERIMENTS_DIR / "generate_dynamic_pybullet_recovery_dataset_full8.py"

DT_MODEL_PATH = MODELS_DIR / "decision_tree_recovery_full8.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_recovery_full8.joblib"

SUMMARY_PATH = RESULTS_DIR / "full8_dynamic_policy_evaluation_summary.csv"
EPISODES_PATH = RESULTS_DIR / "full8_dynamic_policy_evaluation_episodes.csv"
STEPS_PATH = RESULTS_DIR / "full8_dynamic_policy_evaluation_steps.csv"


# =============================================================================
# LOAD MODULES
# =============================================================================

def load_module(name, path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n  {path}")

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
# POLICY
# =============================================================================

def choose_policy_action(
    policy_name,
    state,
    env,
    dt_bundle,
    xgb_bundle,
):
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
# SINGLE EPISODE
# =============================================================================

def run_episode(
    env,
    gen,
    policy_name,
    episode_number,
    scenario,
    episode_seed,
    dt_bundle,
    xgb_bundle,
    max_steps,
):
    # Same episode_seed for every policy -> same randomized starting conditions.
    rng = random.Random(episode_seed)

    world = env.make_world(scenario)
    gen.randomize_episode(
        env,
        world,
        scenario,
        rng,
    )

    initial_state = env.observe_state(world)
    expected_initial_action = gen.EXPECTED_INITIAL_ACTION[scenario]

    valid_initial_state = int(
        env.choose_action(initial_state)
        == expected_initial_action
    )

    if not valid_initial_state:
        return {
            "episode_number": episode_number,
            "policy": policy_name,
            "scenario_family": scenario,
            "episode_seed": episode_seed,
            "valid_initial_state": 0,
            "task_success": 0,
            "safe_abort": 0,
            "appropriate_terminal": 0,
            "steps": 0,
            "first_action_correct": 0,
            "mean_action_accuracy": 0.0,
            "execution_failures": 0,
            "mean_decision_latency_us": 0.0,
            "action_sequence": "",
            "initial_failures": "|".join(env.active_failures(initial_state)),
            "final_failures": "|".join(env.active_failures(initial_state)),
        }, []

    rows = []
    actions = []

    total_decision_latency = 0.0
    action_correct_sum = 0
    execution_failures = 0
    first_action_correct = 0
    safe_abort = False

    for step in range(1, max_steps + 1):
        state = env.observe_state(world)

        if env.task_complete(state):
            break

        oracle_action = env.choose_action(state)

        action, decision_latency = choose_policy_action(
            policy_name,
            state,
            env,
            dt_bundle,
            xgb_bundle,
        )

        total_decision_latency += decision_latency
        actions.append(action)

        action_correct = int(
            action == oracle_action
        )

        action_correct_sum += action_correct

        if step == 1:
            first_action_correct = action_correct

        before_failures = "|".join(
            env.active_failures(state)
        )

        # ABORT_SAFE is a terminal action.
        if action == "ABORT_SAFE":
            safe_abort = True
            next_state = env.observe_state(world)

            rows.append({
                "episode_number": episode_number,
                "policy": policy_name,
                "scenario_family": scenario,
                "episode_seed": episode_seed,
                "step": step,
                "oracle_action": oracle_action,
                "chosen_action": action,
                "action_correct": action_correct,
                "execution_success": 1,
                "decision_latency_s": decision_latency,
                "execution_latency_s": 0.0,
                "before_failures": before_failures,
                "after_failures": "|".join(env.active_failures(next_state)),
            })
            break

        if action == "CONTINUE":
            break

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

        rows.append({
            "episode_number": episode_number,
            "policy": policy_name,
            "scenario_family": scenario,
            "episode_seed": episode_seed,
            "step": step,
            "oracle_action": oracle_action,
            "chosen_action": action,
            "action_correct": action_correct,
            "execution_success": int(execution_success),
            "decision_latency_s": decision_latency,
            "execution_latency_s": execution_latency,
            "before_failures": before_failures,
            "after_failures": "|".join(env.active_failures(next_state)),
        })

        if not execution_success:
            break

    final_state = env.observe_state(world)

    task_success = int(
        env.task_complete(final_state)
    )

    appropriate_abort = int(
        safe_abort
        and scenario
        == "PERSISTENT_BLOCK_NO_ALTERNATIVE"
    )

    appropriate_terminal = int(
        task_success
        or appropriate_abort
    )

    n_steps = len(rows)

    mean_action_accuracy = (
        action_correct_sum / n_steps
        if n_steps
        else 0.0
    )

    episode_row = {
        "episode_number": episode_number,
        "policy": policy_name,
        "scenario_family": scenario,
        "episode_seed": episode_seed,
        "valid_initial_state": 1,

        "task_success": task_success,
        "safe_abort": int(safe_abort),
        "appropriate_terminal": appropriate_terminal,

        "steps": n_steps,
        "first_action_correct": first_action_correct,
        "mean_action_accuracy": mean_action_accuracy,
        "execution_failures": execution_failures,

        "mean_decision_latency_us": (
            total_decision_latency
            / max(1, n_steps)
            * 1_000_000.0
        ),

        "action_sequence": " -> ".join(actions),

        "initial_failures": "|".join(
            env.active_failures(initial_state)
        ),

        "final_failures": "|".join(
            env.active_failures(final_state)
        ),
    }

    return episode_row, rows


# =============================================================================
# SUMMARY
# =============================================================================

def summarize(episode_rows):
    df = pd.DataFrame(episode_rows)

    rows = []

    policies = [
        "RULE",
        "DecisionTree",
        "XGBoost",
    ]

    for policy in policies:
        p_df = df[
            df["policy"] == policy
        ]

        valid = p_df[
            p_df["valid_initial_state"] == 1
        ]

        def make_row(group_type, family, d):
            return {
                "group_type": group_type,
                "policy": policy,
                "scenario_family": family,

                "episodes": len(d),

                "task_success_rate": (
                    d["task_success"].mean()
                    if len(d)
                    else 0.0
                ),

                "appropriate_terminal_rate": (
                    d["appropriate_terminal"].mean()
                    if len(d)
                    else 0.0
                ),

                "first_action_accuracy": (
                    d["first_action_correct"].mean()
                    if len(d)
                    else 0.0
                ),

                "mean_action_accuracy": (
                    d["mean_action_accuracy"].mean()
                    if len(d)
                    else 0.0
                ),

                "mean_steps": (
                    d["steps"].mean()
                    if len(d)
                    else 0.0
                ),

                "mean_decision_latency_us": (
                    d["mean_decision_latency_us"].mean()
                    if len(d)
                    else 0.0
                ),

                "execution_failures": int(
                    d["execution_failures"].sum()
                    if len(d)
                    else 0
                ),
            }

        rows.append(
            make_row(
                "POLICY",
                "OVERALL",
                valid,
            )
        )

        for family in sorted(
            valid["scenario_family"].unique()
        ):
            rows.append(
                make_row(
                    "POLICY_FAMILY",
                    family,
                    valid[
                        valid["scenario_family"] == family
                    ],
                )
            )

    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=90,
        help="Fresh randomized episodes shared across policies.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    for required in [
        ENV_PATH,
        GEN_PATH,
        DT_MODEL_PATH,
        XGB_MODEL_PATH,
    ]:
        if not required.exists():
            raise FileNotFoundError(
                f"Required file not found:\n  {required}"
            )

    env = load_module(
        "mir250_full8_env_eval",
        ENV_PATH,
    )

    gen = load_module(
        "mir250_full8_generator_eval",
        GEN_PATH,
    )

    dt_bundle = joblib.load(
        DT_MODEL_PATH
    )

    xgb_bundle = joblib.load(
        XGB_MODEL_PATH
    )

    scenarios = list(
        env.SCENARIOS
    )

    # One deterministic fresh seed per episode.
    master_rng = random.Random(
        args.seed
    )

    episode_specs = []

    for i in range(args.episodes):
        episode_specs.append({
            "episode_number": i + 1,
            "scenario": scenarios[
                i % len(scenarios)
            ],
            "episode_seed": master_rng.randrange(
                1,
                2_000_000_000,
            ),
        })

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
        * len(episode_specs)
    )

    run_no = 0
    start = time.perf_counter()

    print()
    print("=" * 112)
    print("FULL 8-ACTION CLOSED-LOOP POLICY EVALUATION IN DYNAMIC PYBULLET")
    print("=" * 112)
    print(f"Fresh episodes: {args.episodes}")
    print(f"Seed: {args.seed}")
    print("Policies: RULE, DecisionTree, XGBoost")
    print()

    try:
        for policy in policies:
            print(
                f"Running {policy}..."
            )

            for spec in episode_specs:
                run_no += 1

                ep, steps = run_episode(
                    env=env,
                    gen=gen,
                    policy_name=policy,
                    episode_number=spec["episode_number"],
                    scenario=spec["scenario"],
                    episode_seed=spec["episode_seed"],
                    dt_bundle=dt_bundle,
                    xgb_bundle=xgb_bundle,
                    max_steps=args.max_steps,
                )

                episode_rows.append(ep)
                step_rows.extend(steps)

                if (
                    run_no % 50 == 0
                    or run_no == 1
                    or run_no == total_runs
                ):
                    completed = pd.DataFrame(
                        episode_rows
                    )

                    valid = completed[
                        completed["valid_initial_state"] == 1
                    ]

                    appropriate = (
                        valid["appropriate_terminal"].mean()
                        if len(valid)
                        else 0.0
                    )

                    print(
                        f"[{run_no:>4}/{total_runs}] "
                        f"appropriate_terminal_so_far="
                        f"{appropriate * 100:.1f}% | "
                        f"elapsed={time.perf_counter()-start:.1f}s"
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
    print("=" * 112)
    print("FULL-8 DYNAMIC CLOSED-LOOP RESULTS")
    print("=" * 112)

    overall = summary_df[
        summary_df["group_type"]
        == "POLICY"
    ]

    for _, r in overall.iterrows():
        print(
            f"{r['policy']:<13} | "
            f"task_success={r['task_success_rate'] * 100:6.2f}% | "
            f"appropriate_terminal={r['appropriate_terminal_rate'] * 100:6.2f}% | "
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
