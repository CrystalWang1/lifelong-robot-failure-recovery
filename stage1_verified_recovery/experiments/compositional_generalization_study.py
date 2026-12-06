r"""
experiments/compositional_generalization_study.py

Held-out compositional generalization study for MiR250 + UR5 recovery.

Core design
-----------
TRAIN ONLY on atomic / single-dominant-failure states covering all 8 actions.
TEST ONLY on compound failure combinations that are never used for training.

This asks a harder question than ordinary held-out rows:
    Can a learned state->action policy infer the expert recovery PRIORITY
    when multiple failures occur together, even though training contained
    only atomic failure states?

Models:
    RULE oracle
    Decision Tree
    XGBoost

Atomic training families (8):
    PATH_BLOCKED_ONLY                  -> REPLAN_BASE_PATH
    ARM_UNREACHABLE_ONLY              -> MOVE_BASE_TO_MANIPULATION_POSE
    BASE_POSE_ERROR_ONLY              -> CORRECT_BASE_POSE
    OBJECT_MOVED_ONLY                 -> REPLAN_ARM_TO_OBSERVED_OBJECT
    IK_FAILURE_ONLY                   -> RETRY_ARM_IK
    TRANSIENT_MOTION_BLOCK_ONLY       -> RETRY_MOTION
    PERCEPTION_UNCERTAIN_ONLY         -> SEARCH_AND_REOBSERVE
    PERSISTENT_BLOCK_ONLY             -> ABORT_SAFE

Held-out compound test families (7):
    PATH_BLOCKED_PLUS_OBJECT_MOVED
    BASE_POSE_ERROR_PLUS_OBJECT_MOVED
    ARM_UNREACHABLE_PLUS_OBJECT_MOVED
    IK_FAILURE_PLUS_OBJECT_MOVED
    PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED
    PATH_BLOCKED_PLUS_ARM_UNREACHABLE
    PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED

Recommended pilot:
    py experiments\\compositional_generalization_study.py --train-per-family 40 --test-per-family 10 --seed 2027

Main run:
    py experiments\\compositional_generalization_study.py --train-per-family 100 --test-per-family 100 --seed 2027

Outputs:
    data/compositional_atomic_training.csv
    results/compositional_generalization_summary.csv
    results/compositional_generalization_episodes.csv
    results/compositional_generalization_steps.csv
    results/compositional_generalization_initial_predictions.csv
    results/compositional_decision_tree_rules.txt
    models/decision_tree_compositional_atomic.joblib
    models/xgboost_compositional_atomic.joblib
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
import pybullet as p
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"

TRAIN_PATH = DATA_DIR / "compositional_atomic_training.csv"
SUMMARY_PATH = RESULTS_DIR / "compositional_generalization_summary.csv"
EPISODES_PATH = RESULTS_DIR / "compositional_generalization_episodes.csv"
STEPS_PATH = RESULTS_DIR / "compositional_generalization_steps.csv"
INITIAL_PRED_PATH = RESULTS_DIR / "compositional_generalization_initial_predictions.csv"
RULES_PATH = RESULTS_DIR / "compositional_decision_tree_rules.txt"
DT_MODEL_PATH = MODELS_DIR / "decision_tree_compositional_atomic.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_compositional_atomic.joblib"

FEATURES = [
    "base_at_pose",
    "base_xy_error_m",
    "base_yaw_error_deg",
    "path_blocked",
    "alternate_path_available",
    "object_detected",
    "perception_confident",
    "object_displaced",
    "object_displacement_m",
    "arm_reachable",
    "ik_feasible",
    "motion_blocked",
    "motion_blocked_transient",
    "motion_blocked_persistent",
    "retry_remaining",
]

ATOMIC_FAMILIES = {
    "PATH_BLOCKED_ONLY": "REPLAN_BASE_PATH",
    "ARM_UNREACHABLE_ONLY": "MOVE_BASE_TO_MANIPULATION_POSE",
    "BASE_POSE_ERROR_ONLY": "CORRECT_BASE_POSE",
    "OBJECT_MOVED_ONLY": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "IK_FAILURE_ONLY": "RETRY_ARM_IK",
    "TRANSIENT_MOTION_BLOCK_ONLY": "RETRY_MOTION",
    "PERCEPTION_UNCERTAIN_ONLY": "SEARCH_AND_REOBSERVE",
    "PERSISTENT_BLOCK_ONLY": "ABORT_SAFE",
}

COMPOUND_FAMILIES = [
    "PATH_BLOCKED_PLUS_OBJECT_MOVED",
    "BASE_POSE_ERROR_PLUS_OBJECT_MOVED",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
    "IK_FAILURE_PLUS_OBJECT_MOVED",
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
]

EXPECTED_COMPOUND_INITIAL_ACTION = {
    "PATH_BLOCKED_PLUS_OBJECT_MOVED": "REPLAN_BASE_PATH",
    "BASE_POSE_ERROR_PLUS_OBJECT_MOVED": "CORRECT_BASE_POSE",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED": "MOVE_BASE_TO_MANIPULATION_POSE",
    "IK_FAILURE_PLUS_OBJECT_MOVED": "RETRY_ARM_IK",
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED": "SEARCH_AND_REOBSERVE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE": "REPLAN_BASE_PATH",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED": "REPLAN_BASE_PATH",
}


def load_env():
    if not ENV_PATH.exists():
        raise FileNotFoundError(f"Required environment not found:\n  {ENV_PATH}")
    spec = importlib.util.spec_from_file_location("mir250_comp_env", ENV_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mir250_comp_env"] = module
    spec.loader.exec_module(module)
    return module


def state_row(s):
    return {
        "base_at_pose": int(s.base_at_pose),
        "base_xy_error_m": float(s.base_xy_error_m),
        "base_yaw_error_deg": float(s.base_yaw_error_deg),
        "path_blocked": int(s.path_blocked),
        "alternate_path_available": int(s.alternate_path_available),
        "object_detected": int(s.object_detected),
        "perception_confident": int(s.perception_confident),
        "object_displaced": int(s.object_displaced),
        "object_displacement_m": float(s.object_displacement_m),
        "arm_reachable": int(s.arm_reachable),
        "ik_feasible": int(s.ik_feasible),
        "motion_blocked": int(s.motion_blocked),
        "motion_blocked_transient": int(s.motion_blocked_transient),
        "motion_blocked_persistent": int(s.motion_blocked_persistent),
        "retry_remaining": int(s.retry_remaining),
    }


def state_frame(s, features):
    row = state_row(s)
    return pd.DataFrame([[row[f] for f in features]], columns=features)


def reset_object(world, xyz):
    p.resetBasePositionAndOrientation(world.object_id, xyz, [0, 0, 0, 1])
    p.stepSimulation()


def reset_obstacle(world, xyz):
    if world.obstacle_id is None:
        return
    p.resetBasePositionAndOrientation(world.obstacle_id, xyz, [0, 0, 0, 1])
    p.stepSimulation()


def near_object(rng):
    return (
        rng.uniform(0.99, 1.09),
        rng.uniform(0.09, 0.19),
        rng.uniform(0.49, 0.55),
    )


def displaced_near_object(expected, rng):
    return (
        expected[0] + rng.uniform(-0.035, 0.045),
        expected[1] + rng.uniform(0.09, 0.17),
        expected[2] + rng.uniform(-0.010, 0.010),
    )


def far_object(rng):
    return (
        rng.uniform(1.43, 1.58),
        rng.uniform(0.27, 0.41),
        rng.uniform(0.49, 0.55),
    )


def base_near_goal(env, rng):
    return (
        env.BASE_GOAL[0] + rng.uniform(-0.012, 0.012),
        env.BASE_GOAL[1] + rng.uniform(-0.012, 0.012),
        env.BASE_GOAL[2],
    )


def base_error_pose(env, rng):
    return (
        env.BASE_GOAL[0] + rng.choice([-1, 1]) * rng.uniform(0.10, 0.18),
        env.BASE_GOAL[1] + rng.choice([-1, 1]) * rng.uniform(0.07, 0.13),
        env.BASE_GOAL[2],
    )


def obstacle_pose(rng):
    return (
        rng.uniform(0.31, 0.43),
        rng.uniform(-0.02, 0.02),
        0.22,
    )


def clean_flags(world):
    world.retry_remaining = 1
    world.perception_confident = True
    world.object_detected = True
    world.transient_block = False
    world.persistent_block = False
    world.forced_ik_failure = False
    world.last_replan_waypoint = None


def setup_atomic(env, family, rng):
    """Create an atomic state whose oracle action is exactly one of the 8 actions."""
    expected = near_object(rng)

    if family == "PATH_BLOCKED_ONLY":
        world = env.make_world("PATH_BLOCKED_PLUS_OBJECT_MOVED")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, expected)
        reset_obstacle(world, obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False
        world.active_route_goal = world.base_goal_xyz

    elif family == "ARM_UNREACHABLE_ONLY":
        world = env.make_world("ARM_UNREACHABLE_PLUS_OBJECT_MOVED")
        clean_flags(world)
        actual = far_object(rng)
        world.expected_object_xyz = actual
        reset_object(world, actual)
        env.move_robot_rigid(world, base_near_goal(env, rng))
        world.navigation_complete = True
        world.base_goal_xyz = tuple(p.getBasePositionAndOrientation(world.base_id)[0])
        world.active_route_goal = world.base_goal_xyz

    elif family == "BASE_POSE_ERROR_ONLY":
        world = env.make_world("BASE_POSE_ERROR")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, expected)
        env.move_robot_rigid(
            world,
            base_error_pose(env, rng),
            yaw=math.radians(rng.choice([-1, 1]) * rng.uniform(8.0, 15.0)),
        )
        world.navigation_complete = True
        world.active_route_goal = world.base_goal_xyz

    elif family == "OBJECT_MOVED_ONLY":
        world = env.make_world("OBJECT_MOVED")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, displaced_near_object(expected, rng))
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True

    elif family == "IK_FAILURE_ONLY":
        world = env.make_world("IK_FAILURE")
        clean_flags(world)
        actual = near_object(rng)
        world.expected_object_xyz = actual
        reset_object(world, actual)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.forced_ik_failure = True
        world.retry_remaining = rng.choice([1, 2])

    elif family == "TRANSIENT_MOTION_BLOCK_ONLY":
        world = env.make_world("TRANSIENT_MOTION_BLOCK")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, expected)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.transient_block = True
        world.retry_remaining = rng.choice([1, 2])

    elif family == "PERCEPTION_UNCERTAIN_ONLY":
        world = env.make_world("PERCEPTION_UNCERTAIN")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, expected)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.object_detected = rng.choice([False, False, True])
        world.perception_confident = False

    elif family == "PERSISTENT_BLOCK_ONLY":
        world = env.make_world("PERSISTENT_BLOCK_NO_ALTERNATIVE")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, expected)
        reset_obstacle(world, obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False
        world.persistent_block = True
        world.retry_remaining = 0
        world.active_route_goal = world.base_goal_xyz

    else:
        raise ValueError(family)

    p.stepSimulation()
    return world


def setup_compound(env, family, rng):
    expected = near_object(rng)

    if family == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        world = env.make_world("PATH_BLOCKED_PLUS_OBJECT_MOVED")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, displaced_near_object(expected, rng))
        reset_obstacle(world, obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False

    elif family == "BASE_POSE_ERROR_PLUS_OBJECT_MOVED":
        world = env.make_world("BASE_POSE_ERROR")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, displaced_near_object(expected, rng))
        env.move_robot_rigid(
            world,
            base_error_pose(env, rng),
            yaw=math.radians(rng.choice([-1, 1]) * rng.uniform(8.0, 15.0)),
        )
        world.navigation_complete = True

    elif family == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        world = env.make_world("ARM_UNREACHABLE_PLUS_OBJECT_MOVED")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, far_object(rng))
        env.move_robot_rigid(world, base_near_goal(env, rng))
        world.navigation_complete = True
        world.base_goal_xyz = tuple(p.getBasePositionAndOrientation(world.base_id)[0])
        world.active_route_goal = world.base_goal_xyz

    elif family == "IK_FAILURE_PLUS_OBJECT_MOVED":
        world = env.make_world("IK_FAILURE")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, displaced_near_object(expected, rng))
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.forced_ik_failure = True
        world.retry_remaining = rng.choice([1, 2])

    elif family == "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED":
        world = env.make_world("PERCEPTION_UNCERTAIN")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, displaced_near_object(expected, rng))
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.object_detected = rng.choice([False, False, True])
        world.perception_confident = False

    elif family == "PATH_BLOCKED_PLUS_ARM_UNREACHABLE":
        world = env.make_world("TRIPLE_FAILURE_NAV_ARM_OBJECT")
        clean_flags(world)
        actual = far_object(rng)
        world.expected_object_xyz = actual
        reset_object(world, actual)
        reset_obstacle(world, obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False

    elif family == "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        world = env.make_world("TRIPLE_FAILURE_NAV_ARM_OBJECT")
        clean_flags(world)
        world.expected_object_xyz = expected
        reset_object(world, far_object(rng))
        reset_obstacle(world, obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False

    else:
        raise ValueError(family)

    world.active_route_goal = world.base_goal_xyz
    p.stepSimulation()
    return world


def validated_atomic_example(env, family, seed):
    """Generate one atomic state and physically validate its expert action."""
    rng = random.Random(seed)
    expected_action = ATOMIC_FAMILIES[family]

    for _ in range(40):
        world = setup_atomic(env, family, rng)
        s = env.observe_state(world)
        oracle = env.choose_action(s)

        if oracle != expected_action:
            continue

        # Keep pre-action state; validate action physically when it is executable.
        if oracle == "ABORT_SAFE":
            valid = True
        else:
            try:
                valid = bool(env.execute_action(world, oracle, headless=True))
            except Exception:
                valid = False

        if valid:
            row = state_row(s)
            row.update({
                "training_family": family,
                "recovery_action": oracle,
                "label_source": "RULE",
                "physics_validated": 1,
                "composition_role": "ATOMIC_TRAIN_ONLY",
            })
            return row

    raise RuntimeError(f"Could not generate validated atomic sample for {family}")


def train_models(train_df, seed):
    X = train_df[FEATURES]
    y = train_df["recovery_action"]
    labels = sorted(y.unique())

    dt = DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=seed,
    )
    dt.fit(X, y)

    label_to_int = {label: i for i, label in enumerate(labels)}
    int_to_label = {i: label for label, i in label_to_int.items()}

    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(labels),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X, y.map(label_to_int))

    joblib.dump(
        {"model": dt, "features": FEATURES, "labels": labels},
        DT_MODEL_PATH,
    )
    joblib.dump(
        {
            "model": xgb,
            "features": FEATURES,
            "labels": labels,
            "label_to_int": label_to_int,
            "int_to_label": int_to_label,
        },
        XGB_MODEL_PATH,
    )

    RULES_PATH.write_text(
        export_text(dt, feature_names=FEATURES),
        encoding="utf-8",
    )

    return dt, xgb, int_to_label


def predict(policy, s, env, dt, xgb, int_to_label):
    t0 = time.perf_counter()

    if policy == "RULE":
        action = env.choose_action(s)
    elif policy == "DecisionTree":
        action = str(dt.predict(state_frame(s, FEATURES))[0])
    elif policy == "XGBoost":
        pred = int(xgb.predict(state_frame(s, FEATURES))[0])
        action = str(int_to_label[pred])
    else:
        raise ValueError(policy)

    return action, time.perf_counter() - t0


def run_compound_episode(
    env, policy, family, episode_id, episode_seed,
    dt, xgb, int_to_label, max_steps,
):
    rng = random.Random(episode_seed)

    # Regenerate until the intended compound priority is truly present.
    world = None
    initial = None
    for _ in range(40):
        world = setup_compound(env, family, rng)
        initial = env.observe_state(world)
        if env.choose_action(initial) == EXPECTED_COMPOUND_INITIAL_ACTION[family]:
            break
    else:
        raise RuntimeError(f"Could not generate valid compound state: {family}")

    rows = []
    sequence = []
    first_correct = 0
    correct_count = 0
    safe_abort = False
    execution_failures = 0
    total_decision = 0.0

    for step in range(1, max_steps + 1):
        s = env.observe_state(world)
        if env.task_complete(s):
            break

        oracle = env.choose_action(s)
        action, latency = predict(policy, s, env, dt, xgb, int_to_label)
        total_decision += latency
        sequence.append(action)

        correct = int(action == oracle)
        correct_count += correct
        if step == 1:
            first_correct = correct

        before_failures = "|".join(env.active_failures(s))

        if action == "ABORT_SAFE":
            safe_abort = True
            rows.append({
                "episode_id": episode_id,
                "policy": policy,
                "compound_family": family,
                "step": step,
                "oracle_action": oracle,
                "chosen_action": action,
                "action_correct": correct,
                "decision_latency_s": latency,
                "execution_success": 1,
                "before_failures": before_failures,
                "after_failures": before_failures,
            })
            break

        if action == "CONTINUE":
            break

        try:
            execution_success = bool(env.execute_action(world, action, headless=True))
        except Exception:
            execution_success = False

        if not execution_success:
            execution_failures += 1

        nxt = env.observe_state(world)
        rows.append({
            "episode_id": episode_id,
            "policy": policy,
            "compound_family": family,
            "step": step,
            "oracle_action": oracle,
            "chosen_action": action,
            "action_correct": correct,
            "decision_latency_s": latency,
            "execution_success": int(execution_success),
            "before_failures": before_failures,
            "after_failures": "|".join(env.active_failures(nxt)),
        })

        if not execution_success:
            break

    final = env.observe_state(world)
    success = int(env.task_complete(final))
    n_steps = len(rows)

    episode = {
        "episode_id": episode_id,
        "policy": policy,
        "compound_family": family,
        "episode_seed": episode_seed,
        "task_success": success,
        "safe_abort": int(safe_abort),
        "first_action_correct": first_correct,
        "action_accuracy": correct_count / max(1, n_steps),
        "steps": n_steps,
        "execution_failures": execution_failures,
        "mean_decision_latency_us": total_decision / max(1, n_steps) * 1e6,
        "action_sequence": " -> ".join(sequence),
        "initial_oracle": EXPECTED_COMPOUND_INITIAL_ACTION[family],
        "initial_failures": "|".join(env.active_failures(initial)),
        "final_failures": "|".join(env.active_failures(final)),
    }

    initial_pred = {
        "episode_id": episode_id,
        "policy": policy,
        "compound_family": family,
        "true_priority_action": EXPECTED_COMPOUND_INITIAL_ACTION[family],
        "predicted_action": sequence[0] if sequence else "",
        "correct": first_correct,
        **state_row(initial),
    }

    return episode, rows, initial_pred


def summarize(episodes):
    df = pd.DataFrame(episodes)
    rows = []

    for policy in ["RULE", "DecisionTree", "XGBoost"]:
        pdx = df[df["policy"] == policy]

        def add(scope, family, d):
            rows.append({
                "scope": scope,
                "policy": policy,
                "compound_family": family,
                "episodes": len(d),
                "task_success_rate": d["task_success"].mean() if len(d) else 0.0,
                "first_action_accuracy": d["first_action_correct"].mean() if len(d) else 0.0,
                "mean_action_accuracy": d["action_accuracy"].mean() if len(d) else 0.0,
                "mean_steps": d["steps"].mean() if len(d) else 0.0,
                "execution_failures": int(d["execution_failures"].sum()) if len(d) else 0,
                "mean_decision_latency_us": d["mean_decision_latency_us"].mean() if len(d) else 0.0,
            })

        add("OVERALL", "ALL_COMPOUNDS", pdx)
        for family in COMPOUND_FAMILIES:
            add("FAMILY", family, pdx[pdx["compound_family"] == family])

    return pd.DataFrame(rows)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-family", type=int, default=100)
    ap.add_argument("--test-per-family", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    env = load_env()

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not connect to PyBullet DIRECT mode")

    print()
    print("=" * 116)
    print("HELD-OUT COMPOSITIONAL FAILURE GENERALIZATION STUDY")
    print("=" * 116)
    print(f"Atomic training states: {args.train_per_family} x {len(ATOMIC_FAMILIES)} = {args.train_per_family * len(ATOMIC_FAMILIES)}")
    print(f"Compound test episodes per policy: {args.test_per_family} x {len(COMPOUND_FAMILIES)} = {args.test_per_family * len(COMPOUND_FAMILIES)}")
    print(f"Seed: {args.seed}")
    print("Training compounds included: NONE")
    print()

    try:
        # ------------------------------------------------------------------
        # 1. Generate atomic-only training data
        # ------------------------------------------------------------------
        train_rows = []
        seed_rng = random.Random(args.seed)

        for family in ATOMIC_FAMILIES:
            for i in range(args.train_per_family):
                sample_seed = seed_rng.randrange(1, 2_000_000_000)
                row = validated_atomic_example(env, family, sample_seed)
                row["sample_id"] = f"{family}_{i+1:04d}"
                train_rows.append(row)

        train_df = pd.DataFrame(train_rows)
        train_df.to_csv(TRAIN_PATH, index=False)

        print("Atomic training action distribution:")
        print(train_df["recovery_action"].value_counts().to_string())
        print()

        dt, xgb, int_to_label = train_models(train_df, args.seed)

        # Training fit is reported only as a sanity check, not as generalization.
        dt_train = dt.predict(train_df[FEATURES])
        xgb_train_int = xgb.predict(train_df[FEATURES])
        xgb_train = [int_to_label[int(v)] for v in xgb_train_int]
        print(
            f"Atomic training fit | DecisionTree={accuracy_score(train_df['recovery_action'], dt_train)*100:.2f}% | "
            f"XGBoost={accuracy_score(train_df['recovery_action'], xgb_train)*100:.2f}%"
        )
        print()

        # ------------------------------------------------------------------
        # 2. Fresh compound-only closed-loop testing
        # ------------------------------------------------------------------
        episode_specs = []
        test_rng = random.Random(args.seed + 1000003)
        ep_no = 0

        for family in COMPOUND_FAMILIES:
            for _ in range(args.test_per_family):
                ep_no += 1
                episode_specs.append({
                    "episode_id": f"COMP_{ep_no:05d}",
                    "family": family,
                    "seed": test_rng.randrange(1, 2_000_000_000),
                })

        episode_rows = []
        step_rows = []
        initial_rows = []
        total = len(episode_specs) * 3
        done = 0
        start = time.perf_counter()

        for policy in ["RULE", "DecisionTree", "XGBoost"]:
            print(f"Running compound closed-loop test: {policy}...")
            for spec in episode_specs:
                done += 1
                ep, steps, init = run_compound_episode(
                    env=env,
                    policy=policy,
                    family=spec["family"],
                    episode_id=spec["episode_id"],
                    episode_seed=spec["seed"],
                    dt=dt,
                    xgb=xgb,
                    int_to_label=int_to_label,
                    max_steps=args.max_steps,
                )
                episode_rows.append(ep)
                step_rows.extend(steps)
                initial_rows.append(init)

                if done % 100 == 0 or done == 1 or done == total:
                    print(f"  [{done:>4}/{total}] elapsed={time.perf_counter()-start:.1f}s")

    finally:
        p.disconnect()

    episodes_df = pd.DataFrame(episode_rows)
    steps_df = pd.DataFrame(step_rows)
    initial_df = pd.DataFrame(initial_rows)
    summary_df = summarize(episode_rows)

    episodes_df.to_csv(EPISODES_PATH, index=False)
    steps_df.to_csv(STEPS_PATH, index=False)
    initial_df.to_csv(INITIAL_PRED_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    print()
    print("=" * 116)
    print("COMPOSITIONAL GENERALIZATION RESULTS — COMPOUND FAILURES NEVER SEEN IN TRAINING")
    print("=" * 116)

    overall = summary_df[summary_df["scope"] == "OVERALL"]
    for _, r in overall.iterrows():
        print(
            f"{r['policy']:<13} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"first_action={r['first_action_accuracy']*100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy']*100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"decision={r['mean_decision_latency_us']:.2f} us | "
            f"execution_failures={int(r['execution_failures'])}"
        )

    print()
    print("First-action accuracy by unseen compound family:")
    family_rows = summary_df[summary_df["scope"] == "FAMILY"]
    pivot = family_rows.pivot(
        index="compound_family",
        columns="policy",
        values="first_action_accuracy",
    ) * 100.0
    print(pivot.round(2).to_string())

    print()
    print("Scientific interpretation:")
    print("  Training used ONLY atomic failure states.")
    print("  Every compound test family was held out from training by design.")
    print("  First-action accuracy tests whether the learned model inferred recovery priority under composition.")
    print("  Closed-loop task success tests whether any initial error propagated through physical recovery execution.")

    print()
    print("Saved:")
    print(f"  {TRAIN_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {INITIAL_PRED_PATH}")
    print(f"  {RULES_PATH}")
    print(f"  {DT_MODEL_PATH}")
    print(f"  {XGB_MODEL_PATH}")
    print()


if __name__ == "__main__":
    main()
