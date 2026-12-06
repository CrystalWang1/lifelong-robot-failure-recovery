r"""
experiments/generate_dynamic_pybullet_recovery_dataset_full8.py

Generate a dynamically validated supervised dataset covering the FULL
8-action recovery vocabulary:

    CORRECT_BASE_POSE
    REPLAN_BASE_PATH
    MOVE_BASE_TO_MANIPULATION_POSE
    REPLAN_ARM_TO_OBSERVED_OBJECT
    RETRY_ARM_IK
    RETRY_MOTION
    SEARCH_AND_REOBSERVE
    ABORT_SAFE

Environment:
    experiments/mir250_ur5_dynamic_pybullet_recovery_v4_full8.py

Recommended pilot:
    py experiments\generate_dynamic_pybullet_recovery_dataset_full8.py --episodes 90 --seed 42

Scale-up after pilot:
    py experiments\generate_dynamic_pybullet_recovery_dataset_full8.py --episodes 900 --seed 42

Outputs:
    data/mir250_ur5_dynamic_full8_transitions.csv
    data/mir250_ur5_dynamic_full8_episodes.csv
    data/mir250_ur5_dynamic_full8_supervised_validated.csv
    data/mir250_ur5_dynamic_full8_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"

TRANSITIONS_PATH = DATA_DIR / "mir250_ur5_dynamic_full8_transitions.csv"
EPISODES_PATH = DATA_DIR / "mir250_ur5_dynamic_full8_episodes.csv"
SUPERVISED_PATH = DATA_DIR / "mir250_ur5_dynamic_full8_supervised_validated.csv"
SUMMARY_PATH = DATA_DIR / "mir250_ur5_dynamic_full8_summary.csv"

EXPECTED_INITIAL_ACTION = {
    "PATH_BLOCKED_PLUS_OBJECT_MOVED": "REPLAN_BASE_PATH",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED": "MOVE_BASE_TO_MANIPULATION_POSE",
    "BASE_POSE_ERROR": "CORRECT_BASE_POSE",
    "IK_FAILURE": "RETRY_ARM_IK",
    "TRANSIENT_MOTION_BLOCK": "RETRY_MOTION",
    "PERCEPTION_UNCERTAIN": "SEARCH_AND_REOBSERVE",
    "PERSISTENT_BLOCK_NO_ALTERNATIVE": "ABORT_SAFE",
    "OBJECT_MOVED": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRIPLE_FAILURE_NAV_ARM_OBJECT": "REPLAN_BASE_PATH",
}

ALL_ACTIONS = [
    "CORRECT_BASE_POSE",
    "REPLAN_BASE_PATH",
    "MOVE_BASE_TO_MANIPULATION_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
    "SEARCH_AND_REOBSERVE",
    "ABORT_SAFE",
]


def load_environment():
    if not ENV_PATH.exists():
        raise FileNotFoundError(
            f"\nRequired environment file not found:\n  {ENV_PATH}\n"
        )
    spec = importlib.util.spec_from_file_location("mir250_full8_env", ENV_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mir250_full8_env"] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def flatten_state(prefix, s):
    return {
        f"{prefix}_base_at_pose": int(s.base_at_pose),
        f"{prefix}_base_xy_error_m": round(float(s.base_xy_error_m), 6),
        f"{prefix}_base_yaw_error_deg": round(float(s.base_yaw_error_deg), 6),
        f"{prefix}_path_blocked": int(s.path_blocked),
        f"{prefix}_alternate_path_available": int(s.alternate_path_available),
        f"{prefix}_object_detected": int(s.object_detected),
        f"{prefix}_perception_confident": int(s.perception_confident),
        f"{prefix}_object_displaced": int(s.object_displaced),
        f"{prefix}_object_displacement_m": round(float(s.object_displacement_m), 6),
        f"{prefix}_arm_reachable": int(s.arm_reachable),
        f"{prefix}_ik_feasible": int(s.ik_feasible),
        f"{prefix}_motion_blocked": int(s.motion_blocked),
        f"{prefix}_motion_blocked_transient": int(s.motion_blocked_transient),
        f"{prefix}_motion_blocked_persistent": int(s.motion_blocked_persistent),
        f"{prefix}_retry_remaining": int(s.retry_remaining),
    }


def reset_object(world, xyz):
    p.resetBasePositionAndOrientation(
        world.object_id, xyz, [0.0, 0.0, 0.0, 1.0]
    )
    p.stepSimulation()


def reset_obstacle(world, xyz):
    if world.obstacle_id is None:
        return
    p.resetBasePositionAndOrientation(
        world.obstacle_id, xyz, [0.0, 0.0, 0.0, 1.0]
    )
    p.stepSimulation()


def random_near_object(rng):
    return (
        rng.uniform(1.00, 1.09),
        rng.uniform(0.10, 0.19),
        rng.uniform(0.49, 0.55),
    )


def randomize_episode(env, world, scenario, rng):
    """
    Randomize continuous geometry/conditions while preserving the intended
    initial recovery action.
    """
    expected = random_near_object(rng)
    world.expected_object_xyz = expected
    world.retry_remaining = rng.choice([1, 1, 2])
    world.forced_ik_failure = False
    world.transient_block = False
    world.persistent_block = False
    world.object_detected = True
    world.perception_confident = True

    # Reset base goal for each freshly-created world.
    world.base_goal_xyz = env.BASE_GOAL
    world.active_route_goal = world.base_goal_xyz

    if scenario == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        actual = (
            expected[0] + rng.uniform(-0.04, 0.05),
            expected[1] + rng.uniform(0.10, 0.19),
            expected[2] + rng.uniform(-0.012, 0.012),
        )
        reset_object(world, actual)
        reset_obstacle(
            world,
            (rng.uniform(0.31, 0.44), rng.uniform(-0.025, 0.025), 0.22),
        )
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False

    elif scenario == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        actual = (
            rng.uniform(1.42, 1.58),
            rng.uniform(0.26, 0.41),
            rng.uniform(0.49, 0.55),
        )
        reset_object(world, actual)
        env.move_robot_rigid(
            world,
            (
                env.BASE_GOAL[0] + rng.uniform(-0.015, 0.015),
                env.BASE_GOAL[1] + rng.uniform(-0.015, 0.015),
                env.BASE_GOAL[2],
            ),
        )
        world.navigation_complete = True

    elif scenario == "BASE_POSE_ERROR":
        reset_object(world, expected)
        env.move_robot_rigid(
            world,
            (
                env.BASE_GOAL[0] + rng.choice([-1, 1]) * rng.uniform(0.09, 0.18),
                env.BASE_GOAL[1] + rng.choice([-1, 1]) * rng.uniform(0.07, 0.14),
                env.BASE_GOAL[2],
            ),
            yaw=math.radians(rng.choice([-1, 1]) * rng.uniform(8.0, 16.0)),
        )
        world.navigation_complete = True

    elif scenario == "IK_FAILURE":
        # Keep target physically reachable, but inject a failed first IK attempt.
        reset_object(
            world,
            (
                rng.uniform(0.98, 1.10),
                rng.uniform(0.08, 0.20),
                rng.uniform(0.49, 0.55),
            ),
        )
        world.expected_object_xyz = tuple(
            p.getBasePositionAndOrientation(world.object_id)[0]
        )
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.forced_ik_failure = True
        world.retry_remaining = rng.choice([1, 2])

    elif scenario == "TRANSIENT_MOTION_BLOCK":
        reset_object(world, expected)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.transient_block = True
        world.retry_remaining = rng.choice([1, 2])

    elif scenario == "PERCEPTION_UNCERTAIN":
        reset_object(world, expected)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True
        world.object_detected = rng.choice([False, False, True])
        world.perception_confident = False

    elif scenario == "PERSISTENT_BLOCK_NO_ALTERNATIVE":
        reset_object(world, expected)
        reset_obstacle(
            world,
            (rng.uniform(0.31, 0.44), rng.uniform(-0.025, 0.025), 0.22),
        )
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False
        world.persistent_block = True
        world.retry_remaining = 0

    elif scenario == "OBJECT_MOVED":
        actual = (
            expected[0] + rng.uniform(-0.04, 0.05),
            expected[1] + rng.uniform(0.08, 0.17),
            expected[2] + rng.uniform(-0.012, 0.012),
        )
        reset_object(world, actual)
        env.move_robot_rigid(world, env.BASE_GOAL)
        world.navigation_complete = True

    elif scenario == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        actual = (
            rng.uniform(1.43, 1.60),
            rng.uniform(0.27, 0.43),
            rng.uniform(0.49, 0.55),
        )
        reset_object(world, actual)
        reset_obstacle(
            world,
            (rng.uniform(0.31, 0.44), rng.uniform(-0.025, 0.025), 0.22),
        )
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False

    else:
        raise ValueError(scenario)

    p.stepSimulation()


def valid_initial_state(env, scenario, state):
    return env.choose_action(state) == EXPECTED_INITIAL_ACTION[scenario]


def run_episode(env, episode_id, scenario, rng, max_steps):
    world = None
    initial_state = None

    for generation_attempt in range(1, 31):
        world = env.make_world(scenario)
        randomize_episode(env, world, scenario, rng)
        initial_state = env.observe_state(world)
        if valid_initial_state(env, scenario, initial_state):
            break
    else:
        raise RuntimeError(
            f"Could not generate valid initial state for {scenario}. "
            f"Last failures={env.active_failures(initial_state)} "
            f"oracle={env.choose_action(initial_state)}"
        )

    initial_failures = "|".join(env.active_failures(initial_state))
    transitions = []
    sequence = []
    total_decision = 0.0
    total_execution = 0.0
    safe_abort = False

    for step in range(1, max_steps + 1):
        before = env.observe_state(world)

        if env.task_complete(before):
            break

        t0 = time.perf_counter()
        action = env.choose_action(before)
        decision_latency = time.perf_counter() - t0
        total_decision += decision_latency
        sequence.append(action)

        before_failures = "|".join(env.active_failures(before))

        if action == "CONTINUE":
            break

        if action == "ABORT_SAFE":
            safe_abort = True
            after = env.observe_state(world)
            row = {
                "episode_id": episode_id,
                "scenario_family": scenario,
                "step": step,
                "action": action,
                "policy": "RULE",
                "execution_success": 1,
                "transition_validated": 1,
                "decision_latency_s": round(decision_latency, 8),
                "execution_latency_s": 0.0,
                "before_failures": before_failures,
                "after_failures": "|".join(env.active_failures(after)),
            }
            row.update(flatten_state("s", before))
            row.update(flatten_state("next", after))
            transitions.append(row)
            break

        t1 = time.perf_counter()
        execution_success = bool(
            env.execute_action(world, action, headless=True)
        )
        execution_latency = time.perf_counter() - t1
        total_execution += execution_latency

        after = env.observe_state(world)

        transition_validated = int(
            execution_success
            and (
                env.task_complete(after)
                or env.active_failures(after) != env.active_failures(before)
                or env.choose_action(after) != action
            )
        )

        row = {
            "episode_id": episode_id,
            "scenario_family": scenario,
            "step": step,
            "action": action,
            "policy": "RULE",
            "execution_success": int(execution_success),
            "transition_validated": transition_validated,
            "decision_latency_s": round(decision_latency, 8),
            "execution_latency_s": round(execution_latency, 8),
            "before_failures": before_failures,
            "after_failures": "|".join(env.active_failures(after)),
        }
        row.update(flatten_state("s", before))
        row.update(flatten_state("next", after))
        transitions.append(row)

        if not execution_success:
            break

    final_state = env.observe_state(world)
    success = int(env.task_complete(final_state))
    appropriate_abort = int(
        safe_abort and scenario == "PERSISTENT_BLOCK_NO_ALTERNATIVE"
    )
    appropriate_terminal = int(success or appropriate_abort)

    ep = {
        "episode_id": episode_id,
        "scenario_family": scenario,
        "generation_attempts": generation_attempt,
        "success": success,
        "safe_abort": int(safe_abort),
        "appropriate_terminal": appropriate_terminal,
        "steps": len(transitions),
        "action_sequence": " -> ".join(sequence),
        "initial_action_expected": EXPECTED_INITIAL_ACTION[scenario],
        "initial_failures": initial_failures,
        "final_failures": "|".join(env.active_failures(final_state)),
        "mean_decision_latency_s": round(
            total_decision / max(1, len(transitions)), 8
        ),
        "total_execution_latency_s": round(total_execution, 8),
        "validated_transitions": sum(
            r["transition_validated"] for r in transitions
        ),
    }
    return ep, transitions


def make_supervised(episode_rows, transition_rows):
    appropriate_ids = {
        r["episode_id"]
        for r in episode_rows
        if r["appropriate_terminal"] == 1
    }

    rows = []
    for tr in transition_rows:
        if tr["episode_id"] not in appropriate_ids:
            continue
        if tr["execution_success"] != 1 or tr["transition_validated"] != 1:
            continue
        if tr["action"] == "CONTINUE":
            continue

        rows.append({
            "episode_id": tr["episode_id"],
            "scenario_family": tr["scenario_family"],
            "step": tr["step"],
            "base_at_pose": tr["s_base_at_pose"],
            "base_xy_error_m": tr["s_base_xy_error_m"],
            "base_yaw_error_deg": tr["s_base_yaw_error_deg"],
            "path_blocked": tr["s_path_blocked"],
            "alternate_path_available": tr["s_alternate_path_available"],
            "object_detected": tr["s_object_detected"],
            "perception_confident": tr["s_perception_confident"],
            "object_displaced": tr["s_object_displaced"],
            "object_displacement_m": tr["s_object_displacement_m"],
            "arm_reachable": tr["s_arm_reachable"],
            "ik_feasible": tr["s_ik_feasible"],
            "motion_blocked": tr["s_motion_blocked"],
            "motion_blocked_transient": tr["s_motion_blocked_transient"],
            "motion_blocked_persistent": tr["s_motion_blocked_persistent"],
            "retry_remaining": tr["s_retry_remaining"],
            "recovery_action": tr["action"],
            "label_source": "RULE",
            "physics_validated": 1,
            "label_provenance": "PYBULLET_VALIDATED",
        })
    return rows


def make_summary(episode_rows, transition_rows, supervised_rows):
    rows = []
    groups = ["OVERALL"] + sorted(
        {r["scenario_family"] for r in episode_rows}
    )

    for group in groups:
        if group == "OVERALL":
            eps = episode_rows
            trs = transition_rows
            sup = supervised_rows
        else:
            eps = [r for r in episode_rows if r["scenario_family"] == group]
            trs = [r for r in transition_rows if r["scenario_family"] == group]
            sup = [r for r in supervised_rows if r["scenario_family"] == group]

        rows.append({
            "group": group,
            "episodes": len(eps),
            "task_success_rate": round(
                sum(r["success"] for r in eps) / max(1, len(eps)), 4
            ),
            "appropriate_terminal_rate": round(
                sum(r["appropriate_terminal"] for r in eps) / max(1, len(eps)), 4
            ),
            "mean_steps": round(
                sum(r["steps"] for r in eps) / max(1, len(eps)), 4
            ),
            "transitions": len(trs),
            "validated_transitions": sum(
                r["transition_validated"] for r in trs
            ),
            "supervised_rows": len(sup),
        })
    return rows


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    env = load_environment()

    if args.episodes < len(env.SCENARIOS):
        raise ValueError(
            f"--episodes must be at least {len(env.SCENARIOS)}"
        )

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not connect to PyBullet DIRECT mode.")

    episode_rows = []
    transition_rows = []
    t0 = time.perf_counter()

    try:
        print()
        print("=" * 104)
        print("FULL 8-ACTION DYNAMIC PYBULLET DATA GENERATION")
        print("=" * 104)
        print(f"Episodes: {args.episodes}")
        print(f"Seed: {args.seed}")
        print(f"Families: {len(env.SCENARIOS)}")
        print()

        for i in range(args.episodes):
            scenario = env.SCENARIOS[i % len(env.SCENARIOS)]
            ep, trs = run_episode(
                env,
                f"FULL8_{i+1:05d}",
                scenario,
                rng,
                args.max_steps,
            )
            episode_rows.append(ep)
            transition_rows.extend(trs)

            if (i + 1) % 10 == 0 or i == 0 or i + 1 == args.episodes:
                appropriate = sum(
                    r["appropriate_terminal"] for r in episode_rows
                )
                print(
                    f"[{i+1:>4}/{args.episodes}] "
                    f"appropriate_terminal={appropriate}/{len(episode_rows)} "
                    f"({appropriate/len(episode_rows)*100:.1f}%) | "
                    f"transitions={len(transition_rows)} | "
                    f"elapsed={time.perf_counter()-t0:.1f}s"
                )
    finally:
        p.disconnect()

    supervised = make_supervised(episode_rows, transition_rows)
    summary = make_summary(episode_rows, transition_rows, supervised)

    write_csv(TRANSITIONS_PATH, transition_rows)
    write_csv(EPISODES_PATH, episode_rows)
    write_csv(SUPERVISED_PATH, supervised)
    write_csv(SUMMARY_PATH, summary)

    action_counts = Counter(r["recovery_action"] for r in supervised)
    family_counts = Counter(r["scenario_family"] for r in supervised)

    print()
    print("=" * 104)
    print("FULL-8 DATASET SUMMARY")
    print("=" * 104)
    print(f"Episodes: {len(episode_rows)}")
    print(
        f"Appropriate terminal: "
        f"{sum(r['appropriate_terminal'] for r in episode_rows)} "
        f"({sum(r['appropriate_terminal'] for r in episode_rows)/len(episode_rows)*100:.1f}%)"
    )
    print(f"Transitions: {len(transition_rows)}")
    print(f"Validated supervised rows: {len(supervised)}")
    print(f"Wall time: {time.perf_counter()-t0:.1f}s")

    print("\nAction distribution:")
    for action in ALL_ACTIONS:
        print(f"  {action:<38} {action_counts.get(action, 0):>6}")

    print("\nRows by family:")
    for family, n in sorted(family_counts.items()):
        print(f"  {family:<42} {n:>6}")

    missing = [
        a for a in ALL_ACTIONS
        if action_counts.get(a, 0) == 0
    ]
    print()
    if missing:
        print("WARNING: missing action classes:")
        for a in missing:
            print(f"  {a}")
    else:
        print("All 8 recovery actions are represented.")

    print("\nSaved:")
    print(f"  {TRANSITIONS_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {SUPERVISED_PATH}")
    print(f"  {SUMMARY_PATH}")
    print()


if __name__ == "__main__":
    main()
