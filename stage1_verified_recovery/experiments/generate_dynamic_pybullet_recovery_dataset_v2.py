r"""
experiments/generate_dynamic_pybullet_recovery_dataset.py

Generate physically validated supervised-learning data from the dynamic
MiR250 + UR5 proxy PyBullet environment.

This script imports the Phase-2 dynamic recovery environment:
    experiments/mir250_ur5_dynamic_pybullet_recovery_v3.py

For each randomized episode it:
    1. Creates a compound-failure PyBullet world.
    2. Randomizes obstacle / object geometry while preserving the failure family.
    3. Observes the measured RecoveryState.
    4. Uses the current RULE policy to choose ONE next recovery action.
    5. Physically executes the action in PyBullet DIRECT mode.
    6. Re-observes the resulting state.
    7. Repeats until success / abort / max steps.
    8. Saves transition-level, episode-level, and supervised training CSVs.

Default:
    py experiments\generate_dynamic_pybullet_recovery_dataset.py --episodes 300 --seed 42

Quick test:
    py experiments\generate_dynamic_pybullet_recovery_dataset.py --episodes 30 --seed 42

Outputs:
    data/mir250_ur5_dynamic_transitions.csv
    data/mir250_ur5_dynamic_episodes.csv
    data/mir250_ur5_dynamic_supervised_validated.csv
    data/mir250_ur5_dynamic_summary.csv

Important:
- Uses PyBullet DIRECT mode: no GUI, much faster.
- Current labels come from the validated deterministic recovery policy.
- Only rows from successfully recovered episodes are written to the
  supervised_validated CSV with provenance=PYBULLET_VALIDATED.
- The transition CSV preserves all attempted episodes for auditability.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pybullet as p


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v3.py"

TRANSITIONS_PATH = DATA_DIR / "mir250_ur5_dynamic_transitions.csv"
EPISODES_PATH = DATA_DIR / "mir250_ur5_dynamic_episodes.csv"
SUPERVISED_PATH = DATA_DIR / "mir250_ur5_dynamic_supervised_validated.csv"
SUMMARY_PATH = DATA_DIR / "mir250_ur5_dynamic_summary.csv"


# =============================================================================
# LOAD DYNAMIC ENVIRONMENT
# =============================================================================

def load_environment():
    if not ENV_PATH.exists():
        raise FileNotFoundError(
            f"\nRequired environment file not found:\n  {ENV_PATH}\n\n"
            "Place mir250_ur5_dynamic_pybullet_recovery_v3.py in experiments/ first."
        )

    spec = importlib.util.spec_from_file_location(
        "mir250_dynamic_env",
        ENV_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["mir250_dynamic_env"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# CSV HELPERS
# =============================================================================

def write_csv(path: Path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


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


# =============================================================================
# RANDOMIZATION
# =============================================================================

def set_object_position(world, xyz):
    p.resetBasePositionAndOrientation(
        world.object_id,
        xyz,
        [0.0, 0.0, 0.0, 1.0],
    )
    p.stepSimulation()


def set_obstacle_position(world, xyz):
    if world.obstacle_id is None:
        return

    p.resetBasePositionAndOrientation(
        world.obstacle_id,
        xyz,
        [0.0, 0.0, 0.0, 1.0],
    )
    p.stepSimulation()


def randomize_episode(env, world, scenario, rng):
    """
    Randomize geometry while preserving the intended initial failure family.
    """

    # Object reference point varies slightly episode-to-episode.
    expected = (
        rng.uniform(0.98, 1.10),
        rng.uniform(0.08, 0.18),
        rng.uniform(0.49, 0.56),
    )
    world.expected_object_xyz = expected

    if scenario == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        # Moderate displacement: reachable after normal base arrival.
        actual = (
            expected[0] + rng.uniform(-0.05, 0.06),
            expected[1] + rng.uniform(0.09, 0.20),
            expected[2] + rng.uniform(-0.015, 0.015),
        )
        set_object_position(world, actual)

        # Put obstacle directly across the nominal base route.
        obs = (
            rng.uniform(0.31, 0.45),
            rng.uniform(-0.035, 0.035),
            0.22,
        )
        set_obstacle_position(world, obs)

        env.move_robot_rigid(
            world,
            (
                rng.uniform(-0.03, 0.03),
                rng.uniform(-0.025, 0.025),
                env.BASE_START[2],
            ),
        )

        world.navigation_complete = False
        world.active_route_goal = world.base_goal_xyz

    elif scenario == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        # Start at nominal goal but move object far enough that base repositioning
        # is required before the arm can reach it.
        actual = (
            rng.uniform(1.40, 1.58),
            rng.uniform(0.25, 0.42),
            rng.uniform(0.49, 0.56),
        )
        set_object_position(world, actual)

        env.move_robot_rigid(
            world,
            (
                world.base_goal_xyz[0] + rng.uniform(-0.02, 0.02),
                world.base_goal_xyz[1] + rng.uniform(-0.02, 0.02),
                world.base_goal_xyz[2],
            ),
        )

        world.navigation_complete = True
        world.active_route_goal = world.base_goal_xyz

    elif scenario == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        # Far object + blocked path.
        actual = (
            rng.uniform(1.42, 1.62),
            rng.uniform(0.26, 0.44),
            rng.uniform(0.49, 0.56),
        )
        set_object_position(world, actual)

        obs = (
            rng.uniform(0.31, 0.45),
            rng.uniform(-0.035, 0.035),
            0.22,
        )
        set_obstacle_position(world, obs)

        env.move_robot_rigid(
            world,
            (
                rng.uniform(-0.03, 0.03),
                rng.uniform(-0.025, 0.025),
                env.BASE_START[2],
            ),
        )

        world.navigation_complete = False
        world.active_route_goal = world.base_goal_xyz

    else:
        raise ValueError(scenario)

    # Retry budget variation for future compatibility.
    world.retry_remaining = rng.choice([1, 1, 1, 2])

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
# EPISODE EXECUTION
# =============================================================================

def run_episode(env, episode_id, scenario, rng, max_steps):
    """
    Returns:
        episode_row
        transition_rows
    """

    # Regenerate until intended initial family is truly present.
    # This prevents mislabeled training examples.
    world = None
    initial_state = None

    for generation_attempt in range(1, 21):
        world = env.make_world(scenario)
        randomize_episode(
            env,
            world,
            scenario,
            rng,
        )
        initial_state = env.observe_state(world)

        if initial_family_matches(
            env,
            scenario,
            initial_state,
        ):
            break
    else:
        observed = env.active_failures(initial_state) if initial_state is not None else []
        raise RuntimeError(
            f"Could not generate valid initial state for {scenario}. "
            f"Last observed failures={observed}"
        )

    initial_failures = "|".join(
        env.active_failures(initial_state)
    )

    transitions = []
    action_sequence = []
    total_decision_latency = 0.0
    total_execution_latency = 0.0

    safe_abort = False

    for step in range(1, max_steps + 1):
        before = env.observe_state(world)

        if env.task_complete(before):
            break

        t0 = time.perf_counter()
        action = env.choose_action(before)
        decision_latency = time.perf_counter() - t0
        total_decision_latency += decision_latency

        if action == "CONTINUE":
            break

        action_sequence.append(action)

        before_failures = "|".join(
            env.active_failures(before)
        )

        if action == "ABORT_SAFE":
            safe_abort = True
            after = env.observe_state(world)

            row = {
                "episode_id": episode_id,
                "scenario_family": scenario,
                "step": step,
                "action": action,
                "policy": "RULE",
                "label_provenance": "RULE_VALIDATED",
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
            env.execute_action(
                world,
                action,
                headless=True,
            )
        )
        execution_latency = time.perf_counter() - t1
        total_execution_latency += execution_latency

        after = env.observe_state(world)

        transition_validated = int(
            execution_success
            and (
                env.task_complete(after)
                or env.active_failures(after)
                != env.active_failures(before)
            )
        )

        row = {
            "episode_id": episode_id,
            "scenario_family": scenario,
            "step": step,
            "action": action,
            "policy": "RULE",
            "label_provenance": "RULE_VALIDATED",
            "execution_success": int(execution_success),
            "transition_validated": transition_validated,
            "decision_latency_s": round(decision_latency, 8),
            "execution_latency_s": round(execution_latency, 8),
            "before_failures": before_failures,
            "after_failures": "|".join(env.active_failures(after)),
        }

        row.update(
            flatten_state(
                "s",
                before,
            )
        )

        row.update(
            flatten_state(
                "next",
                after,
            )
        )

        transitions.append(row)

        if not execution_success:
            break

    final_state = env.observe_state(world)

    success = int(
        env.task_complete(final_state)
    )

    terminal_ok = int(
        success or safe_abort
    )

    episode_row = {
        "episode_id": episode_id,
        "scenario_family": scenario,
        "generation_attempts": generation_attempt,
        "success": success,
        "safe_abort": int(safe_abort),
        "terminal_ok": terminal_ok,
        "steps": len(transitions),
        "action_sequence": " -> ".join(action_sequence),
        "initial_failures": initial_failures,
        "final_failures": "|".join(
            env.active_failures(final_state)
        ),
        "mean_decision_latency_s": round(
            total_decision_latency / max(1, len(transitions)),
            8,
        ),
        "total_execution_latency_s": round(
            total_execution_latency,
            8,
        ),
        "validated_transitions": sum(
            r["transition_validated"]
            for r in transitions
        ),
    }

    return episode_row, transitions


# =============================================================================
# SUPERVISED DATASET
# =============================================================================

def make_supervised_validated(
    episode_rows,
    transition_rows,
):
    """
    Keep state -> next-action rows only from successfully recovered episodes
    and physically successful transitions.

    These rows are the cleanest current training examples.
    """

    successful_episode_ids = {
        r["episode_id"]
        for r in episode_rows
        if r["success"] == 1
    }

    rows = []

    for tr in transition_rows:
        if tr["episode_id"] not in successful_episode_ids:
            continue

        if tr["execution_success"] != 1:
            continue

        if tr["transition_validated"] != 1:
            continue

        if tr["action"] in ("CONTINUE", "ABORT_SAFE"):
            continue

        row = {
            "episode_id": tr["episode_id"],
            "scenario_family": tr["scenario_family"],
            "step": tr["step"],

            # Features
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

            # Target label
            "recovery_action": tr["action"],

            # Provenance
            "label_source": "RULE",
            "physics_validated": 1,
            "label_provenance": "PYBULLET_VALIDATED",
        }

        rows.append(row)

    return rows


# =============================================================================
# SUMMARY
# =============================================================================

def make_summary(episode_rows, transition_rows, supervised_rows):
    summary = []

    families = sorted(
        set(
            r["scenario_family"]
            for r in episode_rows
        )
    )

    for family in ["OVERALL"] + families:
        if family == "OVERALL":
            eps = episode_rows
            trs = transition_rows
            sup = supervised_rows
        else:
            eps = [
                r for r in episode_rows
                if r["scenario_family"] == family
            ]
            trs = [
                r for r in transition_rows
                if r["scenario_family"] == family
            ]
            sup = [
                r for r in supervised_rows
                if r["scenario_family"] == family
            ]

        summary.append({
            "group": family,
            "episodes": len(eps),
            "success_rate": round(
                sum(r["success"] for r in eps)
                / max(1, len(eps)),
                4,
            ),
            "mean_steps": round(
                sum(r["steps"] for r in eps)
                / max(1, len(eps)),
                4,
            ),
            "transitions": len(trs),
            "validated_transitions": sum(
                r["transition_validated"]
                for r in trs
            ),
            "supervised_rows": len(sup),
            "mean_decision_latency_s": round(
                sum(r["decision_latency_s"] for r in trs)
                / max(1, len(trs)),
                8,
            ),
            "mean_execution_latency_s": round(
                sum(r["execution_latency_s"] for r in trs)
                / max(1, len(trs)),
                8,
            ),
        })

    return summary


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Total episodes across the three failure families.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=6,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.episodes < 3:
        raise ValueError("--episodes must be at least 3")

    rng = random.Random(args.seed)

    env = load_environment()

    client = p.connect(p.DIRECT)

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet DIRECT mode."
        )

    scenarios = list(env.SCENARIOS)

    episode_rows = []
    transition_rows = []

    t_start = time.perf_counter()

    try:
        print()
        print("=" * 100)
        print("DYNAMIC PYBULLET RECOVERY DATA GENERATION")
        print("=" * 100)
        print(f"Episodes: {args.episodes}")
        print(f"Seed: {args.seed}")
        print(f"Families: {', '.join(scenarios)}")
        print()

        for i in range(args.episodes):
            scenario = scenarios[
                i % len(scenarios)
            ]

            episode_id = f"DYN_{i + 1:05d}"

            ep, trs = run_episode(
                env=env,
                episode_id=episode_id,
                scenario=scenario,
                rng=rng,
                max_steps=args.max_steps,
            )

            episode_rows.append(ep)
            transition_rows.extend(trs)

            if (
                (i + 1) % 10 == 0
                or i == 0
                or i + 1 == args.episodes
            ):
                elapsed = time.perf_counter() - t_start
                successes = sum(
                    r["success"]
                    for r in episode_rows
                )

                print(
                    f"[{i + 1:>4}/{args.episodes}] "
                    f"success={successes}/{len(episode_rows)} "
                    f"({successes / len(episode_rows) * 100:.1f}%) | "
                    f"transitions={len(transition_rows)} | "
                    f"elapsed={elapsed:.1f}s"
                )

    finally:
        p.disconnect()

    supervised_rows = make_supervised_validated(
        episode_rows,
        transition_rows,
    )

    summary_rows = make_summary(
        episode_rows,
        transition_rows,
        supervised_rows,
    )

    write_csv(
        TRANSITIONS_PATH,
        transition_rows,
    )

    write_csv(
        EPISODES_PATH,
        episode_rows,
    )

    write_csv(
        SUPERVISED_PATH,
        supervised_rows,
    )

    write_csv(
        SUMMARY_PATH,
        summary_rows,
    )

    elapsed = time.perf_counter() - t_start

    action_counts = Counter(
        row["recovery_action"]
        for row in supervised_rows
    )

    family_counts = Counter(
        row["scenario_family"]
        for row in supervised_rows
    )

    print()
    print("=" * 100)
    print("DATA GENERATION SUMMARY")
    print("=" * 100)

    total_success = sum(
        r["success"]
        for r in episode_rows
    )

    print(
        f"Episodes: {len(episode_rows)}"
    )
    print(
        f"Successful episodes: {total_success} "
        f"({total_success / len(episode_rows) * 100:.1f}%)"
    )
    print(
        f"All transitions: {len(transition_rows)}"
    )
    print(
        f"Validated supervised rows: {len(supervised_rows)}"
    )
    print(
        f"Wall time: {elapsed:.1f}s"
    )

    print()
    print("Supervised action distribution:")
    for action, n in sorted(
        action_counts.items()
    ):
        print(
            f"  {action:<38} {n:>6}"
        )

    print()
    print("Supervised rows by family:")
    for family, n in sorted(
        family_counts.items()
    ):
        print(
            f"  {family:<42} {n:>6}"
        )

    print()
    print("Saved:")
    print(f"  {TRANSITIONS_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {SUPERVISED_PATH}")
    print(f"  {SUMMARY_PATH}")
    print()


if __name__ == "__main__":
    main()
