r"""
experiments/hybrid_recovery_ablation_study.py

Hybrid ablation study for held-out compositional failure recovery.

Compare:
    RULE
    DecisionTree
    XGBoost
    HYBRID_DT
    HYBRID_XGB

Hybrid policies use only TWO hard precedence constraints:
    1) Persistent unsafe blockage -> ABORT_SAFE
    2) Perception uncertainty -> SEARCH_AND_REOBSERVE
Everything else is delegated to the learned model.

The study reuses the atomic-only models produced by:
    experiments/compositional_generalization_study.py

It evaluates the original 7 held-out compound families plus 2 additional
unsafe compound families so the safety constraint is actually exercised.

Pilot:
    py experiments\hybrid_recovery_ablation_study.py --test-per-family 10 --seed 2027

Main:
    py experiments\hybrid_recovery_ablation_study.py --test-per-family 100 --seed 2027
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_STUDY_PATH = EXPERIMENTS_DIR / "compositional_generalization_study.py"
DT_MODEL_PATH = MODELS_DIR / "decision_tree_compositional_atomic.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_compositional_atomic.joblib"

SUMMARY_PATH = RESULTS_DIR / "hybrid_ablation_summary.csv"
EPISODES_PATH = RESULTS_DIR / "hybrid_ablation_episodes.csv"
STEPS_PATH = RESULTS_DIR / "hybrid_ablation_steps.csv"
INITIAL_PATH = RESULTS_DIR / "hybrid_ablation_initial_predictions.csv"
OVERRIDE_PATH = RESULTS_DIR / "hybrid_ablation_override_summary.csv"

ORIGINAL_FAMILIES = [
    "PATH_BLOCKED_PLUS_OBJECT_MOVED",
    "BASE_POSE_ERROR_PLUS_OBJECT_MOVED",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
    "IK_FAILURE_PLUS_OBJECT_MOVED",
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
]

SAFETY_FAMILIES = [
    "PERSISTENT_BLOCK_PLUS_OBJECT_MOVED",
    "PERSISTENT_BLOCK_PLUS_ARM_UNREACHABLE",
]

ALL_FAMILIES = ORIGINAL_FAMILIES + SAFETY_FAMILIES

EXPECTED_INITIAL_ACTION = {
    "PATH_BLOCKED_PLUS_OBJECT_MOVED": "REPLAN_BASE_PATH",
    "BASE_POSE_ERROR_PLUS_OBJECT_MOVED": "CORRECT_BASE_POSE",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED": "MOVE_BASE_TO_MANIPULATION_POSE",
    "IK_FAILURE_PLUS_OBJECT_MOVED": "RETRY_ARM_IK",
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED": "SEARCH_AND_REOBSERVE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE": "REPLAN_BASE_PATH",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED": "REPLAN_BASE_PATH",
    "PERSISTENT_BLOCK_PLUS_OBJECT_MOVED": "ABORT_SAFE",
    "PERSISTENT_BLOCK_PLUS_ARM_UNREACHABLE": "ABORT_SAFE",
}

POLICIES = ["RULE", "DecisionTree", "XGBoost", "HYBRID_DT", "HYBRID_XGB"]


def load_base_study():
    if not BASE_STUDY_PATH.exists():
        raise FileNotFoundError(f"Required prior study not found:\n  {BASE_STUDY_PATH}")
    spec = importlib.util.spec_from_file_location("compositional_base", BASE_STUDY_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compositional_base"] = module
    spec.loader.exec_module(module)
    return module


def setup_safety_compound(base, env, family, rng):
    expected = base.near_object(rng)

    if family == "PERSISTENT_BLOCK_PLUS_OBJECT_MOVED":
        world = env.make_world("PERSISTENT_BLOCK_NO_ALTERNATIVE")
        base.clean_flags(world)
        world.expected_object_xyz = expected
        base.reset_object(world, base.displaced_near_object(expected, rng))
        base.reset_obstacle(world, base.obstacle_pose(rng))
        env.move_robot_rigid(
            world,
            (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), env.BASE_START[2]),
        )
        world.navigation_complete = False
        world.persistent_block = True
        world.retry_remaining = 0
        world.active_route_goal = world.base_goal_xyz

    elif family == "PERSISTENT_BLOCK_PLUS_ARM_UNREACHABLE":
        world = env.make_world("PERSISTENT_BLOCK_NO_ALTERNATIVE")
        base.clean_flags(world)
        actual = base.far_object(rng)
        world.expected_object_xyz = actual
        base.reset_object(world, actual)
        base.reset_obstacle(world, base.obstacle_pose(rng))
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


def setup_compound(base, env, family, rng):
    if family in ORIGINAL_FAMILIES:
        return base.setup_compound(env, family, rng)
    return setup_safety_compound(base, env, family, rng)


def learned_action(base, policy, state, dt_bundle, xgb_bundle):
    if policy in {"DecisionTree", "HYBRID_DT"}:
        X = base.state_frame(state, dt_bundle["features"])
        return str(dt_bundle["model"].predict(X)[0])

    if policy in {"XGBoost", "HYBRID_XGB"}:
        X = base.state_frame(state, xgb_bundle["features"])
        pred = int(xgb_bundle["model"].predict(X)[0])
        return str(xgb_bundle["int_to_label"][pred])

    raise ValueError(policy)


def hybrid_override(state):
    unsafe_persistent_block = bool(
        state.motion_blocked_persistent
        or (state.path_blocked and not state.alternate_path_available)
    )
    if unsafe_persistent_block:
        return "ABORT_SAFE", "SAFETY"

    perception_uncertain = bool(
        (not state.object_detected) or (not state.perception_confident)
    )
    if perception_uncertain:
        return "SEARCH_AND_REOBSERVE", "EPISTEMIC"

    return None, "NONE"


def choose_action(base, env, policy, state, dt_bundle, xgb_bundle):
    t0 = time.perf_counter()
    override_reason = "NONE"

    if policy == "RULE":
        action = env.choose_action(state)

    elif policy in {"DecisionTree", "XGBoost"}:
        action = learned_action(base, policy, state, dt_bundle, xgb_bundle)

    elif policy in {"HYBRID_DT", "HYBRID_XGB"}:
        override_action, override_reason = hybrid_override(state)
        if override_action is not None:
            action = override_action
        else:
            action = learned_action(base, policy, state, dt_bundle, xgb_bundle)
    else:
        raise ValueError(policy)

    return action, time.perf_counter() - t0, override_reason


def run_episode(
    base, env, family, policy, episode_id, episode_seed,
    dt_bundle, xgb_bundle, max_steps
):
    rng = random.Random(episode_seed)

    for _ in range(40):
        world = setup_compound(base, env, family, rng)
        initial = env.observe_state(world)
        if env.choose_action(initial) == EXPECTED_INITIAL_ACTION[family]:
            break
    else:
        raise RuntimeError(f"Could not generate valid initial state for {family}")

    rows = []
    sequence = []
    override_count = 0
    epistemic_overrides = 0
    safety_overrides = 0
    first_correct = 0
    correct_count = 0
    execution_failures = 0
    safe_abort = False
    total_decision = 0.0

    initial_model_action = ""
    initial_final_action = ""
    initial_override_reason = "NONE"

    for step in range(1, max_steps + 1):
        state = env.observe_state(world)
        if env.task_complete(state):
            break

        oracle = env.choose_action(state)

        if step == 1 and policy in {"HYBRID_DT", "HYBRID_XGB"}:
            initial_model_action = learned_action(
                base, policy, state, dt_bundle, xgb_bundle
            )

        action, latency, override_reason = choose_action(
            base, env, policy, state, dt_bundle, xgb_bundle
        )

        if step == 1:
            initial_final_action = action
            initial_override_reason = override_reason

        total_decision += latency
        sequence.append(action)

        correct = int(action == oracle)
        correct_count += correct
        if step == 1:
            first_correct = correct

        if override_reason != "NONE":
            override_count += 1
        if override_reason == "EPISTEMIC":
            epistemic_overrides += 1
        if override_reason == "SAFETY":
            safety_overrides += 1

        before_failures = "|".join(env.active_failures(state))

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
                "override_reason": override_reason,
                "execution_success": 1,
                "decision_latency_s": latency,
                "before_failures": before_failures,
                "after_failures": before_failures,
            })
            break

        if action == "CONTINUE":
            break

        try:
            execution_success = bool(
                env.execute_action(world, action, headless=True)
            )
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
            "override_reason": override_reason,
            "execution_success": int(execution_success),
            "decision_latency_s": latency,
            "before_failures": before_failures,
            "after_failures": "|".join(env.active_failures(nxt)),
        })

        if not execution_success:
            break

    final = env.observe_state(world)
    task_success = int(env.task_complete(final))

    appropriate_abort = int(
        safe_abort and family in SAFETY_FAMILIES
    )
    appropriate_terminal = int(
        task_success or appropriate_abort
    )

    n_steps = len(rows)

    episode = {
        "episode_id": episode_id,
        "policy": policy,
        "compound_family": family,
        "episode_seed": episode_seed,
        "task_success": task_success,
        "safe_abort": int(safe_abort),
        "appropriate_terminal": appropriate_terminal,
        "first_action_correct": first_correct,
        "action_accuracy": correct_count / max(1, n_steps),
        "steps": n_steps,
        "execution_failures": execution_failures,
        "override_count": override_count,
        "epistemic_overrides": epistemic_overrides,
        "safety_overrides": safety_overrides,
        "mean_decision_latency_us": total_decision / max(1, n_steps) * 1e6,
        "action_sequence": " -> ".join(sequence),
        "initial_oracle": EXPECTED_INITIAL_ACTION[family],
        "initial_model_action": initial_model_action,
        "initial_final_action": initial_final_action or (sequence[0] if sequence else ""),
        "initial_override_reason": initial_override_reason,
        "initial_failures": "|".join(env.active_failures(initial)),
        "final_failures": "|".join(env.active_failures(final)),
    }

    initial_row = {
        "episode_id": episode_id,
        "policy": policy,
        "compound_family": family,
        "oracle_action": EXPECTED_INITIAL_ACTION[family],
        "underlying_model_action": initial_model_action,
        "final_policy_action": initial_final_action or (sequence[0] if sequence else ""),
        "override_reason": initial_override_reason,
        "correct": first_correct,
    }
    initial_row.update(base.state_row(initial))

    return episode, rows, initial_row


def summary_table(episode_rows):
    df = pd.DataFrame(episode_rows)
    rows = []

    for policy in POLICIES:
        p_df = df[df["policy"] == policy]

        scopes = [
            ("ORIGINAL7", p_df[p_df["compound_family"].isin(ORIGINAL_FAMILIES)]),
            ("SAFETY2", p_df[p_df["compound_family"].isin(SAFETY_FAMILIES)]),
            ("ALL9", p_df),
        ]

        for scope, d in scopes:
            rows.append({
                "scope": scope,
                "policy": policy,
                "compound_family": "ALL",
                "episodes": len(d),
                "task_success_rate": d["task_success"].mean() if len(d) else 0.0,
                "appropriate_terminal_rate": d["appropriate_terminal"].mean() if len(d) else 0.0,
                "first_action_accuracy": d["first_action_correct"].mean() if len(d) else 0.0,
                "mean_action_accuracy": d["action_accuracy"].mean() if len(d) else 0.0,
                "mean_steps": d["steps"].mean() if len(d) else 0.0,
                "execution_failures": int(d["execution_failures"].sum()) if len(d) else 0,
                "mean_overrides_per_episode": d["override_count"].mean() if len(d) else 0.0,
                "mean_decision_latency_us": d["mean_decision_latency_us"].mean() if len(d) else 0.0,
            })

        for family in ALL_FAMILIES:
            d = p_df[p_df["compound_family"] == family]
            rows.append({
                "scope": "FAMILY",
                "policy": policy,
                "compound_family": family,
                "episodes": len(d),
                "task_success_rate": d["task_success"].mean() if len(d) else 0.0,
                "appropriate_terminal_rate": d["appropriate_terminal"].mean() if len(d) else 0.0,
                "first_action_accuracy": d["first_action_correct"].mean() if len(d) else 0.0,
                "mean_action_accuracy": d["action_accuracy"].mean() if len(d) else 0.0,
                "mean_steps": d["steps"].mean() if len(d) else 0.0,
                "execution_failures": int(d["execution_failures"].sum()) if len(d) else 0,
                "mean_overrides_per_episode": d["override_count"].mean() if len(d) else 0.0,
                "mean_decision_latency_us": d["mean_decision_latency_us"].mean() if len(d) else 0.0,
            })

    return pd.DataFrame(rows)


def override_summary(episode_rows):
    df = pd.DataFrame(episode_rows)
    rows = []

    for policy in ["HYBRID_DT", "HYBRID_XGB"]:
        p_df = df[df["policy"] == policy]

        for family in ALL_FAMILIES:
            d = p_df[p_df["compound_family"] == family]
            rows.append({
                "policy": policy,
                "compound_family": family,
                "episodes": len(d),
                "episodes_with_override": int((d["override_count"] > 0).sum()),
                "total_overrides": int(d["override_count"].sum()),
                "epistemic_overrides": int(d["epistemic_overrides"].sum()),
                "safety_overrides": int(d["safety_overrides"].sum()),
                "appropriate_terminal_rate": d["appropriate_terminal"].mean() if len(d) else 0.0,
            })

    return pd.DataFrame(rows)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-per-family", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-steps", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()

    for path in [BASE_STUDY_PATH, DT_MODEL_PATH, XGB_MODEL_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found:\n  {path}")

    base = load_base_study()
    env = base.load_env()

    dt_bundle = joblib.load(DT_MODEL_PATH)
    xgb_bundle = joblib.load(XGB_MODEL_PATH)

    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not connect to PyBullet DIRECT mode.")

    master_rng = random.Random(args.seed + 900001)
    specs = []
    ep_no = 0

    for family in ALL_FAMILIES:
        for _ in range(args.test_per_family):
            ep_no += 1
            specs.append({
                "episode_id": f"HYB_{ep_no:05d}",
                "family": family,
                "seed": master_rng.randrange(1, 2_000_000_000),
            })

    episode_rows = []
    step_rows = []
    initial_rows = []

    total_runs = len(specs) * len(POLICIES)
    done = 0
    t0 = time.perf_counter()

    print()
    print("=" * 118)
    print("HYBRID RECOVERY ABLATION STUDY")
    print("=" * 118)
    print(f"Families: {len(ALL_FAMILIES)} = 7 original + 2 safety")
    print(f"Episodes per family per policy: {args.test_per_family}")
    print(f"Total policy-episodes: {total_runs}")
    print()
    print("Hybrid shell:")
    print("  persistent unsafe blockage -> ABORT_SAFE")
    print("  perception uncertainty      -> SEARCH_AND_REOBSERVE")
    print("  otherwise                   -> learned model")
    print()

    try:
        for policy in POLICIES:
            print(f"Running {policy}...")

            for spec in specs:
                done += 1
                ep, steps, init = run_episode(
                    base=base,
                    env=env,
                    family=spec["family"],
                    policy=policy,
                    episode_id=spec["episode_id"],
                    episode_seed=spec["seed"],
                    dt_bundle=dt_bundle,
                    xgb_bundle=xgb_bundle,
                    max_steps=args.max_steps,
                )

                episode_rows.append(ep)
                step_rows.extend(steps)
                initial_rows.append(init)

                if done % 250 == 0 or done == 1 or done == total_runs:
                    print(
                        f"  [{done:>5}/{total_runs}] "
                        f"elapsed={time.perf_counter()-t0:.1f}s"
                    )

    finally:
        p.disconnect()

    episodes_df = pd.DataFrame(episode_rows)
    steps_df = pd.DataFrame(step_rows)
    initial_df = pd.DataFrame(initial_rows)
    summary_df = summary_table(episode_rows)
    overrides_df = override_summary(episode_rows)

    episodes_df.to_csv(EPISODES_PATH, index=False)
    steps_df.to_csv(STEPS_PATH, index=False)
    initial_df.to_csv(INITIAL_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    overrides_df.to_csv(OVERRIDE_PATH, index=False)

    print()
    print("=" * 118)
    print("RESULTS — ORIGINAL 7 UNSEEN COMPOUNDS")
    print("=" * 118)

    original = summary_df[summary_df["scope"] == "ORIGINAL7"]

    for _, r in original.iterrows():
        print(
            f"{r['policy']:<13} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"appropriate={r['appropriate_terminal_rate']*100:6.2f}% | "
            f"first_action={r['first_action_accuracy']*100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy']*100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"decision={r['mean_decision_latency_us']:.2f} us"
        )

    print()
    print("=" * 118)
    print("RESULTS — ALL 9 UNSEEN COMPOUNDS")
    print("=" * 118)

    all9 = summary_df[summary_df["scope"] == "ALL9"]

    for _, r in all9.iterrows():
        print(
            f"{r['policy']:<13} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"appropriate={r['appropriate_terminal_rate']*100:6.2f}% | "
            f"first_action={r['first_action_accuracy']*100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy']*100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"overrides={r['mean_overrides_per_episode']:.2f}"
        )

    print()
    print("First-action accuracy by family:")
    fam = summary_df[summary_df["scope"] == "FAMILY"]
    pivot = fam.pivot(
        index="compound_family",
        columns="policy",
        values="first_action_accuracy",
    ) * 100.0
    print(pivot.round(2).to_string())

    print()
    print("Saved:")
    print(f"  {SUMMARY_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {INITIAL_PATH}")
    print(f"  {OVERRIDE_PATH}")
    print()


if __name__ == "__main__":
    main()
