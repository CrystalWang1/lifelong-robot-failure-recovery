"""
Stage 2 Experiment 07 — Live Two-Step Compound Recovery in PyBullet

This is the first Stage 2 experiment that keeps ONE PyBullet world alive across
two recovery decisions.

Design
------
A compound fault is represented by two ordered active failure mechanisms.
The initial observation combines their sensor/history signatures in the live
world. Recovery actions are executed sequentially in that same PyBullet world.

The first active fault acts as a semantic latch: an action that does not match
the required recovery for that first fault is suppressed and does not advance
the fault state. This mirrors the Stage 1 transient-IK and post-grasp-loss fault
semantics, where non-matching recovery actions are intentionally not credited.

If the correct action executes successfully, the first fault clears and the
robot observes the remaining second fault. The second action is then executed
without resetting the world.

Compared selectors
------------------
1. stage2_transition_aware_search
2. stage2_myopic_value_greedy
3. stage1_xgb_greedy
4. kb_nn1_greedy
5. kb_weighted_topk_greedy

Compatible compound families
----------------------------
All ordered pairs except:
    POST_PLAN_TARGET_DISPLACEMENT <-> POST_GRASP_OBJECT_LOSS

Those two encode mutually different temporal interpretations of object
displacement (pre-grasp stale target vs post-acquisition loss) and are not
stacked in one episode.

Primary outcome
---------------
live_compound_success = both ordered faults cleared by two actions in one
continuous PyBullet episode, with each credited action also satisfying the
low-level execution tolerance.

Important scope
---------------
This is still a controlled simulator experiment. Actuator jam and transient IK
are semantic fault latches, as in Stage 1; target displacement and post-grasp
loss are physical object perturbations in PyBullet.

Smoke test:
    py experiments\\07_live_compound_execution.py

Fuller run:
    py experiments\\07_live_compound_execution.py --trials-per-pair 10
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
STAGE1_SCRIPT = (
    STAGE1_ROOT
    / "experiments"
    / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py"
)
STAGE1_MODEL = (
    STAGE1_ROOT
    / "models"
    / "open_world_v26_18_four_skill_adaptive_xgb.joblib"
)

VALUE_MODEL_PATH = MODELS_DIR / "stage2_value_model_exp04.joblib"
STAGE2_KB = DATA_DIR / "validated_recovery_kb.csv"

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

INCOMPATIBLE_UNORDERED_PAIR = frozenset(
    {
        "POST_PLAN_TARGET_DISPLACEMENT",
        "POST_GRASP_OBJECT_LOSS",
    }
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-pair", type=int, default=1)
    p.add_argument("--seed", type=int, default=87027)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_stage1_python():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not py.exists():
        raise RuntimeError(
            "PyBullet is unavailable and Stage 1 Python was not found:\n"
            f"  {py}"
        )

    if os.environ.get("STAGE2_EXP07_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 07 with the frozen Stage 1 venv:"
    )
    print(f"  {py}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP07_REEXEC"] = "1"

    completed = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(completed.returncode)


def load_stage1_module():
    for p in [
        STAGE1_ROOT,
        STAGE1_ROOT / "experiments",
        STAGE1_ROOT / "src",
    ]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    spec = importlib.util.spec_from_file_location(
        "stage1_v26_18_for_exp07",
        STAGE1_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import frozen Stage 1 script.")

    mod = importlib.util.module_from_spec(spec)

    old = Path.cwd()
    try:
        os.chdir(STAGE1_ROOT)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)

    if not hasattr(mod, "v24"):
        candidates = [
            STAGE1_ROOT / "experiments" / "research_v24_ur5e_workcell_transfer.py",
            STAGE1_ROOT / "experiments" / "research_v24_ur5e_workcell_transfer_OWN_REPO.py",
        ]

        required = {
            "connect_world",
            "spawn_cell",
            "spawn_robot",
            "CartesianPathPlanner",
            "get_tcp",
            "feature_state",
            "execute_recovery",
            "execute_cartesian",
            "get_body_pos",
        }

        for path in candidates:
            if not path.exists():
                continue

            try:
                obj = mod.load_module(
                    path,
                    "stage1_v24_backend_for_exp07",
                )
            except Exception:
                continue

            if all(hasattr(obj, name) for name in required):
                mod.v24 = obj
                print(f"Injected Stage 1 V24 backend: {path}")
                break

    if not hasattr(mod, "v24"):
        raise RuntimeError("Could not inject compatible V24 backend.")

    return mod


def stage1_args(mod, gui):
    old = sys.argv[:]

    try:
        sys.argv = [str(STAGE1_SCRIPT)]
        args = mod.parse_args()
    finally:
        sys.argv = old

    if hasattr(args, "gui"):
        args.gui = bool(gui)

    for name in [
        "sleep",
        "sleep_s",
        "pause",
        "pause_s",
        "render_sleep",
        "visualization_delay",
    ]:
        if hasattr(args, name):
            setattr(args, name, 0.0)

    return args


def load_models():
    value_bundle = joblib.load(VALUE_MODEL_PATH)
    value_pipeline = value_bundle["pipeline"]
    features = list(value_bundle["features"])

    xgb_bundle = joblib.load(STAGE1_MODEL)
    xgb_model = xgb_bundle["model"]

    if list(xgb_bundle["features"]) != features:
        raise RuntimeError("Stage 1 and Stage 2 feature lists differ.")

    mapping = dict(xgb_bundle["action_mapping"])

    if all(isinstance(k, str) for k in mapping):
        action_to_int = {str(k): int(v) for k, v in mapping.items()}
    else:
        action_to_int = {str(v): int(k) for k, v in mapping.items()}

    int_to_action = {
        int(v): str(k)
        for k, v in action_to_int.items()
    }

    return (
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
    return RecoveryRetriever(kb, features=features)


def safe_disconnect():
    try:
        import pybullet as p

        try:
            if int(p.getConnectionInfo().get("isConnected", 0)) == 1:
                p.disconnect()
        except Exception:
            try:
                p.disconnect()
            except Exception:
                pass
    except Exception:
        pass


def compatible_ordered_pairs():
    pairs = []

    for f1, f2 in itertools.permutations(FAILURE_TO_ACTION, 2):
        if frozenset({f1, f2}) == INCOMPATIBLE_UNORDERED_PAIR:
            continue
        pairs.append((f1, f2))

    return pairs


def inject_compound_faults(mod, ctx, ordered_failures, rng, args):
    """
    Create one live world containing the physical/history cues needed by the
    ordered compound fault.

    Returns a mutable episode-state dictionary.
    """
    active = list(ordered_failures)
    shift_m = 0.0
    actual_hover = ctx["planned_hover"].copy()
    displacement_kind = None

    if "POST_GRASP_OBJECT_LOSS" in active:
        # Establish pre-loss acquisition exactly as V26.18 does.
        acquire = mod.v24.execute_cartesian(
            ctx["robot"],
            ctx["planner"],
            ctx["planned_hover"],
            ctx["quat"],
        )

        acquire_error = float(
            np.linalg.norm(
                np.asarray(acquire["final_tcp"], dtype=float)
                - np.asarray(ctx["planned_hover"], dtype=float)
            )
        )

        if acquire_error > args.verify_tolerance:
            raise RuntimeError(
                "Could not establish pre-slip acquisition pose: "
                f"{acquire_error:.6f} m"
            )

        dropped_cell, shift_m = mod.sample_post_grasp_loss(
            ctx["cell_id"],
            rng,
            args,
        )

        actual_hover = (
            np.asarray(dropped_cell, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )
        displacement_kind = "POST_GRASP_OBJECT_LOSS"

    elif "POST_PLAN_TARGET_DISPLACEMENT" in active:
        actual_cell, shift_m = mod.sample_target_displacement(
            ctx["cell_id"],
            rng,
            args,
        )

        actual_hover = (
            np.asarray(actual_cell, dtype=float)
            + np.array([0.0, 0.0, args.hover_height])
        )
        displacement_kind = "POST_PLAN_TARGET_DISPLACEMENT"

    return {
        "active_failures": active,
        "physical_shift_m": float(shift_m),
        "actual_hover": np.asarray(actual_hover, dtype=float),
        "displacement_kind": displacement_kind,
    }


def observe_state(mod, ctx, episode_state, features, args):
    active = list(episode_state["active_failures"])

    displacement_active = (
        episode_state["displacement_kind"] in active
    )

    shift = (
        float(episode_state["physical_shift_m"])
        if displacement_active
        else 0.0
    )

    no_progress = (
        int(args.progress_patience)
        if "TRANSIENT_ACTUATOR_JAM" in active
        else 0
    )

    state = mod.build_state(
        features,
        shift,
        no_progress,
    )

    if "ik_failed" in state:
        state["ik_failed"] = float(
            "TRANSIENT_IK_FAILURE" in active
        )

    if "no_progress_count" in state:
        state["no_progress_count"] = float(no_progress)

    if "same_action_count" in state:
        state["same_action_count"] = 0.0

    if "repeated_no_progress_flag" in state:
        state["repeated_no_progress_flag"] = float(
            "TRANSIENT_ACTUATOR_JAM" in active
        )

    if "last_action_changed_state" in state:
        state["last_action_changed_state"] = float(
            "POST_GRASP_OBJECT_LOSS" in active
        )

    if "state_change_magnitude" in state:
        state["state_change_magnitude"] = (
            shift
            if "POST_GRASP_OBJECT_LOSS" in active
            else 0.0
        )

    return {
        f: float(
            state.get(
                f,
                mod.v24.HISTORY_DEFAULTS.get(f, 0.0),
            )
        )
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


def value_greedy_action(pipeline, state, features):
    values = value_probs(pipeline, state, features)

    return max(
        CANDIDATE_ACTIONS,
        key=lambda action: (values[action], action),
    )


def xgb_action(model, state, features, inv):
    X = pd.DataFrame(
        [[float(state[f]) for f in features]],
        columns=features,
    )

    pred = int(model.predict(X)[0])

    return inv[pred]


def kb_nn1_action(retriever, state):
    cases = retriever.retrieve_cases(state, top_k=1)

    return (
        cases[0].recovery_skill
        if cases
        else None
    )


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

    ranked.sort(
        key=lambda x: (-x[1], x[2], x[0])
    )

    return ranked[0][0]


def simulate_state_after_action(
    mod,
    base_episode_state,
    action,
    features,
    args,
):
    """
    Search transition model. It mirrors the live semantic latch but does not
    execute PyBullet. A matching action clears the first active failure.
    """
    sim = {
        "active_failures": list(base_episode_state["active_failures"]),
        "physical_shift_m": float(base_episode_state["physical_shift_m"]),
        "actual_hover": np.asarray(
            base_episode_state["actual_hover"],
            dtype=float,
        ),
        "displacement_kind": base_episode_state["displacement_kind"],
    }

    active = sim["active_failures"]

    if active and action == FAILURE_TO_ACTION[active[0]]:
        active.pop(0)

    # ctx is not needed for the feature construction.
    dummy_ctx = {}
    return sim, observe_state_without_ctx(
        mod,
        sim,
        features,
        args,
    )


def observe_state_without_ctx(mod, episode_state, features, args):
    active = list(episode_state["active_failures"])

    displacement_active = (
        episode_state["displacement_kind"] in active
    )

    shift = (
        float(episode_state["physical_shift_m"])
        if displacement_active
        else 0.0
    )

    no_progress = (
        int(args.progress_patience)
        if "TRANSIENT_ACTUATOR_JAM" in active
        else 0
    )

    state = mod.build_state(
        features,
        shift,
        no_progress,
    )

    if "ik_failed" in state:
        state["ik_failed"] = float(
            "TRANSIENT_IK_FAILURE" in active
        )
    if "no_progress_count" in state:
        state["no_progress_count"] = float(no_progress)
    if "same_action_count" in state:
        state["same_action_count"] = 0.0
    if "repeated_no_progress_flag" in state:
        state["repeated_no_progress_flag"] = float(
            "TRANSIENT_ACTUATOR_JAM" in active
        )
    if "last_action_changed_state" in state:
        state["last_action_changed_state"] = float(
            "POST_GRASP_OBJECT_LOSS" in active
        )
    if "state_change_magnitude" in state:
        state["state_change_magnitude"] = (
            shift
            if "POST_GRASP_OBJECT_LOSS" in active
            else 0.0
        )

    return {
        f: float(
            state.get(
                f,
                mod.v24.HISTORY_DEFAULTS.get(f, 0.0),
            )
        )
        for f in features
    }


def search_depth2(
    mod,
    pipeline,
    root_episode_state,
    root_state,
    features,
    args,
):
    root_values = value_probs(
        pipeline,
        root_state,
        features,
    )

    eps = 1e-12
    candidates = []

    for a1 in CANDIDATE_ACTIONS:
        sim1, state1 = simulate_state_after_action(
            mod,
            root_episode_state,
            a1,
            features,
            args,
        )

        values2 = value_probs(
            pipeline,
            state1,
            features,
        )

        for a2 in CANDIDATE_ACTIONS:
            sim2, _ = simulate_state_after_action(
                mod,
                sim1,
                a2,
                features,
                args,
            )

            terminal = int(
                len(sim2["active_failures"]) == 0
            )

            heuristic = (
                math.log(max(root_values[a1], eps))
                + math.log(max(values2[a2], eps))
            )

            candidates.append(
                (
                    terminal,
                    heuristic,
                    a1,
                    a2,
                )
            )

    candidates.sort(
        key=lambda x: (
            -x[0],
            -x[1],
            x[2],
            x[3],
        )
    )

    _, _, a1, a2 = candidates[0]

    return [a1, a2]


def no_op_result(mod, ctx, target):
    tcp, _ = mod.v24.get_tcp(ctx["robot"])

    return {
        "task_error_m": float(
            np.linalg.norm(
                np.asarray(tcp, dtype=float)
                - np.asarray(target, dtype=float)
            )
        ),
        "final_tcp": np.asarray(tcp, dtype=float),
    }


def execute_credited_action(
    mod,
    ctx,
    episode_state,
    action,
    args,
):
    """
    Execute one action under the ordered semantic fault latch.

    If action does not match the recovery required by the first active failure,
    it is suppressed and the active-failure list does not advance.
    """
    active = episode_state["active_failures"]

    if not active:
        return {
            "action": action,
            "expected_action": "",
            "action_admissible": 0,
            "low_level_success": 0,
            "fault_cleared": 0,
            "task_error_m": np.nan,
        }

    first_failure = active[0]
    expected = FAILURE_TO_ACTION[first_failure]

    if action != expected:
        result = no_op_result(
            mod,
            ctx,
            episode_state["actual_hover"],
        )

        return {
            "action": action,
            "expected_action": expected,
            "action_admissible": 0,
            "low_level_success": 0,
            "fault_cleared": 0,
            "task_error_m": float(result["task_error_m"]),
        }

    # Correct semantic action: execute its Stage 1 low-level primitive.
    if action == "RETRY_MOTION":
        # Retry the currently planned motion. If an object-displacement fault
        # remains second, this does NOT silently replan to the shifted object.
        target = np.asarray(
            ctx["planned_hover"],
            dtype=float,
        )

        result = mod.execute_shared_action(
            "RETRY_MOTION",
            ctx,
            target,
        )

    elif action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        target = np.asarray(
            episode_state["actual_hover"],
            dtype=float,
        )

        result = mod.execute_shared_action(
            "REPLAN_ARM_TO_OBSERVED_OBJECT",
            ctx,
            target,
        )

    elif action == "RETRY_ARM_IK":
        # Re-run IK against the current plan only.
        target = np.asarray(
            ctx["planned_hover"],
            dtype=float,
        )

        result = mod.execute_ik_failure_recovery(
            "RETRY_ARM_IK",
            ctx,
            target,
        )

    elif action == "REACQUIRE_OBJECT":
        target = np.asarray(
            episode_state["actual_hover"],
            dtype=float,
        )

        result = mod.execute_reacquire_recovery(
            "REACQUIRE_OBJECT",
            ctx,
            target,
        )

    else:
        raise RuntimeError(f"Unknown action: {action}")

    error = float(result["task_error_m"])
    low_level_success = int(
        error <= args.verify_tolerance
    )

    fault_cleared = int(low_level_success == 1)

    if fault_cleared:
        cleared_failure = active.pop(0)

        if cleared_failure in {
            "POST_PLAN_TARGET_DISPLACEMENT",
            "POST_GRASP_OBJECT_LOSS",
        }:
            # The plan/reference is now aligned with the newly observed object.
            ctx["planned_hover"] = np.asarray(
                episode_state["actual_hover"],
                dtype=float,
            ).copy()

    return {
        "action": action,
        "expected_action": expected,
        "action_admissible": 1,
        "low_level_success": low_level_success,
        "fault_cleared": fault_cleared,
        "task_error_m": error,
    }


def run_one_episode(
    mod,
    args,
    ordered_failures,
    seed,
    selector_name,
    value_pipeline,
    features,
    xgb_model,
    inv,
    retriever,
    top_k,
):
    safe_disconnect()

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    try:
        ctx = mod.setup_episode(args)

        episode_state = inject_compound_faults(
            mod,
            ctx,
            ordered_failures,
            rng,
            args,
        )

        initial_state = observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        if selector_name == "stage2_transition_aware_search":
            planned_actions = search_depth2(
                mod,
                value_pipeline,
                episode_state,
                initial_state,
                features,
                args,
            )
        else:
            planned_actions = None

        step_rows = []

        for step in [1, 2]:
            state = observe_state(
                mod,
                ctx,
                episode_state,
                features,
                args,
            )

            if selector_name == "stage2_transition_aware_search":
                action = planned_actions[step - 1]

            elif selector_name == "stage2_myopic_value_greedy":
                action = value_greedy_action(
                    value_pipeline,
                    state,
                    features,
                )

            elif selector_name == "stage1_xgb_greedy":
                action = xgb_action(
                    xgb_model,
                    state,
                    features,
                    inv,
                )

            elif selector_name == "kb_nn1_greedy":
                action = kb_nn1_action(
                    retriever,
                    state,
                )

            elif selector_name == "kb_weighted_topk_greedy":
                action = kb_weighted_action(
                    retriever,
                    state,
                    top_k,
                )

            else:
                raise RuntimeError(
                    f"Unknown selector: {selector_name}"
                )

            before = "|".join(
                episode_state["active_failures"]
            )

            exec_row = execute_credited_action(
                mod,
                ctx,
                episode_state,
                action,
                args,
            )

            after = "|".join(
                episode_state["active_failures"]
            )

            step_rows.append(
                {
                    "step": step,
                    "selected_action": action,
                    "active_before": before,
                    "active_after": after,
                    **exec_row,
                }
            )

        success = int(
            len(episode_state["active_failures"]) == 0
        )

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector_name,
            "failure1": ordered_failures[0],
            "failure2": ordered_failures[1],
            "expected_action1": FAILURE_TO_ACTION[ordered_failures[0]],
            "expected_action2": FAILURE_TO_ACTION[ordered_failures[1]],
            "selected_action1": step_rows[0]["selected_action"],
            "selected_action2": step_rows[1]["selected_action"],
            "step1_fault_cleared": step_rows[0]["fault_cleared"],
            "step2_fault_cleared": step_rows[1]["fault_cleared"],
            "step1_low_level_success": step_rows[0]["low_level_success"],
            "step2_low_level_success": step_rows[1]["low_level_success"],
            "step1_task_error_m": step_rows[0]["task_error_m"],
            "step2_task_error_m": step_rows[1]["task_error_m"],
            "live_compound_success": success,
            "remaining_failures": "|".join(
                episode_state["active_failures"]
            ),
            "episode_runtime_s": time.perf_counter() - t0,
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "selector": selector_name,
            "failure1": ordered_failures[0],
            "failure2": ordered_failures[1],
            "expected_action1": FAILURE_TO_ACTION[ordered_failures[0]],
            "expected_action2": FAILURE_TO_ACTION[ordered_failures[1]],
            "selected_action1": "",
            "selected_action2": "",
            "step1_fault_cleared": np.nan,
            "step2_fault_cleared": np.nan,
            "step1_low_level_success": np.nan,
            "step2_low_level_success": np.nan,
            "step1_task_error_m": np.nan,
            "step2_task_error_m": np.nan,
            "live_compound_success": np.nan,
            "remaining_failures": "",
            "episode_runtime_s": time.perf_counter() - t0,
        }

    finally:
        safe_disconnect()


def summarize(df):
    good = df.loc[df["run_ok"].eq(1)].copy()

    overall = (
        good.groupby("selector")
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_fault_cleared",
                "mean",
            ),
            step2_clear_rate=(
                "step2_fault_cleared",
                "mean",
            ),
            mean_runtime_s=(
                "episode_runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    overall.insert(
        1,
        "ordered_pair",
        "OVERALL",
    )

    good["ordered_pair"] = (
        good["failure1"]
        + " -> "
        + good["failure2"]
    )

    pair = (
        good.groupby(
            ["selector", "ordered_pair"],
            sort=True,
        )
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_fault_cleared",
                "mean",
            ),
            step2_clear_rate=(
                "step2_fault_cleared",
                "mean",
            ),
            mean_runtime_s=(
                "episode_runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    return pd.concat(
        [overall, pair],
        ignore_index=True,
    )


def main():
    cli = parse_args()

    ensure_stage1_python()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mod = load_stage1_module()
    args = stage1_args(mod, cli.gui)

    (
        value_pipeline,
        features,
        xgb_model,
        inv,
    ) = load_models()

    retriever = load_retriever(features)

    pairs = compatible_ordered_pairs()

    selectors = [
        "stage2_transition_aware_search",
        "stage2_myopic_value_greedy",
        "stage1_xgb_greedy",
        "kb_nn1_greedy",
        "kb_weighted_topk_greedy",
    ]

    print("=" * 140)
    print("STAGE 2 — EXPERIMENT 07: LIVE TWO-STEP COMPOUND RECOVERY")
    print("=" * 140)
    print(f"Compatible ordered pair families: {len(pairs)}")
    print(f"Trials per ordered pair:          {cli.trials_per_pair}")
    print(f"Selectors:                        {len(selectors)}")
    print(
        f"Total live PyBullet episodes:     "
        f"{len(pairs) * cli.trials_per_pair * len(selectors)}"
    )
    print()

    rows = []

    for pair_index, pair in enumerate(pairs):
        print("-" * 140)
        print(
            f"{pair[0]} -> {pair[1]}  |  "
            f"{FAILURE_TO_ACTION[pair[0]]} -> "
            f"{FAILURE_TO_ACTION[pair[1]]}"
        )

        for trial in range(cli.trials_per_pair):
            seed = (
                cli.seed
                + pair_index * 10000
                + trial
            )

            for selector in selectors:
                row = run_one_episode(
                    mod=mod,
                    args=args,
                    ordered_failures=pair,
                    seed=seed,
                    selector_name=selector,
                    value_pipeline=value_pipeline,
                    features=features,
                    xgb_model=xgb_model,
                    inv=inv,
                    retriever=retriever,
                    top_k=cli.top_k,
                )

                row["trial"] = trial
                row["matched_seed"] = seed
                rows.append(row)

                print(
                    f"  trial={trial:02d} seed={seed} "
                    f"{selector:31s} "
                    f"a1={row['selected_action1']:31s} "
                    f"a2={row['selected_action2']:31s} "
                    f"success={row['live_compound_success']} "
                    f"{'OK' if row['run_ok'] else 'ERROR'}"
                )

    df = pd.DataFrame(rows)

    episodes_path = (
        RESULTS_DIR
        / "experiment07_live_compound_episodes.csv"
    )

    errors_path = (
        RESULTS_DIR
        / "experiment07_live_compound_errors.csv"
    )

    summary_path = (
        RESULTS_DIR
        / "experiment07_live_compound_summary.csv"
    )

    df.to_csv(
        episodes_path,
        index=False,
    )

    errors = df.loc[
        df["run_ok"].eq(0)
    ].copy()

    errors.to_csv(
        errors_path,
        index=False,
    )

    summary = summarize(df)

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 140)
    print("EXPERIMENT 07 LIVE COMPOUND SUMMARY")
    print("=" * 140)

    overall = summary.loc[
        summary["ordered_pair"].eq("OVERALL")
    ].copy()

    preferred = {
        name: i
        for i, name in enumerate(selectors)
    }

    overall["_order"] = overall["selector"].map(
        preferred
    )

    overall = overall.sort_values(
        ["_order", "selector"]
    ).drop(columns="_order")

    print(overall.to_string(index=False))

    print()
    print(
        f"Backend errors: {len(errors)}/{len(df)}"
    )

    if len(errors):
        print(
            errors[
                [
                    "failure1",
                    "failure2",
                    "trial",
                    "selector",
                    "error",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

    print()
    print("Saved:")
    for path in [
        episodes_path,
        errors_path,
        summary_path,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation boundary: this IS sequential execution in one continuous "
        "PyBullet world. However, actuator-jam and transient-IK faults are "
        "controlled semantic latches inherited from Stage 1 rather than "
        "high-fidelity actuator/solver physics. Report it as controlled live "
        "simulator compound-failure execution."
    )


if __name__ == "__main__":
    main()
