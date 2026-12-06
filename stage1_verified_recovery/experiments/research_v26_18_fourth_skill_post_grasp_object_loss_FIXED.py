r"""
experiments/research_v26_continual_teacher_student_flywheel.py

V26.18 RESEARCH: robust continual learning with retryable teacher calls and execution-level retention.

Runs from:
    C:\robot_research\pybullet_failure_recover_mir250_ur5

Core idea
---------
A lightweight Adaptive XGB handles routine recovery locally. When its recovery
does not solve a physically instantiated failure, the system escalates that
exception to an LLM teacher. Only teacher actions that are EXECUTED and
VERIFIED as successful are accepted as labels. Validated teacher recoveries are
periodically distilled back into a new XGB candidate. A replay gate prevents
promotion if prior competence changes too much.

Unlike V19-V25, the entire loop is automatic:

    operate
      -> generate/encounter failure
      -> local XGB recovery
      -> verify
      -> if unresolved: LLM teacher
      -> execute teacher recovery
      -> verify
      -> retain only validated successes
      -> periodically train candidate XGB
      -> replay/retention gate
      -> promote if safe
      -> continue operating

V26 begins from V21 by default because V21 already knows the actuator-jam
RETRY_MOTION skill but does not yet know the target-displacement
REPLAN_ARM_TO_OBSERVED_OBJECT skill. This makes teacher-dependence reduction
observable within one continual run.

Failure stream
--------------
1. TRANSIENT_ACTUATOR_JAM
      Observable pattern: stable target, repeated execution no-progress.
      Desired recovery: RETRY_MOTION.
      V21 should already handle this locally.

2. POST_PLAN_TARGET_DISPLACEMENT
      Object is physically moved in the UR5e + Robotiq PyBullet workcell after
      the arm target was planned.
      Desired recovery: REPLAN_ARM_TO_OBSERVED_OBJECT.
      V21 should initially fail, causing teacher escalation.

The script is intentionally extensible: add new failure generators and recovery
validators later without changing the continual-learning machinery.

Recommended pilot
-----------------
py experiments\research_v26_continual_teacher_student_flywheel.py --rounds 4 --episodes-per-round 12 --seed 38027

Larger run
----------
py experiments\research_v26_continual_teacher_student_flywheel.py --rounds 6 --episodes-per-round 24 --seed 38027

Use a stronger Ollama teacher
-----------------------------
py experiments\research_v26_continual_teacher_student_flywheel.py --rounds 6 --episodes-per-round 24 --seed 38027 --model YOUR_OLLAMA_MODEL

Outputs
-------
models/open_world_v26_18_four_skill_adaptive_xgb.joblib
models/research_v26_18_student_round_XX.joblib

data/research_v26_18_episodes.csv
data/research_v26_18_new_validated_teacher_memory.csv
data/research_v26_18_training_history.csv

results/research_v26_18_round_summary.csv
results/research_v26_18_promotion_history.csv
results/research_v26_18_learning_curve.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
import requests


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V24_PATH = EXP / "research_v24_ur5e_workcell_transfer_OWN_REPO.py"
V20_PATH = EXP / "research_v20_distill_validated_llm_to_adaptive_xgb.py"

DEFAULT_STUDENT_PATH = MOD / "open_world_v26_16_invariant_coverage_adaptive_xgb.joblib"
FINAL_MODEL_OUT = MOD / "open_world_v26_18_four_skill_adaptive_xgb.joblib"

EPISODES_OUT = DATA / "research_v26_18_episodes.csv"
MEMORY_OUT = DATA / "research_v26_18_new_validated_teacher_memory.csv"
TRAINING_HISTORY_OUT = DATA / "research_v26_18_training_history.csv"

ROUND_OUT = RES / "research_v26_18_round_summary.csv"
PROMOTION_OUT = RES / "research_v26_18_promotion_history.csv"
CURVE_OUT = RES / "research_v26_18_learning_curve.png"
KB_OUT = DATA / "research_v26_18_validated_recovery_kb.csv"
SEMANTIC_AUDIT_OUT = RES / "research_v26_18_invariant_training_audit.csv"


FAILURE_TYPES = [
    "TRANSIENT_ACTUATOR_JAM",
    "POST_PLAN_TARGET_DISPLACEMENT",
    "TRANSIENT_IK_FAILURE",
    "POST_GRASP_OBJECT_LOSS",
]

ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
    "REACQUIRE_OBJECT",
]

SKILL_GUIDE = {
    "REPLAN_BASE_PATH":
        "Use when a mobile-base route is physically blocked.",
    "SEARCH_AND_REOBSERVE":
        "Use when perception is missing, uncertain, occluded, or contradictory.",
    "CORRECT_BASE_POSE":
        "Use when mobile-base localization or pose error is elevated.",
    "REPLAN_ARM_TO_OBSERVED_OBJECT":
        "Use when the observed object position differs from the stale planned arm target. This is the correct action when target_shift_detected=1 and stale_planned_target_differs_from_observed_target=1.",
    "RETRY_ARM_IK":
        "Use ONLY when ik_failed=1. If ik_failed=0, DO NOT choose RETRY_ARM_IK.",
    "RETRY_MOTION":
        "Use when target_shift_detected=0, sensing/target position remain stable, and a commanded motion produced no physical progress.",
    "REACQUIRE_OBJECT":
        "Use when the object had already been grasped/acquired, then was lost or dropped from the gripper, and must be reacquired before the task can continue.",
}

EXPECTED_ACTION = {
    "TRANSIENT_ACTUATOR_JAM": "RETRY_MOTION",
    "POST_PLAN_TARGET_DISPLACEMENT": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRANSIENT_IK_FAILURE": "RETRY_ARM_IK",
    "POST_GRASP_OBJECT_LOSS": "REACQUIRE_OBJECT",
}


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

    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--episodes-per-round", type=int, default=12)
    ap.add_argument("--seed", type=int, default=38027)

    ap.add_argument(
        "--student-model",
        type=str,
        default=str(DEFAULT_STUDENT_PATH),
        help="Initial three-skill Adaptive XGB bundle. Default is frozen V26.16.",
    )

    ap.add_argument(
        "--target-fraction",
        type=float,
        default=1.00,
        help="Diagnostic default is target-displacement only.",
    )

    ap.add_argument("--min-displacement", type=float, default=0.05)
    ap.add_argument("--max-displacement", type=float, default=0.14)

    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=0.001)
    ap.add_argument("--hover-height", type=float, default=0.10)
    ap.add_argument("--verify-tolerance", type=float, default=0.015)
    ap.add_argument("--path-step", type=float, default=0.008)

    ap.add_argument(
        "--update-min-new-validated",
        type=int,
        default=4,
        help="Minimum newly validated teacher recoveries before candidate training.",
    )
    ap.add_argument(
        "--prior-validated-memory",
        type=str,
        default=str(DATA / "research_v26_16_validated_recovery_kb.csv"),
        help="Prior execution-validated recovery memory; default is V19 actuator-jam data.",
    )
    ap.add_argument(
        "--min-prior-validated-per-skill",
        type=int,
        default=4,
        help="Minimum prior validated rows required for a retained recovery skill.",
    )
    ap.add_argument(
        "--required-prior-jam",
        type=int,
        default=5,
        help="Required RETRY_MOTION rows in the prior validated KB.",
    )
    ap.add_argument(
        "--required-prior-target",
        type=int,
        default=12,
        help="Required REPLAN_ARM_TO_OBSERVED_OBJECT rows in the prior validated KB.",
    )
    ap.add_argument(
        "--required-prior-ik",
        type=int,
        default=12,
        help="Required RETRY_ARM_IK rows in the prior validated KB.",
    )
    ap.add_argument(
        "--min-slip",
        type=float,
        default=0.04,
        help="Minimum post-grasp object-loss displacement in meters.",
    )
    ap.add_argument(
        "--max-slip",
        type=float,
        default=0.08,
        help="Maximum post-grasp object-loss displacement in meters.",
    )
    ap.add_argument("--augment-per-case", type=int, default=15)
    ap.add_argument(
        "--visibility-low",
        type=float,
        default=0.40,
        help="Lower bound for nuisance-only visibility coverage augmentation.",
    )
    ap.add_argument(
        "--depth-low",
        type=float,
        default=0.40,
        help="Lower bound for nuisance-only valid-depth coverage augmentation.",
    )
    ap.add_argument(
        "--perception-confidence-low",
        type=float,
        default=0.70,
        help="Lower bound for nuisance-only perception-confidence coverage.",
    )
    ap.add_argument(
        "--lidar-confidence-low",
        type=float,
        default=0.80,
        help="Lower bound for nuisance-only LiDAR-confidence coverage.",
    )
    ap.add_argument(
        "--jam-shift-noise-max",
        type=float,
        default=0.015,
        help=(
            "Maximum non-actionable estimated-shift noise for RETRY_MOTION "
            "coverage. Must remain well below target-displacement magnitudes."
        ),
    )
    ap.add_argument("--teacher-weight", type=float, default=8.0)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--max-replay-rows", type=int, default=5000)

    ap.add_argument(
        "--min-replay-agreement",
        type=float,
        default=0.995,
        help="Candidate must agree with current student on at least this fraction of replay states.",
    )
    ap.add_argument(
        "--min-teaching-fit",
        type=float,
        default=0.95,
        help="Candidate must reproduce at least this fraction of validated teacher labels.",
    )
    ap.add_argument(
        "--min-jam-probe-retention",
        type=float,
        default=0.95,
        help="Legacy diagnostic threshold; synthetic jam probe is reported but no longer gates promotion.",
    )

    ap.add_argument("--model", type=str, default="qwen3:4b")
    ap.add_argument("--ollama-url", type=str, default="http://localhost:11434/api/chat")
    ap.add_argument("--ollama-timeout", type=int, default=600)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=180)
    ap.add_argument(
        "--ollama-retries",
        type=int,
        default=2,
        help="Retry a failed/timed-out Ollama teacher call this many additional times.",
    )
    ap.add_argument(
        "--jam-retention-episodes",
        type=int,
        default=20,
        help="Held-out execution-level actuator-jam episodes used as the promotion retention gate.",
    )
    ap.add_argument(
        "--min-jam-joint-retention",
        type=float,
        default=0.95,
        help=(
            "Minimum held-out actuator-jam joint retention rate for promotion: "
            "the candidate must select RETRY_MOTION AND verify execution success."
        ),
    )
    ap.add_argument(
        "--target-retention-episodes",
        type=int,
        default=20,
        help="Held-out POST_PLAN_TARGET_DISPLACEMENT episodes for old-skill retention.",
    )
    ap.add_argument(
        "--min-target-joint-retention",
        type=float,
        default=0.95,
        help=(
            "Minimum held-out target-displacement joint retention rate: "
            "candidate must select REPLAN_ARM_TO_OBSERVED_OBJECT AND verify execution success."
        ),
    )
    ap.add_argument(
        "--ik-retention-episodes",
        type=int,
        default=20,
        help="Held-out TRANSIENT_IK_FAILURE episodes for old-skill retention.",
    )
    ap.add_argument(
        "--min-ik-joint-retention",
        type=float,
        default=0.95,
        help=(
            "Minimum held-out IK-failure joint retention rate: "
            "candidate must select RETRY_ARM_IK AND verify execution success."
        ),
    )

    ap.add_argument("--gui", action="store_true")

    return ap.parse_args()


def int_to_action(bundle):
    return {int(v): str(k) for k, v in bundle["action_mapping"].items()}


def action_to_int(bundle):
    return {str(k): int(v) for k, v in bundle["action_mapping"].items()}


def load_student(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Initial student model not found:\n  {path}")
    bundle = joblib.load(path)
    required = {"model", "features", "action_mapping"}
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(f"Student bundle missing keys: {sorted(missing)}")
    return bundle


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, v24.HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])

    confidence = np.nan
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(X)[0]))

    return inv[pred], confidence


def skill_guide_text():
    return "\n".join(
        f"- {a}: {SKILL_GUIDE[a]}"
        for a in ALLOWED_ACTIONS
    )


def _teacher_error_type_from_exception(exc):
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return "TIMEOUT"
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return "TIMEOUT"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "CONNECTION_ERROR"
    return "REQUEST_ERROR"


def warmup_teacher(args):
    """
    Warm the Ollama model once before the experiment so model loading is not
    confounded with the first experimental teacher call.
    """
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": "/no_think\nReply with exactly: READY",
            }
        ],
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.0,
            "num_ctx": min(args.num_ctx, 512),
            "num_predict": 8,
        },
    }

    last_error = ""
    for attempt in range(args.ollama_retries + 1):
        try:
            r = requests.post(
                args.ollama_url,
                json=payload,
                timeout=args.ollama_timeout,
            )
            if r.ok:
                return True, ""
            last_error = f"HTTP {r.status_code}: {r.text}"
        except requests.RequestException as exc:
            last_error = str(exc)

        if attempt < args.ollama_retries:
            time.sleep(2.0)

    return False, last_error


def call_teacher(args, observable):
    """
    Robust Qwen answer-first teacher interface.

    V26.18 retains:
      - up to N retries after timeout/request failure
      - timeout/error types are explicitly separated from parse errors
      - raw output remains auditable
      - no correct action is supplied to the teacher
    """
    num_to_action = {
        "1": "REPLAN_BASE_PATH",
        "2": "SEARCH_AND_REOBSERVE",
        "3": "CORRECT_BASE_POSE",
        "4": "REPLAN_ARM_TO_OBSERVED_OBJECT",
        "5": "RETRY_ARM_IK",
        "6": "RETRY_MOTION",
        "7": "REACQUIRE_OBJECT",
    }
    action_to_num = {v: k for k, v in num_to_action.items()}

    prompt = f"""/no_think

Put your recovery decision on the FIRST line in exactly this form:

ANSWER: <1-7>

You may give a short explanation only AFTER the answer line.

OBSERVATIONS:
- object_detected: {observable.get("object_detected")}
- perception_confidence: {observable.get("perception_confidence")}
- estimated_target_shift_m: {observable.get("estimated_target_shift_m")}
- shift_measurement_available: {observable.get("shift_measurement_available")}
- target_shift_detected: {observable.get("target_shift_detected")}
- target_shift_confident: {observable.get("target_shift_confident")}
- stale_planned_target_differs_from_observed_target: {observable.get("stale_planned_target_differs_from_observed_target")}
- no_progress_count: {observable.get("no_progress_count")}
- state_change_magnitude: {observable.get("state_change_magnitude")}
- ik_failed: {observable.get("ik_failed")}
- previous_local_action: {observable.get("previous_local_action")}
- previous_local_action_resolved_problem: {observable.get("previous_local_action_resolved_problem")}
- object_was_grasped: {observable.get("object_was_grasped")}
- grasp_lost: {observable.get("grasp_lost")}
- object_in_gripper: {observable.get("object_in_gripper")}
- gripper_command_closed: {observable.get("gripper_command_closed")}

RECOVERY OPTIONS:
1 = REPLAN_BASE_PATH
    Recompute the mobile-base route around a physical path blockage.

2 = SEARCH_AND_REOBSERVE
    Search/reobserve when perception is missing, uncertain, occluded, or contradictory.

3 = CORRECT_BASE_POSE
    Correct mobile-base localization or pose error.

4 = REPLAN_ARM_TO_OBSERVED_OBJECT
    Replan the arm using the object's currently observed position when the old arm target is stale.

5 = RETRY_ARM_IK
    Retry inverse kinematics when IK actually failed.

6 = RETRY_MOTION
    Retry the same motion when the target remains valid but execution made no progress.

7 = REACQUIRE_OBJECT
    Reacquire an object that had already been grasped/acquired but was subsequently lost or dropped from the gripper.
    Do not use this for a pre-grasp stale target; that remains option 4.

Select the SINGLE BEST recovery using only the observations.
Remember: FIRST LINE MUST BE `ANSWER: <1-7>`.
"""

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "/no_think\n"
                    "You are a robot recovery classifier. "
                    "Put the selected option number on the first line as "
                    "ANSWER: <1-7>. Do not reason before the answer."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.0,
            "num_ctx": args.num_ctx,
            "num_predict": 256,
        },
    }

    total_t0 = time.perf_counter()
    last_error = ""
    last_error_type = ""
    attempts_used = 0

    r = None
    for attempt in range(args.ollama_retries + 1):
        attempts_used = attempt + 1
        try:
            r = requests.post(
                args.ollama_url,
                json=payload,
                timeout=args.ollama_timeout,
            )
            if r.ok:
                break
            last_error = f"HTTP {r.status_code}: {r.text}"
            last_error_type = "HTTP_ERROR"
            r = None
        except requests.RequestException as exc:
            last_error = str(exc)
            last_error_type = _teacher_error_type_from_exception(exc)
            r = None

        if attempt < args.ollama_retries:
            time.sleep(2.0)

    latency = time.perf_counter() - total_t0

    if r is None:
        return {
            "ok": False,
            "action": "",
            "numeric_choice": "",
            "reason": "",
            "raw_response": "",
            "latency_s": latency,
            "error": last_error,
            "error_type": last_error_type or "REQUEST_ERROR",
            "attempts": attempts_used,
        }

    try:
        raw = str(r.json()["message"]["content"]).strip()
    except Exception as exc:
        return {
            "ok": False,
            "action": "",
            "numeric_choice": "",
            "reason": "",
            "raw_response": "",
            "latency_s": latency,
            "error": f"Response extraction error: {exc}",
            "error_type": "RESPONSE_ERROR",
            "attempts": attempts_used,
        }

    import re

    m = re.search(r"\bANSWER\s*:\s*([1-7])\b", raw, flags=re.IGNORECASE)
    if m:
        d = m.group(1)
        return {
            "ok": True, "action": num_to_action[d], "numeric_choice": d,
            "reason": "", "raw_response": raw, "latency_s": latency,
            "error": "", "error_type": "", "attempts": attempts_used,
        }

    first_line = ""
    for line in raw.splitlines():
        if line.strip():
            first_line = line.strip()
            break

    cleaned = first_line.strip().strip("`'\" .,:;[]{}()")
    if cleaned in num_to_action:
        d = cleaned
        return {
            "ok": True, "action": num_to_action[d], "numeric_choice": d,
            "reason": "", "raw_response": raw, "latency_s": latency,
            "error": "", "error_type": "", "attempts": attempts_used,
        }

    patterns = [
        r"(?:choice|answer|option|recovery)\s*(?:is|=|:)?\s*([1-7])\b",
        r"\b([1-7])\s*$",
    ]
    nums = []
    for pat in patterns:
        nums.extend(re.findall(pat, raw, flags=re.IGNORECASE))
    nums = sorted(set(nums))

    if len(nums) == 1:
        d = nums[0]
        return {
            "ok": True, "action": num_to_action[d], "numeric_choice": d,
            "reason": "", "raw_response": raw, "latency_s": latency,
            "error": "", "error_type": "", "attempts": attempts_used,
        }

    upper = raw.upper()
    actions = [a for a in ALLOWED_ACTIONS if a in upper]
    if len(actions) == 1:
        a = actions[0]
        return {
            "ok": True, "action": a, "numeric_choice": action_to_num[a],
            "reason": "", "raw_response": raw, "latency_s": latency,
            "error": "", "error_type": "", "attempts": attempts_used,
        }

    if len(nums) > 1:
        err = f"Ambiguous numeric response; choices found: {nums}"
    elif len(actions) > 1:
        err = f"Ambiguous action response; actions found: {actions}"
    else:
        err = "No unambiguous recovery choice found in teacher output."

    return {
        "ok": False,
        "action": "",
        "numeric_choice": "",
        "reason": "",
        "raw_response": raw,
        "latency_s": latency,
        "error": err,
        "error_type": "PARSE_ERROR",
        "attempts": attempts_used,
    }


def sample_target_displacement(cell_id, rng, args):
    old_pos, old_orn = p.getBasePositionAndOrientation(cell_id)
    old_pos = np.asarray(old_pos, dtype=float)

    for _ in range(100):
        radius = float(
            rng.uniform(args.min_displacement, args.max_displacement)
        )
        theta = float(rng.uniform(-math.pi, math.pi))

        new_pos = old_pos.copy()
        new_pos[0] += radius * math.cos(theta)
        new_pos[1] += radius * math.sin(theta)

        if (
            0.84 <= new_pos[0] <= 1.14
            and 0.04 <= new_pos[1] <= 0.36
        ):
            p.resetBasePositionAndOrientation(
                cell_id,
                new_pos.tolist(),
                old_orn,
            )
            for _ in range(12):
                p.stepSimulation()

            actual = v24.get_body_pos(cell_id)
            measured = float(
                np.linalg.norm(actual[:2] - old_pos[:2])
            )
            return actual, measured

    raise RuntimeError("Could not sample a valid target displacement.")


def setup_episode(args):
    _, table_top_z = v24.connect_world(args.gui)

    cell_id, initial_cell = v24.spawn_cell(table_top_z)
    robot = v24.spawn_robot(table_top_z)
    planner = v24.CartesianPathPlanner(path_step=args.path_step)
    _, quat = v24.get_tcp(robot)

    planned_hover = (
        initial_cell
        + np.array([0.0, 0.0, args.hover_height])
    )

    return {
        "cell_id": cell_id,
        "initial_cell": np.asarray(initial_cell, dtype=float),
        "robot": robot,
        "planner": planner,
        "quat": quat,
        "planned_hover": planned_hover,
    }


def build_state(features, shift_m, no_progress_count):
    return v24.feature_state(
        features,
        shift_m,
        no_progress_count,
    )


def execute_shared_action(
    action,
    ctx,
    actual_hover,
):
    return v24.execute_recovery(
        action,
        ctx["robot"],
        ctx["planner"],
        ctx["quat"],
        ctx["planned_hover"],
        actual_hover,
    )


def target_displacement_episode(
    round_id,
    episode_id,
    rng,
    args,
    model,
    features,
    inv,
):
    """
    Physically moves the object after planning. The student acts first. If the
    selected local recovery fails verification, the teacher gets the exception.
    """
    ctx = setup_episode(args)

    try:
        actual_cell, shift_m = sample_target_displacement(
            ctx["cell_id"],
            rng,
            args,
        )
        actual_hover = (
            actual_cell
            + np.array([0.0, 0.0, args.hover_height])
        )

        # Establish task-level repeated no-progress with the stale plan.
        previous_error = None
        no_progress = 0
        stale_attempts = 0

        while no_progress < args.progress_patience:
            stale_attempts += 1

            move = v24.execute_cartesian(
                ctx["robot"],
                ctx["planner"],
                ctx["planned_hover"],
                ctx["quat"],
            )

            err = float(
                np.linalg.norm(
                    np.asarray(move["final_tcp"])
                    - actual_hover
                )
            )

            if previous_error is not None:
                improvement = previous_error - err
                if improvement <= args.progress_epsilon:
                    no_progress += 1
                else:
                    no_progress = 0

            previous_error = err

            if stale_attempts >= args.progress_patience + 3:
                break

        state = build_state(
            features,
            shift_m,
            no_progress,
        )

        local_action, local_conf = predict(
            model,
            features,
            inv,
            state,
        )

        local_result = execute_shared_action(
            local_action,
            ctx,
            actual_hover,
        )
        local_success = int(
            local_result["task_error_m"]
            <= args.verify_tolerance
        )

        teacher_called = 0
        teacher_action = ""
        teacher_numeric_choice = ""
        teacher_success = 0
        teacher_latency = 0.0
        teacher_reason = ""
        teacher_raw_response = ""
        teacher_error = ""
        teacher_error_type = ""
        teacher_attempts = 0
        teacher_task_error_m = np.nan
        forced_replan_control_success = 0
        forced_replan_control_error_m = np.nan
        final_success = local_success

        validated_row = None

        if not local_success:
            teacher_called = 1

            observable = {
                "object_detected": 1,
                "perception_confidence": 0.98,
                "estimated_target_shift_m": round(float(shift_m), 5),
                "shift_measurement_available": 1,
                "target_shift_detected": 1,
                "target_shift_confident": 1,
                "stale_planned_target_differs_from_observed_target": 1,
                "no_progress_count": int(no_progress),
                "state_change_magnitude": 0.0,
                "ik_failed": 0,
                "previous_local_action": local_action,
                "previous_local_action_resolved_problem": 0,
            }

            proposal = call_teacher(args, observable)
            teacher_latency = float(proposal["latency_s"])
            teacher_raw_response = proposal.get("raw_response", "")
            teacher_error_type = proposal.get("error_type", "")
            teacher_attempts = int(proposal.get("attempts", 1))

            if proposal["ok"]:
                teacher_action = proposal["action"]
                teacher_numeric_choice = proposal.get("numeric_choice", "")
                teacher_reason = proposal["reason"]

                teacher_result = execute_shared_action(
                    teacher_action,
                    ctx,
                    actual_hover,
                )

                teacher_task_error_m = float(teacher_result["task_error_m"])
                teacher_success = int(
                    teacher_task_error_m
                    <= args.verify_tolerance
                )
                final_success = teacher_success

                # DIAGNOSTIC CONTROL:
                # If the teacher's chosen action fails, immediately execute the
                # known-correct target-displacement recovery in the SAME episode.
                # This isolates teacher-selection error from execution-state error.
                if not teacher_success:
                    forced = execute_shared_action(
                        "REPLAN_ARM_TO_OBSERVED_OBJECT",
                        ctx,
                        actual_hover,
                    )
                    forced_replan_control_error_m = float(
                        forced["task_error_m"]
                    )
                    forced_replan_control_success = int(
                        forced_replan_control_error_m
                        <= args.verify_tolerance
                    )

                if teacher_success:
                    validated_row = {
                        **{
                            f: float(
                                state.get(
                                    f,
                                    v24.HISTORY_DEFAULTS.get(f, 0.0),
                                )
                            )
                            for f in features
                        },
                        "round": round_id,
                        "episode": episode_id,
                        "failure_family": "POST_PLAN_TARGET_DISPLACEMENT",
                        "validated_action": teacher_action,
                        "physical_shift_m": shift_m,
                        "teacher_latency_s": teacher_latency,
                        "teacher_numeric_choice": teacher_numeric_choice,
                        "teacher_reason": teacher_reason,
                        "teacher_raw_response": teacher_raw_response,
                        "validated_success": 1,
                    }
            else:
                teacher_error = proposal["error"]

                forced = execute_shared_action(
                    "REPLAN_ARM_TO_OBSERVED_OBJECT",
                    ctx,
                    actual_hover,
                )
                forced_replan_control_error_m = float(
                    forced["task_error_m"]
                )
                forced_replan_control_success = int(
                    forced_replan_control_error_m
                    <= args.verify_tolerance
                )

        return {
            "round": round_id,
            "episode": episode_id,
            "failure_family": "POST_PLAN_TARGET_DISPLACEMENT",
            "physical_shift_m": shift_m,
            "no_progress_count": no_progress,
            "local_action": local_action,
            "local_confidence": local_conf,
            "local_success": local_success,
            "teacher_called": teacher_called,
            "teacher_action": teacher_action,
            "teacher_numeric_choice": teacher_numeric_choice,
            "teacher_success": teacher_success,
            "teacher_latency_s": teacher_latency,
            "teacher_reason": teacher_reason,
            "teacher_raw_response": teacher_raw_response,
            "teacher_error": teacher_error,
            "teacher_error_type": teacher_error_type,
            "teacher_attempts": teacher_attempts,
            "teacher_task_error_m": teacher_task_error_m,
            "forced_replan_control_success": forced_replan_control_success,
            "forced_replan_control_error_m": forced_replan_control_error_m,
            "final_success": int(final_success),
        }, validated_row

    finally:
        try:
            p.disconnect()
        except Exception:
            pass



def execute_ik_failure_recovery(action, ctx, actual_hover):
    """
    Fault-injection semantics for a transient IK-solver failure.

    The target itself is valid and unchanged, but the previous attempt failed
    at inverse kinematics. RETRY_ARM_IK explicitly re-invokes the IK/planning
    path and is allowed to execute. Other recovery actions do not clear the
    injected IK-failure latch in this episode.

    This makes the recovery family semantically distinct from actuator jam
    (RETRY_MOTION) and stale target displacement
    (REPLAN_ARM_TO_OBSERVED_OBJECT).
    """
    if action == "RETRY_ARM_IK":
        return execute_shared_action(
            "RETRY_ARM_IK",
            ctx,
            actual_hover,
        )

    tcp, _ = v24.get_tcp(ctx["robot"])
    return {
        "dense_slices": 0,
        "controller_reached_last": 0,
        "controller_pos_err": np.nan,
        "controller_ori_err": np.nan,
        "final_tcp": np.asarray(tcp, dtype=float),
        "task_error_m": float(
            np.linalg.norm(np.asarray(tcp, dtype=float) - actual_hover)
        ),
    }


def transient_ik_failure_episode(
    round_id,
    episode_id,
    rng,
    args,
    model,
    features,
    inv,
):
    """
    New V26.18 failure family.

    Observable state:
      - target visible and unchanged
      - no target shift
      - IK failure explicitly observed
      - no base/perception problem

    Correct recovery:
      RETRY_ARM_IK

    The correct action is counted as validated knowledge only if it is executed
    and reaches the verified task target.
    """
    ctx = setup_episode(args)

    try:
        actual_hover = ctx["planned_hover"].copy()

        state = build_state(
            features,
            shift_m=0.0,
            no_progress_count=0,
        )

        # Make the failure observable to the local learner.
        if "ik_failed" in state:
            state["ik_failed"] = 1.0
        if "no_progress_count" in state:
            state["no_progress_count"] = 0.0
        if "same_action_count" in state:
            state["same_action_count"] = 0.0
        if "repeated_no_progress_flag" in state:
            state["repeated_no_progress_flag"] = 0.0
        if "state_change_magnitude" in state:
            state["state_change_magnitude"] = 0.0

        local_action, local_conf = predict(
            model,
            features,
            inv,
            state,
        )

        local_result = execute_ik_failure_recovery(
            local_action,
            ctx,
            actual_hover,
        )

        local_task_success = int(
            local_result["task_error_m"] <= args.verify_tolerance
        )
        local_success = int(
            local_action == "RETRY_ARM_IK"
            and local_task_success
        )

        teacher_called = 0
        teacher_action = ""
        teacher_numeric_choice = ""
        teacher_success = 0
        teacher_latency = 0.0
        teacher_reason = ""
        teacher_raw_response = ""
        teacher_error = ""
        teacher_error_type = ""
        teacher_attempts = 0
        teacher_task_error_m = np.nan

        forced_correct_success = 0
        forced_correct_error_m = np.nan

        final_success = local_success
        validated_row = None

        if not local_success:
            teacher_called = 1

            observable = {
                "object_detected": 1,
                "perception_confidence": 0.98,
                "estimated_target_shift_m": 0.0,
                "shift_measurement_available": 1,
                "target_shift_detected": 0,
                "target_shift_confident": 1,
                "stale_planned_target_differs_from_observed_target": 0,
                "no_progress_count": 0,
                "state_change_magnitude": 0.0,
                "ik_failed": 1,
                "previous_local_action": local_action,
                "previous_local_action_resolved_problem": 0,
            }

            proposal = call_teacher(args, observable)
            teacher_latency = float(proposal["latency_s"])
            teacher_raw_response = proposal.get("raw_response", "")
            teacher_error_type = proposal.get("error_type", "")
            teacher_attempts = int(proposal.get("attempts", 1))

            if proposal["ok"]:
                teacher_action = proposal["action"]
                teacher_numeric_choice = proposal.get("numeric_choice", "")
                teacher_reason = proposal["reason"]

                teacher_result = execute_ik_failure_recovery(
                    teacher_action,
                    ctx,
                    actual_hover,
                )

                teacher_task_error_m = float(
                    teacher_result["task_error_m"]
                )

                teacher_success = int(
                    teacher_action == "RETRY_ARM_IK"
                    and teacher_task_error_m <= args.verify_tolerance
                )
                final_success = teacher_success

                if not teacher_success:
                    forced = execute_ik_failure_recovery(
                        "RETRY_ARM_IK",
                        ctx,
                        actual_hover,
                    )
                    forced_correct_error_m = float(
                        forced["task_error_m"]
                    )
                    forced_correct_success = int(
                        forced_correct_error_m
                        <= args.verify_tolerance
                    )

                if teacher_success:
                    validated_row = {
                        **{
                            f: float(
                                state.get(
                                    f,
                                    v24.HISTORY_DEFAULTS.get(f, 0.0),
                                )
                            )
                            for f in features
                        },
                        "round": round_id,
                        "episode": episode_id,
                        "failure_family": "TRANSIENT_IK_FAILURE",
                        "validated_action": teacher_action,
                        "physical_shift_m": 0.0,
                        "teacher_latency_s": teacher_latency,
                        "teacher_numeric_choice": teacher_numeric_choice,
                        "teacher_reason": teacher_reason,
                        "teacher_raw_response": teacher_raw_response,
                        "validated_success": 1,
                    }
            else:
                teacher_error = proposal["error"]

                forced = execute_ik_failure_recovery(
                    "RETRY_ARM_IK",
                    ctx,
                    actual_hover,
                )
                forced_correct_error_m = float(
                    forced["task_error_m"]
                )
                forced_correct_success = int(
                    forced_correct_error_m
                    <= args.verify_tolerance
                )

        return {
            "round": round_id,
            "episode": episode_id,
            "failure_family": "TRANSIENT_IK_FAILURE",
            "physical_shift_m": 0.0,
            "no_progress_count": 0,
            "ik_failed_observed": 1,
            "local_action": local_action,
            "local_confidence": local_conf,
            "local_task_success": local_task_success,
            "local_success": local_success,
            "teacher_called": teacher_called,
            "teacher_action": teacher_action,
            "teacher_numeric_choice": teacher_numeric_choice,
            "teacher_success": teacher_success,
            "teacher_latency_s": teacher_latency,
            "teacher_reason": teacher_reason,
            "teacher_raw_response": teacher_raw_response,
            "teacher_error": teacher_error,
            "teacher_error_type": teacher_error_type,
            "teacher_attempts": teacher_attempts,
            "teacher_task_error_m": teacher_task_error_m,
            "forced_correct_action": "RETRY_ARM_IK",
            "forced_correct_success": forced_correct_success,
            "forced_correct_error_m": forced_correct_error_m,
            "final_success": int(final_success),
        }, validated_row

    finally:
        try:
            p.disconnect()
        except Exception:
            pass


def actuator_jam_episode(
    round_id,
    episode_id,
    rng,
    args,
    model,
    features,
    inv,
):
    """
    A transient actuator-jam episode.

    The robot has a stable target. Three intended motion attempts are suppressed
    at the execution layer to create repeated no-progress. After the jam clears,
    RETRY_MOTION executes the original planned motion and should solve the task.
    """
    ctx = setup_episode(args)

    try:
        actual_hover = ctx["planned_hover"].copy()
        shift_m = 0.0
        no_progress = args.progress_patience

        state = build_state(
            features,
            shift_m,
            no_progress,
        )

        local_action, local_conf = predict(
            model,
            features,
            inv,
            state,
        )

        # Jam has cleared at recovery time.
        local_result = execute_shared_action(
            local_action,
            ctx,
            actual_hover,
        )

        local_success = int(
            local_result["task_error_m"]
            <= args.verify_tolerance
        )

        teacher_called = 0
        teacher_action = ""
        teacher_numeric_choice = ""
        teacher_success = 0
        teacher_latency = 0.0
        teacher_reason = ""
        teacher_raw_response = ""
        teacher_error = ""
        teacher_error_type = ""
        teacher_attempts = 0
        final_success = local_success
        validated_row = None

        if not local_success:
            teacher_called = 1

            observable = {
                "object_detected": 1,
                "perception_confidence": 0.98,
                "estimated_target_shift_m": 0.0,
                "shift_measurement_available": 1,
                "target_shift_detected": 0,
                "target_shift_confident": 1,
                "stale_planned_target_differs_from_observed_target": 0,
                "no_progress_count": int(no_progress),
                "state_change_magnitude": 0.0,
                "ik_failed": 0,
                "previous_local_action": local_action,
                "previous_local_action_resolved_problem": 0,
            }

            proposal = call_teacher(args, observable)
            teacher_latency = float(proposal["latency_s"])
            teacher_raw_response = proposal.get("raw_response", "")
            teacher_error_type = proposal.get("error_type", "")
            teacher_attempts = int(proposal.get("attempts", 1))

            if proposal["ok"]:
                teacher_action = proposal["action"]
                teacher_numeric_choice = proposal.get("numeric_choice", "")
                teacher_reason = proposal["reason"]

                teacher_result = execute_shared_action(
                    teacher_action,
                    ctx,
                    actual_hover,
                )

                teacher_success = int(
                    teacher_result["task_error_m"]
                    <= args.verify_tolerance
                )
                final_success = teacher_success

                if teacher_success:
                    validated_row = {
                        **{
                            f: float(
                                state.get(
                                    f,
                                    v24.HISTORY_DEFAULTS.get(f, 0.0),
                                )
                            )
                            for f in features
                        },
                        "round": round_id,
                        "episode": episode_id,
                        "failure_family": "TRANSIENT_ACTUATOR_JAM",
                        "validated_action": teacher_action,
                        "physical_shift_m": 0.0,
                        "teacher_latency_s": teacher_latency,
                        "teacher_numeric_choice": teacher_numeric_choice,
                        "teacher_reason": teacher_reason,
                        "teacher_raw_response": teacher_raw_response,
                        "validated_success": 1,
                    }
            else:
                teacher_error = proposal["error"]

        return {
            "round": round_id,
            "episode": episode_id,
            "failure_family": "TRANSIENT_ACTUATOR_JAM",
            "physical_shift_m": 0.0,
            "no_progress_count": no_progress,
            "local_action": local_action,
            "local_confidence": local_conf,
            "local_success": local_success,
            "teacher_called": teacher_called,
            "teacher_action": teacher_action,
            "teacher_numeric_choice": teacher_numeric_choice,
            "teacher_success": teacher_success,
            "teacher_latency_s": teacher_latency,
            "teacher_reason": teacher_reason,
            "teacher_raw_response": teacher_raw_response,
            "teacher_error": teacher_error,
            "teacher_error_type": teacher_error_type,
            "teacher_attempts": teacher_attempts,
            "final_success": int(final_success),
        }, validated_row

    finally:
        try:
            p.disconnect()
        except Exception:
            pass



def sample_post_grasp_loss(cell_id, rng, args):
    """
    Move the previously acquired object to a nearby dropped/lost location.

    This is deliberately a post-acquisition failure: the object had already
    been reached before the disturbance. The displacement is therefore not
    treated as an ordinary pre-grasp stale-target event.
    """
    old_pos, old_orn = p.getBasePositionAndOrientation(cell_id)
    old_pos = np.asarray(old_pos, dtype=float)

    for _ in range(100):
        radius = float(rng.uniform(args.min_slip, args.max_slip))
        theta = float(rng.uniform(-math.pi, math.pi))

        new_pos = old_pos.copy()
        new_pos[0] += radius * math.cos(theta)
        new_pos[1] += radius * math.sin(theta)

        if (
            0.84 <= new_pos[0] <= 1.14
            and 0.04 <= new_pos[1] <= 0.36
        ):
            p.resetBasePositionAndOrientation(
                cell_id,
                new_pos.tolist(),
                old_orn,
            )
            for _ in range(12):
                p.stepSimulation()

            actual = v24.get_body_pos(cell_id)
            measured = float(
                np.linalg.norm(actual[:2] - old_pos[:2])
            )
            return actual, measured

    raise RuntimeError(
        "Could not sample a valid post-grasp object-loss displacement."
    )


def execute_reacquire_recovery(action, ctx, actual_hover):
    """
    Fault-injection semantics for post-grasp object loss.

    REACQUIRE_OBJECT clears the lost-object condition by moving back to the
    object's newly observed reacquisition pose. Other ontology actions are
    intentionally not credited as recovery for this post-grasp failure family.
    """
    if action == "REACQUIRE_OBJECT":
        return execute_shared_action(
            "REPLAN_ARM_TO_OBSERVED_OBJECT",
            ctx,
            actual_hover,
        )

    tcp, _ = v24.get_tcp(ctx["robot"])
    return {
        "dense_slices": 0,
        "controller_reached_last": 0,
        "controller_pos_err": np.nan,
        "controller_ori_err": np.nan,
        "final_tcp": np.asarray(tcp, dtype=float),
        "task_error_m": float(
            np.linalg.norm(
                np.asarray(tcp, dtype=float) - actual_hover
            )
        ),
    }


def post_grasp_object_loss_episode(
    round_id,
    episode_id,
    rng,
    args,
    model,
    features,
    inv,
):
    """
    Fourth distinct recovery skill.

    Episode:
      1) robot reaches the original object/acquisition pose,
      2) object is displaced after acquisition to emulate slip/loss,
      3) state indicates an abrupt object-state change but NOT repeated
         no-progress and NOT IK failure,
      4) correct recovery is REACQUIRE_OBJECT.

    The student does not receive an extra handcrafted grasp_lost feature.
    It must generalize from the existing recovery state representation:
      - measured object displacement,
      - high state_change_magnitude,
      - no repeated no-progress,
      - ik_failed=0.
    """
    ctx = setup_episode(args)

    try:
        # Establish that acquisition had already occurred before failure.
        acquire = v24.execute_cartesian(
            ctx["robot"],
            ctx["planner"],
            ctx["planned_hover"],
            ctx["quat"],
        )

        # v24.execute_cartesian() reports the final TCP pose but does not
        # provide a task_error_m field. Compute acquisition error explicitly.
        acquire_error_m = float(
            np.linalg.norm(
                np.asarray(acquire["final_tcp"], dtype=float)
                - np.asarray(ctx["planned_hover"], dtype=float)
            )
        )

        if acquire_error_m > args.verify_tolerance:
            raise RuntimeError(
                "Could not establish the pre-slip acquisition pose: "
                f"TCP error={acquire_error_m:.6f} m"
            )

        dropped_cell, slip_m = sample_post_grasp_loss(
            ctx["cell_id"],
            rng,
            args,
        )
        actual_hover = (
            dropped_cell
            + np.array([0.0, 0.0, args.hover_height])
        )

        state = build_state(
            features,
            shift_m=slip_m,
            no_progress_count=0,
        )

        # Distinguish post-grasp object loss from pre-grasp stale-target failure.
        if "ik_failed" in state:
            state["ik_failed"] = 0.0
        if "no_progress_count" in state:
            state["no_progress_count"] = 0.0
        if "same_action_count" in state:
            state["same_action_count"] = 0.0
        if "last_action_changed_state" in state:
            state["last_action_changed_state"] = 1.0
        if "state_change_magnitude" in state:
            state["state_change_magnitude"] = float(slip_m)
        if "repeated_no_progress_flag" in state:
            state["repeated_no_progress_flag"] = 0.0

        local_action, local_conf = predict(
            model,
            features,
            inv,
            state,
        )

        local_result = execute_reacquire_recovery(
            local_action,
            ctx,
            actual_hover,
        )
        local_task_success = int(
            local_result["task_error_m"]
            <= args.verify_tolerance
        )
        local_success = int(
            local_action == "REACQUIRE_OBJECT"
            and local_task_success
        )

        teacher_called = 0
        teacher_action = ""
        teacher_numeric_choice = ""
        teacher_success = 0
        teacher_latency = 0.0
        teacher_reason = ""
        teacher_raw_response = ""
        teacher_error = ""
        teacher_error_type = ""
        teacher_attempts = 0
        teacher_task_error_m = np.nan

        forced_correct_success = 0
        forced_correct_error_m = np.nan

        final_success = local_success
        validated_row = None

        if not local_success:
            teacher_called = 1

            observable = {
                "object_detected": 1,
                "perception_confidence": 0.98,
                "estimated_target_shift_m": round(float(slip_m), 5),
                "shift_measurement_available": 1,
                "target_shift_detected": 1,
                "target_shift_confident": 1,
                "stale_planned_target_differs_from_observed_target": 1,
                "no_progress_count": 0,
                "state_change_magnitude": round(float(slip_m), 5),
                "ik_failed": 0,
                "previous_local_action": local_action,
                "previous_local_action_resolved_problem": 0,
                "object_was_grasped": 1,
                "grasp_lost": 1,
                "object_in_gripper": 0,
                "gripper_command_closed": 1,
            }

            proposal = call_teacher(args, observable)
            teacher_latency = float(proposal["latency_s"])
            teacher_raw_response = proposal.get(
                "raw_response", ""
            )
            teacher_error_type = proposal.get(
                "error_type", ""
            )
            teacher_attempts = int(
                proposal.get("attempts", 1)
            )

            if proposal["ok"]:
                teacher_action = proposal["action"]
                teacher_numeric_choice = proposal.get(
                    "numeric_choice", ""
                )
                teacher_reason = proposal["reason"]

                teacher_result = execute_reacquire_recovery(
                    teacher_action,
                    ctx,
                    actual_hover,
                )
                teacher_task_error_m = float(
                    teacher_result["task_error_m"]
                )

                teacher_success = int(
                    teacher_action == "REACQUIRE_OBJECT"
                    and teacher_task_error_m
                    <= args.verify_tolerance
                )
                final_success = teacher_success

                if not teacher_success:
                    forced = execute_reacquire_recovery(
                        "REACQUIRE_OBJECT",
                        ctx,
                        actual_hover,
                    )
                    forced_correct_error_m = float(
                        forced["task_error_m"]
                    )
                    forced_correct_success = int(
                        forced_correct_error_m
                        <= args.verify_tolerance
                    )

                if teacher_success:
                    validated_row = {
                        **{
                            f: float(
                                state.get(
                                    f,
                                    v24.HISTORY_DEFAULTS.get(f, 0.0),
                                )
                            )
                            for f in features
                        },
                        "round": round_id,
                        "episode": episode_id,
                        "failure_family": "POST_GRASP_OBJECT_LOSS",
                        "validated_action": teacher_action,
                        "physical_shift_m": float(slip_m),
                        "teacher_latency_s": teacher_latency,
                        "teacher_numeric_choice": teacher_numeric_choice,
                        "teacher_reason": teacher_reason,
                        "teacher_raw_response": teacher_raw_response,
                        "validated_success": 1,
                    }
            else:
                teacher_error = proposal["error"]

                forced = execute_reacquire_recovery(
                    "REACQUIRE_OBJECT",
                    ctx,
                    actual_hover,
                )
                forced_correct_error_m = float(
                    forced["task_error_m"]
                )
                forced_correct_success = int(
                    forced_correct_error_m
                    <= args.verify_tolerance
                )

        return {
            "round": round_id,
            "episode": episode_id,
            "failure_family": "POST_GRASP_OBJECT_LOSS",
            "physical_shift_m": float(slip_m),
            "no_progress_count": 0,
            "state_change_magnitude": float(slip_m),
            "local_action": local_action,
            "local_confidence": local_conf,
            "local_task_success": local_task_success,
            "local_success": local_success,
            "teacher_called": teacher_called,
            "teacher_action": teacher_action,
            "teacher_numeric_choice": teacher_numeric_choice,
            "teacher_success": teacher_success,
            "teacher_latency_s": teacher_latency,
            "teacher_reason": teacher_reason,
            "teacher_raw_response": teacher_raw_response,
            "teacher_error": teacher_error,
            "teacher_error_type": teacher_error_type,
            "teacher_attempts": teacher_attempts,
            "teacher_task_error_m": teacher_task_error_m,
            "forced_correct_action": "REACQUIRE_OBJECT",
            "forced_correct_success": forced_correct_success,
            "forced_correct_error_m": forced_correct_error_m,
            "final_success": int(final_success),
        }, validated_row

    finally:
        try:
            p.disconnect()
        except Exception:
            pass


def choose_failure(rng, args):
    # V26.18 acquisition stream focuses on the fourth genuinely new skill.
    # Skills 1-3 are protected by memory + held-out execution gates.
    return "POST_GRASP_OBJECT_LOSS"



def infer_action_column(df):
    candidates = [
        "validated_action", "teacher_action", "llm_action",
        "target_action", "action", "recovery_action"
    ]
    for c in candidates:
        if c in df.columns:
            vals = set(df[c].dropna().astype(str).str.upper())
            if vals & set(ALLOWED_ACTIONS):
                return c
    for c in df.columns:
        if df[c].dtype == object:
            vals = set(df[c].dropna().astype(str).str.upper())
            if vals & set(ALLOWED_ACTIONS):
                return c
    raise RuntimeError(
        "Could not find an action-label column in prior validated memory. "
        f"Columns: {list(df.columns)}"
    )


def load_prior_validated_memory(path, features, min_per_skill):
    """
    Load an already execution-validated recovery KB without deleting legacy
    rows just because a later-added success-status column is missing.

    Keep a row when:
      - any available success flag explicitly equals 1, OR
      - all available success flags are missing/NaN.

    Drop a row only when explicit success-status values exist and none is 1.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Prior validated-memory file not found:\n  {path}\n"
            "V26.18 requires real execution-validated prior recovery cases."
        )

    raw = pd.read_csv(path)
    if raw.empty:
        raise RuntimeError(f"Prior validated-memory file is empty: {path}")

    action_col = infer_action_column(raw)
    out = pd.DataFrame(index=raw.index)

    for f in features:
        if f in raw.columns:
            out[f] = pd.to_numeric(
                raw[f], errors="coerce"
            ).fillna(v24.HISTORY_DEFAULTS.get(f, 0.0))
        else:
            out[f] = v24.HISTORY_DEFAULTS.get(f, 0.0)

    out["validated_action"] = raw[action_col].astype(str).str.upper()

    success_cols = [
        c for c in [
            "validated_success",
            "physical_success",
            "success",
            "llm_success",
            "recovery_success",
        ]
        if c in raw.columns
    ]

    if success_cols:
        status = pd.DataFrame(
            {c: pd.to_numeric(raw[c], errors="coerce") for c in success_cols},
            index=raw.index,
        )
        explicit_success = status.eq(1).any(axis=1)
        all_missing = status.isna().all(axis=1)
        keep_mask = explicit_success | all_missing

        print("Prior-KB success-status audit:")
        print(f"  columns: {success_cols}")
        print(f"  explicit successes kept: {int(explicit_success.sum())}")
        print(f"  legacy missing-status rows kept: {int(all_missing.sum())}")
        print(f"  explicit non-success rows dropped: {int((~keep_mask).sum())}")
        print()

        out = out.loc[keep_mask].copy()
    else:
        print(
            "Prior-KB success-status audit: no success-status columns; "
            "trusting rows from designated validated KB."
        )
        print()

    out = out[out["validated_action"].isin(ALLOWED_ACTIONS)].copy()

    counts = out["validated_action"].value_counts()
    retained_actions = counts[counts >= min_per_skill].index
    out = out[out["validated_action"].isin(retained_actions)].copy()

    if out.empty:
        raise RuntimeError(
            f"No retained prior skill has >= {min_per_skill} validated cases in {path}"
        )

    out["memory_source"] = "PRIOR_EXECUTION_VALIDATED"
    out["source_file"] = str(path)
    return out.reset_index(drop=True)


def assert_required_prior_skills(
    memory_df,
    required_jam,
    required_target,
    required_ik,
):
    counts = memory_df["validated_action"].value_counts().to_dict()

    jam_n = int(counts.get("RETRY_MOTION", 0))
    target_n = int(
        counts.get("REPLAN_ARM_TO_OBSERVED_OBJECT", 0)
    )
    ik_n = int(counts.get("RETRY_ARM_IK", 0))

    problems = []
    if jam_n < required_jam:
        problems.append(
            f"RETRY_MOTION={jam_n}, required >= {required_jam}"
        )
    if target_n < required_target:
        problems.append(
            "REPLAN_ARM_TO_OBSERVED_OBJECT="
            f"{target_n}, required >= {required_target}"
        )
    if ik_n < required_ik:
        problems.append(
            f"RETRY_ARM_IK={ik_n}, required >= {required_ik}"
        )

    if problems:
        raise RuntimeError(
            "Validated-memory integrity check FAILED:\n  "
            + "\n  ".join(problems)
        )

    print("Validated-memory integrity check: PASS")
    print(f"  RETRY_MOTION: {jam_n}")
    print(
        "  REPLAN_ARM_TO_OBSERVED_OBJECT: "
        f"{target_n}"
    )
    print(f"  RETRY_ARM_IK: {ik_n}")
    print()


def per_skill_memory_retention(candidate, memory_df, features, action_map):
    result = {}
    for action, g in memory_df.groupby("validated_action"):
        X = g[features].astype(float)
        y = int(action_map[action])
        pred = candidate.predict(X).astype(int)
        result[action] = float(np.mean(pred == y))
    return result


def build_cumulative_kb(prior_memory, new_memory, features):
    frames = [prior_memory.copy()]
    if len(new_memory):
        n = new_memory.copy()
        n["memory_source"] = "NEW_TEACHER_EXECUTION_VALIDATED"
        n["source_file"] = "V26.18_CURRENT_RUN"
        frames.append(n)

    kb = pd.concat(frames, ignore_index=True, sort=False)
    for f in features:
        if f not in kb.columns:
            kb[f] = v24.HISTORY_DEFAULTS.get(f, 0.0)
        kb[f] = pd.to_numeric(kb[f], errors="coerce").fillna(
            v24.HISTORY_DEFAULTS.get(f, 0.0)
        )
    kb["validated_action"] = kb["validated_action"].astype(str).str.upper()
    return kb


def _clip01(x):
    return float(np.clip(float(x), 0.0, 1.0))


def _uniform_or_original(rng, low, high, original):
    low = float(low)
    high = float(high)
    if not np.isfinite(low) or not np.isfinite(high) or high < low:
        return float(original)
    return float(rng.uniform(low, high))


def _invariant_augmented_copy(row, action, features, rng, args):
    """
    Expand recovery-memory coverage over nuisance variables while preserving
    the mechanism-defining recovery invariants.

    The purpose is NOT to invent new failure mechanisms. It is to teach the
    student that the same validated recovery should remain correct across
    plausible changes in sensor quality.

    Global protected mechanism/history features:
      - ik_failed
      - shift_measurement_available
      - observed_base_error_m
      - no_progress_count
      - same_action_count
      - last_action_changed_state
      - state_change_magnitude
      - repeated_no_progress_flag
      - LiDAR obstacle geometry

    Action-specific rule for estimated_shift_m_filled:
      RETRY_MOTION:
          allow only small non-actionable shift noise [0, jam_shift_noise_max].
          This broadens sparse jam memory without turning it into target
          displacement.
      REPLAN_ARM_TO_OBSERVED_OBJECT:
          preserve the validated displacement magnitude exactly.
      RETRY_ARM_IK:
          preserve the validated shift exactly; ik_failed remains 1.

    Nuisance variables explicitly expanded:
      visibility_fraction      ~ U(visibility_low, 1.0)
      valid_depth_fraction     ~ U(depth_low, 1.0)
      perception_confidence    ~ U(perception_confidence_low, 1.0)
      lidar_confidence         ~ U(lidar_confidence_low, 1.0)

    These ranges are declared a priori as operating envelopes; they are not
    copied from the held-out retention test state.
    """
    out = {f: float(row[f]) for f in features}

    if "visibility_fraction" in out:
        out["visibility_fraction"] = _uniform_or_original(
            rng,
            args.visibility_low,
            1.0,
            out["visibility_fraction"],
        )

    if "valid_depth_fraction" in out:
        out["valid_depth_fraction"] = _uniform_or_original(
            rng,
            args.depth_low,
            1.0,
            out["valid_depth_fraction"],
        )

    if "perception_confidence" in out:
        out["perception_confidence"] = _uniform_or_original(
            rng,
            args.perception_confidence_low,
            1.0,
            out["perception_confidence"],
        )

    if "lidar_confidence" in out:
        out["lidar_confidence"] = _uniform_or_original(
            rng,
            args.lidar_confidence_low,
            1.0,
            out["lidar_confidence"],
        )

    if (
        action == "RETRY_MOTION"
        and "estimated_shift_m_filled" in out
    ):
        out["estimated_shift_m_filled"] = float(
            rng.uniform(0.0, args.jam_shift_noise_max)
        )

    return out


def _audit_invariants(skill_df, action, features, args):
    """
    Fail fast if invariant-preserving augmentation crosses a mechanism boundary.
    """
    tol = 1e-12

    if "ik_failed" in features:
        vals = skill_df["ik_failed"].astype(float)
        if action == "RETRY_ARM_IK":
            if not np.all(vals >= 0.5):
                raise RuntimeError(
                    "Invariant violation: RETRY_ARM_IK augmentation produced "
                    "ik_failed < 0.5."
                )
        elif not np.all(vals < 0.5):
            raise RuntimeError(
                f"Invariant violation: {action} augmentation produced "
                "ik_failed >= 0.5."
            )

    if "estimated_shift_m_filled" in features:
        shift = skill_df["estimated_shift_m_filled"].astype(float)

        if action == "RETRY_MOTION":
            if float(shift.min()) < -tol:
                raise RuntimeError(
                    "Invariant violation: RETRY_MOTION shift became negative."
                )
            if float(shift.max()) > args.jam_shift_noise_max + tol:
                raise RuntimeError(
                    "Invariant violation: RETRY_MOTION augmentation exceeded "
                    "--jam-shift-noise-max."
                )

        if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
            # This skill must remain clearly separated from the nuisance-scale
            # shift used for RETRY_MOTION.
            if float(shift.min()) <= args.jam_shift_noise_max + tol:
                raise RuntimeError(
                    "Invariant violation: target-displacement memory overlaps "
                    "the RETRY_MOTION nuisance-shift envelope."
                )

    if "repeated_no_progress_flag" in features:
        flag = skill_df["repeated_no_progress_flag"].astype(float)
        if action in {
            "RETRY_MOTION",
            "REPLAN_ARM_TO_OBSERVED_OBJECT",
        }:
            if not np.all(flag >= 0.5):
                raise RuntimeError(
                    f"Invariant violation: {action} lost repeated-no-progress."
                )

    if "shift_measurement_available" in features:
        # Do not manufacture or remove measurement availability.
        by_source = (
            skill_df.groupby("source_episode")[
                "shift_measurement_available"
            ].nunique(dropna=False)
        )
        if (by_source > 1).any():
            raise RuntimeError(
                "Invariant violation: shift_measurement_available changed "
                "within an augmented source episode."
            )


def balanced_validated_training(kb, replay, features, action_map, rng, args):
    """
    V26.18 invariant-preserving recovery-memory expansion.

    1) Equalize base case count across validated recovery skills.
    2) Keep each exact validated example.
    3) Expand only nuisance dimensions across broad predeclared operating
       envelopes.
    4) Keep recovery-defining causal/history variables fixed.
    5) For RETRY_MOTION only, allow small non-actionable shift noise so sparse
       jam memory spans both its historical ~centimeter noise and zero-shift
       cases without entering the target-displacement regime.
    6) Give all validated skills equal effective training mass.

    This is intentionally different from generic augmentation: it expands the
    invariant decision region of an execution-validated recovery mechanism
    rather than perturbing arbitrary features.
    """
    if args.jam_shift_noise_max >= args.min_displacement:
        raise ValueError(
            "--jam-shift-noise-max must be smaller than --min-displacement "
            "so jam coverage cannot overlap the target-displacement mechanism."
        )

    groups = list(kb.groupby("validated_action"))
    if not groups:
        raise RuntimeError("Validated KB contains no recovery skills.")

    target_n = max(len(g) for _, g in groups)
    pieces = []

    for action, g in groups:
        sampled = g.sample(
            n=target_n,
            replace=(len(g) < target_n),
            random_state=int(rng.integers(0, 2**31 - 1)),
        ).reset_index(drop=True)

        rows = []

        for source_episode, (_, row) in enumerate(sampled.iterrows()):
            original = {f: float(row[f]) for f in features}
            original.update({
                "target_action": action,
                "target_int": int(action_map[action]),
                "source_episode": source_episode,
                "training_source": f"VALIDATED_KB_ORIGINAL::{action}",
                "sample_weight": float(args.teacher_weight),
                "skill_action": action,
                "invariant_augmented": 0,
            })
            rows.append(original)

            for _ in range(args.augment_per_case):
                aug = _invariant_augmented_copy(
                    row,
                    action,
                    features,
                    rng,
                    args,
                )
                aug.update({
                    "target_action": action,
                    "target_int": int(action_map[action]),
                    "source_episode": source_episode,
                    "training_source": (
                        f"VALIDATED_KB_INVARIANT_COVERAGE::{action}"
                    ),
                    "sample_weight": float(args.teacher_weight),
                    "skill_action": action,
                    "invariant_augmented": 1,
                })
                rows.append(aug)

        skill_df = pd.DataFrame(rows)

        # Exact causal/history features are immutable within each source case,
        # except estimated_shift_m_filled for RETRY_MOTION, which has a bounded
        # nuisance envelope checked separately.
        protected = [
            "ik_failed",
            "shift_measurement_available",
            "observed_base_error_m",
            "no_progress_count",
            "same_action_count",
            "last_action_changed_state",
            "state_change_magnitude",
            "repeated_no_progress_flag",
            "front_min_clearance_m",
            "front_blockage_fraction",
            "lidar_best_heading_deg",
            "lidar_heading_span_deg",
            "lidar_best_margin_m",
        ]

        if action != "RETRY_MOTION":
            protected.append("estimated_shift_m_filled")

        protected = [f for f in protected if f in features]

        for f in protected:
            nunique = (
                skill_df.groupby("source_episode")[f]
                .nunique(dropna=False)
            )
            if (nunique > 1).any():
                raise RuntimeError(
                    f"Invariant coverage changed protected feature {f} "
                    f"for validated skill {action}."
                )

        _audit_invariants(
            skill_df,
            action,
            features,
            args,
        )

        pieces.append(skill_df)

    result = pd.concat(
        pieces,
        ignore_index=True,
        sort=False,
    )

    counts = result.groupby("skill_action").size()
    if counts.nunique() != 1:
        raise RuntimeError(
            "Validated skills are not balanced after invariant expansion: "
            f"{counts.to_dict()}"
        )

    return result


def make_replay_pool(current_model, features, inv, rng, max_rows):
    replay = v20.build_replay_pool(
        current_model,
        features,
        inv,
        rng,
        max_rows,
    )
    replay["training_source"] = "CURRENT_STUDENT_REPLAY"
    replay["sample_weight"] = 1.0
    return replay


def prepare_teacher_training(
    memory_df,
    replay,
    features,
    action_map,
    rng,
    args,
):
    base = pd.DataFrame()

    for f in features:
        if f in memory_df.columns:
            base[f] = pd.to_numeric(
                memory_df[f],
                errors="coerce",
            ).fillna(
                v24.HISTORY_DEFAULTS.get(f, 0.0)
            )
        else:
            base[f] = v24.HISTORY_DEFAULTS.get(f, 0.0)

    base["target_action"] = memory_df[
        "validated_action"
    ].astype(str).values
    base["target_int"] = [
        action_map[a]
        for a in base["target_action"]
    ]
    base["source_episode"] = np.arange(len(base))

    aug = v20.augment_teaching(
        base,
        replay,
        features,
        action_map,
        rng,
        args.augment_per_case,
        args.teacher_weight,
    )

    aug["training_source"] = np.where(
        aug["training_source"].eq("V19_VALIDATED_ORIGINAL"),
        "V26_VALIDATED_ORIGINAL",
        "V26_LOCAL_AUGMENT",
    )

    return aug



def semantic_training_audit(train_df):
    """
    Audit validated-memory invariant coverage after augmentation.
    Replay rows are excluded.
    """
    v = (
        train_df[train_df["skill_action"].notna()].copy()
        if "skill_action" in train_df.columns
        else train_df.iloc[0:0].copy()
    )

    if v.empty:
        return pd.DataFrame()

    numeric = [
        "ik_failed",
        "estimated_shift_m_filled",
        "shift_measurement_available",
        "no_progress_count",
        "same_action_count",
        "repeated_no_progress_flag",
        "visibility_fraction",
        "valid_depth_fraction",
        "perception_confidence",
        "lidar_confidence",
        "sample_weight",
    ]
    numeric = [c for c in numeric if c in v.columns]

    agg = {c: ["count", "mean", "min", "max"] for c in numeric}

    out = (
        v.groupby(
            ["skill_action", "target_action"],
            dropna=False,
        )
        .agg(agg)
    )

    out.columns = [
        "__".join([str(x) for x in col if str(x)])
        for col in out.columns.to_flat_index()
    ]

    return out.reset_index()


def train_candidate(
    current_bundle,
    replay,
    teaching_aug,
    features,
    args,
):
    train = pd.concat(
        [replay.copy(), teaching_aug.copy()],
        ignore_index=True,
        sort=False,
    )

    train.loc[
        train["training_source"].eq("CURRENT_STUDENT_REPLAY"),
        "sample_weight",
    ] = float(args.replay_weight)

    X = train[features].astype(float)
    y = train["target_int"].astype(int)
    w = train["sample_weight"].astype(float)

    current_model = current_bundle["model"]
    params = current_model.get_params(deep=False).copy()
    cls = type(current_model)

    candidate = cls(**params)
    candidate.fit(X, y, sample_weight=w)

    return candidate, train


def replay_agreement(model_a, model_b, replay, features):
    X = replay[features].astype(float)
    a = model_a.predict(X).astype(int)
    b = model_b.predict(X).astype(int)
    return float(np.mean(a == b))


def teaching_fit(candidate, memory_df, features, action_map):
    X = memory_df[features].astype(float)
    y = np.array(
        [
            action_map[a]
            for a in memory_df["validated_action"].astype(str)
        ],
        dtype=int,
    )
    pred = candidate.predict(X).astype(int)
    return float(np.mean(pred == y))


def jam_probe_retention(candidate, features, inv, n=40):
    """
    Lightweight retention probe. Physical jam retention is also measured in the
    next stream rounds, but this gate prevents obviously destructive promotion.
    """
    correct = 0

    for i in range(n):
        s = v24.feature_state(
            features,
            0.0,
            3,
        )
        # Small benign variation in perception confidence if that feature exists.
        if "perception_confidence" in s:
            s["perception_confidence"] = 0.94 + 0.001 * (i % 20)

        action, _ = predict(
            candidate,
            features,
            inv,
            s,
        )
        correct += int(action == "RETRY_MOTION")

    return correct / n



def jam_execution_retention(
    candidate,
    features,
    inv,
    args,
    seed,
    round_id,
):
    """
    Held-out execution-level old-skill retention test.

    V26.18 reports:
      1) action retention: candidate selects RETRY_MOTION;
      2) task success: selected local action reaches the verified goal;
      3) joint retention: RETRY_MOTION is selected AND execution succeeds.

    Promotion is gated by the joint criterion.
    """
    probe_rng = np.random.default_rng(
        int(seed) * 1000 + int(round_id) * 97 + 2610
    )

    rows = []
    for i in range(args.jam_retention_episodes):
        row, _ = actuator_jam_episode(
            round_id=-round_id,
            episode_id=-(i + 1),
            rng=probe_rng,
            args=args,
            model=candidate,
            features=features,
            inv=inv,
        )
        rows.append(row)

    df = pd.DataFrame(rows)

    selected_retry = df["local_action"].astype(str).eq("RETRY_MOTION")
    verified_success = df["local_success"].astype(int).eq(1)
    joint = selected_retry & verified_success

    task_success_rate = float(verified_success.mean())
    retry_motion_rate = float(selected_retry.mean())
    joint_retention_rate = float(joint.mean())

    df = df.copy()
    df["jam_retention_correct_action"] = selected_retry.astype(int)
    df["jam_retention_verified_success"] = verified_success.astype(int)
    df["jam_retention_joint_success"] = joint.astype(int)

    return (
        task_success_rate,
        retry_motion_rate,
        joint_retention_rate,
        df,
    )



def target_displacement_joint_retention(
    candidate,
    features,
    inv,
    args,
    seed,
    round_id,
):
    """
    Held-out retention test for the first learned novel skill.

    Joint success requires:
      REPLAN_ARM_TO_OBSERVED_OBJECT
      AND verified task success.
    """
    probe_rng = np.random.default_rng(
        int(seed) * 1000 + int(round_id) * 131 + 2612
    )

    rows = []

    for i in range(args.target_retention_episodes):
        ctx = setup_episode(args)

        try:
            actual_cell, shift_m = sample_target_displacement(
                ctx["cell_id"],
                probe_rng,
                args,
            )
            actual_hover = (
                actual_cell
                + np.array([0.0, 0.0, args.hover_height])
            )

            previous_error = None
            no_progress = 0
            stale_attempts = 0

            while no_progress < args.progress_patience:
                stale_attempts += 1

                move = v24.execute_cartesian(
                    ctx["robot"],
                    ctx["planner"],
                    ctx["planned_hover"],
                    ctx["quat"],
                )

                err = float(
                    np.linalg.norm(
                        np.asarray(move["final_tcp"])
                        - actual_hover
                    )
                )

                if previous_error is not None:
                    improvement = previous_error - err
                    if improvement <= args.progress_epsilon:
                        no_progress += 1
                    else:
                        no_progress = 0

                previous_error = err

                if stale_attempts >= args.progress_patience + 3:
                    break

            state = build_state(
                features,
                shift_m,
                no_progress,
            )

            action, confidence = predict(
                candidate,
                features,
                inv,
                state,
            )

            result = execute_shared_action(
                action,
                ctx,
                actual_hover,
            )

            task_success = int(
                result["task_error_m"] <= args.verify_tolerance
            )
            action_correct = int(
                action == "REPLAN_ARM_TO_OBSERVED_OBJECT"
            )
            joint = int(action_correct and task_success)

            rows.append({
                "probe_episode": i + 1,
                "physical_shift_m": shift_m,
                "local_action": action,
                "local_confidence": confidence,
                "task_error_m": result["task_error_m"],
                "action_correct": action_correct,
                "task_success": task_success,
                "joint_success": joint,
            })

        finally:
            try:
                p.disconnect()
            except Exception:
                pass

    df = pd.DataFrame(rows)

    return (
        float(df["task_success"].mean()),
        float(df["action_correct"].mean()),
        float(df["joint_success"].mean()),
        df,
    )



def ik_execution_retention(
    candidate,
    features,
    inv,
    args,
    seed,
    round_id,
):
    """
    Held-out execution-level retention for the previously learned IK skill.

    Joint success requires:
      RETRY_ARM_IK
      AND verified task success.
    """
    rows = []

    for i in range(args.ik_retention_episodes):
        ctx = setup_episode(args)

        try:
            actual_hover = ctx["planned_hover"].copy()

            state = build_state(
                features,
                shift_m=0.0,
                no_progress_count=0,
            )

            if "ik_failed" in state:
                state["ik_failed"] = 1.0
            if "no_progress_count" in state:
                state["no_progress_count"] = 0.0
            if "same_action_count" in state:
                state["same_action_count"] = 0.0
            if "repeated_no_progress_flag" in state:
                state["repeated_no_progress_flag"] = 0.0
            if "state_change_magnitude" in state:
                state["state_change_magnitude"] = 0.0

            action, confidence = predict(
                candidate,
                features,
                inv,
                state,
            )

            result = execute_ik_failure_recovery(
                action,
                ctx,
                actual_hover,
            )

            task_success = int(
                result["task_error_m"]
                <= args.verify_tolerance
            )
            correct_action = int(
                action == "RETRY_ARM_IK"
            )
            joint = int(
                correct_action and task_success
            )

            rows.append({
                "probe_episode": i + 1,
                "local_action": action,
                "local_confidence": confidence,
                "task_error_m": result["task_error_m"],
                "action_correct": correct_action,
                "task_success": task_success,
                "joint_success": joint,
            })

        finally:
            try:
                p.disconnect()
            except Exception:
                pass

    df = pd.DataFrame(rows)

    return (
        float(df["task_success"].mean()),
        float(df["action_correct"].mean()),
        float(df["joint_success"].mean()),
        df,
    )


def save_learning_curve(round_df):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    if len(round_df) == 0:
        return

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)

    ax.plot(
        round_df["round"],
        round_df["local_solve_rate"],
        marker="o",
        label="Local XGB solve rate",
    )
    ax.plot(
        round_df["round"],
        round_df["teacher_escalation_rate"],
        marker="o",
        label="Teacher escalation rate",
    )
    ax.plot(
        round_df["round"],
        round_df["overall_success_rate"],
        marker="o",
        label="Overall verified success",
    )

    ax.set_xlabel("Continual-learning round")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("V26 Continual Recovery-Learning Flywheel")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CURVE_OUT, dpi=180)
    plt.close(fig)


def main():
    global v24, v20

    args = parse_args()

    if not (0.0 <= args.target_fraction <= 1.0):
        raise ValueError("--target-fraction must be between 0 and 1.")
    if args.rounds < 1 or args.episodes_per_round < 1:
        raise ValueError("Rounds and episodes-per-round must be >= 1.")

    v24 = load_module(
        V24_PATH,
        "research_v26_v24",
    )
    v20 = load_module(
        V20_PATH,
        "research_v26_v20",
    )

    DATA.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    MOD.mkdir(parents=True, exist_ok=True)

    current_bundle = load_student(args.student_model)
    current_bundle = dict(current_bundle)

    # V26.18 expands the recovery ontology by one action while preserving all
    # old numeric labels. The frozen V26.18 model still predicts only old labels;
    # the newly trained candidate can additionally learn REACQUIRE_OBJECT.
    mapping = dict(current_bundle["action_mapping"])
    if "REACQUIRE_OBJECT" not in mapping:
        mapping["REACQUIRE_OBJECT"] = max(
            int(v) for v in mapping.values()
        ) + 1
    current_bundle["action_mapping"] = mapping

    current_model = current_bundle["model"]
    features = list(current_bundle["features"])
    inv = int_to_action(current_bundle)
    action_map = action_to_int(current_bundle)

    prior_validated_memory = load_prior_validated_memory(
        args.prior_validated_memory,
        features,
        args.min_prior_validated_per_skill,
    )
    print("Prior execution-validated memory:")
    print(prior_validated_memory["validated_action"].value_counts().to_string())
    print()

    assert_required_prior_skills(
        prior_validated_memory,
        args.required_prior_jam,
        args.required_prior_target,
        args.required_prior_ik,
    )

    rng = np.random.default_rng(args.seed)

    build_cumulative_kb(
        prior_validated_memory, pd.DataFrame(), features
    ).to_csv(KB_OUT, index=False)

    episode_rows = []
    validated_memory = []
    training_history = []
    promotion_rows = []
    round_rows = []

    new_validated_since_update = 0
    global_episode = 0

    print("=" * 150)
    print("V26.18 FOURTH-SKILL CONTINUAL LEARNING: POST-GRASP OBJECT LOSS")
    print("=" * 150)
    print(f"Initial student: {args.student_model}")
    print(f"Teacher: {args.model}")
    print(f"Rounds: {args.rounds}")
    print(f"Episodes/round: {args.episodes_per_round}")
    print(f"Ollama timeout: {args.ollama_timeout}s")
    print(f"Ollama retries: {args.ollama_retries}")
    print(f"Held-out jam retention episodes/gate: {args.jam_retention_episodes}")
    print(f"Jam joint-retention threshold: {args.min_jam_joint_retention:.3f}")
    print(f"Target-displacement retention episodes: {args.target_retention_episodes}")
    print(f"Target joint-retention threshold: {args.min_target_joint_retention:.3f}")
    print(
        "Invariant coverage envelopes: "
        f"visibility=[{args.visibility_low:.2f},1.00], "
        f"depth=[{args.depth_low:.2f},1.00], "
        f"perception_conf=[{args.perception_confidence_low:.2f},1.00], "
        f"lidar_conf=[{args.lidar_confidence_low:.2f},1.00]"
    )
    print(
        "RETRY_MOTION non-actionable shift envelope: "
        f"[0.000,{args.jam_shift_noise_max:.3f}] m"
    )
    print(f"IK retention episodes: {args.ik_retention_episodes}")
    print(f"IK joint-retention threshold: {args.min_ik_joint_retention:.3f}")
    print(
        f"Post-grasp loss displacement: "
        f"[{args.min_slip:.3f},{args.max_slip:.3f}] m"
    )
    print("New failure family: POST_GRASP_OBJECT_LOSS")
    print("Expected new recovery skill: REACQUIRE_OBJECT")
    print()

    print("Warming Ollama teacher...")
    warm_ok, warm_error = warmup_teacher(args)
    if warm_ok:
        print("Teacher warm-up: OK")
    else:
        print("Teacher warm-up: FAILED")
        print("Warm-up error:", warm_error)
        raise RuntimeError(
            "Ollama teacher warm-up failed. Experimental episodes were not started."
        )
    print()

    for round_id in range(1, args.rounds + 1):
        print()
        print("=" * 150)
        print(f"ROUND {round_id}")
        print("=" * 150)

        start_idx = len(episode_rows)
        round_new_validated = 0

        for episode_in_round in range(1, args.episodes_per_round + 1):
            global_episode += 1

            failure = choose_failure(rng, args)

            if failure == "POST_GRASP_OBJECT_LOSS":
                row, validated = post_grasp_object_loss_episode(
                    round_id,
                    global_episode,
                    rng,
                    args,
                    current_model,
                    features,
                    inv,
                )
            elif failure == "TRANSIENT_IK_FAILURE":
                row, validated = transient_ik_failure_episode(
                    round_id,
                    global_episode,
                    rng,
                    args,
                    current_model,
                    features,
                    inv,
                )
            elif failure == "POST_PLAN_TARGET_DISPLACEMENT":
                row, validated = target_displacement_episode(
                    round_id,
                    global_episode,
                    rng,
                    args,
                    current_model,
                    features,
                    inv,
                )
            else:
                row, validated = actuator_jam_episode(
                    round_id,
                    global_episode,
                    rng,
                    args,
                    current_model,
                    features,
                    inv,
                )

            episode_rows.append(row)

            if validated is not None:
                validated_memory.append(validated)
                new_validated_since_update += 1
                round_new_validated += 1

            print(
                f"[R{round_id} E{episode_in_round:02d}] "
                f"{failure:31s} | "
                f"local={row['local_action']:31s} "
                f"success={row['local_success']} | "
                f"teacher={row['teacher_called']} "
                f"{row['teacher_action'] or '-':31s} "
                f"teacher_success={row['teacher_success']} | "
                f"forced_correct={row.get('forced_correct_success', row.get('forced_replan_control_success', '-'))}"
            )
            if row["teacher_called"]:
                print(
                    "    RAW_TEACHER:",
                    repr(row.get("teacher_raw_response", "")),
                    "| ERROR_TYPE:",
                    row.get("teacher_error_type", ""),
                    "| ATTEMPTS:",
                    row.get("teacher_attempts", 0),
                    "| ERROR:",
                    row.get("teacher_error", ""),
                    "| teacher_err_m:",
                    row.get("teacher_task_error_m", np.nan),
                    "| forced_replan_err_m:",
                    row.get("forced_replan_control_error_m", np.nan),
                )

        # ---------------------------------------------------------
        # Periodic candidate training + promotion gate
        # ---------------------------------------------------------
        promoted = 0
        replay_agree = np.nan
        teach_fit = np.nan
        jam_retention = np.nan
        jam_execution_retention_rate = np.nan
        jam_execution_retry_motion_rate = np.nan
        jam_execution_joint_retention_rate = np.nan
        target_execution_task_success_rate = np.nan
        target_execution_correct_action_rate = np.nan
        target_execution_joint_retention_rate = np.nan
        prior_validated_retention = np.nan
        prior_jam_memory_retention = np.nan
        prior_target_memory_retention = np.nan
        prior_ik_memory_retention = np.nan

        ik_execution_task_success_rate = np.nan
        ik_execution_correct_action_rate = np.nan
        ik_execution_joint_retention_rate = np.nan

        candidate_path = ""

        if (
            new_validated_since_update
            >= args.update_min_new_validated
            and len(validated_memory) > 0
        ):
            memory_df = pd.DataFrame(validated_memory)

            replay = make_replay_pool(
                current_model,
                features,
                inv,
                rng,
                args.max_replay_rows,
            )

            cumulative_kb = build_cumulative_kb(
                prior_validated_memory,
                memory_df,
                features,
            )

            assert_required_prior_skills(
                cumulative_kb,
                args.required_prior_jam,
                args.required_prior_target,
                args.required_prior_ik,
            )

            cumulative_kb.to_csv(KB_OUT, index=False)

            teaching_aug = balanced_validated_training(
                cumulative_kb,
                replay,
                features,
                action_map,
                rng,
                args,
            )

            candidate, train_df = train_candidate(
                current_bundle,
                replay,
                teaching_aug,
                features,
                args,
            )

            semantic_audit_df = semantic_training_audit(train_df)
            if len(semantic_audit_df):
                semantic_audit_df["trained_after_round"] = round_id
                if SEMANTIC_AUDIT_OUT.exists():
                    prior_audit = pd.read_csv(SEMANTIC_AUDIT_OUT)
                    semantic_audit_df = pd.concat(
                        [prior_audit, semantic_audit_df],
                        ignore_index=True,
                        sort=False,
                    )
                semantic_audit_df.to_csv(
                    SEMANTIC_AUDIT_OUT,
                    index=False,
                )

            replay_agree = replay_agreement(
                current_model,
                candidate,
                replay,
                features,
            )

            teach_fit = teaching_fit(
                candidate,
                memory_df,
                features,
                action_map,
            )

            # Legacy synthetic probe is retained only as a diagnostic.
            jam_retention = jam_probe_retention(
                candidate,
                features,
                inv,
            )

            prior_X = prior_validated_memory[features].astype(float)
            prior_y = np.array(
                [action_map[a] for a in prior_validated_memory["validated_action"].astype(str)],
                dtype=int,
            )
            prior_pred = candidate.predict(prior_X).astype(int)
            prior_validated_retention = float(np.mean(prior_pred == prior_y))

            prior_skill_retention = per_skill_memory_retention(
                candidate,
                prior_validated_memory,
                features,
                action_map,
            )
            prior_jam_memory_retention = float(
                prior_skill_retention.get("RETRY_MOTION", np.nan)
            )
            prior_target_memory_retention = float(
                prior_skill_retention.get(
                    "REPLAN_ARM_TO_OBSERVED_OBJECT",
                    np.nan,
                )
            )

            prior_ik_memory_retention = float(
                prior_skill_retention.get(
                    "RETRY_ARM_IK",
                    np.nan,
                )
            )

            (
                jam_execution_retention_rate,
                jam_execution_retry_motion_rate,
                jam_execution_joint_retention_rate,
                jam_execution_df,
            ) = jam_execution_retention(
                candidate,
                features,
                inv,
                args,
                args.seed,
                round_id,
            )

            (
                target_execution_task_success_rate,
                target_execution_correct_action_rate,
                target_execution_joint_retention_rate,
                target_execution_df,
            ) = target_displacement_joint_retention(
                candidate,
                features,
                inv,
                args,
                args.seed,
                round_id,
            )

            (
                ik_execution_task_success_rate,
                ik_execution_correct_action_rate,
                ik_execution_joint_retention_rate,
                ik_execution_df,
            ) = ik_execution_retention(
                candidate,
                features,
                inv,
                args,
                args.seed,
                round_id,
            )

            gate_pass = (
                replay_agree >= args.min_replay_agreement
                and teach_fit >= args.min_teaching_fit
                and prior_validated_retention >= 0.95
                and prior_jam_memory_retention >= 0.95
                and prior_target_memory_retention >= 0.95
                and prior_ik_memory_retention >= 0.95
                and jam_execution_joint_retention_rate >= args.min_jam_joint_retention
                and target_execution_joint_retention_rate >= args.min_target_joint_retention
                and ik_execution_joint_retention_rate >= args.min_ik_joint_retention
            )

            if gate_pass:
                promoted = 1

                current_bundle = dict(current_bundle)
                current_bundle["model"] = candidate
                current_bundle["v26_round"] = round_id
                current_bundle["v26_validated_teacher_examples"] = len(validated_memory)
                current_bundle["v26_replay_agreement_at_promotion"] = replay_agree
                current_bundle["v26_teaching_fit_at_promotion"] = teach_fit
                current_bundle["v26_15_prior_jam_memory_retention_at_promotion"] = prior_jam_memory_retention
                current_bundle["v26_15_prior_target_memory_retention_at_promotion"] = prior_target_memory_retention
                current_bundle["v26_18_prior_ik_memory_retention_at_promotion"] = prior_ik_memory_retention
                current_bundle["v26_18_ik_joint_retention_at_promotion"] = ik_execution_joint_retention_rate
                current_bundle["v26_18_new_skill"] = "POST_GRASP_OBJECT_LOSS"
                current_bundle["v26_18_new_skill_action"] = "REACQUIRE_OBJECT"
                current_bundle["v26_jam_probe_retention_at_promotion"] = jam_retention
                current_bundle["v26_10_jam_task_success_at_promotion"] = jam_execution_retention_rate
                current_bundle["v26_10_jam_retry_motion_rate_at_promotion"] = jam_execution_retry_motion_rate
                current_bundle["v26_10_jam_joint_retention_at_promotion"] = jam_execution_joint_retention_rate
                current_bundle["v26_12_target_task_success_at_promotion"] = target_execution_task_success_rate
                current_bundle["v26_12_target_correct_action_at_promotion"] = target_execution_correct_action_rate
                current_bundle["v26_12_target_joint_retention_at_promotion"] = target_execution_joint_retention_rate
                current_bundle["v26_12_new_skill"] = "TRANSIENT_IK_FAILURE"
                current_bundle["v26_12_new_skill_action"] = "RETRY_ARM_IK"

                current_model = candidate

                round_model_path = (
                    MOD / f"research_v26_18_student_round_{round_id:02d}.joblib"
                )
                joblib.dump(
                    current_bundle,
                    round_model_path,
                )
                joblib.dump(
                    current_bundle,
                    FINAL_MODEL_OUT,
                )
                candidate_path = str(round_model_path)

                new_validated_since_update = 0

            train_df = train_df.copy()
            train_df["trained_after_round"] = round_id
            training_history.append(train_df)

            promotion_rows.append({
                "round": round_id,
                "validated_memory_total": len(validated_memory),
                "replay_n": len(replay),
                "replay_agreement": replay_agree,
                "teaching_fit": teach_fit,
                "jam_probe_retention_diagnostic": jam_retention,
                "jam_execution_task_success_rate": jam_execution_retention_rate,
                "jam_execution_retry_motion_rate": jam_execution_retry_motion_rate,
                "jam_execution_joint_retention_rate": jam_execution_joint_retention_rate,
                "target_execution_task_success_rate": target_execution_task_success_rate,
                "target_execution_correct_action_rate": target_execution_correct_action_rate,
                "target_execution_joint_retention_rate": target_execution_joint_retention_rate,
                "prior_validated_retention": prior_validated_retention,
                "prior_jam_memory_retention": prior_jam_memory_retention,
                "prior_target_memory_retention": prior_target_memory_retention,
                "prior_ik_memory_retention": prior_ik_memory_retention,
                "ik_execution_task_success_rate": ik_execution_task_success_rate,
                "ik_execution_correct_action_rate": ik_execution_correct_action_rate,
                "ik_execution_joint_retention_rate": ik_execution_joint_retention_rate,
                "gate_pass": int(gate_pass),
                "promoted": promoted,
                "candidate_model_path": candidate_path,
            })

            print()
            print(
                f"  Candidate gate | replay={replay_agree:.4f} | "
                f"teaching={teach_fit:.4f} | "
                f"jam_probe_diag={jam_retention:.4f} | "
                f"jam_task_success={jam_execution_retention_rate:.4f} | "
                f"jam_retry_motion={jam_execution_retry_motion_rate:.4f} | "
                f"jam_joint={jam_execution_joint_retention_rate:.4f} | "
                f"target_joint={target_execution_joint_retention_rate:.4f} | "
                f"ik_joint={ik_execution_joint_retention_rate:.4f} | "
                f"prior_all={prior_validated_retention:.4f} | "
                f"prior_jam={prior_jam_memory_retention:.4f} | "
                f"prior_target={prior_target_memory_retention:.4f} | "
                f"prior_ik={prior_ik_memory_retention:.4f} | "
                f"PROMOTED={promoted}"
            )

        # ---------------------------------------------------------
        # Round summary
        # ---------------------------------------------------------
        r = pd.DataFrame(
            episode_rows[start_idx:]
        )

        ik = r[
            r["failure_family"].eq("TRANSIENT_IK_FAILURE")
        ]
        target = r[
            r["failure_family"].eq("POST_PLAN_TARGET_DISPLACEMENT")
        ]
        jam = r[
            r["failure_family"].eq("TRANSIENT_ACTUATOR_JAM")
        ]
        reacquire = r[
            r["failure_family"].eq("POST_GRASP_OBJECT_LOSS")
        ]

        round_row = {
            "round": round_id,
            "n": len(r),
            "local_solve_rate": r["local_success"].mean(),
            "teacher_escalation_rate": r["teacher_called"].mean(),
            "teacher_success_rate_when_called": (
                r.loc[
                    r["teacher_called"].eq(1),
                    "teacher_success",
                ].mean()
                if r["teacher_called"].sum()
                else np.nan
            ),
            "overall_success_rate": r["final_success"].mean(),
            "new_validated_teacher_examples": round_new_validated,
            "validated_memory_total": len(validated_memory),

            "ik_n": len(ik),
            "ik_local_solve_rate": (
                ik["local_success"].mean()
                if len(ik)
                else np.nan
            ),
            "ik_teacher_escalation_rate": (
                ik["teacher_called"].mean()
                if len(ik)
                else np.nan
            ),

            "target_n": len(target),
            "target_local_solve_rate": (
                target["local_success"].mean()
                if len(target)
                else np.nan
            ),
            "target_teacher_escalation_rate": (
                target["teacher_called"].mean()
                if len(target)
                else np.nan
            ),

            "jam_n": len(jam),
            "jam_local_solve_rate": (
                jam["local_success"].mean()
                if len(jam)
                else np.nan
            ),

            "reacquire_n": len(reacquire),
            "reacquire_local_solve_rate": (
                reacquire["local_success"].mean()
                if len(reacquire)
                else np.nan
            ),
            "reacquire_teacher_escalation_rate": (
                reacquire["teacher_called"].mean()
                if len(reacquire)
                else np.nan
            ),

            "model_promoted_after_round": promoted,
            "promotion_replay_agreement": replay_agree,
            "promotion_teaching_fit": teach_fit,
            "promotion_jam_probe_retention_diagnostic": jam_retention,
            "promotion_jam_execution_task_success_rate": jam_execution_retention_rate,
            "promotion_jam_execution_retry_motion_rate": jam_execution_retry_motion_rate,
            "promotion_jam_execution_joint_retention_rate": jam_execution_joint_retention_rate,
            "promotion_target_execution_task_success_rate": target_execution_task_success_rate,
            "promotion_target_execution_correct_action_rate": target_execution_correct_action_rate,
            "promotion_target_execution_joint_retention_rate": target_execution_joint_retention_rate,
            "promotion_prior_validated_retention": prior_validated_retention,
            "promotion_prior_jam_memory_retention": prior_jam_memory_retention,
            "promotion_prior_target_memory_retention": prior_target_memory_retention,
            "promotion_prior_ik_memory_retention": prior_ik_memory_retention,
            "promotion_ik_execution_task_success_rate": ik_execution_task_success_rate,
            "promotion_ik_execution_correct_action_rate": ik_execution_correct_action_rate,
            "promotion_ik_execution_joint_retention_rate": ik_execution_joint_retention_rate,
        }

        round_rows.append(round_row)

        print()
        print(
            f"ROUND {round_id} SUMMARY | "
            f"local={round_row['local_solve_rate']:.3f} | "
            f"teacher={round_row['teacher_escalation_rate']:.3f} | "
            f"overall={round_row['overall_success_rate']:.3f} | "
            f"new_validated={round_new_validated} | "
            f"promoted={promoted}"
        )

        # Save incrementally so a long run is auditable if interrupted.
        pd.DataFrame(episode_rows).to_csv(
            EPISODES_OUT,
            index=False,
        )
        pd.DataFrame(validated_memory).to_csv(
            MEMORY_OUT,
            index=False,
        )
        pd.DataFrame(round_rows).to_csv(
            ROUND_OUT,
            index=False,
        )
        pd.DataFrame(promotion_rows).to_csv(
            PROMOTION_OUT,
            index=False,
        )

        if training_history:
            pd.concat(
                training_history,
                ignore_index=True,
                sort=False,
            ).to_csv(
                TRAINING_HISTORY_OUT,
                index=False,
            )

    # If no promotion occurred, save the current starting bundle as the final
    # model so downstream scripts always have a well-defined artifact.
    if not FINAL_MODEL_OUT.exists():
        joblib.dump(
            current_bundle,
            FINAL_MODEL_OUT,
        )

    episodes_df = pd.DataFrame(episode_rows)
    round_df = pd.DataFrame(round_rows)

    save_learning_curve(round_df)

    # -------------------------------------------------------------
    # Final report
    # -------------------------------------------------------------
    print()
    print("=" * 150)
    print("V26.18 FOURTH-SKILL CONTINUAL LEARNING FINAL SUMMARY")
    print("=" * 150)
    print(round_df.to_string(index=False))

    print()
    print("OVERALL")
    print("-" * 150)
    print(
        f"Episodes:                     {len(episodes_df)}\n"
        f"Local solve rate:             {episodes_df['local_success'].mean():.4f}\n"
        f"Teacher escalation rate:      {episodes_df['teacher_called'].mean():.4f}\n"
        f"Overall verified success:     {episodes_df['final_success'].mean():.4f}\n"
        f"Validated teacher examples:   {len(validated_memory)}\n"
        f"Promotions:                   {sum(x['promoted'] for x in promotion_rows) if promotion_rows else 0}"
    )

    if len(round_df) >= 2:
        print()
        print("TEACHER-DEPENDENCE CHANGE")
        print("-" * 150)
        print(
            f"Round 1 escalation:           {round_df.iloc[0]['teacher_escalation_rate']:.4f}\n"
            f"Final-round escalation:       {round_df.iloc[-1]['teacher_escalation_rate']:.4f}\n"
            f"Round 1 local solve:          {round_df.iloc[0]['local_solve_rate']:.4f}\n"
            f"Final-round local solve:      {round_df.iloc[-1]['local_solve_rate']:.4f}"
        )

    if "forced_correct_success" in episodes_df.columns:
        escalated = episodes_df[
            episodes_df["teacher_called"].eq(1)
        ].copy()
        if len(escalated):
            print()
            print("FOURTH-SKILL TEACHER VS FORCED-CORRECT-ACTION DIAGNOSTIC")
            print("-" * 150)
            print(
                f"Escalated post-grasp-loss cases:              {len(escalated)}\n"
                f"Teacher parsed usable action rate:      {escalated['teacher_action'].fillna('').ne('').mean():.4f}\n"
                f"Teacher recovery success rate:          {escalated['teacher_success'].mean():.4f}\n"
                f"Forced REACQUIRE_OBJECT success rate:       {escalated['forced_correct_success'].mean():.4f}"
            )
            print()
            print("Teacher action counts:")
            print(
                escalated["teacher_action"]
                .fillna("<EMPTY>")
                .value_counts()
                .to_string()
            )

    print()
    print("TEACHER INFRASTRUCTURE / DECISION DIAGNOSTICS")
    print("-" * 150)
    if "teacher_error_type" in episodes_df.columns:
        called = episodes_df.loc[episodes_df["teacher_called"].eq(1)].copy()
        if len(called):
            print("Teacher error-type counts:")
            print(
                called["teacher_error_type"]
                .fillna("")
                .replace("", "NONE")
                .value_counts()
                .to_string()
            )
            print()
            print(f"Mean teacher attempts when called: {called['teacher_attempts'].mean():.3f}")
        else:
            print("No teacher calls occurred.")

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "The central V26 result is not a single success percentage. It is the "
        "trajectory across rounds. Strong evidence for the continual recovery "
        "flywheel is: (1) high verified total success, (2) teacher escalation "
        "falls after validated recoveries are distilled, (3) local XGB solve "
        "rate rises, (4) prior actuator-jam recovery remains strong, and "
        "(5) candidate models are promoted only after replay, teaching-fit, "
        "and retention gates pass. This demonstrates progressive compilation "
        "of expensive exception reasoning into reusable lightweight recovery "
        "competence."
    )

    print()
    print("Saved:")
    print(f"  {FINAL_MODEL_OUT}")
    print(f"  {EPISODES_OUT}")
    print(f"  {MEMORY_OUT}")
    print(f"  {TRAINING_HISTORY_OUT}")
    print(f"  {ROUND_OUT}")
    print(f"  {PROMOTION_OUT}")
    print(f"  {CURVE_OUT}")
    print(f"  {KB_OUT}")
    print(f"  {SEMANTIC_AUDIT_OUT}")


if __name__ == "__main__":
    main()
