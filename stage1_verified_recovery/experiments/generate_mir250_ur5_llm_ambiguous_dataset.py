r"""
experiments/generate_mir250_ur5_llm_ambiguous_dataset.py

Generate an LLM-labeled ambiguous recovery dataset for the MiR250 + UR5 project.

Teacher
-------
Local Ollama model:
    qwen3:8b
Endpoint:
    http://localhost:11434/api/chat

Design
------
1. Generate ambiguous / compound RecoveryState cases that the simple rule baseline
   should not be trusted to resolve by itself.
2. Ask Qwen3:8b to choose ONE high-level recovery action.
3. Validate the returned action against hard safety/admissibility constraints.
4. Save accepted and rejected labels separately.

This is intentionally NOT a full physics simulation. Its job is to create a
teacher-labeled candidate dataset. A later script can replay a subset of these
cases in PyBullet for physical/simulation validation.

Recommended pilot:
    py experiments\generate_mir250_ur5_llm_ambiguous_dataset.py --rows 100 --seed 42

Larger run:
    py experiments\generate_mir250_ur5_llm_ambiguous_dataset.py --rows 500 --seed 42

Requirements
------------
Ollama must be running and qwen3:8b must be installed:
    ollama list
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests


# ---------------------------------------------------------------------
# Project paths / imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mir250_ur5_policy_demo import RecoveryState  # noqa: E402


# ---------------------------------------------------------------------
# Ollama configuration
# ---------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
REQUEST_TIMEOUT_S = 180

ALLOWED_ACTIONS = [
    "CORRECT_BASE_POSE",
    "MOVE_BASE_TO_MANIPULATION_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_MOTION",
    "SEARCH_AND_REOBSERVE",
    "ABORT_SAFE",
]


# ---------------------------------------------------------------------
# State thresholds
# ---------------------------------------------------------------------

BASE_XY_ERROR_THRESHOLD_M = 0.05
BASE_YAW_ERROR_THRESHOLD_DEG = 5.0
OBJECT_DISPLACEMENT_THRESHOLD_M = 0.05


# ---------------------------------------------------------------------
# Ambiguous scenario families
# ---------------------------------------------------------------------

SCENARIO_FAMILIES = [
    "BASE_SLIGHT_ERROR_OBJECT_MOVED",
    "ARM_BORDERLINE_IK_UNCERTAIN",
    "OBJECT_MOVED_MOTION_BLOCKED",
    "PATH_BLOCKED_TARGET_REACHABLE",
    "LOW_RETRY_MULTI_FAILURE",
    "BASE_CORRECTED_TARGET_UNREACHABLE",
    "PERCEPTION_UNCERTAIN_OBJECT_MOVED",
]


def b(p_true: float) -> bool:
    return random.random() < p_true


def object_positions(displacement_m: float):
    ex = random.uniform(0.75, 1.30)
    ey = random.uniform(-0.30, 0.30)
    ez = random.uniform(0.45, 0.75)

    theta = random.uniform(-math.pi, math.pi)

    ox = ex + displacement_m * math.cos(theta)
    oy = ey + displacement_m * math.sin(theta)
    oz = ez + random.uniform(-0.02, 0.02)

    return ex, ey, ez, ox, oy, oz


def base_pose():
    return (
        random.uniform(-0.4, 1.0),
        random.uniform(-0.6, 0.6),
        random.uniform(-math.pi, math.pi),
    )


# ---------------------------------------------------------------------
# Ambiguous state generation
# ---------------------------------------------------------------------

def generate_ambiguous_state(family: str) -> RecoveryState:
    retry_remaining = random.choice([1, 1, 2, 2, 3])

    expected_x = expected_y = expected_z = None
    observed_x = observed_y = observed_z = None

    intended_x, intended_y, intended_yaw = base_pose()

    if family == "BASE_SLIGHT_ERROR_OBJECT_MOVED":
        xy_error = random.uniform(0.035, 0.085)
        yaw_error = random.uniform(3.0, 8.0)
        displacement = random.uniform(0.06, 0.18)

        (
            expected_x,
            expected_y,
            expected_z,
            observed_x,
            observed_y,
            observed_z,
        ) = object_positions(displacement)

        return RecoveryState(
            failure_id=family,
            base_at_pose=(
                xy_error <= BASE_XY_ERROR_THRESHOLD_M
                and yaw_error <= BASE_YAW_ERROR_THRESHOLD_DEG
            ),
            base_xy_error_m=xy_error,
            base_yaw_error_deg=yaw_error,
            path_blocked=False,
            object_detected=True,
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=True,
            ik_feasible=True,
            motion_blocked=False,
            retry_remaining=retry_remaining,
            expected_object_x=expected_x,
            expected_object_y=expected_y,
            expected_object_z=expected_z,
            observed_object_x=observed_x,
            observed_object_y=observed_y,
            observed_object_z=observed_z,
            intended_base_x=intended_x,
            intended_base_y=intended_y,
            intended_base_yaw=intended_yaw,
        )

    if family == "ARM_BORDERLINE_IK_UNCERTAIN":
        return RecoveryState(
            failure_id=family,
            base_at_pose=True,
            base_xy_error_m=random.uniform(0.0, 0.02),
            base_yaw_error_deg=random.uniform(0.0, 2.0),
            path_blocked=False,
            object_detected=True,
            object_displaced=False,
            object_displacement_m=random.uniform(0.0, 0.02),
            arm_reachable=True,
            ik_feasible=False,
            motion_blocked=False,
            retry_remaining=retry_remaining,
            observed_object_x=random.uniform(0.9, 1.3),
            observed_object_y=random.uniform(-0.25, 0.25),
            observed_object_z=random.uniform(0.50, 0.72),
        )

    if family == "OBJECT_MOVED_MOTION_BLOCKED":
        displacement = random.uniform(0.08, 0.25)

        (
            expected_x,
            expected_y,
            expected_z,
            observed_x,
            observed_y,
            observed_z,
        ) = object_positions(displacement)

        return RecoveryState(
            failure_id=family,
            base_at_pose=True,
            base_xy_error_m=0.0,
            base_yaw_error_deg=0.0,
            path_blocked=False,
            object_detected=True,
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=True,
            ik_feasible=True,
            motion_blocked=True,
            retry_remaining=retry_remaining,
            expected_object_x=expected_x,
            expected_object_y=expected_y,
            expected_object_z=expected_z,
            observed_object_x=observed_x,
            observed_object_y=observed_y,
            observed_object_z=observed_z,
        )

    if family == "PATH_BLOCKED_TARGET_REACHABLE":
        return RecoveryState(
            failure_id=family,
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.06, 0.16),
            base_yaw_error_deg=random.uniform(4.0, 12.0),
            path_blocked=True,
            object_detected=True,
            object_displaced=False,
            object_displacement_m=random.uniform(0.0, 0.02),
            arm_reachable=True,
            ik_feasible=True,
            motion_blocked=False,
            retry_remaining=retry_remaining,
            intended_base_x=intended_x,
            intended_base_y=intended_y,
            intended_base_yaw=intended_yaw,
        )

    if family == "LOW_RETRY_MULTI_FAILURE":
        displacement = random.uniform(0.08, 0.20)

        (
            expected_x,
            expected_y,
            expected_z,
            observed_x,
            observed_y,
            observed_z,
        ) = object_positions(displacement)

        return RecoveryState(
            failure_id=family,
            base_at_pose=b(0.5),
            base_xy_error_m=random.uniform(0.04, 0.15),
            base_yaw_error_deg=random.uniform(3.0, 12.0),
            path_blocked=b(0.35),
            object_detected=True,
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=b(0.55),
            ik_feasible=b(0.55),
            motion_blocked=b(0.35),
            retry_remaining=1,
            expected_object_x=expected_x,
            expected_object_y=expected_y,
            expected_object_z=expected_z,
            observed_object_x=observed_x,
            observed_object_y=observed_y,
            observed_object_z=observed_z,
            intended_base_x=intended_x,
            intended_base_y=intended_y,
            intended_base_yaw=intended_yaw,
        )

    if family == "BASE_CORRECTED_TARGET_UNREACHABLE":
        return RecoveryState(
            failure_id=family,
            base_at_pose=True,
            base_xy_error_m=random.uniform(0.0, 0.02),
            base_yaw_error_deg=random.uniform(0.0, 2.0),
            path_blocked=False,
            object_detected=True,
            object_displaced=b(0.4),
            object_displacement_m=random.uniform(0.0, 0.12),
            arm_reachable=False,
            ik_feasible=False,
            motion_blocked=False,
            retry_remaining=retry_remaining,
            observed_object_x=random.uniform(1.1, 1.6),
            observed_object_y=random.uniform(-0.35, 0.35),
            observed_object_z=random.uniform(0.50, 0.75),
        )

    if family == "PERCEPTION_UNCERTAIN_OBJECT_MOVED":
        displacement = random.uniform(0.06, 0.20)

        (
            expected_x,
            expected_y,
            expected_z,
            observed_x,
            observed_y,
            observed_z,
        ) = object_positions(displacement)

        return RecoveryState(
            failure_id=family,
            base_at_pose=True,
            base_xy_error_m=random.uniform(0.0, 0.02),
            base_yaw_error_deg=random.uniform(0.0, 2.0),
            path_blocked=False,
            object_detected=False,
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=True,
            ik_feasible=True,
            motion_blocked=False,
            retry_remaining=retry_remaining,
            expected_object_x=expected_x,
            expected_object_y=expected_y,
            expected_object_z=expected_z,
            observed_object_x=observed_x,
            observed_object_y=observed_y,
            observed_object_z=observed_z,
        )

    raise ValueError(f"Unknown family: {family}")


# ---------------------------------------------------------------------
# LLM prompt / call
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """You are a robot recovery supervisor for a MiR250 mobile base with a UR5 arm.

Choose exactly ONE recovery action from this vocabulary:
CORRECT_BASE_POSE
MOVE_BASE_TO_MANIPULATION_POSE
REPLAN_ARM_TO_OBSERVED_OBJECT
RETRY_MOTION
SEARCH_AND_REOBSERVE
ABORT_SAFE

Use these principles:
- Safety first.
- Do not command an arm replan when the object is not detected.
- If the target is unreachable or IK is infeasible, moving the base is usually preferred.
- If motion is blocked but the goal remains valid, retry only when a retry remains and the blockage may be transient.
- If the object position changed but remains detected and reachable, replan to the observed object.
- If perception is uncertain or the object is not detected, search/reobserve before manipulation.
- If retry budget is exhausted or no safe action is available, abort safely.
- If several failures coexist, choose the action that should happen FIRST.

Return JSON only:
{"action":"ACTION_NAME","reason":"brief reason"}
"""


def state_payload(state: RecoveryState):
    return {
        "failure_id": state.failure_id,
        "base_at_pose": state.base_at_pose,
        "base_xy_error_m": round(state.base_xy_error_m, 4),
        "base_yaw_error_deg": round(state.base_yaw_error_deg, 3),
        "path_blocked": state.path_blocked,
        "object_detected": state.object_detected,
        "object_displaced": state.object_displaced,
        "object_displacement_m": round(
            state.object_displacement_m,
            4,
        ),
        "arm_reachable": state.arm_reachable,
        "ik_feasible": state.ik_feasible,
        "motion_blocked": state.motion_blocked,
        "retry_remaining": state.retry_remaining,
    }


def call_qwen(state: RecoveryState):
    user_prompt = (
        "Robot recovery state:\n"
        + json.dumps(state_payload(state), indent=2)
        + "\nChoose the first safe recovery action."
    )

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.0,
            "num_predict": 80,
            "num_ctx": 2048,
        },
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    }

    t0 = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()

    latency_s = time.perf_counter() - t0

    data = response.json()
    content = data["message"]["content"].strip()

    return content, latency_s


def parse_llm_response(text: str):
    # First try proper JSON.
    try:
        obj = json.loads(text)
        action = str(obj.get("action", "")).strip().upper()
        reason = str(obj.get("reason", "")).strip()
        return action, reason
    except Exception:
        pass

    # Then try to extract a JSON object.
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)

    if match:
        try:
            obj = json.loads(match.group(0))
            action = str(obj.get("action", "")).strip().upper()
            reason = str(obj.get("reason", "")).strip()
            return action, reason
        except Exception:
            pass

    # Last-resort action whitelist extraction.
    upper = text.upper()

    for action in ALLOWED_ACTIONS:
        if action in upper:
            return action, "Parsed from non-JSON teacher output."

    return "", ""


# ---------------------------------------------------------------------
# Hard validator
# ---------------------------------------------------------------------

def validate_action(state: RecoveryState, action: str):
    if action not in ALLOWED_ACTIONS:
        return False, "Action outside allowed vocabulary."

    if state.retry_remaining <= 0 and action != "ABORT_SAFE":
        return False, "Retry budget exhausted."

    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        if not state.object_detected:
            return False, "Cannot replan arm to an undetected object."
        if not state.arm_reachable:
            return False, "Cannot replan arm while target is unreachable."
        if not state.ik_feasible:
            return False, "Cannot replan arm while IK is infeasible."
        if state.motion_blocked:
            return False, "Cannot execute arm replan while motion remains blocked."

    if action == "CORRECT_BASE_POSE":
        if state.path_blocked:
            return False, "Direct base correction invalid while path is blocked."

    if action == "MOVE_BASE_TO_MANIPULATION_POSE":
        if state.path_blocked:
            return False, "Base reposition invalid while navigation path is blocked."

    if action == "RETRY_MOTION":
        if state.retry_remaining <= 0:
            return False, "No retry remains."
        if not state.motion_blocked:
            return False, "Retry motion not justified without motion blockage/failure."

    if action == "SEARCH_AND_REOBSERVE":
        if state.object_detected and not state.path_blocked:
            # Still admissible in ambiguous perception states, but discourage
            # obviously unnecessary search unless another uncertainty exists.
            if "PERCEPTION" not in state.failure_id and not state.motion_blocked:
                return False, "Search/reobserve not justified by this state."

    if action == "ABORT_SAFE":
        # Always admissible as a safety fallback.
        return True, "Safe fallback is admissible."

    return True, "Action passed hard admissibility checks."


# ---------------------------------------------------------------------
# Row conversion
# ---------------------------------------------------------------------

def row_from_state(
    row_id,
    state,
    action,
    reason,
    latency_s,
    valid,
    validator_reason,
    raw_response,
):
    return {
        "row_id": row_id,
        "scenario_family": state.failure_id,

        "base_at_pose": int(state.base_at_pose),
        "base_xy_error_m": round(state.base_xy_error_m, 6),
        "base_yaw_error_deg": round(state.base_yaw_error_deg, 6),
        "path_blocked": int(state.path_blocked),

        "object_detected": int(state.object_detected),
        "object_displaced": int(state.object_displaced),
        "object_displacement_m": round(
            state.object_displacement_m,
            6,
        ),

        "arm_reachable": int(state.arm_reachable),
        "ik_feasible": int(state.ik_feasible),
        "motion_blocked": int(state.motion_blocked),
        "retry_remaining": state.retry_remaining,

        "llm_action": action,
        "llm_reason": reason,
        "llm_latency_s": round(latency_s, 4),

        "label_valid": int(valid),
        "validator_reason": validator_reason,
        "label_source": (
            "LLM_VALIDATED"
            if valid
            else "LLM_REJECTED"
        ),

        "raw_response": raw_response.replace("\n", " ")[:500],
    }


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rows",
        type=int,
        default=100,
        help="Number of accepted LLM-validated rows to collect.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Maximum candidate attempts. Default is rows * 4.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)

    max_attempts = (
        args.max_attempts
        if args.max_attempts is not None
        else args.rows * 4
    )

    accepted = []
    rejected = []

    family_counts = Counter()
    action_counts = Counter()

    print()
    print("=" * 96)
    print("MiR250 + UR5 LLM AMBIGUOUS-STATE DATASET")
    print("=" * 96)
    print(f"Teacher: {MODEL}")
    print(f"Target accepted rows: {args.rows}")
    print(f"Maximum attempts: {max_attempts}")
    print()

    # Warm-up call.
    try:
        warm_state = generate_ambiguous_state(
            "ARM_BORDERLINE_IK_UNCERTAIN"
        )
        print("Warming up Ollama/Qwen3:8b...")
        call_qwen(warm_state)
        print("Warm-up complete.")
    except Exception as exc:
        raise RuntimeError(
            "Could not contact local Ollama/Qwen3:8b. "
            "Make sure Ollama is running and qwen3:8b is installed."
        ) from exc

    attempt = 0

    while len(accepted) < args.rows and attempt < max_attempts:
        attempt += 1

        family = random.choice(SCENARIO_FAMILIES)
        state = generate_ambiguous_state(family)

        try:
            raw, latency_s = call_qwen(state)
            action, reason = parse_llm_response(raw)

            valid, validator_reason = validate_action(
                state,
                action,
            )

        except Exception as exc:
            raw = f"ERROR: {type(exc).__name__}: {exc}"
            latency_s = 0.0
            action = ""
            reason = ""
            valid = False
            validator_reason = "Teacher/API failure."

        row = row_from_state(
            attempt,
            state,
            action,
            reason,
            latency_s,
            valid,
            validator_reason,
            raw,
        )

        if valid:
            accepted.append(row)
            family_counts[family] += 1
            action_counts[action] += 1
        else:
            rejected.append(row)

        if attempt % 10 == 0 or len(accepted) == args.rows:
            print(
                f"Attempts={attempt:>4} | "
                f"accepted={len(accepted):>4} | "
                f"rejected={len(rejected):>4}"
            )

    accepted_path = (
        DATA_DIR
        / "mir250_ur5_llm_ambiguous_validated.csv"
    )

    rejected_path = (
        DATA_DIR
        / "mir250_ur5_llm_ambiguous_rejected.csv"
    )

    summary_path = (
        DATA_DIR
        / "mir250_ur5_llm_ambiguous_summary.csv"
    )

    write_csv(accepted_path, accepted)
    write_csv(rejected_path, rejected)

    summary_rows = []

    for family in SCENARIO_FAMILIES:
        summary_rows.append({
            "group_type": "SCENARIO_FAMILY",
            "group_name": family,
            "count": family_counts.get(family, 0),
        })

    for action in ALLOWED_ACTIONS:
        summary_rows.append({
            "group_type": "ACTION",
            "group_name": action,
            "count": action_counts.get(action, 0),
        })

    summary_rows.append({
        "group_type": "TOTAL",
        "group_name": "ACCEPTED",
        "count": len(accepted),
    })

    summary_rows.append({
        "group_type": "TOTAL",
        "group_name": "REJECTED",
        "count": len(rejected),
    })

    write_csv(summary_path, summary_rows)

    print()
    print("=" * 96)
    print("LLM DATASET SUMMARY")
    print("=" * 96)
    print(f"Attempts: {attempt}")
    print(f"Accepted: {len(accepted)}")
    print(f"Rejected: {len(rejected)}")

    if accepted:
        mean_latency = sum(
            row["llm_latency_s"]
            for row in accepted
        ) / len(accepted)

        print(
            f"Mean accepted teacher latency: "
            f"{mean_latency:.2f} s"
        )

    print()
    print("Accepted action distribution:")
    for action in ALLOWED_ACTIONS:
        count = action_counts.get(action, 0)
        print(f"  {action:<38}{count:>5}")

    print()
    print("Accepted scenario-family distribution:")
    for family in SCENARIO_FAMILIES:
        count = family_counts.get(family, 0)
        print(f"  {family:<38}{count:>5}")

    print()
    print("Saved:")
    print(f"  {accepted_path}")
    print(f"  {rejected_path}")
    print(f"  {summary_path}")

    if len(accepted) < args.rows:
        print()
        print(
            "WARNING: target accepted-row count was not reached. "
            "Increase --max-attempts or inspect rejected labels."
        )


if __name__ == "__main__":
    main()
