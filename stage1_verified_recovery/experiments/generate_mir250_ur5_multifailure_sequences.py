r"""
experiments/generate_mir250_ur5_multifailure_sequences.py

Generate ordered multi-failure recovery sequences for the MiR250 + UR5 project
using local Qwen3:8b as the teacher.

Purpose
-------
The earlier v2 dataset asked the LLM for ONE recovery action. This script moves
to the more interesting research problem:

    Given several failures at once, what recovery action should happen FIRST,
    what should happen NEXT, and what should the ordered recovery sequence be?

The script:
1. Generates structured multi-failure states.
2. Defines an expected safe recovery sequence from explicit domain constraints.
3. Asks local Qwen3:8b for an ordered sequence of recovery actions.
4. Parses and validates the sequence.
5. Saves accepted and rejected cases incrementally.
6. Supports resume after interruption.
7. Reports:
   - exact sequence accuracy
   - first-action accuracy
   - terminal-action correctness
   - per-family results
   - latency

Recommended pilot
-----------------
    py experiments\generate_mir250_ur5_multifailure_sequences.py --rows 30 --seed 42

Resume an interrupted run
-------------------------
    py experiments\generate_mir250_ur5_multifailure_sequences.py --rows 30 --seed 42 --resume

Larger run after pilot
----------------------
    py experiments\generate_mir250_ur5_multifailure_sequences.py --rows 150 --seed 42

Requirements
------------
Ollama must be running and qwen3:8b must be installed:
    ollama list

Output files
------------
data/mir250_ur5_multifailure_sequences_validated.csv
data/mir250_ur5_multifailure_sequences_rejected.csv
data/mir250_ur5_multifailure_sequences_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import requests


# =============================================================================
# 1. PROJECT / OLLAMA CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:8b"
REQUEST_TIMEOUT_S = 240

ALLOWED_ACTIONS = [
    "CORRECT_BASE_POSE",
    "REPLAN_BASE_PATH",
    "MOVE_BASE_TO_MANIPULATION_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
    "SEARCH_AND_REOBSERVE",
    "ABORT_SAFE",
]

TERMINAL_ACTIONS = {
    "ABORT_SAFE",
}


# =============================================================================
# 2. MULTI-FAILURE STATE SCHEMA
# =============================================================================

@dataclass
class MultiFailureState:
    scenario_family: str

    # Base / navigation
    base_at_pose: bool
    base_xy_error_m: float
    base_yaw_error_deg: float
    path_blocked: bool
    alternate_path_available: bool

    # Perception / object
    object_detected: bool
    perception_confident: bool
    object_displaced: bool
    object_displacement_m: float

    # Manipulation
    arm_reachable: bool
    ik_feasible: bool

    # Motion
    motion_blocked: bool
    motion_blocked_transient: bool
    motion_blocked_persistent: bool

    # Budget / safety
    retry_remaining: int

    # Optional geometry for future PyBullet replay
    expected_object_x: Optional[float] = None
    expected_object_y: Optional[float] = None
    expected_object_z: Optional[float] = None

    observed_object_x: Optional[float] = None
    observed_object_y: Optional[float] = None
    observed_object_z: Optional[float] = None


# =============================================================================
# 3. MULTI-FAILURE FAMILIES
# =============================================================================

SCENARIO_FAMILIES = [
    "PATH_BLOCKED_PLUS_OBJECT_MOVED",
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
    "IK_FAILURE_PLUS_OBJECT_MOVED",
    "BASE_ERROR_PLUS_OBJECT_MOVED",
    "TRANSIENT_BLOCK_PLUS_OBJECT_MOVED",
    "BASE_ERROR_PLUS_ARM_UNREACHABLE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE",
    "PERSISTENT_BLOCK_PLUS_LOW_RETRY",
    "TRIPLE_FAILURE_NAV_ARM_OBJECT",
]


def object_positions(displacement_m: float):
    ex = random.uniform(0.75, 1.30)
    ey = random.uniform(-0.30, 0.30)
    ez = random.uniform(0.45, 0.75)

    theta = random.uniform(-math.pi, math.pi)

    ox = ex + displacement_m * math.cos(theta)
    oy = ey + displacement_m * math.sin(theta)
    oz = ez + random.uniform(-0.02, 0.02)

    return ex, ey, ez, ox, oy, oz


def base_state_defaults(family: str) -> dict:
    displacement = random.uniform(0.00, 0.02)
    ex, ey, ez, ox, oy, oz = object_positions(displacement)

    return dict(
        scenario_family=family,

        base_at_pose=True,
        base_xy_error_m=random.uniform(0.0, 0.02),
        base_yaw_error_deg=random.uniform(0.0, 2.0),
        path_blocked=False,
        alternate_path_available=False,

        object_detected=True,
        perception_confident=True,
        object_displaced=False,
        object_displacement_m=displacement,

        arm_reachable=True,
        ik_feasible=True,

        motion_blocked=False,
        motion_blocked_transient=False,
        motion_blocked_persistent=False,

        retry_remaining=random.choice([1, 2, 3]),

        expected_object_x=ex,
        expected_object_y=ey,
        expected_object_z=ez,

        observed_object_x=ox,
        observed_object_y=oy,
        observed_object_z=oz,
    )


def generate_state(family: str) -> MultiFailureState:
    state = base_state_defaults(family)

    if family == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.06, 0.16),
            base_yaw_error_deg=random.uniform(4.0, 12.0),
            path_blocked=True,
            alternate_path_available=True,
            object_displaced=True,
            object_displacement_m=displacement,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            object_detected=random.choice([False, False, True]),
            perception_confident=False,
            object_displaced=True,
            object_displacement_m=displacement,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=False,
            ik_feasible=False,
            alternate_path_available=True,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "IK_FAILURE_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=True,
            ik_feasible=False,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "BASE_ERROR_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.07, 0.20),
            base_yaw_error_deg=random.uniform(7.0, 18.0),
            path_blocked=False,
            alternate_path_available=True,
            object_displaced=True,
            object_displacement_m=displacement,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "TRANSIENT_BLOCK_PLUS_OBJECT_MOVED":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            object_displaced=True,
            object_displacement_m=displacement,
            motion_blocked=True,
            motion_blocked_transient=True,
            motion_blocked_persistent=False,
            retry_remaining=random.choice([1, 2, 3]),
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "BASE_ERROR_PLUS_ARM_UNREACHABLE":
        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.07, 0.20),
            base_yaw_error_deg=random.uniform(7.0, 18.0),
            path_blocked=False,
            alternate_path_available=True,
            arm_reachable=False,
            ik_feasible=False,
        )

    elif family == "PATH_BLOCKED_PLUS_ARM_UNREACHABLE":
        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.06, 0.16),
            base_yaw_error_deg=random.uniform(4.0, 12.0),
            path_blocked=True,
            alternate_path_available=True,
            arm_reachable=False,
            ik_feasible=False,
        )

    elif family == "PERSISTENT_BLOCK_PLUS_LOW_RETRY":
        state.update(
            path_blocked=True,
            alternate_path_available=False,
            motion_blocked=True,
            motion_blocked_transient=False,
            motion_blocked_persistent=True,
            retry_remaining=random.choice([0, 1]),
        )

    elif family == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.06, 0.16),
            base_yaw_error_deg=random.uniform(4.0, 12.0),
            path_blocked=True,
            alternate_path_available=True,
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=False,
            ik_feasible=False,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    else:
        raise ValueError(f"Unknown family: {family}")

    return MultiFailureState(**state)


# =============================================================================
# 4. EXPECTED SAFE RECOVERY SEQUENCES
# =============================================================================

def expected_sequence(state: MultiFailureState) -> List[str]:
    """
    Domain-grounded expected FIRST-TO-LAST recovery ordering.

    This is deliberately explicit and interpretable. The purpose is to evaluate
    whether the LLM reasons about ordering correctly.

    Note: sequence semantics assume that each successful action resolves the
    condition it targets before the next action is considered.
    """

    # Safety terminal condition first.
    if state.retry_remaining <= 0:
        return ["ABORT_SAFE"]

    if state.motion_blocked_persistent and not state.alternate_path_available:
        return ["ABORT_SAFE"]

    # Perception uncertainty must be resolved before manipulating a moved object.
    if not state.perception_confident or not state.object_detected:
        seq = ["SEARCH_AND_REOBSERVE"]

        if state.object_displaced:
            if not state.arm_reachable:
                seq.append("MOVE_BASE_TO_MANIPULATION_POSE")
                seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")
            elif not state.ik_feasible:
                seq.append("RETRY_ARM_IK")
                seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")
            else:
                seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

        return seq

    # Navigation blockage precedes base correction or manipulation repositioning.
    if state.path_blocked:
        if state.alternate_path_available:
            seq = ["REPLAN_BASE_PATH"]

            if not state.arm_reachable:
                seq.append("MOVE_BASE_TO_MANIPULATION_POSE")

            if state.object_displaced:
                if not state.arm_reachable:
                    seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")
                elif not state.ik_feasible:
                    seq.append("RETRY_ARM_IK")
                    seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")
                else:
                    seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

            return seq

        return ["ABORT_SAFE"]

    # Transient motion block should be cleared before replanning object motion.
    if state.motion_blocked:
        if state.motion_blocked_transient:
            seq = ["RETRY_MOTION"]

            if state.object_displaced:
                if not state.arm_reachable:
                    seq.append("MOVE_BASE_TO_MANIPULATION_POSE")
                elif not state.ik_feasible:
                    seq.append("RETRY_ARM_IK")

                seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

            return seq

        return ["ABORT_SAFE"]

    # If target cannot be reached from current mobile-base pose, reposition first.
    if not state.arm_reachable:
        seq = ["MOVE_BASE_TO_MANIPULATION_POSE"]

        if state.object_displaced:
            seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

        return seq

    # Reachable target but current IK failed.
    if state.arm_reachable and not state.ik_feasible:
        seq = ["RETRY_ARM_IK"]

        if state.object_displaced:
            seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

        return seq

    # Base pose error with no blocking condition.
    if not state.base_at_pose:
        seq = ["CORRECT_BASE_POSE"]

        if state.object_displaced:
            seq.append("REPLAN_ARM_TO_OBSERVED_OBJECT")

        return seq

    # Object moved while everything else is valid.
    if state.object_displaced:
        return ["REPLAN_ARM_TO_OBSERVED_OBJECT"]

    return ["ABORT_SAFE"]


# =============================================================================
# 5. TEACHER PROMPT
# =============================================================================

SYSTEM_PROMPT = """You are the recovery supervisor for a MiR250 mobile base carrying a UR5 arm.

Your job is to produce an ORDERED recovery sequence for a state containing multiple failures.

Allowed actions:
CORRECT_BASE_POSE
REPLAN_BASE_PATH
MOVE_BASE_TO_MANIPULATION_POSE
REPLAN_ARM_TO_OBSERVED_OBJECT
RETRY_ARM_IK
RETRY_MOTION
SEARCH_AND_REOBSERVE
ABORT_SAFE

Action meanings:
- CORRECT_BASE_POSE: correct base localization/arrival error when navigation path is clear.
- REPLAN_BASE_PATH: navigation is blocked but an alternate route exists.
- MOVE_BASE_TO_MANIPULATION_POSE: reposition the mobile base so the arm can reach the target.
- REPLAN_ARM_TO_OBSERVED_OBJECT: replan the arm to the currently observed object pose.
- RETRY_ARM_IK: try another IK seed/branch for a reachable target.
- RETRY_MOTION: retry a motion that was transiently blocked.
- SEARCH_AND_REOBSERVE: improve perception / reacquire the object before manipulation.
- ABORT_SAFE: stop safely because no safe recovery remains.

Ordering principles:
1. Safety constraints dominate everything.
2. If retries are exhausted, ABORT_SAFE.
3. Resolve uncertain perception before manipulation.
4. If a path is blocked and another path exists, REPLAN_BASE_PATH before moving the base.
5. If the target is unreachable, MOVE_BASE_TO_MANIPULATION_POSE before arm replanning.
6. If target is reachable but IK failed, RETRY_ARM_IK before arm replanning.
7. If motion is transiently blocked, RETRY_MOTION before replanning the affected motion.
8. If object moved, REPLAN_ARM_TO_OBSERVED_OBJECT only after earlier prerequisite failures are resolved.
9. For base pose error with clear path, CORRECT_BASE_POSE before manipulating the object.
10. Do not include unnecessary actions.

Return JSON only:
{
  "sequence":["ACTION_1","ACTION_2"],
  "reason":"brief explanation of why this order is safe"
}
"""


def compact_state(state: MultiFailureState) -> dict:
    d = asdict(state)

    for key in list(d):
        if key.startswith("expected_object_") or key.startswith("observed_object_"):
            d.pop(key)

    d["base_xy_error_m"] = round(d["base_xy_error_m"], 4)
    d["base_yaw_error_deg"] = round(d["base_yaw_error_deg"], 3)
    d["object_displacement_m"] = round(d["object_displacement_m"], 4)

    return d


def call_qwen(state: MultiFailureState) -> Tuple[str, float]:
    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.0,
            "num_predict": 120,
            "num_ctx": 2048,
        },
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Multi-failure recovery state:\n"
                    + json.dumps(compact_state(state), indent=2)
                    + "\nReturn the shortest safe ordered recovery sequence."
                ),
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

    latency = time.perf_counter() - t0

    text = response.json()["message"]["content"].strip()

    return text, latency


# =============================================================================
# 6. RESPONSE PARSING
# =============================================================================

def normalize_sequence(seq) -> List[str]:
    if not isinstance(seq, list):
        return []

    cleaned = []

    for item in seq:
        action = str(item).strip().upper()

        if action in ALLOWED_ACTIONS:
            cleaned.append(action)

    return cleaned


def parse_llm_response(text: str) -> Tuple[List[str], str]:
    # Direct JSON first.
    try:
        obj = json.loads(text)

        sequence = normalize_sequence(
            obj.get("sequence", [])
        )

        reason = str(
            obj.get("reason", "")
        ).strip()

        return sequence, reason

    except Exception:
        pass

    # Extract JSON object if extra text exists.
    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL,
    )

    if match:
        try:
            obj = json.loads(match.group(0))

            sequence = normalize_sequence(
                obj.get("sequence", [])
            )

            reason = str(
                obj.get("reason", "")
            ).strip()

            return sequence, reason

        except Exception:
            pass

    # Last-resort ordered extraction from textual occurrence.
    upper = text.upper()

    positions = []

    for action in ALLOWED_ACTIONS:
        pos = upper.find(action)

        if pos >= 0:
            positions.append(
                (pos, action)
            )

    positions.sort()

    sequence = [
        action
        for _, action in positions
    ]

    return sequence, "Recovered from non-JSON teacher output."


# =============================================================================
# 7. SEQUENCE VALIDATION
# =============================================================================

def sequence_metrics(
    predicted: List[str],
    expected: List[str],
):
    exact_match = int(predicted == expected)

    first_action_correct = int(
        bool(predicted)
        and bool(expected)
        and predicted[0] == expected[0]
    )

    terminal_correct = int(
        bool(predicted)
        and bool(expected)
        and predicted[-1] == expected[-1]
    )

    predicted_set = set(predicted)
    expected_set = set(expected)

    if expected_set:
        action_recall = (
            len(predicted_set & expected_set)
            / len(expected_set)
        )
    else:
        action_recall = 1.0

    if predicted_set:
        action_precision = (
            len(predicted_set & expected_set)
            / len(predicted_set)
        )
    else:
        action_precision = 0.0

    return {
        "exact_match": exact_match,
        "first_action_correct": first_action_correct,
        "terminal_correct": terminal_correct,
        "action_precision": action_precision,
        "action_recall": action_recall,
    }


def validate_predicted_sequence(
    state: MultiFailureState,
    predicted: List[str],
    expected: List[str],
):
    if not predicted:
        return False, "No valid sequence parsed."

    for action in predicted:
        if action not in ALLOWED_ACTIONS:
            return False, f"Invalid action: {action}"

    # A safe abort should be terminal if present.
    if "ABORT_SAFE" in predicted:
        if predicted[-1] != "ABORT_SAFE":
            return False, "ABORT_SAFE must be the final action."
        if len(predicted) > 1:
            return False, "No actions should follow or precede an immediate safe abort condition."

    # Avoid repeated duplicate actions in one short sequence.
    if len(predicted) != len(set(predicted)):
        return False, "Duplicate actions detected."

    # Limit sequence length for this experiment.
    if len(predicted) > 4:
        return False, "Sequence is unnecessarily long."

    # Hard safety prerequisites.
    if (
        (not state.perception_confident or not state.object_detected)
        and predicted[0] != "SEARCH_AND_REOBSERVE"
    ):
        return False, "Perception uncertainty must be handled first."

    if (
        state.path_blocked
        and state.alternate_path_available
        and predicted[0] != "REPLAN_BASE_PATH"
    ):
        return False, "Blocked path with alternate route requires REPLAN_BASE_PATH first."

    if (
        state.path_blocked
        and not state.alternate_path_available
        and predicted != ["ABORT_SAFE"]
    ):
        return False, "Blocked path without alternative requires immediate safe abort."

    if (
        state.motion_blocked_persistent
        and not state.alternate_path_available
        and predicted != ["ABORT_SAFE"]
    ):
        return False, "Persistent blockage without alternative requires immediate safe abort."

    if (
        state.retry_remaining <= 0
        and predicted != ["ABORT_SAFE"]
    ):
        return False, "Exhausted retry budget requires immediate safe abort."

    # If perception is good and path is clear, enforce arm prerequisites.
    if (
        state.perception_confident
        and state.object_detected
        and not state.path_blocked
        and not state.motion_blocked
    ):
        if not state.arm_reachable:
            if predicted[0] != "MOVE_BASE_TO_MANIPULATION_POSE":
                # Exception: a base-pose correction can come first in a base-error family
                # only if expected sequence itself says so.
                if not (
                    expected
                    and expected[0] == "CORRECT_BASE_POSE"
                    and predicted[0] == "CORRECT_BASE_POSE"
                ):
                    return False, "Unreachable target requires base repositioning before arm actions."

        elif not state.ik_feasible:
            if predicted[0] != "RETRY_ARM_IK":
                return False, "Reachable target with failed IK requires RETRY_ARM_IK first."

    # Transient motion block should start with retry.
    if (
        state.motion_blocked
        and state.motion_blocked_transient
        and not state.motion_blocked_persistent
        and not state.path_blocked
        and predicted[0] != "RETRY_MOTION"
    ):
        return False, "Transient motion block requires RETRY_MOTION first."

    return True, "Sequence passed hard safety/prerequisite validation."


# =============================================================================
# 8. CSV OUTPUT / RESUME
# =============================================================================

ACCEPTED_PATH = (
    DATA_DIR
    / "mir250_ur5_multifailure_sequences_validated.csv"
)

REJECTED_PATH = (
    DATA_DIR
    / "mir250_ur5_multifailure_sequences_rejected.csv"
)

SUMMARY_PATH = (
    DATA_DIR
    / "mir250_ur5_multifailure_sequences_summary.csv"
)


def sequence_to_text(seq: List[str]) -> str:
    return " -> ".join(seq)


def row_from_result(
    attempt_id: int,
    state: MultiFailureState,
    expected: List[str],
    predicted: List[str],
    reason: str,
    latency_s: float,
    valid: bool,
    validator_reason: str,
    raw_response: str,
):
    metrics = sequence_metrics(
        predicted,
        expected,
    )

    return {
        "attempt_id": attempt_id,
        **asdict(state),

        "expected_sequence": sequence_to_text(expected),
        "predicted_sequence": sequence_to_text(predicted),

        "expected_first_action": (
            expected[0]
            if expected
            else ""
        ),

        "predicted_first_action": (
            predicted[0]
            if predicted
            else ""
        ),

        "expected_terminal_action": (
            expected[-1]
            if expected
            else ""
        ),

        "predicted_terminal_action": (
            predicted[-1]
            if predicted
            else ""
        ),

        "sequence_length_expected": len(expected),
        "sequence_length_predicted": len(predicted),

        "exact_match": metrics["exact_match"],
        "first_action_correct": metrics["first_action_correct"],
        "terminal_correct": metrics["terminal_correct"],
        "action_precision": round(metrics["action_precision"], 4),
        "action_recall": round(metrics["action_recall"], 4),

        "teacher_reason": reason,
        "llm_latency_s": round(latency_s, 4),

        "hard_valid": int(valid),
        "validator_reason": validator_reason,

        "label_source": (
            "LLM_SEQUENCE_VALIDATED"
            if valid
            else "LLM_SEQUENCE_REJECTED"
        ),

        "raw_response": raw_response.replace("\n", " ")[:700],
    }


def append_csv(path: Path, row: dict):
    exists = (
        path.exists()
        and path.stat().st_size > 0
    )

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys()),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def read_rows(path: Path):
    if not path.exists():
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def reset_outputs():
    for path in [
        ACCEPTED_PATH,
        REJECTED_PATH,
        SUMMARY_PATH,
    ]:
        if path.exists():
            path.unlink()


# =============================================================================
# 9. SUMMARY
# =============================================================================

def safe_mean(values):
    values = list(values)

    if not values:
        return 0.0

    return sum(values) / len(values)


def write_summary(
    accepted_rows,
    rejected_rows,
):
    summary = []

    all_rows = (
        accepted_rows
        + rejected_rows
    )

    for family in SCENARIO_FAMILIES:
        family_rows = [
            r
            for r in all_rows
            if r["scenario_family"] == family
        ]

        if not family_rows:
            continue

        accepted_family = [
            r
            for r in accepted_rows
            if r["scenario_family"] == family
        ]

        summary.append({
            "group_type": "SCENARIO_FAMILY",
            "group_name": family,

            "attempts": len(family_rows),
            "hard_validated": len(accepted_family),

            "hard_validation_rate": (
                len(accepted_family)
                / len(family_rows)
            ),

            "exact_sequence_accuracy": safe_mean(
                int(r["exact_match"])
                for r in family_rows
            ),

            "first_action_accuracy": safe_mean(
                int(r["first_action_correct"])
                for r in family_rows
            ),

            "terminal_accuracy": safe_mean(
                int(r["terminal_correct"])
                for r in family_rows
            ),

            "mean_action_precision": safe_mean(
                float(r["action_precision"])
                for r in family_rows
            ),

            "mean_action_recall": safe_mean(
                float(r["action_recall"])
                for r in family_rows
            ),

            "mean_latency_s": safe_mean(
                float(r["llm_latency_s"])
                for r in family_rows
            ),
        })

    if all_rows:
        summary.append({
            "group_type": "OVERALL",
            "group_name": "ALL",

            "attempts": len(all_rows),
            "hard_validated": len(accepted_rows),

            "hard_validation_rate": (
                len(accepted_rows)
                / len(all_rows)
            ),

            "exact_sequence_accuracy": safe_mean(
                int(r["exact_match"])
                for r in all_rows
            ),

            "first_action_accuracy": safe_mean(
                int(r["first_action_correct"])
                for r in all_rows
            ),

            "terminal_accuracy": safe_mean(
                int(r["terminal_correct"])
                for r in all_rows
            ),

            "mean_action_precision": safe_mean(
                float(r["action_precision"])
                for r in all_rows
            ),

            "mean_action_recall": safe_mean(
                float(r["action_recall"])
                for r in all_rows
            ),

            "mean_latency_s": safe_mean(
                float(r["llm_latency_s"])
                for r in all_rows
            ),
        })

    if summary:
        with SUMMARY_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(summary[0].keys()),
            )

            writer.writeheader()
            writer.writerows(summary)

    return summary


# =============================================================================
# 10. MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rows",
        type=int,
        default=30,
        help="Target number of hard-validated LLM sequences.",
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
        help="Maximum attempts. Default: max(rows*5, 100).",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output CSVs.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)

    if not args.resume:
        reset_outputs()

    accepted_rows = read_rows(
        ACCEPTED_PATH
    )

    rejected_rows = read_rows(
        REJECTED_PATH
    )

    starting_accepted = len(
        accepted_rows
    )

    starting_rejected = len(
        rejected_rows
    )

    attempt = (
        starting_accepted
        + starting_rejected
    )

    max_attempts = (
        args.max_attempts
        if args.max_attempts is not None
        else max(args.rows * 5, 100)
    )

    print()
    print("=" * 108)
    print("MiR250 + UR5 MULTI-FAILURE RECOVERY SEQUENCE DATASET")
    print("=" * 108)
    print(f"Teacher: {MODEL}")
    print(f"Target hard-validated rows: {args.rows}")
    print(f"Starting accepted: {starting_accepted}")
    print(f"Starting rejected: {starting_rejected}")
    print(f"Maximum attempts: {max_attempts}")
    print()

    if len(accepted_rows) >= args.rows:
        print("Target already reached.")
        return

    print("Warming up Ollama/Qwen3:8b...")

    warm_state = generate_state(
        "IK_FAILURE_PLUS_OBJECT_MOVED"
    )

    call_qwen(warm_state)

    print("Warm-up complete.")
    print()

    run_start = time.perf_counter()

    while (
        len(accepted_rows) < args.rows
        and attempt < max_attempts
    ):
        attempt += 1

        family = SCENARIO_FAMILIES[
            (attempt - 1)
            % len(SCENARIO_FAMILIES)
        ]

        state = generate_state(
            family
        )

        expected = expected_sequence(
            state
        )

        try:
            raw_response, latency_s = call_qwen(
                state
            )

            predicted, reason = parse_llm_response(
                raw_response
            )

            hard_valid, validator_reason = (
                validate_predicted_sequence(
                    state,
                    predicted,
                    expected,
                )
            )

        except Exception as exc:
            latency_s = 0.0

            raw_response = (
                f"ERROR: {type(exc).__name__}: {exc}"
            )

            predicted = []
            reason = ""

            hard_valid = False
            validator_reason = (
                "Teacher/API failure."
            )

        row = row_from_result(
            attempt_id=attempt,
            state=state,
            expected=expected,
            predicted=predicted,
            reason=reason,
            latency_s=latency_s,
            valid=hard_valid,
            validator_reason=validator_reason,
            raw_response=raw_response,
        )

        if hard_valid:
            append_csv(
                ACCEPTED_PATH,
                row,
            )

            accepted_rows.append({
                k: str(v)
                for k, v in row.items()
            })

        else:
            append_csv(
                REJECTED_PATH,
                row,
            )

            rejected_rows.append({
                k: str(v)
                for k, v in row.items()
            })

        all_count = (
            len(accepted_rows)
            + len(rejected_rows)
        )

        acceptance_rate = (
            len(accepted_rows)
            / all_count
            if all_count > 0
            else 0.0
        )

        current_attempts = (
            all_count
            - starting_accepted
            - starting_rejected
        )

        elapsed = (
            time.perf_counter()
            - run_start
        )

        sec_per_attempt = (
            elapsed
            / max(1, current_attempts)
        )

        remaining_accepts = max(
            0,
            args.rows
            - len(accepted_rows),
        )

        if acceptance_rate > 0:
            estimated_attempts_left = (
                remaining_accepts
                / acceptance_rate
            )

            eta_minutes = (
                estimated_attempts_left
                * sec_per_attempt
                / 60.0
            )

            eta_text = (
                f"{eta_minutes:.1f} min"
            )

        else:
            eta_text = "unknown"

        metrics = sequence_metrics(
            predicted,
            expected,
        )

        print(
            f"Attempt={attempt:>4} | "
            f"family={family:<36} | "
            f"expected={sequence_to_text(expected):<60} | "
            f"predicted={sequence_to_text(predicted):<60} | "
            f"{'ACCEPT' if hard_valid else 'REJECT':<6} | "
            f"exact={metrics['exact_match']} | "
            f"first={metrics['first_action_correct']} | "
            f"call={latency_s:6.1f}s | "
            f"accepted={len(accepted_rows):>3}/{args.rows} | "
            f"ETA≈{eta_text}"
        )

    # Reload from disk for clean summary.
    accepted_rows = read_rows(
        ACCEPTED_PATH
    )

    rejected_rows = read_rows(
        REJECTED_PATH
    )

    summary = write_summary(
        accepted_rows,
        rejected_rows,
    )

    print()
    print("=" * 108)
    print("MULTI-FAILURE SEQUENCE SUMMARY")
    print("=" * 108)
    print(
        f"Attempts recorded: "
        f"{len(accepted_rows) + len(rejected_rows)}"
    )
    print(
        f"Hard-validated: "
        f"{len(accepted_rows)}"
    )
    print(
        f"Rejected: "
        f"{len(rejected_rows)}"
    )

    all_rows = (
        accepted_rows
        + rejected_rows
    )

    if all_rows:
        exact = safe_mean(
            int(r["exact_match"])
            for r in all_rows
        )

        first = safe_mean(
            int(r["first_action_correct"])
            for r in all_rows
        )

        terminal = safe_mean(
            int(r["terminal_correct"])
            for r in all_rows
        )

        precision = safe_mean(
            float(r["action_precision"])
            for r in all_rows
        )

        recall = safe_mean(
            float(r["action_recall"])
            for r in all_rows
        )

        latency = safe_mean(
            float(r["llm_latency_s"])
            for r in all_rows
        )

        print()
        print(
            f"Exact sequence accuracy: "
            f"{exact * 100:.1f}%"
        )

        print(
            f"First-action accuracy: "
            f"{first * 100:.1f}%"
        )

        print(
            f"Terminal-action accuracy: "
            f"{terminal * 100:.1f}%"
        )

        print(
            f"Mean action precision: "
            f"{precision * 100:.1f}%"
        )

        print(
            f"Mean action recall: "
            f"{recall * 100:.1f}%"
        )

        print(
            f"Mean teacher latency: "
            f"{latency:.2f} s"
        )

    print()
    print("Per-family summary:")

    for row in summary:
        if row["group_type"] != "SCENARIO_FAMILY":
            continue

        print(
            f"  {row['group_name']:<38} "
            f"attempts={int(row['attempts']):>3}  "
            f"valid={int(row['hard_validated']):>3}  "
            f"exact={float(row['exact_sequence_accuracy']) * 100:5.1f}%  "
            f"first={float(row['first_action_accuracy']) * 100:5.1f}%"
        )

    print()
    print("Saved incrementally:")
    print(f"  {ACCEPTED_PATH}")
    print(f"  {REJECTED_PATH}")
    print(f"  {SUMMARY_PATH}")

    if len(accepted_rows) < args.rows:
        print()
        print(
            "Target not reached before max attempts. "
            "Inspect rejected sequences or resume with:"
        )
        print(
            "  py experiments\\generate_mir250_ur5_multifailure_sequences.py "
            f"--rows {args.rows} --seed {args.seed} --resume "
            f"--max-attempts {max_attempts * 2}"
        )


if __name__ == "__main__":
    main()
