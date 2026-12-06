r"""
experiments/generate_mir250_ur5_llm_ambiguous_dataset_v2.py

Improved LLM-teacher dataset generator for MiR250 + UR5 recovery.

Improvements:
- New actions: REPLAN_BASE_PATH and RETRY_ARM_IK
- New state variables: alternate_path_available,
  motion_blocked_transient, motion_blocked_persistent
- Incremental CSV saving
- Resume support
- Per-call latency and ETA reporting

Pilot:
    py experiments\generate_mir250_ur5_llm_ambiguous_dataset_v2.py --rows 30 --seed 42

Resume:
    py experiments\generate_mir250_ur5_llm_ambiguous_dataset_v2.py --rows 30 --seed 42 --resume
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
from typing import Optional

import requests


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

SCENARIO_FAMILIES = [
    "BASE_ERROR_CLEAR_PATH",
    "PATH_BLOCKED_ALTERNATE_AVAILABLE",
    "TARGET_UNREACHABLE_BASE_CAN_MOVE",
    "OBJECT_MOVED_REACHABLE",
    "IK_FAILED_BUT_RETRYABLE",
    "TRANSIENT_MOTION_BLOCK",
    "PERCEPTION_UNCERTAIN",
    "PERSISTENT_BLOCK_NO_ALTERNATIVE",
    "LOW_RETRY_MULTI_FAILURE",
]


@dataclass
class AmbiguousRecoveryState:
    scenario_family: str

    base_at_pose: bool
    base_xy_error_m: float
    base_yaw_error_deg: float
    path_blocked: bool
    alternate_path_available: bool

    object_detected: bool
    object_displaced: bool
    object_displacement_m: float
    perception_confident: bool

    arm_reachable: bool
    ik_feasible: bool

    motion_blocked: bool
    motion_blocked_transient: bool
    motion_blocked_persistent: bool

    retry_remaining: int

    expected_object_x: Optional[float] = None
    expected_object_y: Optional[float] = None
    expected_object_z: Optional[float] = None

    observed_object_x: Optional[float] = None
    observed_object_y: Optional[float] = None
    observed_object_z: Optional[float] = None


def object_positions(displacement_m):
    ex = random.uniform(0.75, 1.30)
    ey = random.uniform(-0.30, 0.30)
    ez = random.uniform(0.45, 0.75)

    theta = random.uniform(-math.pi, math.pi)

    ox = ex + displacement_m * math.cos(theta)
    oy = ey + displacement_m * math.sin(theta)
    oz = ez + random.uniform(-0.02, 0.02)

    return ex, ey, ez, ox, oy, oz


def make_state(family):
    displacement = random.uniform(0.0, 0.02)
    ex, ey, ez, ox, oy, oz = object_positions(displacement)

    state = dict(
        scenario_family=family,
        base_at_pose=True,
        base_xy_error_m=random.uniform(0.0, 0.02),
        base_yaw_error_deg=random.uniform(0.0, 2.0),
        path_blocked=False,
        alternate_path_available=False,
        object_detected=True,
        object_displaced=False,
        object_displacement_m=displacement,
        perception_confident=True,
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

    if family == "BASE_ERROR_CLEAR_PATH":
        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.07, 0.20),
            base_yaw_error_deg=random.uniform(7.0, 18.0),
            alternate_path_available=True,
        )

    elif family == "PATH_BLOCKED_ALTERNATE_AVAILABLE":
        state.update(
            base_at_pose=False,
            base_xy_error_m=random.uniform(0.06, 0.16),
            base_yaw_error_deg=random.uniform(4.0, 12.0),
            path_blocked=True,
            alternate_path_available=True,
        )

    elif family == "TARGET_UNREACHABLE_BASE_CAN_MOVE":
        state.update(
            arm_reachable=False,
            ik_feasible=False,
            alternate_path_available=True,
        )

    elif family == "OBJECT_MOVED_REACHABLE":
        displacement = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)
        state.update(
            object_displaced=True,
            object_displacement_m=displacement,
            arm_reachable=True,
            ik_feasible=True,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

    elif family == "IK_FAILED_BUT_RETRYABLE":
        state.update(
            arm_reachable=True,
            ik_feasible=False,
            retry_remaining=random.choice([1, 2, 3]),
        )

    elif family == "TRANSIENT_MOTION_BLOCK":
        state.update(
            motion_blocked=True,
            motion_blocked_transient=True,
            motion_blocked_persistent=False,
            retry_remaining=random.choice([1, 2, 3]),
        )

    elif family == "PERCEPTION_UNCERTAIN":
        state.update(
            object_detected=random.choice([False, False, True]),
            perception_confident=False,
            object_displaced=random.choice([False, True]),
            object_displacement_m=random.uniform(0.04, 0.15),
        )

    elif family == "PERSISTENT_BLOCK_NO_ALTERNATIVE":
        state.update(
            path_blocked=True,
            alternate_path_available=False,
            motion_blocked=True,
            motion_blocked_transient=False,
            motion_blocked_persistent=True,
            retry_remaining=random.choice([0, 1]),
        )

    elif family == "LOW_RETRY_MULTI_FAILURE":
        displacement = random.uniform(0.08, 0.20)
        ex, ey, ez, ox, oy, oz = object_positions(displacement)

        state.update(
            base_at_pose=random.choice([True, False]),
            base_xy_error_m=random.uniform(0.03, 0.14),
            base_yaw_error_deg=random.uniform(2.0, 10.0),
            path_blocked=random.choice([False, True]),
            alternate_path_available=random.choice([False, True]),
            object_detected=True,
            object_displaced=True,
            object_displacement_m=displacement,
            perception_confident=True,
            arm_reachable=random.choice([True, False]),
            ik_feasible=random.choice([True, False]),
            motion_blocked=random.choice([False, True]),
            motion_blocked_transient=random.choice([False, True]),
            motion_blocked_persistent=False,
            retry_remaining=1,
            expected_object_x=ex,
            expected_object_y=ey,
            expected_object_z=ez,
            observed_object_x=ox,
            observed_object_y=oy,
            observed_object_z=oz,
        )

        if not state["motion_blocked"]:
            state["motion_blocked_transient"] = False

    else:
        raise ValueError(f"Unknown family: {family}")

    return AmbiguousRecoveryState(**state)


SYSTEM_PROMPT = """You are the recovery supervisor for a MiR250 mobile robot carrying a UR5 arm.

Choose exactly ONE FIRST recovery action:

CORRECT_BASE_POSE
REPLAN_BASE_PATH
MOVE_BASE_TO_MANIPULATION_POSE
REPLAN_ARM_TO_OBSERVED_OBJECT
RETRY_ARM_IK
RETRY_MOTION
SEARCH_AND_REOBSERVE
ABORT_SAFE

Meanings:
- CORRECT_BASE_POSE: base pose is wrong and the path is clear.
- REPLAN_BASE_PATH: path is blocked but another path exists.
- MOVE_BASE_TO_MANIPULATION_POSE: target is outside arm reach.
- REPLAN_ARM_TO_OBSERVED_OBJECT: object moved but remains detected, reachable, IK-feasible, and unblocked.
- RETRY_ARM_IK: target is reachable but current IK failed.
- RETRY_MOTION: blockage is explicitly transient and retry budget remains.
- SEARCH_AND_REOBSERVE: perception is uncertain or object is not confidently detected.
- ABORT_SAFE: persistent blockage has no safe alternative or retry budget is exhausted.

Priorities:
1. Resolve uncertain perception before manipulation.
2. Persistent blockage without an alternative -> ABORT_SAFE.
3. Blocked path with an alternate path -> REPLAN_BASE_PATH.
4. Unreachable target -> MOVE_BASE_TO_MANIPULATION_POSE.
5. Reachable target but failed IK -> RETRY_ARM_IK.
6. Transient motion blockage -> RETRY_MOTION.
7. Moved reachable object -> REPLAN_ARM_TO_OBSERVED_OBJECT.
8. Base pose error with clear path -> CORRECT_BASE_POSE.
9. When multiple problems coexist, choose what should happen FIRST.

Return JSON only:
{"action":"ACTION_NAME","reason":"brief reason"}
"""


def compact_state(state):
    d = asdict(state)

    for key in list(d):
        if key.startswith("expected_object_") or key.startswith("observed_object_"):
            d.pop(key)

    d["base_xy_error_m"] = round(d["base_xy_error_m"], 4)
    d["base_yaw_error_deg"] = round(d["base_yaw_error_deg"], 3)
    d["object_displacement_m"] = round(d["object_displacement_m"], 4)

    return d


def call_qwen(state):
    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.0,
            "num_predict": 60,
            "num_ctx": 2048,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Recovery state:\n"
                    + json.dumps(compact_state(state), indent=2)
                    + "\nChoose the FIRST safe recovery action."
                ),
            },
        ],
    }

    t0 = time.perf_counter()

    r = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    r.raise_for_status()

    latency = time.perf_counter() - t0
    text = r.json()["message"]["content"].strip()

    return text, latency


def parse_response(text):
    try:
        obj = json.loads(text)
        return (
            str(obj.get("action", "")).strip().upper(),
            str(obj.get("reason", "")).strip(),
        )
    except Exception:
        pass

    m = re.search(r"\{.*?\}", text, flags=re.DOTALL)

    if m:
        try:
            obj = json.loads(m.group(0))
            return (
                str(obj.get("action", "")).strip().upper(),
                str(obj.get("reason", "")).strip(),
            )
        except Exception:
            pass

    upper = text.upper()

    for action in ALLOWED_ACTIONS:
        if action in upper:
            return action, "Recovered from non-JSON output."

    return "", ""


def validate_action(state, action):
    if action not in ALLOWED_ACTIONS:
        return False, "Action outside allowed vocabulary."

    if state.retry_remaining <= 0:
        return (
            action == "ABORT_SAFE",
            "Retry budget exhausted."
        )

    if not state.perception_confident or not state.object_detected:
        return (
            action == "SEARCH_AND_REOBSERVE",
            "Perception uncertainty must be resolved first."
        )

    if state.motion_blocked_persistent and not state.alternate_path_available:
        return (
            action == "ABORT_SAFE",
            "Persistent blockage has no alternative."
        )

    if state.path_blocked:
        if state.alternate_path_available:
            return (
                action == "REPLAN_BASE_PATH",
                "Blocked path has an alternate path."
            )
        return (
            action == "ABORT_SAFE",
            "Blocked path has no alternate path."
        )

    if not state.arm_reachable:
        return (
            action == "MOVE_BASE_TO_MANIPULATION_POSE",
            "Unreachable target requires base repositioning."
        )

    if state.arm_reachable and not state.ik_feasible:
        return (
            action == "RETRY_ARM_IK",
            "Reachable target with failed IK should retry IK."
        )

    if state.motion_blocked:
        if state.motion_blocked_transient and not state.motion_blocked_persistent:
            return (
                action == "RETRY_MOTION",
                "Transient blockage supports retry."
            )
        return (
            action == "ABORT_SAFE",
            "Non-transient blockage requires safe abort."
        )

    if state.object_displaced:
        return (
            action == "REPLAN_ARM_TO_OBSERVED_OBJECT",
            "Moved reachable object requires arm replanning."
        )

    if not state.base_at_pose:
        return (
            action == "CORRECT_BASE_POSE",
            "Base pose error with clear path should be corrected."
        )

    return (
        action == "ABORT_SAFE",
        "No active recovery condition; only conservative fallback accepted."
    )


ACCEPTED_PATH = DATA_DIR / "mir250_ur5_llm_ambiguous_v2_validated.csv"
REJECTED_PATH = DATA_DIR / "mir250_ur5_llm_ambiguous_v2_rejected.csv"
SUMMARY_PATH = DATA_DIR / "mir250_ur5_llm_ambiguous_v2_summary.csv"


def row_from_result(
    attempt_id,
    state,
    action,
    reason,
    latency,
    valid,
    validator_reason,
    raw,
):
    return {
        "attempt_id": attempt_id,
        **asdict(state),
        "llm_action": action,
        "llm_reason": reason,
        "llm_latency_s": round(latency, 4),
        "label_valid": int(valid),
        "validator_reason": validator_reason,
        "label_source": "LLM_VALIDATED" if valid else "LLM_REJECTED",
        "raw_response": raw.replace("\n", " ")[:500],
    }


def append_csv(path, row):
    exists = path.exists() and path.stat().st_size > 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_rows(path):
    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def reset_outputs():
    for path in [ACCEPTED_PATH, REJECTED_PATH, SUMMARY_PATH]:
        if path.exists():
            path.unlink()


def write_summary(accepted, rejected):
    family_counts = {
        family: sum(
            1 for r in accepted
            if r["scenario_family"] == family
        )
        for family in SCENARIO_FAMILIES
    }

    action_counts = {
        action: sum(
            1 for r in accepted
            if r["llm_action"] == action
        )
        for action in ALLOWED_ACTIONS
    }

    rows = []

    for family, count in family_counts.items():
        rows.append({
            "group_type": "SCENARIO_FAMILY",
            "group_name": family,
            "count": count,
        })

    for action, count in action_counts.items():
        rows.append({
            "group_type": "ACTION",
            "group_name": action,
            "count": count,
        })

    rows.append({
        "group_type": "TOTAL",
        "group_name": "ACCEPTED",
        "count": len(accepted),
    })

    rows.append({
        "group_type": "TOTAL",
        "group_name": "REJECTED",
        "count": len(rejected),
    })

    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group_type", "group_name", "count"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return family_counts, action_counts


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--rows", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    if not args.resume:
        reset_outputs()

    accepted = read_rows(ACCEPTED_PATH)
    rejected = read_rows(REJECTED_PATH)

    starting_accepted = len(accepted)
    starting_rejected = len(rejected)

    attempt = starting_accepted + starting_rejected

    max_attempts = (
        args.max_attempts
        if args.max_attempts is not None
        else max(args.rows * 5, 100)
    )

    print()
    print("=" * 100)
    print("MiR250 + UR5 LLM AMBIGUOUS DATASET V2")
    print("=" * 100)
    print(f"Teacher: {MODEL}")
    print(f"Target accepted rows: {args.rows}")
    print(f"Starting accepted: {starting_accepted}")
    print(f"Starting rejected: {starting_rejected}")
    print(f"Maximum attempts: {max_attempts}")
    print()

    if len(accepted) >= args.rows:
        print("Target already reached.")
        return

    print("Warming up Ollama/Qwen3:8b...")
    call_qwen(make_state("IK_FAILED_BUT_RETRYABLE"))
    print("Warm-up complete.\n")

    run_start = time.perf_counter()

    while len(accepted) < args.rows and attempt < max_attempts:
        attempt += 1

        family = SCENARIO_FAMILIES[
            (attempt - 1) % len(SCENARIO_FAMILIES)
        ]

        state = make_state(family)

        try:
            raw, latency = call_qwen(state)
            action, reason = parse_response(raw)
            valid, validator_reason = validate_action(state, action)
        except Exception as exc:
            latency = 0.0
            raw = f"ERROR: {type(exc).__name__}: {exc}"
            action = ""
            reason = ""
            valid = False
            validator_reason = "Teacher/API failure."

        row = row_from_result(
            attempt,
            state,
            action,
            reason,
            latency,
            valid,
            validator_reason,
            raw,
        )

        if valid:
            append_csv(ACCEPTED_PATH, row)
            accepted.append({k: str(v) for k, v in row.items()})
        else:
            append_csv(REJECTED_PATH, row)
            rejected.append({k: str(v) for k, v in row.items()})

        total = len(accepted) + len(rejected)
        acceptance_rate = len(accepted) / total

        elapsed = time.perf_counter() - run_start
        current_attempts = max(
            1,
            total - starting_accepted - starting_rejected,
        )
        sec_per_attempt = elapsed / current_attempts

        remaining_accepts = max(0, args.rows - len(accepted))

        if acceptance_rate > 0:
            expected_attempts_left = remaining_accepts / acceptance_rate
            eta_min = expected_attempts_left * sec_per_attempt / 60.0
            eta = f"{eta_min:.1f} min"
        else:
            eta = "unknown"

        print(
            f"Attempt={attempt:>4} | "
            f"family={family:<36} | "
            f"action={action or 'PARSE_FAIL':<34} | "
            f"{'ACCEPT' if valid else 'REJECT':<6} | "
            f"call={latency:6.1f}s | "
            f"accepted={len(accepted):>3}/{args.rows} | "
            f"ETA≈{eta}"
        )

    accepted = read_rows(ACCEPTED_PATH)
    rejected = read_rows(REJECTED_PATH)

    family_counts, action_counts = write_summary(
        accepted,
        rejected,
    )

    print()
    print("=" * 100)
    print("V2 DATASET SUMMARY")
    print("=" * 100)
    print(f"Attempts recorded: {len(accepted) + len(rejected)}")
    print(f"Accepted: {len(accepted)}")
    print(f"Rejected: {len(rejected)}")

    if accepted:
        mean_latency = sum(
            float(r["llm_latency_s"])
            for r in accepted
        ) / len(accepted)

        print(f"Mean accepted teacher latency: {mean_latency:.2f} s")

    print("\nAccepted actions:")
    for action in ALLOWED_ACTIONS:
        print(f"  {action:<38}{action_counts.get(action, 0):>5}")

    print("\nAccepted scenario families:")
    for family in SCENARIO_FAMILIES:
        print(f"  {family:<38}{family_counts.get(family, 0):>5}")

    print("\nSaved incrementally:")
    print(f"  {ACCEPTED_PATH}")
    print(f"  {REJECTED_PATH}")
    print(f"  {SUMMARY_PATH}")

    if len(accepted) < args.rows:
        print(
            "\nTarget not reached. Inspect rejected rows or rerun with "
            "--resume and a larger --max-attempts."
        )


if __name__ == "__main__":
    main()
