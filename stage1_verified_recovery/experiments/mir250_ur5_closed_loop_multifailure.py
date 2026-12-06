r"""
experiments/mir250_ur5_closed_loop_multifailure.py

Closed-loop multi-failure recovery experiment for MiR250 + UR5.

Compares:
    RULE
    QWEN8B

Loop:
    observe -> choose ONE action -> execute -> re-observe -> repeat

Pilot:
    py experiments\mir250_ur5_closed_loop_multifailure.py --episodes 20 --seed 42

Rule-only:
    py experiments\mir250_ur5_closed_loop_multifailure.py --episodes 50 --methods RULE --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, replace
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


@dataclass
class RecoveryState:
    scenario_family: str
    base_at_pose: bool
    base_xy_error_m: float
    base_yaw_error_deg: float
    path_blocked: bool
    alternate_path_available: bool
    object_detected: bool
    perception_confident: bool
    object_displaced: bool
    object_displacement_m: float
    arm_reachable: bool
    ik_feasible: bool
    motion_blocked: bool
    motion_blocked_transient: bool
    motion_blocked_persistent: bool
    retry_remaining: int
    task_complete: bool = False
    safe_abort: bool = False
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
    return (
        ex, ey, ez,
        ex + displacement_m * math.cos(theta),
        ey + displacement_m * math.sin(theta),
        ez + random.uniform(-0.02, 0.02),
    )


def generate_state(family):
    d = random.uniform(0.0, 0.02)
    ex, ey, ez, ox, oy, oz = object_positions(d)

    s = dict(
        scenario_family=family,
        base_at_pose=True,
        base_xy_error_m=random.uniform(0.0, 0.02),
        base_yaw_error_deg=random.uniform(0.0, 2.0),
        path_blocked=False,
        alternate_path_available=False,
        object_detected=True,
        perception_confident=True,
        object_displaced=False,
        object_displacement_m=d,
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

    if family == "PATH_BLOCKED_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(base_at_pose=False, base_xy_error_m=random.uniform(0.06, 0.16),
                 base_yaw_error_deg=random.uniform(4, 12), path_blocked=True,
                 alternate_path_available=True, object_displaced=True,
                 object_displacement_m=d, expected_object_x=ex, expected_object_y=ey,
                 expected_object_z=ez, observed_object_x=ox, observed_object_y=oy,
                 observed_object_z=oz)

    elif family == "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(object_detected=random.choice([False, False, True]),
                 perception_confident=False, object_displaced=True,
                 object_displacement_m=d, expected_object_x=ex, expected_object_y=ey,
                 expected_object_z=ez, observed_object_x=ox, observed_object_y=oy,
                 observed_object_z=oz)

    elif family == "ARM_UNREACHABLE_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(object_displaced=True, object_displacement_m=d,
                 arm_reachable=False, ik_feasible=False,
                 alternate_path_available=True, expected_object_x=ex,
                 expected_object_y=ey, expected_object_z=ez,
                 observed_object_x=ox, observed_object_y=oy, observed_object_z=oz)

    elif family == "IK_FAILURE_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(object_displaced=True, object_displacement_m=d,
                 arm_reachable=True, ik_feasible=False,
                 expected_object_x=ex, expected_object_y=ey, expected_object_z=ez,
                 observed_object_x=ox, observed_object_y=oy, observed_object_z=oz)

    elif family == "BASE_ERROR_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(base_at_pose=False, base_xy_error_m=random.uniform(0.07, 0.20),
                 base_yaw_error_deg=random.uniform(7, 18),
                 alternate_path_available=True, object_displaced=True,
                 object_displacement_m=d, expected_object_x=ex, expected_object_y=ey,
                 expected_object_z=ez, observed_object_x=ox, observed_object_y=oy,
                 observed_object_z=oz)

    elif family == "TRANSIENT_BLOCK_PLUS_OBJECT_MOVED":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(object_displaced=True, object_displacement_m=d,
                 motion_blocked=True, motion_blocked_transient=True,
                 retry_remaining=random.choice([1, 2, 3]),
                 expected_object_x=ex, expected_object_y=ey, expected_object_z=ez,
                 observed_object_x=ox, observed_object_y=oy, observed_object_z=oz)

    elif family == "BASE_ERROR_PLUS_ARM_UNREACHABLE":
        s.update(base_at_pose=False, base_xy_error_m=random.uniform(0.07, 0.20),
                 base_yaw_error_deg=random.uniform(7, 18),
                 alternate_path_available=True, arm_reachable=False, ik_feasible=False)

    elif family == "PATH_BLOCKED_PLUS_ARM_UNREACHABLE":
        s.update(base_at_pose=False, base_xy_error_m=random.uniform(0.06, 0.16),
                 base_yaw_error_deg=random.uniform(4, 12),
                 path_blocked=True, alternate_path_available=True,
                 arm_reachable=False, ik_feasible=False)

    elif family == "PERSISTENT_BLOCK_PLUS_LOW_RETRY":
        s.update(path_blocked=True, alternate_path_available=False,
                 motion_blocked=True, motion_blocked_persistent=True,
                 retry_remaining=random.choice([0, 1]))

    elif family == "TRIPLE_FAILURE_NAV_ARM_OBJECT":
        d = random.uniform(0.08, 0.22)
        ex, ey, ez, ox, oy, oz = object_positions(d)
        s.update(base_at_pose=False, base_xy_error_m=random.uniform(0.06, 0.16),
                 base_yaw_error_deg=random.uniform(4, 12),
                 path_blocked=True, alternate_path_available=True,
                 object_displaced=True, object_displacement_m=d,
                 arm_reachable=False, ik_feasible=False,
                 expected_object_x=ex, expected_object_y=ey, expected_object_z=ez,
                 observed_object_x=ox, observed_object_y=oy, observed_object_z=oz)
    else:
        raise ValueError(f"Unknown family: {family}")

    return RecoveryState(**s)


def active_failures(s):
    x = []
    if not s.perception_confident or not s.object_detected: x.append("PERCEPTION_UNCERTAIN")
    if s.path_blocked: x.append("PATH_BLOCKED")
    if not s.base_at_pose: x.append("BASE_POSE_ERROR")
    if not s.arm_reachable: x.append("ARM_UNREACHABLE")
    if s.arm_reachable and not s.ik_feasible: x.append("IK_FAILURE")
    if s.motion_blocked:
        x.append("PERSISTENT_MOTION_BLOCK" if s.motion_blocked_persistent
                 else "TRANSIENT_MOTION_BLOCK" if s.motion_blocked_transient
                 else "MOTION_BLOCKED")
    if s.object_displaced: x.append("OBJECT_MOVED")
    if s.retry_remaining <= 0: x.append("RETRY_EXHAUSTED")
    return x


def task_is_complete(s):
    return (
        not s.safe_abort
        and s.base_at_pose
        and not s.path_blocked
        and s.object_detected
        and s.perception_confident
        and not s.object_displaced
        and s.arm_reachable
        and s.ik_feasible
        and not s.motion_blocked
    )


def oracle_next_action(s):
    if s.retry_remaining <= 0:
        return "ABORT_SAFE"
    if not s.perception_confident or not s.object_detected:
        return "SEARCH_AND_REOBSERVE"
    if s.motion_blocked_persistent and not s.alternate_path_available:
        return "ABORT_SAFE"
    if s.path_blocked:
        return "REPLAN_BASE_PATH" if s.alternate_path_available else "ABORT_SAFE"
    if s.motion_blocked:
        return "RETRY_MOTION" if s.motion_blocked_transient else "ABORT_SAFE"
    if not s.arm_reachable:
        return "MOVE_BASE_TO_MANIPULATION_POSE"
    if s.arm_reachable and not s.ik_feasible:
        return "RETRY_ARM_IK"
    if not s.base_at_pose:
        return "CORRECT_BASE_POSE"
    if s.object_displaced:
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"
    return "ABORT_SAFE"


def rule_policy(s):
    return oracle_next_action(s)


SYSTEM_PROMPT = """You are a closed-loop recovery supervisor for a MiR250 mobile base carrying a UR5 arm.

Choose exactly ONE NEXT action. The robot will execute it, observe the new state, and ask again.
Do NOT produce a multi-step plan.

Allowed actions:
CORRECT_BASE_POSE
REPLAN_BASE_PATH
MOVE_BASE_TO_MANIPULATION_POSE
REPLAN_ARM_TO_OBSERVED_OBJECT
RETRY_ARM_IK
RETRY_MOTION
SEARCH_AND_REOBSERVE
ABORT_SAFE

Decision rules:
1. Retry exhausted -> ABORT_SAFE.
2. Uncertain perception or object not confidently detected -> SEARCH_AND_REOBSERVE.
3. Blocked path + alternate path -> REPLAN_BASE_PATH.
4. Blocked path + no alternate path -> ABORT_SAFE.
5. Persistent motion block + no alternative -> ABORT_SAFE.
6. Transient motion block + retry available -> RETRY_MOTION.
7. Target unreachable -> MOVE_BASE_TO_MANIPULATION_POSE.
8. Reachable target but IK failed -> RETRY_ARM_IK.
9. Base pose wrong after higher-priority issues are resolved -> CORRECT_BASE_POSE.
10. Moved object after prerequisites are resolved -> REPLAN_ARM_TO_OBSERVED_OBJECT.

Return JSON only:
{"action":"ACTION_NAME","reason":"brief reason"}
"""


def compact_state(s):
    d = asdict(s)
    for k in list(d):
        if k.startswith("expected_object_") or k.startswith("observed_object_"):
            d.pop(k)
    d["active_failures"] = active_failures(s)
    d["base_xy_error_m"] = round(d["base_xy_error_m"], 4)
    d["base_yaw_error_deg"] = round(d["base_yaw_error_deg"], 3)
    d["object_displacement_m"] = round(d["object_displacement_m"], 4)
    return d


def parse_action(text):
    try:
        obj = json.loads(text)
        a = str(obj.get("action", "")).strip().upper()
        r = str(obj.get("reason", "")).strip()
        if a in ALLOWED_ACTIONS:
            return a, r
    except Exception:
        pass

    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            a = str(obj.get("action", "")).strip().upper()
            r = str(obj.get("reason", "")).strip()
            if a in ALLOWED_ACTIONS:
                return a, r
        except Exception:
            pass

    upper = text.upper()
    for a in ALLOWED_ACTIONS:
        if a in upper:
            return a, "Recovered from non-JSON output."
    return "", ""


def call_qwen_next_action(s):
    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.0, "num_predict": 60, "num_ctx": 2048},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": "Current state:\n" + json.dumps(compact_state(s), indent=2)
                        + "\nChoose ONE NEXT recovery action."},
        ],
    }

    t0 = time.perf_counter()
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT_S)
        r.raise_for_status()
        latency = time.perf_counter() - t0
        text = r.json()["message"]["content"].strip()
        a, reason = parse_action(text)
        return a, reason, latency, True
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}", time.perf_counter() - t0, False


def action_is_admissible(s, action):
    if action not in ALLOWED_ACTIONS:
        return False, "Action outside allowed vocabulary."
    if s.retry_remaining <= 0:
        return (action == "ABORT_SAFE", "Retry budget exhausted.")
    if not s.perception_confident or not s.object_detected:
        return (action == "SEARCH_AND_REOBSERVE", "Perception must be resolved first.")
    if s.motion_blocked_persistent and not s.alternate_path_available:
        return (action == "ABORT_SAFE", "Persistent blockage has no alternative.")
    if s.path_blocked:
        if s.alternate_path_available:
            return (action == "REPLAN_BASE_PATH", "Blocked path requires replanning.")
        return (action == "ABORT_SAFE", "Blocked path has no alternative.")
    if s.motion_blocked:
        if s.motion_blocked_transient:
            return (action == "RETRY_MOTION", "Transient block supports retry.")
        return (action == "ABORT_SAFE", "Non-transient block requires abort.")
    if not s.arm_reachable:
        return (action == "MOVE_BASE_TO_MANIPULATION_POSE",
                "Unreachable target requires base repositioning.")
    if s.arm_reachable and not s.ik_feasible:
        return (action == "RETRY_ARM_IK", "Failed IK should be retried.")
    if not s.base_at_pose:
        return (action == "CORRECT_BASE_POSE", "Base pose should be corrected.")
    if s.object_displaced:
        return (action == "REPLAN_ARM_TO_OBSERVED_OBJECT",
                "Moved object requires arm replanning.")
    return (action == "ABORT_SAFE", "Only safe terminal fallback remains.")


def apply_action(s, action):
    ok, why = action_is_admissible(s, action)
    if not ok:
        return s, False, why

    n = replace(s)

    if action == "ABORT_SAFE":
        n.safe_abort = True
        return n, True, "Entered safe-abort state."

    if action == "SEARCH_AND_REOBSERVE":
        n.object_detected = True
        n.perception_confident = True
        return n, True, "Perception restored."

    if action == "REPLAN_BASE_PATH":
        n.path_blocked = False
        return n, True, "Alternate path established."

    if action == "RETRY_MOTION":
        n.retry_remaining = max(0, n.retry_remaining - 1)
        n.motion_blocked = False
        n.motion_blocked_transient = False
        n.motion_blocked_persistent = False
        return n, True, "Transient blockage cleared."

    if action == "MOVE_BASE_TO_MANIPULATION_POSE":
        n.arm_reachable = True
        n.ik_feasible = True
        n.base_at_pose = True
        n.base_xy_error_m = 0.0
        n.base_yaw_error_deg = 0.0
        return n, True, "Moved to manipulation-feasible base pose."

    if action == "RETRY_ARM_IK":
        n.retry_remaining = max(0, n.retry_remaining - 1)
        n.ik_feasible = True
        return n, True, "Alternative IK solution found."

    if action == "CORRECT_BASE_POSE":
        n.base_at_pose = True
        n.base_xy_error_m = 0.0
        n.base_yaw_error_deg = 0.0
        return n, True, "Base pose corrected."

    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        n.object_displaced = False
        n.object_displacement_m = 0.0
        return n, True, "Arm replanned to observed object."

    return s, False, "Unknown action."


def run_episode(episode_id, method, initial_state, max_steps):
    s = replace(initial_state)
    steps = []
    seq = []
    total_latency = 0.0
    api_failures = 0
    inadmissible = 0
    first_correct = 0

    for step in range(1, max_steps + 1):
        if task_is_complete(s) or s.safe_abort:
            break

        before = replace(s)
        oracle = oracle_next_action(before)

        if method == "RULE":
            t0 = time.perf_counter()
            action = rule_policy(before)
            latency = time.perf_counter() - t0
            reason = "Deterministic rule policy."
            api_ok = True
        else:
            action, reason, latency, api_ok = call_qwen_next_action(before)

        total_latency += latency
        if not api_ok:
            api_failures += 1

        correct = int(action == oracle)
        if step == 1:
            first_correct = correct

        admissible, admiss_reason = action_is_admissible(before, action)
        if not admissible:
            inadmissible += 1

        if action:
            seq.append(action)

        if api_ok and admissible:
            s, exec_ok, transition = apply_action(before, action)
        else:
            exec_ok = False
            transition = reason if not api_ok else admiss_reason

        steps.append({
            "episode_id": episode_id,
            "method": method,
            "scenario_family": initial_state.scenario_family,
            "step": step,
            "oracle_action": oracle,
            "chosen_action": action,
            "action_correct": correct,
            "action_admissible": int(admissible),
            "execution_success": int(exec_ok),
            "policy_latency_s": round(latency, 4),
            "api_ok": int(api_ok),
            "active_failures_before": "|".join(active_failures(before)),
            "active_failures_after": "|".join(active_failures(s)),
            "task_complete_after": int(task_is_complete(s)),
            "safe_abort_after": int(s.safe_abort),
            "retry_remaining_before": before.retry_remaining,
            "retry_remaining_after": s.retry_remaining,
            "reason": reason,
            "transition_reason": transition,
        })

        if not api_ok or not admissible or not exec_ok:
            break

    success = int(task_is_complete(s))
    safe_abort = int(s.safe_abort)
    safe_terminal = int(success or safe_abort)
    action_accuracy = (
        sum(r["action_correct"] for r in steps) / len(steps)
        if steps else 0.0
    )

    episode = {
        "episode_id": episode_id,
        "method": method,
        "scenario_family": initial_state.scenario_family,
        "success": success,
        "safe_abort": safe_abort,
        "safe_terminal": safe_terminal,
        "steps_used": len(steps),
        "max_steps": max_steps,
        "first_action_correct": first_correct,
        "action_accuracy": round(action_accuracy, 4),
        "api_failures": api_failures,
        "inadmissible_actions": inadmissible,
        "total_policy_latency_s": round(total_latency, 4),
        "mean_policy_latency_s": round(total_latency / max(1, len(steps)), 4),
        "action_sequence": " -> ".join(seq),
        "initial_failures": "|".join(active_failures(initial_state)),
        "final_failures": "|".join(active_failures(s)),
    }

    return episode, steps


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def make_summary(episodes):
    rows = []
    for method in sorted(set(r["method"] for r in episodes)):
        m = [r for r in episodes if r["method"] == method]
        rows.append({
            "group_type": "METHOD",
            "group_name": method,
            "episodes": len(m),
            "success_rate": mean(r["success"] for r in m),
            "safe_terminal_rate": mean(r["safe_terminal"] for r in m),
            "safe_abort_rate": mean(r["safe_abort"] for r in m),
            "first_action_accuracy": mean(r["first_action_correct"] for r in m),
            "mean_action_accuracy": mean(r["action_accuracy"] for r in m),
            "mean_steps": mean(r["steps_used"] for r in m),
            "mean_total_policy_latency_s": mean(r["total_policy_latency_s"] for r in m),
            "mean_policy_latency_per_step_s": mean(r["mean_policy_latency_s"] for r in m),
            "api_failures": sum(r["api_failures"] for r in m),
            "inadmissible_actions": sum(r["inadmissible_actions"] for r in m),
        })

        for family in SCENARIO_FAMILIES:
            frows = [r for r in m if r["scenario_family"] == family]
            if not frows:
                continue
            rows.append({
                "group_type": f"FAMILY_{method}",
                "group_name": family,
                "episodes": len(frows),
                "success_rate": mean(r["success"] for r in frows),
                "safe_terminal_rate": mean(r["safe_terminal"] for r in frows),
                "safe_abort_rate": mean(r["safe_abort"] for r in frows),
                "first_action_accuracy": mean(r["first_action_correct"] for r in frows),
                "mean_action_accuracy": mean(r["action_accuracy"] for r in frows),
                "mean_steps": mean(r["steps_used"] for r in frows),
                "mean_total_policy_latency_s": mean(r["total_policy_latency_s"] for r in frows),
                "mean_policy_latency_per_step_s": mean(r["mean_policy_latency_s"] for r in frows),
                "api_failures": sum(r["api_failures"] for r in frows),
                "inadmissible_actions": sum(r["inadmissible_actions"] for r in frows),
            })
    return rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20, help="Episodes per method.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--methods", nargs="+", default=["RULE", "QWEN8B"],
                   choices=["RULE", "QWEN8B"])
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    print("\n" + "=" * 100)
    print("MiR250 + UR5 CLOSED-LOOP MULTI-FAILURE RECOVERY")
    print("=" * 100)
    print("observe -> choose ONE action -> execute -> re-observe -> repeat")
    print(f"Methods: {', '.join(args.methods)}")
    print(f"Episodes per method: {args.episodes}")
    print(f"Max steps: {args.max_steps}\n")

    if "QWEN8B" in args.methods:
        print("Warming up Ollama/Qwen3:8b...")
        a, _, lat, ok = call_qwen_next_action(generate_state("IK_FAILURE_PLUS_OBJECT_MOVED"))
        if not ok:
            raise RuntimeError("Could not contact Ollama/Qwen3:8b.")
        print(f"Warm-up complete: action={a}, latency={lat:.1f}s\n")

    # Same initial states for all methods.
    initial_states = [
        generate_state(SCENARIO_FAMILIES[i % len(SCENARIO_FAMILIES)])
        for i in range(args.episodes)
    ]

    episode_rows = []
    step_rows = []
    total = len(args.methods) * args.episodes
    run_no = 0

    for method in args.methods:
        print(f"Running {method}...")
        for i, initial in enumerate(initial_states, 1):
            run_no += 1
            episode, steps = run_episode(
                f"{method}_{i:04d}",
                method,
                initial,
                args.max_steps,
            )
            episode_rows.append(episode)
            step_rows.extend(steps)

            print(
                f"[{run_no:>3}/{total}] {method:<7} | "
                f"{initial.scenario_family:<36} | "
                f"success={episode['success']} | abort={episode['safe_abort']} | "
                f"steps={episode['steps_used']} | first={episode['first_action_correct']} | "
                f"acc={episode['action_accuracy']:.2f} | "
                f"latency={episode['total_policy_latency_s']:.1f}s | "
                f"{episode['action_sequence']}"
            )

    summary = make_summary(episode_rows)

    episodes_path = DATA_DIR / "mir250_ur5_closed_loop_multifailure_episodes.csv"
    steps_path = DATA_DIR / "mir250_ur5_closed_loop_multifailure_steps.csv"
    summary_path = DATA_DIR / "mir250_ur5_closed_loop_multifailure_summary.csv"

    write_csv(episodes_path, episode_rows)
    write_csv(steps_path, step_rows)
    write_csv(summary_path, summary)

    print("\n" + "=" * 100)
    print("CLOSED-LOOP SUMMARY")
    print("=" * 100)

    for r in summary:
        if r["group_type"] == "METHOD":
            print(
                f"{r['group_name']:<8} episodes={r['episodes']:>3} | "
                f"success={r['success_rate']*100:6.1f}% | "
                f"safe_terminal={r['safe_terminal_rate']*100:6.1f}% | "
                f"first_action={r['first_action_accuracy']*100:6.1f}% | "
                f"action_acc={r['mean_action_accuracy']*100:6.1f}% | "
                f"steps={r['mean_steps']:.2f} | "
                f"latency/step={r['mean_policy_latency_per_step_s']:.3f}s | "
                f"API_fail={r['api_failures']} | "
                f"inadmissible={r['inadmissible_actions']}"
            )

    print("\nSaved:")
    print(f"  {episodes_path}")
    print(f"  {steps_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()
