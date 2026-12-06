r"""
experiments/research_v19_feedback_aware_llm_recovery.py

V19 RESEARCH: Feedback-aware LLM recovery with compact recovery skill guide.

Builds directly on V18.

V18 finding
-----------
The LLM integration worked technically:
- selective escalation worked,
- JSON/action validity was 100%,
- but actuator-jam recovery was 0% because the LLM repeatedly chose
  SEARCH_AND_REOBSERVE.

V19 question
------------
Can an LLM recover more effectively when it receives:
1) a compact recovery skill guide, and
2) explicit feedback about which recovery actions already failed to make
   meaningful physical progress?

Key design principle
--------------------
The LLM still does NOT receive the hidden simulator fault label.
It only sees observable state/history and execution feedback.

Architecture
------------
physical failure
 -> Core / Adaptive recovery
 -> router reject OR no progress x3
 -> LLM + recovery skill guide
 -> execute proposed action
 -> re-sense
 -> if unresolved:
      report failed action + physical outcome back to LLM
      prohibit unjustified repetition
      request another action
 -> validate physically successful recovery
 -> save validated teaching example

Allowed recovery ontology
-------------------------
REPLAN_BASE_PATH
SEARCH_AND_REOBSERVE
CORRECT_BASE_POSE
REPLAN_ARM_TO_OBSERVED_OBJECT
RETRY_ARM_IK
RETRY_MOTION

Recommended pilot
-----------------
py experiments\research_v19_feedback_aware_llm_recovery.py --episodes-per-type 10 --seed 21027

Publication-scale run after pilot
---------------------------------
py experiments\research_v19_feedback_aware_llm_recovery.py --episodes-per-type 40 --seed 21027

Outputs
-------
data/research_v19_feedback_llm_episodes.csv
data/research_v19_feedback_llm_steps.csv
data/research_v19_validated_llm_teaching.csv
results/research_v19_feedback_llm_summary.csv
results/research_v19_feedback_llm_by_type.csv
results/research_v19_llm_action_sequence.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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

V16_PATH = EXP / "research_v16_progress_aware_escalation.py"

CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
ADAPTIVE_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"

EPISODES_OUT = DATA / "research_v19_feedback_llm_episodes.csv"
STEPS_OUT = DATA / "research_v19_feedback_llm_steps.csv"
TEACHING_OUT = DATA / "research_v19_validated_llm_teaching.csv"

SUMMARY_OUT = RES / "research_v19_feedback_llm_summary.csv"
BY_TYPE_OUT = RES / "research_v19_feedback_llm_by_type.csv"
ACTION_SEQ_OUT = RES / "research_v19_llm_action_sequence.csv"

ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

RECOVERY_SKILL_GUIDE = {
    "REPLAN_BASE_PATH": (
        "Use when navigation is blocked or the current base path is physically obstructed. "
        "Evidence includes poor front clearance or high blockage."
    ),
    "SEARCH_AND_REOBSERVE": (
        "Use when sensor confidence is low, the object is not detected, visibility/depth is poor, "
        "or sensing is contradictory. Do not repeat this action if it already produced no meaningful "
        "state change and sensing remains stable."
    ),
    "CORRECT_BASE_POSE": (
        "Use when the observed mobile-base pose error is meaningfully elevated or localization is inconsistent."
    ),
    "REPLAN_ARM_TO_OBSERVED_OBJECT": (
        "Use when the object is detected but the observed object position has changed and the arm target should be updated."
    ),
    "RETRY_ARM_IK": (
        "Use when inverse kinematics failed while the target observation remains valid."
    ),
    "RETRY_MOTION": (
        "Use when sensing appears stable and valid, but a commanded physical recovery produced no progress. "
        "This is preferred after repeated no-progress when there is no evidence that re-observation or replanning "
        "is needed."
    ),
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
    ap.add_argument("--episodes-per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=21027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)

    ap.add_argument("--model", type=str, default="qwen3:1.7b")
    ap.add_argument("--ollama-url", type=str, default="http://localhost:11434/api/chat")
    ap.add_argument("--ollama-timeout", type=int, default=180)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=220)
    ap.add_argument("--llm-max-rounds", type=int, default=3)

    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def compact_observation(state, previous_action):
    return {
        "front_min_clearance_m": round(float(state.get("front_min_clearance_m", 0.0)), 4),
        "front_blockage_fraction": round(float(state.get("front_blockage_fraction", 0.0)), 4),
        "lidar_confidence": round(float(state.get("lidar_confidence", 0.0)), 4),
        "lidar_est_traversable": int(state.get("lidar_est_traversable", 0)),
        "object_detected": int(state.get("object_detected", 0)),
        "visibility_fraction": round(float(state.get("visibility_fraction", 0.0)), 4),
        "valid_depth_fraction": round(float(state.get("valid_depth_fraction", 0.0)), 4),
        "perception_confidence": round(float(state.get("perception_confidence", 0.0)), 4),
        "movement_known": int(state.get("movement_known", 0)),
        "observed_base_error_m": round(float(state.get("observed_base_error_m", 0.0)), 4),
        "estimated_shift_m_filled": round(float(state.get("estimated_shift_m_filled", 0.0)), 4),
        "ik_failed": int(state.get("ik_failed", 0)),
        "no_progress_count": int(state.get("no_progress_count", 0)),
        "state_change_magnitude": round(float(state.get("state_change_magnitude", 0.0)), 6),
        "last_action_changed_state": int(state.get("last_action_changed_state", 1)),
        "previous_action": previous_action or "NONE",
    }


def format_skill_guide():
    return "\n".join(
        f"- {action}: {RECOVERY_SKILL_GUIDE[action]}"
        for action in ALLOWED_ACTIONS
    )


def build_llm_prompt(
    state,
    previous_action,
    escalation_reason,
    attempted_actions,
    failed_feedback,
):
    obs = compact_observation(state, previous_action)

    if attempted_actions:
        attempt_text = ", ".join(attempted_actions)
    else:
        attempt_text = "NONE"

    if failed_feedback:
        feedback_text = "\n".join(
            f"- {item}"
            for item in failed_feedback
        )
    else:
        feedback_text = "NONE"

    return f"""You are the exception-recovery reasoner for a mobile manipulator.

WHY YOU WERE CALLED:
{escalation_reason}

OBSERVABLE STATE:
{json.dumps(obs, separators=(",", ":"))}

RECOVERY SKILL GUIDE:
{format_skill_guide()}

ACTIONS ALREADY ATTEMPTED BY THE LLM IN THIS ESCALATION:
{attempt_text}

OBSERVED OUTCOME FEEDBACK:
{feedback_text}

DECISION RULES:
1. Choose exactly ONE action from the allowed ontology.
2. Use only the observable evidence; do not assume a hidden simulator fault label.
3. If an action already failed to make meaningful progress, do not repeat it unless new sensor evidence clearly justifies repetition.
4. If sensing is stable/valid but repeated physical commands produce no progress, prefer RETRY_MOTION over SEARCH_AND_REOBSERVE.
5. Keep the reason to one short sentence.
6. Do not output coordinates or free-form actions.

Return ONLY:
{{"action":"ONE_ALLOWED_ACTION","reason":"one short sentence"}}
"""


def call_llm(
    args,
    state,
    previous_action,
    escalation_reason,
    attempted_actions,
    failed_feedback,
):
    prompt = build_llm_prompt(
        state,
        previous_action,
        escalation_reason,
        attempted_actions,
        failed_feedback,
    )

    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a robot recovery planner. "
                    "Return only one complete JSON object. "
                    "No markdown. No chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
        },
    }

    t0 = time.perf_counter()

    try:
        resp = requests.post(
            args.ollama_url,
            json=payload,
            timeout=args.ollama_timeout,
        )
    except requests.RequestException as exc:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": time.perf_counter() - t0,
            "error": f"REQUEST_ERROR: {exc}",
            "raw": "",
        }

    latency = time.perf_counter() - t0

    if not resp.ok:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"HTTP_{resp.status_code}: {resp.text}",
            "raw": resp.text,
        }

    try:
        raw = resp.json()["message"]["content"]
        parsed = json.loads(raw)
    except Exception as exc:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"JSON_PARSE_ERROR: {exc}",
            "raw": resp.text,
        }

    action = str(parsed.get("action", "")).strip().upper()
    reason = str(parsed.get("reason", "")).strip()

    if action not in ALLOWED_ACTIONS:
        return {
            "ok": False,
            "action": action,
            "reason": reason,
            "latency_s": latency,
            "error": f"INVALID_ACTION: {action}",
            "raw": raw,
        }

    return {
        "ok": True,
        "action": action,
        "reason": reason,
        "latency_s": latency,
        "error": "",
        "raw": raw,
    }


def make_teaching_row(
    episode,
    fault_type,
    escalation_reason,
    llm_round,
    state,
    action,
    reason,
    latency_s,
    adaptive_features,
):
    row = {
        "episode": episode,
        "fault_type_for_evaluation_only": fault_type,
        "escalation_reason": escalation_reason,
        "llm_round": llm_round,
        "llm_action": action,
        "llm_reason": reason,
        "llm_latency_s": latency_s,
        "validated_success": 1,
    }

    for f in adaptive_features:
        row[f] = state.get(f, 0.0)

    return row


def run_episode_v19(
    episode,
    fault_type,
    rng,
    v16,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    adaptive_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
    args,
):
    world = v16.clean_world(v3, env, episode)
    ctx = v16.inject_fault(v3, env, world, fault_type, rng)

    step_rows = []
    teaching_rows = []

    previous_action = ""
    prev_vec = None
    no_progress_count = 0

    escalation_reason = ""
    llm_called = False
    llm_valid = False
    llm_resolved = False
    llm_calls = 0
    total_llm_latency = 0.0

    first_raw = v16.sense(v3, env, world, ctx)
    first_state = v16.enrich_history(
        first_raw,
        previous_action="",
        no_progress_count=0,
        changed=1,
        delta=1.0,
    )
    initial_signature = v16.signature(first_state, ctx)

    for step in range(1, args.max_steps + 1):
        raw = v16.sense(v3, env, world, ctx)
        cur_vec = v16.progress_vector(raw)

        if prev_vec is None:
            changed = 1
            delta = 1.0
        else:
            delta = float(np.linalg.norm(cur_vec - prev_vec))
            changed = int(delta > args.progress_epsilon)

        if previous_action:
            if changed:
                no_progress_count = 0
            else:
                no_progress_count += 1

        state = v16.enrich_history(
            raw,
            previous_action,
            no_progress_count,
            changed,
            delta,
        )

        sig = v16.signature(state, ctx)

        if v16.resolved(state, ctx):
            return {
                "episode": episode,
                "fault_type": fault_type,
                "initial_signature": initial_signature,
                "final_signature": sig,
                "resolved": 1,
                "resolved_locally_before_llm": int(not llm_called),
                "llm_called": int(llm_called),
                "llm_valid": int(llm_valid),
                "llm_resolved": int(llm_resolved),
                "llm_calls": llm_calls,
                "llm_latency_s": total_llm_latency,
                "escalation_reason": escalation_reason,
                "steps": len(step_rows),
            }, step_rows, teaching_rows

        trigger = ""

        if no_progress_count >= args.progress_patience:
            trigger = "OUTCOME_NO_PROGRESS"
        else:
            chosen_route, p_ad = v16.route(router_bundle, state)
            if chosen_route == "LLM":
                trigger = "EPISTEMIC_ROUTER_REJECT"

        if trigger:
            escalation_reason = trigger
            llm_called = True

            attempted_actions = []
            failed_feedback = []

            for llm_round in range(1, args.llm_max_rounds + 1):
                llm_calls += 1

                proposal = call_llm(
                    args,
                    state,
                    previous_action,
                    trigger,
                    attempted_actions,
                    failed_feedback,
                )
                total_llm_latency += float(proposal["latency_s"])

                if not proposal["ok"]:
                    step_rows.append({
                        "episode": episode,
                        "fault_type": fault_type,
                        "step": step,
                        "phase": "LLM",
                        "signature": sig,
                        "route": "LLM",
                        "escalation_reason": trigger,
                        "action": proposal["action"] or "INVALID_LLM_OUTPUT",
                        "execution_ok": 0,
                        "resolved_after_action": 0,
                        "llm_round": llm_round,
                        "llm_valid": 0,
                        "llm_latency_s": proposal["latency_s"],
                        "llm_reason": proposal["reason"],
                        "llm_error": proposal["error"],
                        "no_progress_count": no_progress_count,
                        "state_change_magnitude": delta,
                    })
                    break

                llm_valid = True
                action = proposal["action"]
                attempted_actions.append(action)

                before_state = dict(state)
                before_vec = cur_vec.copy()

                ok = v16.execute_recovery(
                    v5,
                    v3,
                    env,
                    world,
                    ctx,
                    action,
                )

                after_raw = v16.sense(v3, env, world, ctx)
                after_vec = v16.progress_vector(after_raw)

                after_delta = float(np.linalg.norm(after_vec - before_vec))
                after_changed = int(after_delta > args.progress_epsilon)

                after_no_progress = (
                    0 if after_changed else int(state["no_progress_count"]) + 1
                )

                after_state = v16.enrich_history(
                    after_raw,
                    action,
                    after_no_progress,
                    after_changed,
                    after_delta,
                )

                resolved_after = int(v16.resolved(after_state, ctx))

                step_rows.append({
                    "episode": episode,
                    "fault_type": fault_type,
                    "step": step,
                    "phase": "LLM",
                    "signature": sig,
                    "route": "LLM",
                    "escalation_reason": trigger,
                    "action": action,
                    "execution_ok": int(ok),
                    "resolved_after_action": resolved_after,
                    "llm_round": llm_round,
                    "llm_valid": 1,
                    "llm_latency_s": proposal["latency_s"],
                    "llm_reason": proposal["reason"],
                    "llm_error": "",
                    "no_progress_count": int(state["no_progress_count"]),
                    "state_change_magnitude": after_delta,
                })

                if resolved_after:
                    llm_resolved = True

                    teaching_rows.append(
                        make_teaching_row(
                            episode,
                            fault_type,
                            trigger,
                            llm_round,
                            before_state,
                            action,
                            proposal["reason"],
                            proposal["latency_s"],
                            adaptive_features,
                        )
                    )

                    return {
                        "episode": episode,
                        "fault_type": fault_type,
                        "initial_signature": initial_signature,
                        "final_signature": v16.signature(after_state, ctx),
                        "resolved": 1,
                        "resolved_locally_before_llm": 0,
                        "llm_called": 1,
                        "llm_valid": 1,
                        "llm_resolved": 1,
                        "llm_calls": llm_calls,
                        "llm_latency_s": total_llm_latency,
                        "escalation_reason": trigger,
                        "steps": len(step_rows),
                    }, step_rows, teaching_rows

                # Explicit physical outcome feedback for the next LLM round.
                if after_changed:
                    failed_feedback.append(
                        f"{action} changed the observed state but did not resolve the problem; "
                        f"state_change_magnitude={after_delta:.6f}."
                    )
                else:
                    failed_feedback.append(
                        f"{action} produced NO MEANINGFUL STATE CHANGE; "
                        f"state_change_magnitude={after_delta:.6f}; "
                        f"no_progress_count is now {after_no_progress}."
                    )

                state = after_state
                cur_vec = after_vec
                previous_action = action
                no_progress_count = after_no_progress
                sig = v16.signature(after_state, ctx)

            break

        chosen_route, p_ad = v16.route(router_bundle, state)

        if chosen_route == "CORE":
            action = v16.predict(
                core_model,
                core_features,
                core_inv,
                state,
            )
        elif chosen_route == "ADAPTIVE":
            action = v16.predict(
                adaptive_model,
                adaptive_features,
                adaptive_inv,
                state,
            )
        else:
            escalation_reason = "EPISTEMIC_ROUTER_REJECT"
            break

        ok = v16.execute_recovery(
            v5,
            v3,
            env,
            world,
            ctx,
            action,
        )

        step_rows.append({
            "episode": episode,
            "fault_type": fault_type,
            "step": step,
            "phase": "LIGHTWEIGHT",
            "signature": sig,
            "route": chosen_route,
            "escalation_reason": "",
            "action": action,
            "execution_ok": int(ok),
            "resolved_after_action": 0,
            "llm_round": 0,
            "llm_valid": 0,
            "llm_latency_s": 0.0,
            "llm_reason": "",
            "llm_error": "",
            "no_progress_count": no_progress_count,
            "state_change_magnitude": delta,
        })

        previous_action = action
        prev_vec = cur_vec

    final_raw = v16.sense(v3, env, world, ctx)
    final_state = v16.enrich_history(
        final_raw,
        previous_action,
        no_progress_count,
        1,
        0.0,
    )

    final_resolved = int(v16.resolved(final_state, ctx))

    return {
        "episode": episode,
        "fault_type": fault_type,
        "initial_signature": initial_signature,
        "final_signature": v16.signature(final_state, ctx),
        "resolved": final_resolved,
        "resolved_locally_before_llm": int(final_resolved and not llm_called),
        "llm_called": int(llm_called),
        "llm_valid": int(llm_valid),
        "llm_resolved": int(llm_resolved),
        "llm_calls": llm_calls,
        "llm_latency_s": total_llm_latency,
        "escalation_reason": escalation_reason,
        "steps": len(step_rows),
    }, step_rows, teaching_rows


def main():
    args = parse_args()

    v16 = load_module(
        V16_PATH,
        "research_v19_v16",
    )
    v5 = load_module(
        v16.V5_PATH,
        "research_v19_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v19_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v19_env",
    )

    core_model, core_features, core_inv = v16.load_policy(
        CORE_MODEL_PATH
    )
    adaptive_model, adaptive_features, adaptive_inv = v16.load_policy(
        ADAPTIVE_MODEL_PATH
    )
    router_bundle = joblib.load(
        ROUTER_MODEL_PATH
    )

    rng = np.random.default_rng(args.seed)

    p.connect(p.GUI if args.gui else p.DIRECT)

    episode_rows = []
    step_rows = []
    teaching_rows = []

    try:
        ep = 0

        for fault_type in v16.FAULT_TYPES:
            for _ in range(args.episodes_per_type):
                ep += 1

                summary, steps, teaching = run_episode_v19(
                    ep,
                    fault_type,
                    rng,
                    v16,
                    v5,
                    v3,
                    env,
                    core_model,
                    core_features,
                    core_inv,
                    adaptive_model,
                    adaptive_features,
                    adaptive_inv,
                    router_bundle,
                    args,
                )

                episode_rows.append(summary)
                step_rows.extend(steps)
                teaching_rows.extend(teaching)

                print(
                    f"[{ep:4d}] "
                    f"{fault_type:<27} | "
                    f"resolved={summary['resolved']} | "
                    f"LLM={summary['llm_called']} | "
                    f"LLM_solved={summary['llm_resolved']} | "
                    f"calls={summary['llm_calls']} | "
                    f"latency={summary['llm_latency_s']:.1f}s"
                )

    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)
    teaching = pd.DataFrame(teaching_rows)

    episodes.to_csv(EPISODES_OUT, index=False)
    steps.to_csv(STEPS_OUT, index=False)
    teaching.to_csv(TEACHING_OUT, index=False)

    llm_eps = episodes[episodes["llm_called"] == 1]

    summary_df = pd.DataFrame([{
        "n": len(episodes),
        "overall_resolution_rate": episodes["resolved"].mean(),
        "local_resolution_before_llm_rate": episodes["resolved_locally_before_llm"].mean(),
        "llm_episode_rate": episodes["llm_called"].mean(),
        "llm_valid_output_rate_when_called": (
            llm_eps["llm_valid"].mean()
            if len(llm_eps) else np.nan
        ),
        "llm_resolution_rate_when_called": (
            llm_eps["llm_resolved"].mean()
            if len(llm_eps) else np.nan
        ),
        "mean_llm_calls_per_escalated_episode": (
            llm_eps["llm_calls"].mean()
            if len(llm_eps) else np.nan
        ),
        "mean_llm_latency_s_per_escalated_episode": (
            llm_eps["llm_latency_s"].mean()
            if len(llm_eps) else np.nan
        ),
        "validated_teaching_examples": len(teaching),
    }])

    summary_df.to_csv(SUMMARY_OUT, index=False)

    by_type = (
        episodes.groupby("fault_type")
        .agg(
            n=("episode", "size"),
            resolution_rate=("resolved", "mean"),
            local_before_llm_rate=("resolved_locally_before_llm", "mean"),
            llm_episode_rate=("llm_called", "mean"),
            llm_resolution_rate=("llm_resolved", "mean"),
            mean_llm_calls=("llm_calls", "mean"),
            mean_llm_latency_s=("llm_latency_s", "mean"),
        )
        .reset_index()
    )

    by_type.to_csv(BY_TYPE_OUT, index=False)

    if len(steps):
        llm_steps = steps[
            (steps["phase"] == "LLM")
            & (steps["llm_valid"] == 1)
        ].copy()

        action_sequence = (
            llm_steps.groupby(
                ["fault_type", "llm_round", "action"]
            )
            .size()
            .reset_index(name="n")
        )
    else:
        action_sequence = pd.DataFrame(
            columns=["fault_type", "llm_round", "action", "n"]
        )

    action_sequence.to_csv(ACTION_SEQ_OUT, index=False)

    print()
    print("=" * 150)
    print("V19 FEEDBACK-AWARE LLM RECOVERY SUMMARY")
    print("=" * 150)
    print(summary_df.to_string(index=False))

    print()
    print("BY PHYSICAL FAILURE MECHANISM")
    print("-" * 150)
    print(by_type.to_string(index=False))

    print()
    print("LLM ACTION SEQUENCE")
    print("-" * 150)
    if len(action_sequence):
        print(action_sequence.to_string(index=False))
    else:
        print("No valid LLM actions were produced.")

    print()
    print("Saved:")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {TEACHING_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")
    print(f"  {ACTION_SEQ_OUT}")


if __name__ == "__main__":
    main()
