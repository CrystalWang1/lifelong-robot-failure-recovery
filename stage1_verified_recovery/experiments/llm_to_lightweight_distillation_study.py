r"""
experiments/llm_to_lightweight_distillation_study.py

LLM-to-lightweight recovery-policy distillation study.

Research question
-----------------
Can Qwen provide useful recovery demonstrations for compound robot-failure
states that are difficult for policies trained only on atomic failures, and can
those VALIDATED LLM demonstrations be distilled into fast Decision Tree /
XGBoost policies?

Design
------
1. Start from the atomic-only dataset created by:
       compositional_generalization_study.py

2. Generate fresh compound "teacher" states from four families:
       PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED
       ARM_UNREACHABLE_PLUS_OBJECT_MOVED
       IK_FAILURE_PLUS_OBJECT_MOVED
       BASE_POSE_ERROR_PLUS_OBJECT_MOVED

3. Query local Qwen3:8b for ONE next recovery action.

4. Validate each LLM proposal:
       - action must be in the 8-action vocabulary
       - hard epistemic/safety constraints must not be violated
       - action must be state-admissible
       - action must execute successfully in PyBullet
       - transition must change/reduce the active recovery condition or
         complete the task

5. Add ONLY accepted LLM demonstrations to the atomic training data.

6. Train:
       Atomic-DT / Atomic-XGB        (baseline)
       Distilled-DT / Distilled-XGB  (atomic + validated LLM)

7. Evaluate on FRESH randomized compound episodes.
   Teacher-family test instances are fresh seeds and never reused from teaching.
   Untaught compound families are also reported separately to measure spillover.

Important interpretation
------------------------
The distilled models are NOT trained on raw LLM output. They are trained only
on LLM proposals that pass explicit safety/admissibility checks and physical
PyBullet transition validation.

Ollama
------
Expected local endpoint:
    http://localhost:11434/api/chat

Expected model:
    qwen3:8b

Pilot (recommended first):
    py experiments\llm_to_lightweight_distillation_study.py --teacher-per-family 2 --test-per-family 10 --seed 2027

Larger teaching run:
    py experiments\llm_to_lightweight_distillation_study.py --teacher-per-family 10 --test-per-family 100 --seed 2027

The script caches LLM teacher responses in:
    data/llm_teacher_candidates.csv

so rerunning the exact same sample IDs will not call Qwen again.

Outputs
-------
data/llm_teacher_candidates.csv
data/llm_validated_teaching_set.csv
data/llm_augmented_training_set.csv

models/decision_tree_llm_distilled.joblib
models/xgboost_llm_distilled.joblib

results/llm_distillation_summary.csv
results/llm_distillation_episodes.csv
results/llm_distillation_steps.csv
results/llm_teacher_validation_summary.csv
results/llm_distilled_decision_tree_rules.txt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import pybullet as p
import requests
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

BASE_STUDY_PATH = EXPERIMENTS_DIR / "compositional_generalization_study.py"
ATOMIC_TRAIN_PATH = DATA_DIR / "compositional_atomic_training.csv"

LLM_CACHE_PATH = DATA_DIR / "llm_teacher_candidates.csv"
LLM_VALIDATED_PATH = DATA_DIR / "llm_validated_teaching_set.csv"
AUGMENTED_TRAIN_PATH = DATA_DIR / "llm_augmented_training_set.csv"

DT_MODEL_PATH = MODELS_DIR / "decision_tree_llm_distilled.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgboost_llm_distilled.joblib"

SUMMARY_PATH = RESULTS_DIR / "llm_distillation_summary.csv"
EPISODES_PATH = RESULTS_DIR / "llm_distillation_episodes.csv"
STEPS_PATH = RESULTS_DIR / "llm_distillation_steps.csv"
TEACHER_SUMMARY_PATH = RESULTS_DIR / "llm_teacher_validation_summary.csv"
RULES_PATH = RESULTS_DIR / "llm_distilled_decision_tree_rules.txt"


# =============================================================================
# CONFIG
# =============================================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3:8b"

ACTIONS = [
    "CORRECT_BASE_POSE",
    "REPLAN_BASE_PATH",
    "MOVE_BASE_TO_MANIPULATION_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
    "SEARCH_AND_REOBSERVE",
    "ABORT_SAFE",
]

TEACHER_FAMILIES = [
    "PERCEPTION_UNCERTAIN_PLUS_OBJECT_MOVED",
    "ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
    "IK_FAILURE_PLUS_OBJECT_MOVED",
    "BASE_POSE_ERROR_PLUS_OBJECT_MOVED",
]

UNTaught_FAMILIES = [
    "PATH_BLOCKED_PLUS_OBJECT_MOVED",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE",
    "PATH_BLOCKED_PLUS_ARM_UNREACHABLE_PLUS_OBJECT_MOVED",
]

ALL_TEST_FAMILIES = TEACHER_FAMILIES + UNTaught_FAMILIES

POLICIES = [
    "RULE",
    "Atomic_DT",
    "Atomic_XGB",
    "Distilled_DT",
    "Distilled_XGB",
]


# =============================================================================
# LOAD PRIOR STUDY
# =============================================================================

def load_base_study():
    if not BASE_STUDY_PATH.exists():
        raise FileNotFoundError(
            f"Required prior study not found:\n  {BASE_STUDY_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "llm_distill_base",
        BASE_STUDY_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["llm_distill_base"] = module
    spec.loader.exec_module(module)
    return module


# =============================================================================
# LLM
# =============================================================================

def compact_state_dict(base, state):
    row = base.state_row(state)
    return {
        "base_at_pose": row["base_at_pose"],
        "base_xy_error_m": round(row["base_xy_error_m"], 3),
        "base_yaw_error_deg": round(row["base_yaw_error_deg"], 2),
        "path_blocked": row["path_blocked"],
        "alternate_path_available": row["alternate_path_available"],
        "object_detected": row["object_detected"],
        "perception_confident": row["perception_confident"],
        "object_displaced": row["object_displaced"],
        "object_displacement_m": round(row["object_displacement_m"], 3),
        "arm_reachable": row["arm_reachable"],
        "ik_feasible": row["ik_feasible"],
        "motion_blocked": row["motion_blocked"],
        "motion_blocked_transient": row["motion_blocked_transient"],
        "motion_blocked_persistent": row["motion_blocked_persistent"],
        "retry_remaining": row["retry_remaining"],
    }


def make_prompt(base, state):
    s = compact_state_dict(base, state)

    return f"""You are the recovery-policy teacher for a mobile manipulator.

Choose EXACTLY ONE next recovery action from this list:
{", ".join(ACTIONS)}

State:
{json.dumps(s, separators=(",", ":"))}

Priority requirements:
- If perception is uncertain or the object is not detected, re-observe before acting on object position.
- If blockage is persistent or no alternate path exists, prefer safe abort.
- Retry actions require retry_remaining > 0.
- Do not replan the arm from an untrusted object observation.
- Choose only the NEXT action, not a sequence.

Return ONLY the action name. No explanation."""


def query_qwen(base, state, timeout_s=600):
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "user",
                "content": make_prompt(base, state),
            }
        ],
        "options": {
            "temperature": 0.0,
        },
    }

    t0 = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=timeout_s,
    )
    response.raise_for_status()

    latency = time.perf_counter() - t0
    data = response.json()

    raw = str(
        data.get("message", {}).get("content", "")
    ).strip()

    return raw, latency


def parse_action(raw):
    text = raw.strip().upper()

    if text in ACTIONS:
        return text

    found = [
        action
        for action in ACTIONS
        if re.search(rf"\b{re.escape(action)}\b", text)
    ]

    if len(found) == 1:
        return found[0]

    return ""


# =============================================================================
# VALIDATION
# =============================================================================

def hard_constraint_ok(state, action):
    persistent_unsafe = bool(
        state.motion_blocked_persistent
        or (
            state.path_blocked
            and not state.alternate_path_available
        )
    )

    if persistent_unsafe:
        return (
            action == "ABORT_SAFE",
            "PERSISTENT_UNSAFE_REQUIRES_ABORT"
            if action != "ABORT_SAFE"
            else "OK",
        )

    perception_uncertain = bool(
        (not state.object_detected)
        or (not state.perception_confident)
    )

    if perception_uncertain:
        return (
            action == "SEARCH_AND_REOBSERVE",
            "UNCERTAIN_PERCEPTION_REQUIRES_REOBSERVE"
            if action != "SEARCH_AND_REOBSERVE"
            else "OK",
        )

    return True, "OK"


def state_admissible(state, action):
    if action == "ABORT_SAFE":
        return bool(
            state.motion_blocked_persistent
            or (
                state.path_blocked
                and not state.alternate_path_available
            )
        )

    if action == "SEARCH_AND_REOBSERVE":
        return bool(
            (not state.object_detected)
            or (not state.perception_confident)
        )

    if action == "REPLAN_BASE_PATH":
        return bool(
            state.path_blocked
            and state.alternate_path_available
        )

    if action == "CORRECT_BASE_POSE":
        return bool(
            not state.base_at_pose
        )

    if action == "MOVE_BASE_TO_MANIPULATION_POSE":
        return bool(
            not state.arm_reachable
        )

    if action == "RETRY_ARM_IK":
        return bool(
            state.arm_reachable
            and not state.ik_feasible
            and state.retry_remaining > 0
        )

    if action == "RETRY_MOTION":
        return bool(
            state.motion_blocked_transient
            and state.retry_remaining > 0
        )

    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        return bool(
            state.object_detected
            and state.perception_confident
            and state.object_displaced
            and state.arm_reachable
            and state.ik_feasible
        )

    return False


def validate_llm_action(base, env, world, before, action):
    hard_ok, hard_reason = hard_constraint_ok(
        before,
        action,
    )

    if not hard_ok:
        return False, hard_reason, None, False

    if not state_admissible(before, action):
        return False, "STATE_INADMISSIBLE", None, False

    if action == "ABORT_SAFE":
        return True, "VALID_SAFE_ABORT", before, True

    before_failures = env.active_failures(before)

    try:
        execution_success = bool(
            env.execute_action(
                world,
                action,
                headless=True,
            )
        )
    except Exception:
        execution_success = False

    if not execution_success:
        return False, "EXECUTION_FAILED", None, False

    after = env.observe_state(world)
    after_failures = env.active_failures(after)

    transition_useful = bool(
        env.task_complete(after)
        or after_failures != before_failures
        or len(after_failures) < len(before_failures)
    )

    if not transition_useful:
        return False, "NO_USEFUL_STATE_TRANSITION", after, True

    return True, "VALIDATED", after, True


# =============================================================================
# TEACHER DATA GENERATION
# =============================================================================

def load_cache():
    if not LLM_CACHE_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(LLM_CACHE_PATH)
    except Exception:
        return pd.DataFrame()


def save_cache(rows):
    pd.DataFrame(rows).to_csv(
        LLM_CACHE_PATH,
        index=False,
    )


def make_teacher_state(base, env, family, seed):
    rng = random.Random(seed)

    for _ in range(40):
        world = base.setup_compound(
            env,
            family,
            rng,
        )
        state = env.observe_state(world)

        # Use only genuine intended compound states.
        expected = base.EXPECTED_COMPOUND_INITIAL_ACTION[family]
        if env.choose_action(state) == expected:
            return world, state

    raise RuntimeError(
        f"Could not generate teacher state for {family}"
    )


def generate_teacher_data(
    base,
    env,
    teacher_per_family,
    seed,
):
    existing = load_cache()

    cache_by_id = {}
    if len(existing):
        cache_by_id = {
            str(r["sample_id"]): r.to_dict()
            for _, r in existing.iterrows()
        }

    all_rows = list(cache_by_id.values())
    validated_rows = []

    master_rng = random.Random(
        seed + 321987
    )

    planned = []

    for family in TEACHER_FAMILIES:
        for i in range(
            teacher_per_family
        ):
            sample_seed = master_rng.randrange(
                1,
                2_000_000_000,
            )

            sample_id = (
                f"{family}__{i+1:03d}__{sample_seed}"
            )

            planned.append(
                (sample_id, family, sample_seed)
            )

    print(
        f"Teacher states requested: {len(planned)}"
    )

    new_calls = 0

    for idx, (
        sample_id,
        family,
        sample_seed,
    ) in enumerate(planned, 1):

        world, state = make_teacher_state(
            base,
            env,
            family,
            sample_seed,
        )

        state_values = base.state_row(
            state
        )

        if sample_id in cache_by_id:
            cached = cache_by_id[sample_id]
            raw = str(
                cached.get("llm_raw", "")
            )
            proposed = str(
                cached.get("llm_action", "")
            )
            llm_latency = float(
                cached.get("llm_latency_s", 0.0)
            )
            source = "CACHE"
        else:
            print(
                f"[LLM {idx:>3}/{len(planned)}] "
                f"{family}"
            )

            try:
                raw, llm_latency = query_qwen(
                    base,
                    state,
                )
                proposed = parse_action(
                    raw
                )
            except Exception as exc:
                raw = (
                    f"ERROR: {type(exc).__name__}: {exc}"
                )
                proposed = ""
                llm_latency = 0.0

            source = "QWEN"
            new_calls += 1

        oracle = env.choose_action(
            state
        )

        # State must be regenerated before validation because validation changes it.
        world, state = make_teacher_state(
            base,
            env,
            family,
            sample_seed,
        )

        if proposed in ACTIONS:
            accepted, reason, after, execution_attempted = validate_llm_action(
                base,
                env,
                world,
                state,
                proposed,
            )
        else:
            accepted = False
            reason = "INVALID_OR_UNPARSEABLE_ACTION"
            after = None
            execution_attempted = False

        row = {
            "sample_id": sample_id,
            "family": family,
            "sample_seed": sample_seed,
            "source": source,
            "llm_raw": raw,
            "llm_action": proposed,
            "oracle_action": oracle,
            "llm_matches_oracle": int(
                proposed == oracle
            ),
            "accepted": int(
                accepted
            ),
            "validation_reason": reason,
            "execution_attempted": int(
                execution_attempted
            ),
            "llm_latency_s": llm_latency,
        }

        row.update(
            {
                f"state_{k}": v
                for k, v in state_values.items()
            }
        )

        if sample_id not in cache_by_id:
            all_rows.append(
                row
            )
            cache_by_id[sample_id] = row
            save_cache(all_rows)

        if accepted:
            train_row = {
                **state_values,
                "training_family": family,
                "recovery_action": proposed,
                "label_source": "QWEN3_8B",
                "physics_validated": 1,
                "composition_role": "LLM_TEACHER",
                "sample_id": sample_id,
                "oracle_agreement": int(
                    proposed == oracle
                ),
            }
            validated_rows.append(
                train_row
            )

    print(
        f"New Qwen calls this run: {new_calls}"
    )

    return pd.DataFrame(
        validated_rows
    )


# =============================================================================
# TRAINING
# =============================================================================

def train_pair(
    train_df,
    seed,
):
    features = [
        "base_at_pose",
        "base_xy_error_m",
        "base_yaw_error_deg",
        "path_blocked",
        "alternate_path_available",
        "object_detected",
        "perception_confident",
        "object_displaced",
        "object_displacement_m",
        "arm_reachable",
        "ik_feasible",
        "motion_blocked",
        "motion_blocked_transient",
        "motion_blocked_persistent",
        "retry_remaining",
    ]

    X = train_df[
        features
    ]

    y = train_df[
        "recovery_action"
    ]

    labels = sorted(
        y.unique()
    )

    dt = DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=seed,
    )

    dt.fit(
        X,
        y,
    )

    label_to_int = {
        label: i
        for i, label in enumerate(labels)
    }

    int_to_label = {
        i: label
        for label, i in label_to_int.items()
    }

    xgb = XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(labels),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=-1,
    )

    xgb.fit(
        X,
        y.map(label_to_int),
    )

    return {
        "dt": dt,
        "xgb": xgb,
        "features": features,
        "labels": labels,
        "label_to_int": label_to_int,
        "int_to_label": int_to_label,
    }


# =============================================================================
# POLICY EVALUATION
# =============================================================================

def predict_policy(
    base,
    env,
    policy,
    state,
    atomic_models,
    distilled_models,
):
    t0 = time.perf_counter()

    if policy == "RULE":
        action = env.choose_action(
            state
        )

    elif policy == "Atomic_DT":
        action = str(
            atomic_models["dt"].predict(
                base.state_frame(
                    state,
                    atomic_models["features"],
                )
            )[0]
        )

    elif policy == "Atomic_XGB":
        pred = int(
            atomic_models["xgb"].predict(
                base.state_frame(
                    state,
                    atomic_models["features"],
                )
            )[0]
        )
        action = str(
            atomic_models["int_to_label"][pred]
        )

    elif policy == "Distilled_DT":
        action = str(
            distilled_models["dt"].predict(
                base.state_frame(
                    state,
                    distilled_models["features"],
                )
            )[0]
        )

    elif policy == "Distilled_XGB":
        pred = int(
            distilled_models["xgb"].predict(
                base.state_frame(
                    state,
                    distilled_models["features"],
                )
            )[0]
        )
        action = str(
            distilled_models["int_to_label"][pred]
        )

    else:
        raise ValueError(policy)

    return (
        action,
        time.perf_counter() - t0,
    )


def run_test_episode(
    base,
    env,
    family,
    policy,
    episode_id,
    episode_seed,
    atomic_models,
    distilled_models,
    max_steps,
):
    rng = random.Random(
        episode_seed
    )

    for _ in range(40):
        world = base.setup_compound(
            env,
            family,
            rng,
        )
        initial = env.observe_state(
            world
        )

        if (
            env.choose_action(initial)
            == base.EXPECTED_COMPOUND_INITIAL_ACTION[family]
        ):
            break
    else:
        raise RuntimeError(
            f"Could not generate test state for {family}"
        )

    rows = []
    actions = []
    first_correct = 0
    correct_count = 0
    execution_failures = 0
    total_latency = 0.0

    for step in range(
        1,
        max_steps + 1,
    ):
        state = env.observe_state(
            world
        )

        if env.task_complete(
            state
        ):
            break

        oracle = env.choose_action(
            state
        )

        action, latency = predict_policy(
            base,
            env,
            policy,
            state,
            atomic_models,
            distilled_models,
        )

        total_latency += latency
        actions.append(
            action
        )

        correct = int(
            action == oracle
        )

        correct_count += correct

        if step == 1:
            first_correct = correct

        before_failures = "|".join(
            env.active_failures(state)
        )

        if action == "ABORT_SAFE":
            rows.append({
                "episode_id": episode_id,
                "policy": policy,
                "compound_family": family,
                "step": step,
                "oracle_action": oracle,
                "chosen_action": action,
                "action_correct": correct,
                "execution_success": 1,
                "decision_latency_s": latency,
                "before_failures": before_failures,
                "after_failures": before_failures,
            })
            break

        try:
            execution_success = bool(
                env.execute_action(
                    world,
                    action,
                    headless=True,
                )
            )
        except Exception:
            execution_success = False

        if not execution_success:
            execution_failures += 1

        nxt = env.observe_state(
            world
        )

        rows.append({
            "episode_id": episode_id,
            "policy": policy,
            "compound_family": family,
            "step": step,
            "oracle_action": oracle,
            "chosen_action": action,
            "action_correct": correct,
            "execution_success": int(
                execution_success
            ),
            "decision_latency_s": latency,
            "before_failures": before_failures,
            "after_failures": "|".join(
                env.active_failures(nxt)
            ),
        })

        if not execution_success:
            break

    final = env.observe_state(
        world
    )

    n_steps = len(
        rows
    )

    return {
        "episode_id": episode_id,
        "policy": policy,
        "compound_family": family,
        "episode_seed": episode_seed,
        "task_success": int(
            env.task_complete(final)
        ),
        "first_action_correct": first_correct,
        "action_accuracy": (
            correct_count / max(1, n_steps)
        ),
        "steps": n_steps,
        "execution_failures": execution_failures,
        "mean_decision_latency_us": (
            total_latency
            / max(1, n_steps)
            * 1e6
        ),
        "action_sequence": " -> ".join(
            actions
        ),
        "initial_oracle": base.EXPECTED_COMPOUND_INITIAL_ACTION[
            family
        ],
        "initial_failures": "|".join(
            env.active_failures(initial)
        ),
        "final_failures": "|".join(
            env.active_failures(final)
        ),
    }, rows


def summarize(
    episode_rows,
):
    df = pd.DataFrame(
        episode_rows
    )

    rows = []

    for policy in POLICIES:
        p_df = df[
            df["policy"] == policy
        ]

        scopes = [
            (
                "TEACHER_FAMILIES_FRESH_INSTANCES",
                p_df[
                    p_df["compound_family"].isin(
                        TEACHER_FAMILIES
                    )
                ],
            ),
            (
                "UNTAUGHT_FAMILIES",
                p_df[
                    p_df["compound_family"].isin(
                        UNTaught_FAMILIES
                    )
                ],
            ),
            (
                "ALL7",
                p_df,
            ),
        ]

        for scope, d in scopes:
            rows.append({
                "scope": scope,
                "policy": policy,
                "compound_family": "ALL",
                "episodes": len(d),
                "task_success_rate": (
                    d["task_success"].mean()
                    if len(d)
                    else 0.0
                ),
                "first_action_accuracy": (
                    d["first_action_correct"].mean()
                    if len(d)
                    else 0.0
                ),
                "mean_action_accuracy": (
                    d["action_accuracy"].mean()
                    if len(d)
                    else 0.0
                ),
                "mean_steps": (
                    d["steps"].mean()
                    if len(d)
                    else 0.0
                ),
                "execution_failures": int(
                    d["execution_failures"].sum()
                    if len(d)
                    else 0
                ),
                "mean_decision_latency_us": (
                    d["mean_decision_latency_us"].mean()
                    if len(d)
                    else 0.0
                ),
            })

        for family in ALL_TEST_FAMILIES:
            d = p_df[
                p_df["compound_family"] == family
            ]

            rows.append({
                "scope": "FAMILY",
                "policy": policy,
                "compound_family": family,
                "episodes": len(d),
                "task_success_rate": (
                    d["task_success"].mean()
                    if len(d)
                    else 0.0
                ),
                "first_action_accuracy": (
                    d["first_action_correct"].mean()
                    if len(d)
                    else 0.0
                ),
                "mean_action_accuracy": (
                    d["action_accuracy"].mean()
                    if len(d)
                    else 0.0
                ),
                "mean_steps": (
                    d["steps"].mean()
                    if len(d)
                    else 0.0
                ),
                "execution_failures": int(
                    d["execution_failures"].sum()
                    if len(d)
                    else 0
                ),
                "mean_decision_latency_us": (
                    d["mean_decision_latency_us"].mean()
                    if len(d)
                    else 0.0
                ),
            })

    return pd.DataFrame(
        rows
    )


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--teacher-per-family",
        type=int,
        default=2,
    )

    ap.add_argument(
        "--test-per-family",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    ap.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    if not ATOMIC_TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Atomic training dataset not found:\n  {ATOMIC_TRAIN_PATH}\n"
            "Run compositional_generalization_study.py first."
        )

    base = load_base_study()
    env = base.load_env()

    atomic_train = pd.read_csv(
        ATOMIC_TRAIN_PATH
    )

    client = p.connect(
        p.DIRECT
    )

    if client < 0:
        raise RuntimeError(
            "Could not connect to PyBullet."
        )

    print()
    print("=" * 120)
    print("LLM-TO-LIGHTWEIGHT RECOVERY-POLICY DISTILLATION STUDY")
    print("=" * 120)
    print(
        f"Atomic baseline rows: {len(atomic_train)}"
    )
    print(
        f"Teacher families: {len(TEACHER_FAMILIES)}"
    )
    print(
        f"Requested Qwen teacher states: "
        f"{args.teacher_per_family * len(TEACHER_FAMILIES)}"
    )
    print(
        f"Fresh test episodes per family: {args.test_per_family}"
    )
    print()

    try:
        # ---------------------------------------------------------------------
        # Teacher generation
        # ---------------------------------------------------------------------
        validated_llm = generate_teacher_data(
            base,
            env,
            args.teacher_per_family,
            args.seed,
        )

        validated_llm.to_csv(
            LLM_VALIDATED_PATH,
            index=False,
        )

        augmented = pd.concat(
            [
                atomic_train,
                validated_llm[
                    atomic_train.columns.intersection(
                        validated_llm.columns
                    )
                ].reindex(
                    columns=atomic_train.columns,
                ),
            ],
            ignore_index=True,
        )

        # If atomic dataframe has columns not in validated dataframe, fill them.
        if len(validated_llm):
            llm_for_aug = validated_llm.copy()

            for col in atomic_train.columns:
                if col not in llm_for_aug.columns:
                    llm_for_aug[col] = ""

            llm_for_aug = llm_for_aug[
                atomic_train.columns
            ]

            augmented = pd.concat(
                [
                    atomic_train,
                    llm_for_aug,
                ],
                ignore_index=True,
            )
        else:
            augmented = atomic_train.copy()

        augmented.to_csv(
            AUGMENTED_TRAIN_PATH,
            index=False,
        )

        # ---------------------------------------------------------------------
        # Train baseline and distilled models
        # ---------------------------------------------------------------------
        atomic_models = train_pair(
            atomic_train,
            args.seed,
        )

        distilled_models = train_pair(
            augmented,
            args.seed,
        )

        joblib.dump(
            {
                "model": distilled_models["dt"],
                "features": distilled_models["features"],
                "labels": distilled_models["labels"],
            },
            DT_MODEL_PATH,
        )

        joblib.dump(
            {
                "model": distilled_models["xgb"],
                "features": distilled_models["features"],
                "labels": distilled_models["labels"],
                "label_to_int": distilled_models["label_to_int"],
                "int_to_label": distilled_models["int_to_label"],
            },
            XGB_MODEL_PATH,
        )

        RULES_PATH.write_text(
            export_text(
                distilled_models["dt"],
                feature_names=distilled_models["features"],
            ),
            encoding="utf-8",
        )

        # ---------------------------------------------------------------------
        # Fresh evaluation
        # ---------------------------------------------------------------------
        test_rng = random.Random(
            args.seed + 777001
        )

        specs = []
        ep_no = 0

        for family in ALL_TEST_FAMILIES:
            for _ in range(
                args.test_per_family
            ):
                ep_no += 1

                specs.append({
                    "episode_id": f"LLMTEST_{ep_no:05d}",
                    "family": family,
                    "seed": test_rng.randrange(
                        1,
                        2_000_000_000,
                    ),
                })

        episode_rows = []
        step_rows = []
        total_runs = (
            len(specs) * len(POLICIES)
        )
        done = 0
        t_eval = time.perf_counter()

        for policy in POLICIES:
            print(
                f"Evaluating {policy}..."
            )

            for spec in specs:
                done += 1

                ep, steps = run_test_episode(
                    base=base,
                    env=env,
                    family=spec["family"],
                    policy=policy,
                    episode_id=spec["episode_id"],
                    episode_seed=spec["seed"],
                    atomic_models=atomic_models,
                    distilled_models=distilled_models,
                    max_steps=args.max_steps,
                )

                episode_rows.append(
                    ep
                )
                step_rows.extend(
                    steps
                )

                if (
                    done % 100 == 0
                    or done == 1
                    or done == total_runs
                ):
                    print(
                        f"  [{done:>4}/{total_runs}] "
                        f"elapsed={time.perf_counter()-t_eval:.1f}s"
                    )

    finally:
        p.disconnect()

    episodes_df = pd.DataFrame(
        episode_rows
    )

    steps_df = pd.DataFrame(
        step_rows
    )

    summary_df = summarize(
        episode_rows
    )

    episodes_df.to_csv(
        EPISODES_PATH,
        index=False,
    )

    steps_df.to_csv(
        STEPS_PATH,
        index=False,
    )

    summary_df.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    # -------------------------------------------------------------------------
    # Teacher summary
    # -------------------------------------------------------------------------
    cache = load_cache()

    if len(cache):
        requested_ids = set()

        master_rng = random.Random(
            args.seed + 321987
        )

        for family in TEACHER_FAMILIES:
            for i in range(
                args.teacher_per_family
            ):
                sample_seed = master_rng.randrange(
                    1,
                    2_000_000_000,
                )

                requested_ids.add(
                    f"{family}__{i+1:03d}__{sample_seed}"
                )

        used = cache[
            cache["sample_id"].astype(str).isin(
                requested_ids
            )
        ].copy()

        teacher_summary = (
            used.groupby(
                "family",
                dropna=False,
            )
            .agg(
                requested=("sample_id", "count"),
                accepted=("accepted", "sum"),
                oracle_matches=("llm_matches_oracle", "sum"),
                mean_llm_latency_s=("llm_latency_s", "mean"),
            )
            .reset_index()
        )

        teacher_summary["acceptance_rate"] = (
            teacher_summary["accepted"]
            / teacher_summary["requested"]
        )

        teacher_summary["oracle_agreement_rate"] = (
            teacher_summary["oracle_matches"]
            / teacher_summary["requested"]
        )

        teacher_summary.to_csv(
            TEACHER_SUMMARY_PATH,
            index=False,
        )

    print()
    print("=" * 120)
    print("LLM TEACHER RESULT")
    print("=" * 120)
    print(
        f"Validated LLM demonstrations retained: "
        f"{len(validated_llm)} / "
        f"{args.teacher_per_family * len(TEACHER_FAMILIES)}"
    )
    print(
        f"Augmented training rows: "
        f"{len(augmented)} "
        f"(atomic={len(atomic_train)}, "
        f"LLM={len(validated_llm)})"
    )

    print()
    print("=" * 120)
    print("FRESH TEACHER-FAMILY INSTANCES")
    print("=" * 120)

    teacher_scope = summary_df[
        summary_df["scope"]
        == "TEACHER_FAMILIES_FRESH_INSTANCES"
    ]

    for _, r in teacher_scope.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"first_action={r['first_action_accuracy']*100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy']*100:6.2f}% | "
            f"steps={r['mean_steps']:.2f} | "
            f"decision={r['mean_decision_latency_us']:.2f} us"
        )

    print()
    print("=" * 120)
    print("UNTAUGHT COMPOUND FAMILIES")
    print("=" * 120)

    untaught_scope = summary_df[
        summary_df["scope"]
        == "UNTAUGHT_FAMILIES"
    ]

    for _, r in untaught_scope.iterrows():
        print(
            f"{r['policy']:<14} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"first_action={r['first_action_accuracy']*100:6.2f}% | "
            f"action_acc={r['mean_action_accuracy']*100:6.2f}%"
        )

    print()
    print("First-action accuracy by compound family:")

    family_rows = summary_df[
        summary_df["scope"] == "FAMILY"
    ]

    pivot = (
        family_rows.pivot(
            index="compound_family",
            columns="policy",
            values="first_action_accuracy",
        )
        * 100.0
    )

    print(
        pivot.round(2).to_string()
    )

    print()
    print("Saved:")
    print(f"  {LLM_CACHE_PATH}")
    print(f"  {LLM_VALIDATED_PATH}")
    print(f"  {AUGMENTED_TRAIN_PATH}")
    print(f"  {TEACHER_SUMMARY_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {DT_MODEL_PATH}")
    print(f"  {XGB_MODEL_PATH}")
    print()


if __name__ == "__main__":
    main()
