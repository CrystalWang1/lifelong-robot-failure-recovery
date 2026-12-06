r"""
experiments/research_v22_second_novel_skill_continual_learning.py

V22 RESEARCH: Learn a genuinely different second recovery skill and retain the first.

What V21 established
--------------------
V21 showed repeated consolidation of the actuator-jam skill:
    repeated no progress -> RETRY_MOTION
with no detectable forgetting.

V22 makes the test harder by introducing a DISTINCT held-out physical failure:

    POST_PLAN_TARGET_DISPLACEMENT

A target is physically placed in PyBullet, its original position is treated as
the already-planned manipulation target, and then the target is physically
moved after planning. The stale plan repeatedly fails to make progress.

Correct recovery:
    REPLAN_ARM_TO_OBSERVED_OBJECT

V22 full learning loop
----------------------
1. Physically create and displace the target.
2. Derive observable target-shift evidence from the actual PyBullet body pose.
3. Trigger outcome novelty after no progress x3.
4. Call the same small local LLM with the recovery skill guide.
5. Execute the constrained LLM recovery.
6. Physically validate that the internal plan is realigned to the observed
   physical target.
7. Save only validated successes.
8. Distill those validated examples into a new V22 Adaptive XGB.
9. Test whether V22:
      - preserves prior V21 behavior,
      - preserves the actuator-jam RETRY_MOTION skill,
      - learns the new target-displacement REPLAN_ARM_TO_OBSERVED_OBJECT skill,
      - keeps residual LLM use low on previously learned failures.

Important scientific distinction
--------------------------------
The target-displacement mechanism is different from TRANSIENT_ACTUATOR_JAM.
This is the first multi-skill continual-recovery test:
    Skill 1: RETRY_MOTION
    Skill 2: REPLAN_ARM_TO_OBSERVED_OBJECT

The hidden fault label is never supplied to the LLM. The LLM sees only
observable state/history plus the compact recovery skill guide.

Recommended pilot
-----------------
py experiments\research_v22_second_novel_skill_continual_learning.py --collect-target-cases 10 --eval-target-cases 40 --eval-old-per-type 20 --seed 24027

Larger run
----------
py experiments\research_v22_second_novel_skill_continual_learning.py --collect-target-cases 20 --eval-target-cases 80 --eval-old-per-type 40 --seed 24027

Outputs
-------
models/open_world_v22_multiskill_adaptive_xgb.joblib

data/research_v22_target_llm_teaching.csv
data/research_v22_training.csv
data/research_v22_target_eval.csv
data/research_v22_old_fault_eval.csv

results/research_v22_summary.csv
results/research_v22_target_skill_comparison.csv
results/research_v22_old_skill_retention.csv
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

V20_PATH = EXP / "research_v20_distill_validated_llm_to_adaptive_xgb.py"

V21_CANDIDATES = [
    EXP / "research_v21_retention_sequential_validation_FIXED3.py",
    EXP / "research_v21_retention_sequential_validation.py",
]

V13_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"
V21_MODEL_PATH = MOD / "open_world_v21_sequential_adaptive_xgb.joblib"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"

MODEL_OUT = MOD / "open_world_v22_multiskill_adaptive_xgb.joblib"

TEACHING_OUT = DATA / "research_v22_target_llm_teaching.csv"
TRAINING_OUT = DATA / "research_v22_training.csv"
TARGET_EVAL_OUT = DATA / "research_v22_target_eval.csv"
OLD_EVAL_OUT = DATA / "research_v22_old_fault_eval.csv"

SUMMARY_OUT = RES / "research_v22_summary.csv"
TARGET_COMPARE_OUT = RES / "research_v22_target_skill_comparison.csv"
OLD_RETENTION_OUT = RES / "research_v22_old_skill_retention.csv"


ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

SKILL_GUIDE = {
    "REPLAN_BASE_PATH":
        "Use when the mobile-base path is physically blocked or unsafe.",
    "SEARCH_AND_REOBSERVE":
        "Use when perception is missing, low-confidence, occluded, or contradictory.",
    "CORRECT_BASE_POSE":
        "Use when mobile-base localization or pose error is meaningfully elevated.",
    "REPLAN_ARM_TO_OBSERVED_OBJECT":
        "Use when the object is confidently observed at a position different from the stale planned target.",
    "RETRY_ARM_IK":
        "Use when inverse kinematics failed while the target observation itself remains valid.",
    "RETRY_MOTION":
        "Use when sensing and the target remain stable but a physical command made no progress, such as a transient execution failure.",
}


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_v21_script():
    for path in V21_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find a V21 script. Expected one of:\n"
        + "\n".join(f"  {p}" for p in V21_CANDIDATES)
    )


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--collect-target-cases", type=int, default=10)
    ap.add_argument("--eval-target-cases", type=int, default=40)
    ap.add_argument("--eval-old-per-type", type=int, default=20)
    ap.add_argument("--seed", type=int, default=24027)

    ap.add_argument("--target-augment", type=int, default=20)
    ap.add_argument("--target-weight", type=float, default=8.0)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--max-replay-rows", type=int, default=5000)

    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)

    ap.add_argument("--model", type=str, default="qwen3:1.7b")
    ap.add_argument("--ollama-url", type=str, default="http://localhost:11434/api/chat")
    ap.add_argument("--ollama-timeout", type=int, default=180)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=180)

    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def int_to_action_mapping(bundle):
    return {int(v): str(k) for k, v in bundle["action_mapping"].items()}


def action_to_int_mapping(bundle):
    return {str(k): int(v) for k, v in bundle["action_mapping"].items()}


def predict_action(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state.get(f, v20.HISTORY_DEFAULTS.get(f, 0.0))) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])
    return inv[pred]


def deterministic_seed(base_seed, block, idx):
    return int(base_seed + block * 100_000 + idx * 1013)


def reset_simple_target_world(gui=False):
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)

    plane_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1.5, 1.5, 0.01])
    plane_body = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=plane_shape,
        basePosition=[0, 0, -0.01],
    )

    target_collision = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=[0.035, 0.035, 0.035],
    )
    target_visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[0.035, 0.035, 0.035],
    )

    initial = np.array([0.65, 0.00, 0.035], dtype=float)

    target_id = p.createMultiBody(
        baseMass=0.05,
        baseCollisionShapeIndex=target_collision,
        baseVisualShapeIndex=target_visual,
        basePosition=initial.tolist(),
    )

    for _ in range(10):
        p.stepSimulation()

    return {
        "plane_id": plane_body,
        "target_id": target_id,
        "planned_target": initial.copy(),
        "initial_target": initial.copy(),
    }


def physically_displace_target(world, rng):
    dx = float(rng.uniform(0.10, 0.18))
    dy_mag = float(rng.uniform(0.05, 0.12))
    dy = dy_mag if rng.random() < 0.5 else -dy_mag

    old_pos, old_orn = p.getBasePositionAndOrientation(world["target_id"])
    new_pos = np.array(old_pos, dtype=float)
    new_pos[0] += dx
    new_pos[1] += dy

    p.resetBasePositionAndOrientation(
        world["target_id"],
        new_pos.tolist(),
        old_orn,
    )

    for _ in range(5):
        p.stepSimulation()

    return new_pos


def observe_target(world):
    pos, _ = p.getBasePositionAndOrientation(world["target_id"])
    pos = np.array(pos, dtype=float)
    shift = float(np.linalg.norm(pos[:2] - world["planned_target"][:2]))
    return pos, shift


def target_state(world, adaptive_features, no_progress_count=3):
    observed_pos, shift = observe_target(world)

    # State is assembled from measurements derived from the actual PyBullet
    # target position. Only feature names present in the current Adaptive XGB
    # are ultimately consumed by the model.
    s = {
        "front_min_clearance_m": 1.0,
        "front_blockage_fraction": 0.0,
        "lidar_confidence": 0.98,
        "lidar_est_traversable": 1,
        "object_detected": 1,
        "visibility_fraction": 1.0,
        "valid_depth_fraction": 1.0,
        "perception_confidence": 0.98,
        "movement_known": 1,
        "observed_base_error_m": 0.0,
        "estimated_shift_m_filled": shift,
        "ik_failed": 0,
        "no_progress_count": int(no_progress_count),
        "same_action_count": int(no_progress_count),
        "last_action_changed_state": 0,
        "state_change_magnitude": 0.0,
        "repeated_no_progress_flag": 1,
    }

    # Make sure every adaptive feature exists.
    for f in adaptive_features:
        s.setdefault(f, v20.HISTORY_DEFAULTS.get(f, 0.0))

    s["_observed_target_x"] = float(observed_pos[0])
    s["_observed_target_y"] = float(observed_pos[1])
    s["_observed_target_z"] = float(observed_pos[2])
    s["_target_shift_m"] = shift

    return s


def execute_target_recovery(world, action):
    """
    Constrained V22 recovery executor.

    REPLAN_ARM_TO_OBSERVED_OBJECT:
        update the stale planned target to the currently observed physical
        PyBullet target pose. This is the correct recovery.

    SEARCH_AND_REOBSERVE:
        obtains a new observation but leaves the stale plan unchanged.

    RETRY_MOTION / RETRY_ARM_IK:
        retry against the same stale target; therefore unresolved.

    Base actions do not alter the stale arm target.
    """
    observed, _ = observe_target(world)

    if action == "REPLAN_ARM_TO_OBSERVED_OBJECT":
        world["planned_target"] = observed.copy()

    # Step physics so validation is always based on a post-action observation.
    for _ in range(3):
        p.stepSimulation()

    _, shift_after = observe_target(world)
    resolved = int(shift_after <= 0.01)

    return {
        "resolved": resolved,
        "remaining_plan_error_m": shift_after,
    }


def skill_guide_text():
    return "\n".join(
        f"- {a}: {SKILL_GUIDE[a]}"
        for a in ALLOWED_ACTIONS
    )


def build_llm_prompt(state):
    obs = {
        "object_detected": int(state.get("object_detected", 0)),
        "perception_confidence": round(float(state.get("perception_confidence", 0)), 4),
        "visibility_fraction": round(float(state.get("visibility_fraction", 0)), 4),
        "valid_depth_fraction": round(float(state.get("valid_depth_fraction", 0)), 4),
        "estimated_target_shift_m": round(float(state.get("estimated_shift_m_filled", 0)), 4),
        "movement_known": int(state.get("movement_known", 0)),
        "ik_failed": int(state.get("ik_failed", 0)),
        "no_progress_count": int(state.get("no_progress_count", 0)),
        "last_action_changed_state": int(state.get("last_action_changed_state", 0)),
        "state_change_magnitude": round(float(state.get("state_change_magnitude", 0)), 6),
    }

    return f"""You are the exception-recovery reasoner for a mobile manipulator.

The robot has a previously planned arm target. Repeated execution using the
current plan has produced no meaningful progress.

OBSERVABLE STATE:
{json.dumps(obs, separators=(",", ":"))}

RECOVERY SKILL GUIDE:
{skill_guide_text()}

RULES:
1. Choose exactly one allowed recovery action.
2. Use only the observable evidence.
3. A confidently observed target displacement means the current arm target may be stale.
4. Do not output coordinates.
5. Return one short reason only.

Return ONLY:
{{"action":"ONE_ALLOWED_ACTION","reason":"one short sentence"}}
"""


def call_llm(args, state):
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a robot recovery planner. Return only one complete "
                    "JSON object. No markdown. No chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": build_llm_prompt(state),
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
        r = requests.post(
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
            "error": str(exc),
        }

    latency = time.perf_counter() - t0

    if not r.ok:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"HTTP {r.status_code}: {r.text}",
        }

    try:
        raw = r.json()["message"]["content"]
        obj = json.loads(raw)
        action = str(obj.get("action", "")).strip().upper()
        reason = str(obj.get("reason", "")).strip()
    except Exception as exc:
        return {
            "ok": False,
            "action": "",
            "reason": "",
            "latency_s": latency,
            "error": f"JSON parse error: {exc}",
        }

    if action not in ALLOWED_ACTIONS:
        return {
            "ok": False,
            "action": action,
            "reason": reason,
            "latency_s": latency,
            "error": f"Invalid action: {action}",
        }

    return {
        "ok": True,
        "action": action,
        "reason": reason,
        "latency_s": latency,
        "error": "",
    }


def collect_target_teaching(args, adaptive_features):
    rows = []
    attempts = 0
    max_attempts = max(100, args.collect_target_cases * 10)

    rng = np.random.default_rng(args.seed + 10_000)

    while len(rows) < args.collect_target_cases and attempts < max_attempts:
        attempts += 1

        world = reset_simple_target_world()
        physically_displace_target(world, rng)

        state = target_state(
            world,
            adaptive_features,
            no_progress_count=args.progress_patience,
        )

        proposal = call_llm(args, state)

        if not proposal["ok"]:
            print(
                f"[target collect {attempts:3d}] "
                f"LLM invalid | {proposal['error']}"
            )
            continue

        result = execute_target_recovery(
            world,
            proposal["action"],
        )

        print(
            f"[target collect {attempts:3d}] "
            f"shift={state['_target_shift_m']:.3f}m | "
            f"LLM={proposal['action']} | "
            f"resolved={result['resolved']} | "
            f"latency={proposal['latency_s']:.1f}s"
        )

        if result["resolved"]:
            row = {
                f: float(state.get(f, v20.HISTORY_DEFAULTS.get(f, 0.0)))
                for f in adaptive_features
            }
            row.update({
                "case_id": attempts,
                "validated_action": proposal["action"],
                "llm_reason": proposal["reason"],
                "llm_latency_s": proposal["latency_s"],
                "physical_shift_m": state["_target_shift_m"],
                "validated_success": 1,
            })
            rows.append(row)

    df = pd.DataFrame(rows)

    print()
    print("V22 NEW-SKILL COLLECTION")
    print("-" * 150)
    print(f"Target validated cases: {args.collect_target_cases}")
    print(f"Physical cases attempted: {attempts}")
    print(f"Validated LLM recoveries: {len(df)}")

    if len(df) == 0:
        raise RuntimeError(
            "V22 collected zero validated target-displacement recoveries."
        )

    return df


def make_replay_pool(v21_model, features, inv, rng, max_rows):
    replay = v20.build_replay_pool(
        v21_model,
        features,
        inv,
        rng,
        max_rows,
    )
    replay["training_source"] = "V21_REPLAY_PSEUDOLABEL"
    return replay


def augment_target_teaching(
    teaching,
    replay,
    features,
    action_map,
    rng,
    n_aug,
    weight,
):
    base = pd.DataFrame()

    for f in features:
        base[f] = pd.to_numeric(
            teaching.get(f, 0.0),
            errors="coerce",
        ).fillna(v20.HISTORY_DEFAULTS.get(f, 0.0))

    base["target_action"] = teaching["validated_action"].astype(str).values
    base["target_int"] = [action_map[a] for a in base["target_action"]]
    base["source_episode"] = teaching["case_id"].values

    aug = v20.augment_teaching(
        base,
        replay,
        features,
        action_map,
        rng,
        n_aug,
        weight,
    )

    aug["training_source"] = np.where(
        aug["training_source"].eq("V19_VALIDATED_ORIGINAL"),
        "V22_TARGET_VALIDATED_ORIGINAL",
        "V22_TARGET_LOCAL_AUGMENT",
    )

    return aug


def train_v22(v21_bundle, replay, target_aug, features, args):
    train = pd.concat(
        [replay.copy(), target_aug.copy()],
        ignore_index=True,
        sort=False,
    )

    train.loc[
        train["training_source"] == "V21_REPLAY_PSEUDOLABEL",
        "sample_weight",
    ] = float(args.replay_weight)

    X = train[features].astype(float)
    y = train["target_int"].astype(int)
    w = train["sample_weight"].astype(float)

    old_model = v21_bundle["model"]
    params = old_model.get_params(deep=False).copy()
    model_cls = type(old_model)

    new_model = model_cls(**params)
    new_model.fit(X, y, sample_weight=w)

    return new_model, train


def agreement(model_a, model_b, replay, features):
    X = replay[features].astype(float)
    return float(
        np.mean(
            model_a.predict(X).astype(int)
            == model_b.predict(X).astype(int)
        )
    )


def eval_target_skill(
    args,
    v21_model,
    v22_model,
    features,
    inv,
):
    rows = []
    rng = np.random.default_rng(args.seed + 30_000)

    for i in range(args.eval_target_cases):
        world = reset_simple_target_world()
        physically_displace_target(world, rng)

        state = target_state(
            world,
            features,
            no_progress_count=args.progress_patience,
        )

        action21 = predict_action(
            v21_model,
            features,
            inv,
            state,
        )

        # Evaluate V21 physically.
        r21 = execute_target_recovery(
            world,
            action21,
        )

        # Rebuild exact physical case for V22 by recreating target and applying
        # the same measured displacement vector.
        shift_vec = np.array([
            state["_observed_target_x"],
            state["_observed_target_y"],
            state["_observed_target_z"],
        ]) - np.array([0.65, 0.0, 0.035])

        world2 = reset_simple_target_world()
        old_pos, old_orn = p.getBasePositionAndOrientation(world2["target_id"])
        new_pos = np.array(old_pos, dtype=float) + shift_vec
        p.resetBasePositionAndOrientation(
            world2["target_id"],
            new_pos.tolist(),
            old_orn,
        )
        for _ in range(5):
            p.stepSimulation()

        state2 = target_state(
            world2,
            features,
            no_progress_count=args.progress_patience,
        )

        action22 = predict_action(
            v22_model,
            features,
            inv,
            state2,
        )

        r22 = execute_target_recovery(
            world2,
            action22,
        )

        rows.append({
            "case": i + 1,
            "physical_shift_m": state["_target_shift_m"],
            "v21_action": action21,
            "v21_resolved": r21["resolved"],
            "v22_action": action22,
            "v22_resolved": r22["resolved"],
        })

    return pd.DataFrame(rows)


def eval_old_faults(
    args,
    v21_mod,
    v16,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    v13_model,
    v21_model,
    v22_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
):
    rows = []

    for fault_index, fault_type in enumerate(v16.FAULT_TYPES):
        for i in range(args.eval_old_per_type):
            seed_i = deterministic_seed(
                args.seed + 50_000,
                fault_index,
                i,
            )
            world_episode_id = 950_000 + fault_index * 10_000 + i + 1

            row21, _ = v21_mod.run_physical_policy(
                "V21",
                v21_model,
                world_episode_id,
                fault_type,
                seed_i,
                v16,
                v5,
                v3,
                env,
                core_model,
                core_features,
                core_inv,
                v13_model,
                adaptive_features,
                adaptive_inv,
                router_bundle,
                args,
            )

            row22, _ = v21_mod.run_physical_policy(
                "V22",
                v22_model,
                world_episode_id,
                fault_type,
                seed_i,
                v16,
                v5,
                v3,
                env,
                core_model,
                core_features,
                core_inv,
                v13_model,
                adaptive_features,
                adaptive_inv,
                router_bundle,
                args,
            )

            rows.extend([row21, row22])

    return pd.DataFrame(rows)


def main():
    global v20

    args = parse_args()

    v20 = load_module(
        V20_PATH,
        "research_v22_v20",
    )

    v21_path = find_v21_script()
    v21_mod = load_module(
        v21_path,
        "research_v22_v21",
    )

    # V21 helper functions reference the module-global name `v20`.
    # When V21 runs directly, its main() assigns that global.
    # Here V21 is imported only for helper reuse, so main() never runs.
    # Inject the already-loaded V20 module explicitly.
    v21_mod.v20 = v20

    v16 = load_module(
        v20.V16_PATH,
        "research_v22_v16",
    )
    v5 = load_module(
        v16.V5_PATH,
        "research_v22_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v22_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v22_env",
    )

    for required in [
        V13_MODEL_PATH,
        V21_MODEL_PATH,
        CORE_MODEL_PATH,
        ROUTER_MODEL_PATH,
    ]:
        if not required.exists():
            raise FileNotFoundError(f"Missing required model:\n  {required}")

    v13_bundle = joblib.load(V13_MODEL_PATH)
    v21_bundle = joblib.load(V21_MODEL_PATH)
    core_bundle = joblib.load(CORE_MODEL_PATH)
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    v13_model = v13_bundle["model"]
    v21_model = v21_bundle["model"]

    adaptive_features = list(v21_bundle["features"])
    adaptive_inv = int_to_action_mapping(v21_bundle)
    adaptive_action_map = action_to_int_mapping(v21_bundle)

    core_model = core_bundle["model"]
    core_features = list(core_bundle["features"])
    core_inv = int_to_action_mapping(core_bundle)

    rng = np.random.default_rng(args.seed)

    # ============================================================
    # PHASE 1: collect new physically validated LLM skill
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        teaching = collect_target_teaching(
            args,
            adaptive_features,
        )
    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    teaching.to_csv(
        TEACHING_OUT,
        index=False,
    )

    # ============================================================
    # PHASE 2: replay-preserving V21 -> V22 distillation
    # ============================================================
    replay = make_replay_pool(
        v21_model,
        adaptive_features,
        adaptive_inv,
        rng,
        args.max_replay_rows,
    )

    target_aug = augment_target_teaching(
        teaching,
        replay,
        adaptive_features,
        adaptive_action_map,
        rng,
        args.target_augment,
        args.target_weight,
    )

    v22_model, training = train_v22(
        v21_bundle,
        replay,
        target_aug,
        adaptive_features,
        args,
    )

    training.to_csv(
        TRAINING_OUT,
        index=False,
    )

    replay_agreement = agreement(
        v21_model,
        v22_model,
        replay,
        adaptive_features,
    )

    v22_bundle = dict(v21_bundle)
    v22_bundle["model"] = v22_model
    v22_bundle["v22_method"] = (
        "V21 replay preservation + physically validated LLM recovery for "
        "post-plan target displacement."
    )
    v22_bundle["v22_new_skill"] = "REPLAN_ARM_TO_OBSERVED_OBJECT"
    v22_bundle["v22_independent_validated_target_examples"] = int(len(teaching))
    v22_bundle["v22_replay_agreement"] = float(replay_agreement)

    joblib.dump(
        v22_bundle,
        MODEL_OUT,
    )

    print()
    print("=" * 150)
    print("V22 MULTI-SKILL TRAINING")
    print("=" * 150)
    print(f"Replay states:                           {len(replay)}")
    print(f"Independent validated target cases:      {len(teaching)}")
    print(f"Target rows incl. local augmentation:     {len(target_aug)}")
    print(f"V21 -> V22 replay agreement:             {replay_agreement*100:.2f}%")
    print(f"Saved model: {MODEL_OUT}")

    # ============================================================
    # PHASE 3: fresh new-skill physical evaluation
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        target_eval = eval_target_skill(
            args,
            v21_model,
            v22_model,
            adaptive_features,
            adaptive_inv,
        )
    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    target_eval.to_csv(
        TARGET_EVAL_OUT,
        index=False,
    )

    # ============================================================
    # PHASE 4: old-skill physical retention
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        old_eval = eval_old_faults(
            args,
            v21_mod,
            v16,
            v5,
            v3,
            env,
            core_model,
            core_features,
            core_inv,
            v13_model,
            v21_model,
            v22_model,
            adaptive_features,
            adaptive_inv,
            router_bundle,
        )
    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    old_eval.to_csv(
        OLD_EVAL_OUT,
        index=False,
    )

    # ============================================================
    # PHASE 5: summaries
    # ============================================================
    target_compare = pd.DataFrame([{
        "n": len(target_eval),
        "v21_target_resolution_rate": target_eval["v21_resolved"].mean(),
        "v22_target_resolution_rate": target_eval["v22_resolved"].mean(),
        "v21_replan_arm_rate": (
            target_eval["v21_action"].eq("REPLAN_ARM_TO_OBSERVED_OBJECT").mean()
        ),
        "v22_replan_arm_rate": (
            target_eval["v22_action"].eq("REPLAN_ARM_TO_OBSERVED_OBJECT").mean()
        ),
    }])

    target_compare.to_csv(
        TARGET_COMPARE_OUT,
        index=False,
    )

    old_retention = (
        old_eval.groupby(["policy", "fault_type"])
        .agg(
            n=("episode", "size"),
            lightweight_resolution_rate=("resolved_lightweight", "mean"),
            outcome_memory_rate=("outcome_memory_used", "mean"),
            residual_llm_rate=("residual_llm_required", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    old_retention.to_csv(
        OLD_RETENTION_OUT,
        index=False,
    )

    jam = old_retention[
        old_retention["fault_type"].eq("TRANSIENT_ACTUATOR_JAM")
    ]

    v22_jam_resolution = float(
        jam.loc[
            jam["policy"].eq("V22"),
            "lightweight_resolution_rate",
        ].iloc[0]
    )

    v22_jam_llm = float(
        jam.loc[
            jam["policy"].eq("V22"),
            "residual_llm_rate",
        ].iloc[0]
    )

    summary = pd.DataFrame([{
        "independent_validated_new_skill_examples": len(teaching),
        "v21_v22_replay_agreement": replay_agreement,
        "v21_new_target_resolution_rate": target_compare["v21_target_resolution_rate"].iloc[0],
        "v22_new_target_resolution_rate": target_compare["v22_target_resolution_rate"].iloc[0],
        "v22_new_target_replan_action_rate": target_compare["v22_replan_arm_rate"].iloc[0],
        "v22_prior_jam_resolution_rate": v22_jam_resolution,
        "v22_prior_jam_residual_llm_rate": v22_jam_llm,
    }])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    print()
    print("=" * 150)
    print("V22 SECOND NOVEL SKILL + CONTINUAL LEARNING SUMMARY")
    print("=" * 150)
    print(summary.to_string(index=False))

    print()
    print("NEW TARGET-DISPLACEMENT SKILL")
    print("-" * 150)
    print(target_compare.to_string(index=False))

    action_compare = (
        target_eval.groupby(["v21_action", "v22_action"])
        .size()
        .reset_index(name="n")
    )
    print()
    print("V21 -> V22 ACTION SHIFT ON NEW PHYSICAL FAILURE")
    print("-" * 150)
    print(action_compare.to_string(index=False))

    print()
    print("OLD PHYSICAL SKILL RETENTION")
    print("-" * 150)
    print(old_retention.to_string(index=False))

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "A strong V22 result should show: "
        "(1) high V21->V22 replay agreement; "
        "(2) V22 learns REPLAN_ARM_TO_OBSERVED_OBJECT on fresh physically "
        "displaced targets; "
        "(3) the prior actuator-jam RETRY_MOTION skill remains effective; and "
        "(4) existing sensor-failure recovery remains intact. "
        "This is stronger than V21 because the second teaching stream is a "
        "different physical failure mechanism requiring a different recovery action."
    )

    print()
    print("Saved:")
    print(f"  {MODEL_OUT}")
    print(f"  {TEACHING_OUT}")
    print(f"  {TRAINING_OUT}")
    print(f"  {TARGET_EVAL_OUT}")
    print(f"  {OLD_EVAL_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {TARGET_COMPARE_OUT}")
    print(f"  {OLD_RETENTION_OUT}")


if __name__ == "__main__":
    main()
