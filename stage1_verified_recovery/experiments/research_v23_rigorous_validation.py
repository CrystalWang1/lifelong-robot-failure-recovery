r"""
experiments/research_v23_rigorous_validation.py

V23 RESEARCH: Rigorous validation of the multi-skill continual-recovery result.

This experiment DOES NOT add another recovery skill.

It validates the V22 result using:
1) Multi-seed physical evaluation of the new target-displacement skill.
2) Multi-seed physical retention evaluation of all previously learned failure types.
3) A prompt ablation:
      ontology-only LLM
      vs.
      LLM + compact recovery skill guide
4) Exact inspection of every replay state whose prediction changed from V21 to V22.
5) 95% Wilson confidence intervals for the main success rates.

Core hypotheses
---------------
H1 New-skill acquisition:
    V22 should resolve fresh post-plan target displacement substantially better
    than V21.

H2 Old-skill retention:
    V22 should preserve the prior actuator-jam RETRY_MOTION competence and the
    three earlier physical sensor-failure recoveries.

H3 Selective knowledge support:
    The compact recovery skill guide should improve the LLM's probability of
    choosing REPLAN_ARM_TO_OBSERVED_OBJECT over an ontology-only prompt.

H4 Localized model change:
    V21->V22 replay disagreement should remain very small, and changed replay
    states should be inspectable rather than hidden behind a single aggregate.

Recommended pilot
-----------------
py experiments\research_v23_rigorous_validation.py --seeds 25027,26027,27027 --target-cases-per-seed 30 --old-cases-per-type-per-seed 15 --llm-ablation-cases 8

Larger publication-oriented run
--------------------------------
py experiments\research_v23_rigorous_validation.py --seeds 25027,26027,27027,28027,29027 --target-cases-per-seed 50 --old-cases-per-type-per-seed 30 --llm-ablation-cases 15

Outputs
-------
data/research_v23_target_multiseed.csv
data/research_v23_old_fault_multiseed.csv
data/research_v23_llm_prompt_ablation.csv
data/research_v23_replay_changed_states.csv

results/research_v23_summary.csv
results/research_v23_target_by_seed.csv
results/research_v23_old_fault_by_seed.csv
results/research_v23_llm_ablation_summary.csv
results/research_v23_replay_shift_summary.csv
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

V20_PATH = EXP / "research_v20_distill_validated_llm_to_adaptive_xgb.py"

V21_CANDIDATES = [
    EXP / "research_v21_retention_sequential_validation_FIXED3.py",
    EXP / "research_v21_retention_sequential_validation.py",
]

V22_CANDIDATES = [
    EXP / "research_v22_second_novel_skill_continual_learning_FIXED.py",
    EXP / "research_v22_second_novel_skill_continual_learning.py",
]

V13_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"
V21_MODEL_PATH = MOD / "open_world_v21_sequential_adaptive_xgb.joblib"
V22_MODEL_PATH = MOD / "open_world_v22_multiskill_adaptive_xgb.joblib"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"

TARGET_OUT = DATA / "research_v23_target_multiseed.csv"
OLD_OUT = DATA / "research_v23_old_fault_multiseed.csv"
LLM_ABLATION_OUT = DATA / "research_v23_llm_prompt_ablation.csv"
REPLAY_CHANGED_OUT = DATA / "research_v23_replay_changed_states.csv"

SUMMARY_OUT = RES / "research_v23_summary.csv"
TARGET_SEED_OUT = RES / "research_v23_target_by_seed.csv"
OLD_SEED_OUT = RES / "research_v23_old_fault_by_seed.csv"
LLM_ABLATION_SUMMARY_OUT = RES / "research_v23_llm_ablation_summary.csv"
REPLAY_SHIFT_SUMMARY_OUT = RES / "research_v23_replay_shift_summary.csv"


ALLOWED_ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_existing(candidates, label):
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {label}. Expected one of:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seeds",
        type=str,
        default="25027,26027,27027",
        help="Comma-separated evaluation seeds.",
    )
    ap.add_argument("--target-cases-per-seed", type=int, default=30)
    ap.add_argument("--old-cases-per-type-per-seed", type=int, default=15)

    ap.add_argument("--llm-ablation-cases", type=int, default=8)
    ap.add_argument("--llm-ablation-seed", type=int, default=31027)

    ap.add_argument("--progress-patience", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)

    ap.add_argument("--model", type=str, default="qwen3:1.7b")
    ap.add_argument("--ollama-url", type=str, default="http://localhost:11434/api/chat")
    ap.add_argument("--ollama-timeout", type=int, default=180)
    ap.add_argument("--num-ctx", type=int, default=1024)
    ap.add_argument("--num-predict", type=int, default=180)

    ap.add_argument("--max-replay-rows", type=int, default=5000)
    ap.add_argument("--gui", action="store_true")

    return ap.parse_args()


def parse_seed_list(text):
    vals = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            vals.append(int(part))
    if not vals:
        raise ValueError("At least one seed is required.")
    return vals


def wilson_ci(successes, n, z=1.96):
    if n <= 0:
        return (np.nan, np.nan)

    phat = successes / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    half = (
        z
        * math.sqrt(
            (phat * (1 - phat) / n)
            + (z * z) / (4 * n * n)
        )
        / denom
    )
    return max(0.0, center - half), min(1.0, center + half)


def int_to_action_mapping(bundle):
    return {int(v): str(k) for k, v in bundle["action_mapping"].items()}


def predict_action(model, features, inv, state, history_defaults):
    X = pd.DataFrame(
        [[float(state.get(f, history_defaults.get(f, 0.0))) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])
    return inv[pred]


def deterministic_seed(base_seed, block, idx):
    return int(base_seed + block * 100_000 + idx * 1019)


def build_target_case_from_shift(v22, shift_vec):
    world = v22.reset_simple_target_world()

    old_pos, old_orn = p.getBasePositionAndOrientation(world["target_id"])
    new_pos = np.array(old_pos, dtype=float) + np.asarray(shift_vec, dtype=float)

    p.resetBasePositionAndOrientation(
        world["target_id"],
        new_pos.tolist(),
        old_orn,
    )

    for _ in range(5):
        p.stepSimulation()

    return world


def run_target_multiseed(
    args,
    seeds,
    v22,
    v20,
    v21_model,
    v22_model,
    adaptive_features,
    adaptive_inv,
):
    rows = []

    for seed in seeds:
        rng = np.random.default_rng(seed)

        for case_i in range(args.target_cases_per_seed):
            # Generate a physical displacement once.
            world = v22.reset_simple_target_world()
            v22.physically_displace_target(world, rng)

            state21 = v22.target_state(
                world,
                adaptive_features,
                no_progress_count=args.progress_patience,
            )

            observed = np.array([
                state21["_observed_target_x"],
                state21["_observed_target_y"],
                state21["_observed_target_z"],
            ])
            origin = np.array([0.65, 0.0, 0.035])
            shift_vec = observed - origin

            action21 = predict_action(
                v21_model,
                adaptive_features,
                adaptive_inv,
                state21,
                v20.HISTORY_DEFAULTS,
            )
            result21 = v22.execute_target_recovery(
                world,
                action21,
            )

            # Rebuild matched physical case for V22.
            world22 = build_target_case_from_shift(v22, shift_vec)
            state22 = v22.target_state(
                world22,
                adaptive_features,
                no_progress_count=args.progress_patience,
            )

            action22 = predict_action(
                v22_model,
                adaptive_features,
                adaptive_inv,
                state22,
                v20.HISTORY_DEFAULTS,
            )
            result22 = v22.execute_target_recovery(
                world22,
                action22,
            )

            rows.append({
                "seed": seed,
                "case": case_i + 1,
                "physical_shift_m": float(state21["_target_shift_m"]),
                "v21_action": action21,
                "v21_resolved": int(result21["resolved"]),
                "v22_action": action22,
                "v22_resolved": int(result22["resolved"]),
            })

    return pd.DataFrame(rows)


def run_old_fault_multiseed(
    args,
    seeds,
    v21,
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

    for seed in seeds:
        for fault_index, fault_type in enumerate(v16.FAULT_TYPES):
            for i in range(args.old_cases_per_type_per_seed):
                seed_i = deterministic_seed(
                    seed,
                    20 + fault_index,
                    i,
                )
                episode_id = (
                    seed * 10_000
                    + fault_index * 1_000
                    + i
                    + 1
                )

                row21, _ = v21.run_physical_policy(
                    "V21",
                    v21_model,
                    episode_id,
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

                row22, _ = v21.run_physical_policy(
                    "V22",
                    v22_model,
                    episode_id,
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

                row21["eval_seed"] = seed
                row22["eval_seed"] = seed

                rows.extend([row21, row22])

    return pd.DataFrame(rows)


def ontology_only_prompt(state):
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

    actions = "\n".join(f"- {a}" for a in ALLOWED_ACTIONS)

    return f"""You are the exception-recovery reasoner for a mobile manipulator.

The current recovery has produced repeated no progress.

OBSERVABLE STATE:
{json.dumps(obs, separators=(",", ":"))}

ALLOWED ACTIONS:
{actions}

Choose exactly one allowed action using only the observable evidence.
Do not output coordinates.

Return ONLY:
{{"action":"ONE_ALLOWED_ACTION","reason":"one short sentence"}}
"""


def call_llm_with_prompt(args, prompt):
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


def run_llm_prompt_ablation(args, v22, adaptive_features):
    rows = []
    rng = np.random.default_rng(args.llm_ablation_seed)

    for i in range(args.llm_ablation_cases):
        world = v22.reset_simple_target_world()
        v22.physically_displace_target(world, rng)

        state = v22.target_state(
            world,
            adaptive_features,
            no_progress_count=args.progress_patience,
        )

        p0 = ontology_only_prompt(state)
        p1 = v22.build_llm_prompt(state)

        r0 = call_llm_with_prompt(args, p0)
        r1 = call_llm_with_prompt(args, p1)

        rows.append({
            "case": i + 1,
            "physical_shift_m": float(state["_target_shift_m"]),

            "ontology_ok": int(r0["ok"]),
            "ontology_action": r0["action"],
            "ontology_correct": int(
                r0["ok"]
                and r0["action"] == "REPLAN_ARM_TO_OBSERVED_OBJECT"
            ),
            "ontology_latency_s": float(r0["latency_s"]),
            "ontology_reason": r0["reason"],
            "ontology_error": r0["error"],

            "skill_ok": int(r1["ok"]),
            "skill_action": r1["action"],
            "skill_correct": int(
                r1["ok"]
                and r1["action"] == "REPLAN_ARM_TO_OBSERVED_OBJECT"
            ),
            "skill_latency_s": float(r1["latency_s"]),
            "skill_reason": r1["reason"],
            "skill_error": r1["error"],
        })

        print(
            f"[LLM ablation {i+1:2d}/{args.llm_ablation_cases}] "
            f"shift={state['_target_shift_m']:.3f}m | "
            f"ontology={r0['action'] or 'INVALID'} | "
            f"skill={r1['action'] or 'INVALID'}"
        )

    return pd.DataFrame(rows)


def inspect_replay_shift(
    args,
    v20,
    v21_model,
    v22_model,
    features,
    inv,
):
    rng = np.random.default_rng(42027)

    replay = v20.build_replay_pool(
        v21_model,
        features,
        inv,
        rng,
        args.max_replay_rows,
    )

    X = replay[features].astype(float)

    old_int = v21_model.predict(X).astype(int)
    new_int = v22_model.predict(X).astype(int)

    changed = old_int != new_int

    detail = replay.loc[changed, features].copy()

    if len(detail):
        detail["v21_action"] = [inv[int(x)] for x in old_int[changed]]
        detail["v22_action"] = [inv[int(x)] for x in new_int[changed]]
        detail["replay_row_index"] = replay.index[changed].to_numpy()

    agreement = float(np.mean(~changed))

    return replay, detail, agreement


def summarize_binary(df, value_col):
    n = len(df)
    s = int(pd.to_numeric(df[value_col], errors="coerce").fillna(0).sum())
    rate = s / n if n else np.nan
    lo, hi = wilson_ci(s, n)
    return n, s, rate, lo, hi


def main():
    args = parse_args()
    seeds = parse_seed_list(args.seeds)

    v20 = load_module(
        V20_PATH,
        "research_v23_v20",
    )

    v21_path = find_existing(
        V21_CANDIDATES,
        "V21 script",
    )
    v21 = load_module(
        v21_path,
        "research_v23_v21",
    )
    v21.v20 = v20

    v22_path = find_existing(
        V22_CANDIDATES,
        "V22 script",
    )
    v22 = load_module(
        v22_path,
        "research_v23_v22",
    )
    v22.v20 = v20

    v16 = load_module(
        v20.V16_PATH,
        "research_v23_v16",
    )
    v5 = load_module(
        v16.V5_PATH,
        "research_v23_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v23_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v23_env",
    )

    required = [
        V13_MODEL_PATH,
        V21_MODEL_PATH,
        V22_MODEL_PATH,
        CORE_MODEL_PATH,
        ROUTER_MODEL_PATH,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing required model:\n  {path}")

    v13_bundle = joblib.load(V13_MODEL_PATH)
    v21_bundle = joblib.load(V21_MODEL_PATH)
    v22_bundle = joblib.load(V22_MODEL_PATH)
    core_bundle = joblib.load(CORE_MODEL_PATH)
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    v13_model = v13_bundle["model"]
    v21_model = v21_bundle["model"]
    v22_model = v22_bundle["model"]

    adaptive_features = list(v22_bundle["features"])
    adaptive_inv = int_to_action_mapping(v22_bundle)

    core_model = core_bundle["model"]
    core_features = list(core_bundle["features"])
    core_inv = int_to_action_mapping(core_bundle)

    # ============================================================
    # 1) Multi-seed new target skill
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        target_df = run_target_multiseed(
            args,
            seeds,
            v22,
            v20,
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

    target_df.to_csv(
        TARGET_OUT,
        index=False,
    )

    target_by_seed = (
        target_df.groupby("seed")
        .agg(
            n=("case", "size"),
            v21_resolution=("v21_resolved", "mean"),
            v22_resolution=("v22_resolved", "mean"),
            v21_replan_rate=(
                "v21_action",
                lambda x: np.mean(x == "REPLAN_ARM_TO_OBSERVED_OBJECT"),
            ),
            v22_replan_rate=(
                "v22_action",
                lambda x: np.mean(x == "REPLAN_ARM_TO_OBSERVED_OBJECT"),
            ),
        )
        .reset_index()
    )

    target_by_seed.to_csv(
        TARGET_SEED_OUT,
        index=False,
    )

    # ============================================================
    # 2) Multi-seed old skill retention
    # ============================================================
    p.connect(p.GUI if args.gui else p.DIRECT)

    try:
        old_df = run_old_fault_multiseed(
            args,
            seeds,
            v21,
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

    old_df.to_csv(
        OLD_OUT,
        index=False,
    )

    old_by_seed = (
        old_df.groupby(["policy", "eval_seed", "fault_type"])
        .agg(
            n=("episode", "size"),
            resolution_rate=("resolved_lightweight", "mean"),
            residual_llm_rate=("residual_llm_required", "mean"),
            outcome_memory_rate=("outcome_memory_used", "mean"),
            mean_steps=("steps", "mean"),
        )
        .reset_index()
    )

    old_by_seed.to_csv(
        OLD_SEED_OUT,
        index=False,
    )

    # ============================================================
    # 3) LLM skill-guide prompt ablation
    # ============================================================
    p.connect(p.DIRECT)

    try:
        llm_df = run_llm_prompt_ablation(
            args,
            v22,
            adaptive_features,
        )
    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    llm_df.to_csv(
        LLM_ABLATION_OUT,
        index=False,
    )

    # ============================================================
    # 4) Replay-shift inspection
    # ============================================================
    replay, changed_df, replay_agreement = inspect_replay_shift(
        args,
        v20,
        v21_model,
        v22_model,
        adaptive_features,
        adaptive_inv,
    )

    changed_df.to_csv(
        REPLAY_CHANGED_OUT,
        index=False,
    )

    replay_shift_summary = pd.DataFrame([{
        "replay_n": len(replay),
        "changed_predictions": len(changed_df),
        "unchanged_predictions": len(replay) - len(changed_df),
        "v21_v22_replay_agreement": replay_agreement,
    }])

    replay_shift_summary.to_csv(
        REPLAY_SHIFT_SUMMARY_OUT,
        index=False,
    )

    # ============================================================
    # 5) Aggregate summary + Wilson CIs
    # ============================================================
    n21, s21, r21, lo21, hi21 = summarize_binary(
        target_df,
        "v21_resolved",
    )
    n22, s22, r22, lo22, hi22 = summarize_binary(
        target_df,
        "v22_resolved",
    )

    v22_old = old_df[
        old_df["policy"].eq("V22")
    ].copy()

    nold, sold, rold, loold, hiold = summarize_binary(
        v22_old,
        "resolved_lightweight",
    )

    v22_jam = v22_old[
        v22_old["fault_type"].eq("TRANSIENT_ACTUATOR_JAM")
    ].copy()

    njam, sjam, rjam, lojam, hijam = summarize_binary(
        v22_jam,
        "resolved_lightweight",
    )

    nonsensor = v22_old[
        ~v22_old["fault_type"].eq("TRANSIENT_ACTUATOR_JAM")
    ].copy()

    nsens, ssens, rsens, losens, hisens = summarize_binary(
        nonsensor,
        "resolved_lightweight",
    )

    nol, sol, rol, lool, hiol = summarize_binary(
        llm_df,
        "ontology_correct",
    )
    nsk, ssk, rsk, losk, hisk = summarize_binary(
        llm_df,
        "skill_correct",
    )

    llm_summary = pd.DataFrame([
        {
            "condition": "ONTOLOGY_ONLY",
            "n": nol,
            "correct": sol,
            "correct_rate": rol,
            "ci95_low": lool,
            "ci95_high": hiol,
            "mean_latency_s": llm_df["ontology_latency_s"].mean(),
        },
        {
            "condition": "SKILL_GUIDE",
            "n": nsk,
            "correct": ssk,
            "correct_rate": rsk,
            "ci95_low": losk,
            "ci95_high": hisk,
            "mean_latency_s": llm_df["skill_latency_s"].mean(),
        },
    ])

    llm_summary.to_csv(
        LLM_ABLATION_SUMMARY_OUT,
        index=False,
    )

    summary = pd.DataFrame([{
        "n_seeds": len(seeds),
        "target_cases_total": len(target_df),

        "v21_new_target_resolution_rate": r21,
        "v21_new_target_ci95_low": lo21,
        "v21_new_target_ci95_high": hi21,

        "v22_new_target_resolution_rate": r22,
        "v22_new_target_ci95_low": lo22,
        "v22_new_target_ci95_high": hi22,

        "v22_old_fault_resolution_rate": rold,
        "v22_old_fault_ci95_low": loold,
        "v22_old_fault_ci95_high": hiold,

        "v22_prior_jam_resolution_rate": rjam,
        "v22_prior_jam_ci95_low": lojam,
        "v22_prior_jam_ci95_high": hijam,

        "v22_sensor_fault_resolution_rate": rsens,
        "v22_sensor_fault_ci95_low": losens,
        "v22_sensor_fault_ci95_high": hisens,

        "ontology_only_llm_correct_rate": rol,
        "skill_guide_llm_correct_rate": rsk,

        "replay_states": len(replay),
        "replay_changed_predictions": len(changed_df),
        "v21_v22_replay_agreement": replay_agreement,
    }])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    # ============================================================
    # Console report
    # ============================================================
    print()
    print("=" * 150)
    print("V23 RIGOROUS MULTI-SEED VALIDATION SUMMARY")
    print("=" * 150)
    print(summary.to_string(index=False))

    print()
    print("NEW TARGET-DISPLACEMENT SKILL BY SEED")
    print("-" * 150)
    print(target_by_seed.to_string(index=False))

    print()
    print("OLD-SKILL RETENTION BY SEED")
    print("-" * 150)
    print(old_by_seed.to_string(index=False))

    print()
    print("LLM RECOVERY-KNOWLEDGE ABLATION")
    print("-" * 150)
    print(llm_summary.to_string(index=False))

    print()
    print("REPLAY-SHIFT INSPECTION")
    print("-" * 150)
    print(replay_shift_summary.to_string(index=False))

    if len(changed_df):
        cols = [
            c for c in (
                ["replay_row_index", "v21_action", "v22_action"]
                + adaptive_features
            )
            if c in changed_df.columns
        ]
        print()
        print("CHANGED REPLAY STATES")
        print("-" * 150)
        print(changed_df[cols].to_string(index=False))
    else:
        print("No replay-state predictions changed.")

    print()
    print("INTERPRETATION GUIDE")
    print("-" * 150)
    print(
        "V23 is intentionally validation-focused. A strong result has: "
        "(1) stable V22 target-displacement success across seeds; "
        "(2) stable retention of the prior actuator-jam and sensor-failure skills; "
        "(3) higher correct recovery selection with the recovery skill guide than "
        "with ontology alone; and "
        "(4) only a very small, inspectable set of replay prediction changes. "
        "This supports robustness and localized continual learning rather than "
        "claiming success from one favorable random seed."
    )

    print()
    print("Saved:")
    print(f"  {TARGET_OUT}")
    print(f"  {OLD_OUT}")
    print(f"  {LLM_ABLATION_OUT}")
    print(f"  {REPLAY_CHANGED_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {TARGET_SEED_OUT}")
    print(f"  {OLD_SEED_OUT}")
    print(f"  {LLM_ABLATION_SUMMARY_OUT}")
    print(f"  {REPLAY_SHIFT_SUMMARY_OUT}")


if __name__ == "__main__":
    main()
