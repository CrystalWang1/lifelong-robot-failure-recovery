r"""
experiments/open_world_selective_llm_pilot_v8.py

Open-world selective-LLM pilot.

The transition-trained XGBoost policy handles familiar failures. This pilot
creates several failure mechanisms absent from that training distribution and
tests selective escalation to a local LLM.

Novel mechanisms:
- LIDAR_DEGRADED
- RGBD_DEGRADED
- SENSOR_CONTRADICTION
- REPEATED_NO_PROGRESS

The LLM is called only for states flagged as out-of-distribution or showing a
sensor-health / no-progress anomaly. Validated LLM outputs are saved for possible
later distillation, but this script does not retrain the lightweight model.

Run:
py experiments\open_world_selective_llm_pilot_v8.py --familiar-n 30 --novel-n 20 --seed 9027
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p
import requests
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

V5_PATH = EXPERIMENTS_DIR / "emergent_failure_randomized_world_study_v5.py"
MODEL_PATH = MODELS_DIR / "emergent_v6_transition_xgb.joblib"
TRAIN_PATH = DATA_DIR / "emergent_v6_augmented_training.csv"

TEST_PATH = DATA_DIR / "open_world_v8_test_states.csv"
VALIDATED_PATH = DATA_DIR / "open_world_v8_validated_llm_teaching.csv"
SUMMARY_PATH = RESULTS_DIR / "open_world_v8_summary.csv"
PRED_PATH = RESULTS_DIR / "open_world_v8_predictions.csv"
BY_TYPE_PATH = RESULTS_DIR / "open_world_v8_by_novel_type.csv"

ACTIONS = [
    "REPLAN_BASE_PATH",
    "SEARCH_AND_REOBSERVE",
    "CORRECT_BASE_POSE",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "RETRY_MOTION",
]

NOVEL_TYPES = [
    "LIDAR_DEGRADED",
    "RGBD_DEGRADED",
    "SENSOR_CONTRADICTION",
    "REPEATED_NO_PROGRESS",
]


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
    ap.add_argument("--familiar-n", type=int, default=30)
    ap.add_argument("--novel-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=9027)
    ap.add_argument("--model", type=str, default="qwen3:8b")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--ood-contamination", type=float, default=0.05)
    return ap.parse_args()


def load_transition_model():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    features = bundle["features"]
    mapping = bundle["action_mapping"]
    inv = {int(v): k for k, v in mapping.items()}
    return model, features, inv


def fit_ood_detector(features, contamination):
    train = pd.read_csv(TRAIN_PATH)
    X = train[features].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    scaler = StandardScaler()
    Z = scaler.fit_transform(X)

    detector = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=2027,
    )
    detector.fit(Z)
    return scaler, detector


def xgb_predict(model, features, inv, state):
    X = pd.DataFrame([[state[f] for f in features]], columns=features).astype(float)
    pred = int(model.predict(X)[0])
    return inv[pred]


def ood_score(scaler, detector, features, state):
    X = pd.DataFrame([[state[f] for f in features]], columns=features).astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    Z = scaler.transform(X)
    pred = int(detector.predict(Z)[0])
    score = float(detector.decision_function(Z)[0])
    return int(pred == -1), score


def health_anomaly(state):
    lidar_bad = float(state["lidar_confidence"]) < 0.20

    rgbd_bad = (
        float(state["valid_depth_fraction"]) < 0.20
        or float(state["perception_confidence"]) < 0.25
    )

    contradiction = (
        int(state["lidar_est_traversable"]) == 1
        and (
            float(state["front_min_clearance_m"]) < 0.35
            or float(state["front_blockage_fraction"]) > 0.70
        )
    )

    repeated_no_progress = int(state.get("no_progress_count", 0)) >= 2

    reasons = []
    if lidar_bad:
        reasons.append("LOW_LIDAR_CONFIDENCE")
    if rgbd_bad:
        reasons.append("LOW_RGBD_CONFIDENCE")
    if contradiction:
        reasons.append("SENSOR_CONTRADICTION")
    if repeated_no_progress:
        reasons.append("REPEATED_NO_PROGRESS")

    return int(bool(reasons)), "|".join(reasons)


def make_novel_state(base_state, novel_type, rng):
    s = dict(base_state)
    s["novel_type"] = novel_type
    s["no_progress_count"] = 0
    s["last_action"] = ""
    s["last_action_changed_state"] = 1

    expected = "SEARCH_AND_REOBSERVE"
    admissible = {"SEARCH_AND_REOBSERVE"}

    if novel_type == "LIDAR_DEGRADED":
        s["lidar_confidence"] = float(rng.uniform(0.02, 0.12))
        s["front_min_clearance_m"] = float(rng.uniform(0.25, 2.5))
        s["front_blockage_fraction"] = float(rng.uniform(0.0, 1.0))
        s["lidar_best_margin_m"] = float(rng.uniform(0.0, 1.8))

    elif novel_type == "RGBD_DEGRADED":
        s["valid_depth_fraction"] = float(rng.uniform(0.00, 0.12))
        s["perception_confidence"] = float(rng.uniform(0.02, 0.18))
        s["visibility_fraction"] = float(rng.uniform(0.00, 0.30))
        s["movement_known"] = 0
        s["shift_measurement_available"] = 0

    elif novel_type == "SENSOR_CONTRADICTION":
        s["lidar_est_traversable"] = 1
        s["front_min_clearance_m"] = float(rng.uniform(0.15, 0.30))
        s["front_blockage_fraction"] = float(rng.uniform(0.80, 1.00))
        s["lidar_confidence"] = float(rng.uniform(0.65, 0.95))

    elif novel_type == "REPEATED_NO_PROGRESS":
        s["no_progress_count"] = int(rng.integers(2, 5))
        s["last_action"] = str(s.get("oracle_action", "RETRY_MOTION"))
        s["last_action_changed_state"] = 0

    else:
        raise ValueError(novel_type)

    return s, expected, admissible


def extract_action(text):
    upper = text.upper()
    m = re.search(r'"action"\s*:\s*"([A-Z_]+)"', upper)
    if m and m.group(1) in ACTIONS:
        return m.group(1)

    found = [a for a in ACTIONS if a in upper]
    if len(found) == 1:
        return found[0]
    return None


def ask_llm(state, model_name, timeout):
    shift_text = (
        f"{float(state['estimated_shift_m_filled']):.3f} m"
        if int(state["shift_measurement_available"]) == 1
        else "unavailable"
    )

    prompt = f"""
You are the exception-recovery supervisor for a mobile manipulator.

Choose ONE immediate action:
- REPLAN_BASE_PATH
- SEARCH_AND_REOBSERVE
- CORRECT_BASE_POSE
- REPLAN_ARM_TO_OBSERVED_OBJECT
- RETRY_ARM_IK
- RETRY_MOTION

This state may be outside the normal learned controller's training distribution.
Pay special attention to degraded sensors, contradictory evidence, and repeated
actions that are not changing the state. Do not blindly repeat a recovery when
the evidence is unreliable.

LiDAR/navigation:
- front minimum clearance: {float(state['front_min_clearance_m']):.3f} m
- front blockage fraction: {float(state['front_blockage_fraction']):.3f}
- best heading: {float(state['lidar_best_heading_deg']):.1f} deg
- heading span: {float(state['lidar_heading_span_deg']):.1f} deg
- best margin: {float(state['lidar_best_margin_m']):.3f} m
- LiDAR confidence: {float(state['lidar_confidence']):.3f}
- traversability estimator: {int(state['lidar_est_traversable'])}

RGB-D:
- target detected: {int(state['object_detected'])}
- target visibility: {float(state['visibility_fraction']):.3f}
- valid depth fraction: {float(state['valid_depth_fraction']):.3f}
- perception confidence: {float(state['perception_confidence']):.3f}
- movement known: {int(state['movement_known'])}
- estimated target displacement: {shift_text}

Robot/execution:
- observed base pose error: {float(state['observed_base_error_m']):.3f} m
- IK failed: {int(state['ik_failed'])}
- previous action: {state.get('last_action') or 'none'}
- consecutive no-progress attempts: {int(state.get('no_progress_count', 0))}
- previous action changed sensed state: {int(state.get('last_action_changed_state', 1))}

Principles:
- If evidence is contradictory or sensor quality is too poor to safely commit,
  gather a new observation rather than trusting a bad estimate.
- If the same recovery has repeatedly produced no state change, do not blindly
  repeat it; gather new information before selecting another recovery.
- Prefer a safe information-gathering action when the cause is genuinely unclear.

Return ONLY compact JSON:
{{"action":"ACTION_NAME","reason":"brief reason"}}
""".strip()

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }

    t0 = time.perf_counter()
    r = requests.post(
        "http://localhost:11434/api/chat",
        json=payload,
        timeout=timeout,
    )
    r.raise_for_status()

    elapsed = time.perf_counter() - t0
    text = r.json().get("message", {}).get("content", "").strip()
    return extract_action(text), text, elapsed


def main():
    args = parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model:\n  {MODEL_PATH}")
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Missing training data:\n  {TRAIN_PATH}")

    v5 = load_module(V5_PATH, "open_world_v8_v5")
    v3 = load_module(v5.V3_PATH, "open_world_v8_v3")
    env = load_module(v3.ENV_PATH, "open_world_v8_env")

    model, features, inv = load_transition_model()
    scaler, detector = fit_ood_detector(features, args.ood_contamination)
    rng = np.random.default_rng(args.seed)

    total_needed = args.familiar_n + args.novel_n
    specs = v5.sample_specs(max(total_needed * 2, 100), args.seed)
    base_states = []

    p.connect(p.DIRECT)
    try:
        for spec in specs:
            world, _ = v5.build_randomized_world(v3, env, spec)
            s = dict(v3.sense(env, world))
            s["oracle_action"] = v5.oracle_action(s)
            s["object_detected"] = int(s["object_detected"])
            s["movement_known"] = int(s["movement_known"])
            s["lidar_est_traversable"] = int(s["lidar_est_traversable"])
            base_states.append(s)

            if len(base_states) >= total_needed:
                break
    finally:
        p.disconnect()

    if len(base_states) < total_needed:
        raise RuntimeError(
            f"Could only generate {len(base_states)} base states; need {total_needed}."
        )

    rows = []

    for i in range(args.familiar_n):
        s = dict(base_states[i])
        s["case_type"] = "FAMILIAR"
        s["novel_type"] = ""
        s["no_progress_count"] = 0
        s["last_action"] = ""
        s["last_action_changed_state"] = 1
        s["expected_action"] = s["oracle_action"]
        s["admissible_actions"] = s["oracle_action"]
        rows.append(s)

    novel_base = base_states[args.familiar_n:args.familiar_n + args.novel_n]

    for j, base in enumerate(novel_base):
        novel_type = NOVEL_TYPES[j % len(NOVEL_TYPES)]
        s, expected, admissible = make_novel_state(base, novel_type, rng)
        s["case_type"] = "OPEN_WORLD"
        s["expected_action"] = expected
        s["admissible_actions"] = "|".join(sorted(admissible))
        rows.append(s)

    test = pd.DataFrame(rows).sample(
        frac=1.0,
        random_state=args.seed,
    ).reset_index(drop=True)

    test.to_csv(TEST_PATH, index=False)

    pred_rows = []
    validated_rows = []

    print()
    print("=" * 132)
    print("OPEN-WORLD SELECTIVE-LLM PILOT V8")
    print("=" * 132)
    print(
        f"familiar={args.familiar_n} | open_world={args.novel_n} | "
        f"seed={args.seed} | model={args.model}"
    )

    for idx, row in test.iterrows():
        s = row.to_dict()

        light_action = xgb_predict(model, features, inv, s)
        is_ood, score = ood_score(scaler, detector, features, s)
        has_health_anomaly, health_reason = health_anomaly(s)

        escalate = int(is_ood == 1 or has_health_anomaly == 1)

        llm_action = ""
        llm_latency = np.nan
        llm_error = ""

        selected_action = light_action
        selected_source = "LIGHTWEIGHT"

        if escalate:
            try:
                action, raw, latency = ask_llm(
                    s,
                    args.model,
                    args.timeout,
                )
                llm_action = action or ""
                llm_latency = latency

                if action in ACTIONS:
                    selected_action = action
                    selected_source = "LLM"
                else:
                    selected_source = "LIGHTWEIGHT_FALLBACK"

            except Exception as ex:
                llm_error = f"{type(ex).__name__}: {ex}"
                selected_source = "LIGHTWEIGHT_FALLBACK"

        allowed = set(str(s["admissible_actions"]).split("|"))

        light_ok = int(light_action in allowed)
        selected_ok = int(selected_action in allowed)
        llm_ok = int(llm_action in allowed) if llm_action else np.nan

        pred_rows.append({
            "case_id": idx + 1,
            "case_type": s["case_type"],
            "novel_type": s["novel_type"],
            "expected_action": s["expected_action"],
            "admissible_actions": s["admissible_actions"],
            "lightweight_action": light_action,
            "lightweight_admissible": light_ok,
            "ood_flag": is_ood,
            "ood_score": score,
            "health_anomaly": has_health_anomaly,
            "health_reason": health_reason,
            "escalated": escalate,
            "llm_action": llm_action,
            "llm_admissible": llm_ok,
            "llm_latency_s": llm_latency,
            "selected_source": selected_source,
            "selected_action": selected_action,
            "selected_admissible": selected_ok,
            "llm_error": llm_error,
        })

        if escalate and llm_action and llm_action in allowed:
            teaching = {
                "case_id": idx + 1,
                "case_type": s["case_type"],
                "novel_type": s["novel_type"],
                "validated_action": llm_action,
                "llm_latency_s": llm_latency,
            }
            for f in features:
                teaching[f] = s[f]
            validated_rows.append(teaching)

        print(
            f"[{idx+1:>3}/{len(test)}] "
            f"{s['case_type']:<10} "
            f"{str(s['novel_type']):<23} | "
            f"OOD={is_ood} health={has_health_anomaly} esc={escalate} | "
            f"XGB={light_action:<30} ok={light_ok} | "
            f"LLM={str(llm_action):<30} | "
            f"selected={selected_action:<30} ok={selected_ok}"
        )

    pred = pd.DataFrame(pred_rows)
    pred.to_csv(PRED_PATH, index=False)

    validated = pd.DataFrame(validated_rows)
    validated.to_csv(VALIDATED_PATH, index=False)

    summary_rows = []

    for case_type, d in pred.groupby("case_type"):
        escalated = d[d["escalated"] == 1]
        summary_rows.append({
            "case_type": case_type,
            "n": len(d),
            "lightweight_admissible_rate": d["lightweight_admissible"].mean(),
            "selective_admissible_rate": d["selected_admissible"].mean(),
            "escalation_rate": d["escalated"].mean(),
            "llm_admissible_when_called": (
                escalated["llm_admissible"].dropna().mean()
                if len(escalated)
                else np.nan
            ),
            "mean_llm_latency_s": (
                escalated["llm_latency_s"].dropna().mean()
                if len(escalated)
                else np.nan
            ),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SUMMARY_PATH, index=False)

    novel = pred[pred["case_type"] == "OPEN_WORLD"]
    by_type_rows = []

    for novel_type, d in novel.groupby("novel_type"):
        escalated = d[d["escalated"] == 1]
        by_type_rows.append({
            "novel_type": novel_type,
            "n": len(d),
            "lightweight_admissible_rate": d["lightweight_admissible"].mean(),
            "selective_admissible_rate": d["selected_admissible"].mean(),
            "escalation_rate": d["escalated"].mean(),
            "llm_admissible_when_called": (
                escalated["llm_admissible"].dropna().mean()
                if len(escalated)
                else np.nan
            ),
        })

    by_type = pd.DataFrame(by_type_rows)
    by_type.to_csv(BY_TYPE_PATH, index=False)

    print()
    print("=" * 132)
    print("OPEN-WORLD V8 SUMMARY")
    print("=" * 132)

    for _, r in summary.iterrows():
        llm_rate = (
            f"{r['llm_admissible_when_called']*100:6.2f}%"
            if pd.notna(r["llm_admissible_when_called"])
            else "   n/a"
        )
        latency = (
            f"{r['mean_llm_latency_s']:.1f}s"
            if pd.notna(r["mean_llm_latency_s"])
            else "n/a"
        )

        print(
            f"{r['case_type']:<10} | "
            f"n={int(r['n']):>3} | "
            f"XGB_adm={r['lightweight_admissible_rate']*100:6.2f}% | "
            f"Selective_adm={r['selective_admissible_rate']*100:6.2f}% | "
            f"escalation={r['escalation_rate']*100:6.2f}% | "
            f"LLM_adm_called={llm_rate} | "
            f"LLM_latency={latency}"
        )

    print()
    print("OPEN-WORLD BY TYPE")
    print("-" * 132)
    print(by_type.to_string(index=False))

    print()
    print(
        "Validated LLM demonstrations retained for possible later distillation: "
        f"{len(validated)}"
    )

    print()
    print("Saved:")
    print(f"  {TEST_PATH}")
    print(f"  {VALIDATED_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {PRED_PATH}")
    print(f"  {BY_TYPE_PATH}")


if __name__ == "__main__":
    main()
