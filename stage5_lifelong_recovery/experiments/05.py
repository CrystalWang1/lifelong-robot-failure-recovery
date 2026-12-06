from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"
MEM_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"

DP = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"
PAIRED = (
    STAGE5 / "_experiment5A03_strong_shift_stage2_clone"
    / "results" / "experiment15L_multiseed_paired_episodes.csv"
)

OUT_CSV = STAGE5 / "results" / "experiment5A05_observation_bias_calibration.csv"
OUT_EP = STAGE5 / "results" / "experiment5A05_observation_bias_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5A05_selected_observation_shift.json"

# Frozen before outcomes are evaluated.
BIAS_CANDIDATES_M = [0.02, 0.04, 0.06]

MIN_ORACLE = 0.80
MIN_STAGE4 = 0.50
MIN_HEADROOM_PP = 5.0

RAW = {
    "best3_p": "local.best3.p",
    "last_action_changed_state": "local.s2.last_action_changed_state",
    "state_change_magnitude": "local.s2.state_change_magnitude",
    "ik_failed": "local.s2.ik_failed",
    "estimated_shift_m_filled": "local.s2.estimated_shift_m_filled",
}

GATE_COLS = {
    "best3_p": "dp_local_best3_p",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}


def stage4_predict(model, raw_feature_matrix):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], dtype=float)
    ymem = np.asarray(model["y_memory"])
    k = int(model["k"])

    Z = scaler.transform(raw_feature_matrix)
    preds = []

    for q in Z:
        d = np.sqrt(((Xmem - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[: min(k, len(d))]
        w = 1.0 / np.maximum(d[idx], 1e-9)

        keep_w = float(w[ymem[idx] == "KEEP"].sum())
        replan_w = float(w[ymem[idx] == "REPLAN"].sum())

        if np.isclose(keep_w, replan_w):
            preds.append("TIE")
        else:
            preds.append("KEEP" if keep_w > replan_w else "REPLAN")

    return np.asarray(preds, dtype=object)


def stage3_predict(model, features_df):
    pipe = model["pipeline"]
    threshold = float(model["decision_threshold"])
    p = pipe.predict_proba(features_df)[:, 1]
    return np.where(p >= threshold, "REPLAN", "KEEP"), p


def policy_success(choice, keep_success, replan_success, fallback=None):
    out = np.zeros(len(choice), dtype=int)

    for i, c in enumerate(choice):
        if c == "KEEP":
            out[i] = keep_success[i]
        elif c == "REPLAN":
            out[i] = replan_success[i]
        elif fallback is not None:
            out[i] = replan_success[i] if fallback[i] == "REPLAN" else keep_success[i]
        else:
            raise RuntimeError("TIE encountered with no fallback.")

    return out


def main():
    for p in [GATE_MODEL, MEM_MODEL, DP, PAIRED]:
        if not p.exists():
            raise FileNotFoundError(p)

    gate = joblib.load(GATE_MODEL)
    mem = joblib.load(MEM_MODEL)

    dp = pd.read_csv(DP).copy()
    paired = pd.read_csv(PAIRED).copy()

    # Strict one-to-one development join.
    dp["__seed"] = dp["local.seed"].astype(str)
    dp["__f1"] = dp["local.triple[0]"].astype(str)
    dp["__f2"] = dp["local.triple[1]"].astype(str)
    dp["__f3"] = dp["local.triple[2]"].astype(str)

    paired["__seed"] = paired["seed"].astype(str)
    paired["__f1"] = paired["failure1"].astype(str)
    paired["__f2"] = paired["failure2"].astype(str)
    paired["__f3"] = paired["failure3"].astype(str)

    keys = ["__seed", "__f1", "__f2", "__f3"]

    if dp.duplicated(keys).any() or paired.duplicated(keys).any():
        raise RuntimeError("Development join keys are not one-to-one.")

    merged = dp.merge(
        paired[keys + ["15J_success", "15K_v2_success"]],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    matched = int((merged["_merge"] == "both").sum())
    if len(merged) != 180 or matched != 180:
        raise RuntimeError(
            f"Expected 180 matched development episodes; got "
            f"{len(merged)} rows and {matched} matches."
        )

    keep = pd.to_numeric(merged["15J_success"]).astype(int).to_numpy()
    replan = pd.to_numeric(merged["15K_v2_success"]).astype(int).to_numpy()
    oracle = np.maximum(keep, replan)
    oracle_rate = float(oracle.mean())

    mem_features = list(mem["features"])
    expected_features = [
        "best3_p",
        "last_action_changed_state",
        "state_change_magnitude",
        "ik_failed",
        "estimated_shift_m_filled",
    ]
    if mem_features != expected_features:
        print("Frozen Stage4 feature order:", mem_features)

    def raw_matrix(df):
        return np.column_stack([
            pd.to_numeric(df[RAW[f]], errors="raise").astype(float).to_numpy()
            for f in mem_features
        ])

    def gate_df(df):
        cols = list(gate["features"])
        out = pd.DataFrame(index=df.index)

        for short, col in GATE_COLS.items():
            out[col] = pd.to_numeric(df[RAW[short]], errors="raise").astype(float)

        return out[cols]

    # Baseline integrity check on the unperturbed strong-shift development set.
    base_gate_choice, _ = stage3_predict(gate, gate_df(merged))
    base_mem_choice = stage4_predict(mem, raw_matrix(merged))

    base_gate_success = policy_success(base_gate_choice, keep, replan)
    base_mem_success = policy_success(
        base_mem_choice, keep, replan, fallback=base_gate_choice
    )

    gate_rate = float(base_gate_success.mean())
    mem_rate = float(base_mem_success.mean())

    print("=" * 116)
    print("STAGE 5A-05: DEVELOPMENT-ONLY OBSERVATION-BIAS CALIBRATION")
    print("=" * 116)
    print("Base physical regime: strong shift 0.17-0.21 m")
    print("Perturbation: systematic underestimation of observed estimated_shift_m_filled")
    print("True paired outcomes: unchanged")
    print("Simulation rerun: NO")
    print("Final Stage 5 seeds used: NO")
    print()
    print(f"Integrity check — Stage3: {gate_rate:.3f} (expected about 0.833)")
    print(f"Integrity check — Stage4: {mem_rate:.3f} (expected about 0.917)")
    print(f"Integrity check — Oracle: {oracle_rate:.3f} (expected about 0.917)")
    print()

    if abs(gate_rate - 0.8333333333) > 0.02:
        raise RuntimeError("Stage3 integrity check failed.")

    if abs(mem_rate - 0.9166666667) > 0.02:
        raise RuntimeError("Stage4 integrity check failed.")

    if abs(oracle_rate - 0.9166666667) > 0.02:
        raise RuntimeError("Oracle integrity check failed.")

    rows = []
    ep_rows = []

    for bias in BIAS_CANDIDATES_M:
        pert = merged.copy()

        original = pd.to_numeric(
            pert[RAW["estimated_shift_m_filled"]],
            errors="raise",
        ).astype(float)

        # Sensor-calibration drift:
        # the true physical episode is unchanged, but the robot observes
        # a displacement smaller than reality.
        observed = np.maximum(0.0, original.to_numpy() - bias)
        pert[RAW["estimated_shift_m_filled"]] = observed

        gchoice, gprob = stage3_predict(gate, gate_df(pert))
        mchoice = stage4_predict(mem, raw_matrix(pert))

        gsucc = policy_success(gchoice, keep, replan)
        msucc = policy_success(
            mchoice, keep, replan, fallback=gchoice
        )

        s3 = float(gsucc.mean())
        s4 = float(msucc.mean())
        headroom_pp = 100.0 * (oracle_rate - s4)

        qualifies = (
            oracle_rate >= MIN_ORACLE
            and s4 >= MIN_STAGE4
            and headroom_pp >= MIN_HEADROOM_PP
        )

        changed_mem = int(np.sum(mchoice != base_mem_choice))
        changed_gate = int(np.sum(gchoice != base_gate_choice))

        rows.append({
            "bias_m": bias,
            "bias_cm": bias * 100.0,
            "n": len(pert),
            "stage3_success": s3,
            "stage4_success": s4,
            "oracle_success": oracle_rate,
            "headroom_pp": headroom_pp,
            "stage3_decisions_changed_vs_unbiased": changed_gate,
            "stage4_decisions_changed_vs_unbiased": changed_mem,
            "qualifies": bool(qualifies),
        })

        for i in range(len(pert)):
            ep_rows.append({
                "bias_m": bias,
                "seed": merged["local.seed"].iloc[i],
                "failure1": merged["local.triple[0]"].iloc[i],
                "failure2": merged["local.triple[1]"].iloc[i],
                "failure3": merged["local.triple[2]"].iloc[i],
                "true_estimated_shift_feature": float(original.iloc[i]),
                "biased_observed_shift_feature": float(observed[i]),
                "stage3_choice": gchoice[i],
                "stage4_choice": mchoice[i],
                "keep_success": int(keep[i]),
                "replan_success": int(replan[i]),
                "stage3_success": int(gsucc[i]),
                "stage4_success": int(msucc[i]),
                "oracle_success": int(oracle[i]),
                "stage3_replan_probability": float(gprob[i]),
            })

    summary = pd.DataFrame(rows)
    detail = pd.DataFrame(ep_rows)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_CSV, index=False)
    detail.to_csv(OUT_EP, index=False)

    qualifying = summary[summary["qualifies"]].sort_values("bias_m")
    selected = (
        None
        if qualifying.empty
        else float(qualifying.iloc[0]["bias_m"])
    )

    manifest = {
        "experiment": "Stage5 5A-05 observation-bias development calibration",
        "base_physical_regime_m": [0.17, 0.21],
        "development_seed_bases": [5030027, 5130027, 5230027],
        "final_stage5_seeds_used": False,
        "perturbed_feature": "estimated_shift_m_filled",
        "perturbation": (
            "systematic underestimation: "
            "observed = max(0, original - bias)"
        ),
        "bias_candidates_m_frozen_before_evaluation": BIAS_CANDIDATES_M,
        "selection_rule": {
            "oracle_success_min": MIN_ORACLE,
            "stage4_success_min": MIN_STAGE4,
            "oracle_headroom_min_pp": MIN_HEADROOM_PP,
            "choose": "mildest qualifying bias",
        },
        "selected_bias_m": selected,
        "status": (
            "SELECTED_DEVELOPMENT_OBSERVATION_SHIFT"
            if selected is not None
            else "NO_OBSERVATION_BIAS_CANDIDATE_QUALIFIED"
        ),
    }

    OUT_JSON.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("CALIBRATION RESULTS")
    print("-" * 116)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_OBSERVATION_BIAS_CANDIDATE_QUALIFIED")
        print("Do not touch final Stage 5 seeds.")
        print(
            "Next: test a different observable shift family "
            "or failure interaction."
        )
    else:
        print(
            f"SELECTED DEVELOPMENT OBSERVATION SHIFT: "
            f"{selected:.2f} m underestimation"
        )
        print(
            "This is development calibration only; "
            "final Stage 5 seeds remain untouched."
        )
        print(
            "Next: freeze this deployment shift and design "
            "sequential factual-only memory updating."
        )

    print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_EP)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
