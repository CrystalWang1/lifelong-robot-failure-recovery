#!/usr/bin/env python
"""
Stage 3 Experiment 15B — Decision-Information Boundary Analysis
===============================================================

Purpose
-------
Explain the single OOD failure mode found in Experiment 15A WITHOUT retraining
or tuning the frozen gate.

The 25 gate errors all occurred for:
    TRANSIENT_ACTUATOR_JAM -> TRANSIENT_IK_FAILURE -> POST_GRASP_OBJECT_LOSS

A closely related mirror-order triple:
    TRANSIENT_IK_FAILURE -> TRANSIENT_ACTUATOR_JAM -> POST_GRASP_OBJECT_LOSS

had the opposite optimal policy and zero gate errors.

This diagnostic compares the five frozen gate inputs, gate decisions, and any
available gate probability between these two triples. It asks whether the
decision-time representation contains enough information to distinguish them.

No model is trained.

Run
---
python experiments\\15B_decision_information_boundary.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experiment14G_true_ood_paired_with_gate.csv"
OUT = ROOT / "results"

BAD = (
    "TRANSIENT_ACTUATOR_JAM -> TRANSIENT_IK_FAILURE -> "
    "POST_GRASP_OBJECT_LOSS"
)
MIRROR = (
    "TRANSIENT_IK_FAILURE -> TRANSIENT_ACTUATOR_JAM -> "
    "POST_GRASP_OBJECT_LOSS"
)

FEATURES = [
    "dp_local_best3_p",
    "dp_local_s2_state_change_magnitude",
    "dp_local_s2_last_action_changed_state",
    "dp_local_s2_ik_failed",
    "dp_local_s2_estimated_shift_m_filled",
]

PROB_CANDIDATES = [
    "frozen_gate_probability",
    "gate_probability",
    "replan_probability",
    "p_replan",
]


def cohen_d(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(b, errors="coerce").dropna().to_numpy(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va = a.var(ddof=1)
    vb = b.var(ddof=1)
    pooled = np.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2))
    if pooled == 0:
        return 0.0 if np.isclose(a.mean(), b.mean()) else np.inf
    return (a.mean() - b.mean()) / pooled


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if not DATA.is_file():
        raise FileNotFoundError(DATA)

    df = pd.read_csv(DATA)

    req = ["failure1", "failure2", "failure3", "frozen_gate_choice"] + FEATURES
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    df["failure_triple"] = (
        df["failure1"].astype(str) + " -> " +
        df["failure2"].astype(str) + " -> " +
        df["failure3"].astype(str)
    )

    a = df[df["failure_triple"].eq(BAD)].copy()
    b = df[df["failure_triple"].eq(MIRROR)].copy()

    if len(a) != 25 or len(b) != 25:
        print(f"Warning: expected 25/25 rows, found {len(a)}/{len(b)}")

    prob_col = next((c for c in PROB_CANDIDATES if c in df.columns), None)

    rows = []
    for f in FEATURES:
        av = pd.to_numeric(a[f], errors="coerce")
        bv = pd.to_numeric(b[f], errors="coerce")
        rows.append({
            "feature": f,
            "bad_mean": av.mean(),
            "bad_sd": av.std(ddof=1),
            "bad_min": av.min(),
            "bad_max": av.max(),
            "mirror_mean": bv.mean(),
            "mirror_sd": bv.std(ddof=1),
            "mirror_min": bv.min(),
            "mirror_max": bv.max(),
            "cohen_d_bad_minus_mirror": cohen_d(av, bv),
            "range_overlap": not (
                av.max() < bv.min() or bv.max() < av.min()
            ),
        })

    feature_summary = pd.DataFrame(rows)

    choice_summary = pd.DataFrame([
        {
            "group": "OOD_error_triple",
            "failure_triple": BAD,
            "n": len(a),
            "keep_choice_n": int((a["frozen_gate_choice"].astype(str).str.upper().str.contains("KEEP")).sum()),
            "replan_choice_n": int((a["frozen_gate_choice"].astype(str).str.upper().str.contains("REPLAN")).sum()),
            "15J_success": pd.to_numeric(a["15J_success"], errors="coerce").mean(),
            "15K_v2_success": pd.to_numeric(a["15K_v2_success"], errors="coerce").mean(),
            "gate_success": pd.to_numeric(a["frozen_gate_success"], errors="coerce").mean(),
        },
        {
            "group": "mirror_order_triple",
            "failure_triple": MIRROR,
            "n": len(b),
            "keep_choice_n": int((b["frozen_gate_choice"].astype(str).str.upper().str.contains("KEEP")).sum()),
            "replan_choice_n": int((b["frozen_gate_choice"].astype(str).str.upper().str.contains("REPLAN")).sum()),
            "15J_success": pd.to_numeric(b["15J_success"], errors="coerce").mean(),
            "15K_v2_success": pd.to_numeric(b["15K_v2_success"], errors="coerce").mean(),
            "gate_success": pd.to_numeric(b["frozen_gate_success"], errors="coerce").mean(),
        }
    ])

    if prob_col:
        choice_summary["mean_replan_probability"] = [
            pd.to_numeric(a[prob_col], errors="coerce").mean(),
            pd.to_numeric(b[prob_col], errors="coerce").mean(),
        ]
        choice_summary["min_replan_probability"] = [
            pd.to_numeric(a[prob_col], errors="coerce").min(),
            pd.to_numeric(b[prob_col], errors="coerce").min(),
        ]
        choice_summary["max_replan_probability"] = [
            pd.to_numeric(a[prob_col], errors="coerce").max(),
            pd.to_numeric(b[prob_col], errors="coerce").max(),
        ]

    # Exact/rounded feature-pattern overlap diagnostic.
    comb = pd.concat([
        a.assign(_group="bad"),
        b.assign(_group="mirror")
    ], ignore_index=True)

    rounded = comb[FEATURES].copy()
    for c in rounded.columns:
        rounded[c] = pd.to_numeric(rounded[c], errors="coerce").round(6)

    comb["_feature_signature"] = rounded.astype(str).agg("|".join, axis=1)
    sig = (
        comb.groupby("_feature_signature")["_group"]
        .agg(lambda s: ",".join(sorted(set(s))))
        .reset_index(name="groups")
    )
    shared_signatures = sig[sig["groups"].eq("bad,mirror")]

    feature_summary_path = OUT / "experiment15B_feature_comparison.csv"
    choice_summary_path = OUT / "experiment15B_policy_choice_comparison.csv"
    rows_path = OUT / "experiment15B_two_third_position_triples.csv"
    json_path = OUT / "experiment15B_summary.json"

    feature_summary.to_csv(feature_summary_path, index=False)
    choice_summary.to_csv(choice_summary_path, index=False)

    keep_cols = [
        "failure_triple", "frozen_gate_choice",
        "15J_success", "15K_v2_success", "frozen_gate_success",
    ] + ([prob_col] if prob_col else []) + FEATURES
    comb[keep_cols + ["_group", "_feature_signature"]].to_csv(rows_path, index=False)

    summary = {
        "bad_triple": BAD,
        "mirror_triple": MIRROR,
        "bad_n": int(len(a)),
        "mirror_n": int(len(b)),
        "probability_column": prob_col,
        "shared_exact_rounded_6dp_feature_signatures": int(len(shared_signatures)),
        "bad_gate_keep_rate": float(
            a["frozen_gate_choice"].astype(str).str.upper().str.contains("KEEP").mean()
        ),
        "mirror_gate_keep_rate": float(
            b["frozen_gate_choice"].astype(str).str.upper().str.contains("KEEP").mean()
        ),
        "note": (
            "Diagnostic only. The object-loss disturbance is third in both triples, "
            "so its larger OOD slip occurs after the Stage 3 decision point."
        ),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 132)
    print("STAGE 3 — EXPERIMENT 15B: DECISION-INFORMATION BOUNDARY ANALYSIS")
    print("=" * 132)

    print("\nPOLICY / OUTCOME COMPARISON")
    print("-" * 132)
    print(choice_summary.to_string(index=False))

    print("\nFROZEN FIVE-FEATURE COMPARISON")
    print("-" * 132)
    print(feature_summary.to_string(index=False))

    print("\nREPRESENTATION OVERLAP")
    print("-" * 132)
    print(f"Shared exact feature signatures after rounding to 6 decimals: {len(shared_signatures)}")
    print(f"Probability column found: {prob_col}")

    print("\nMECHANISTIC INTERPRETATION")
    print("-" * 132)
    print(
        "In both compared triples, POST_GRASP_OBJECT_LOSS occurs third. "
        "Therefore the enlarged 0.09–0.13 m OOD slip has not yet occurred when "
        "the frozen Stage 3 gate makes its post-step-1 KEEP/REPLAN decision. "
        "If the gate produces the same decision for both triples despite opposite "
        "optimal policies, this identifies a decision-information boundary: "
        "future disturbance regime/order information is not adequately represented "
        "in the frozen five-feature decision state."
    )

    print("\nOUTPUTS")
    print("-" * 132)
    print(feature_summary_path)
    print(choice_summary_path)
    print(rows_path)
    print(json_path)

    print("\nIMPORTANT")
    print("-" * 132)
    print("Diagnostic only. Do NOT retrain or retune the frozen gate from this analysis.")


if __name__ == "__main__":
    main()
