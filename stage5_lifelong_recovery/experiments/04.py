from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
MEMORY = STAGE4 / "data" / "episodic_memory.csv"
MOD_DP = STAGE5 / "data" / "experiment5A03_moderate_decision_points.csv"
STR_DP = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"

OUT_CSV = STAGE5 / "results" / "experiment5A04_shift_geometry_audit.csv"
OUT_JSON = STAGE5 / "results" / "experiment5A04_shift_geometry_audit_summary.json"

FEATURE_MAP = {
    "best3_p": "dp_local_best3_p",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

def weighted_knn(frozen, q):
    X = np.asarray(frozen["X_memory"], dtype=float)
    y = np.asarray(frozen["y_memory"])
    k = int(frozen["k"])
    d = np.sqrt(((X - q) ** 2).sum(axis=1))
    idx = np.argsort(d)[:min(k, len(d))]
    w = 1.0 / np.maximum(d[idx], 1e-9)
    keep_w = float(w[y[idx] == "KEEP"].sum())
    replan_w = float(w[y[idx] == "REPLAN"].sum())
    pred = "KEEP" if keep_w >= replan_w else "REPLAN"
    confidence = abs(keep_w - replan_w) / max(keep_w + replan_w, 1e-12)
    return pred, float(d[idx[0]]), float(np.mean(d[idx])), confidence

def main():
    for p in [MODEL, MEMORY, MOD_DP, STR_DP]:
        if not p.exists():
            raise FileNotFoundError(p)

    frozen = joblib.load(MODEL)
    memory = pd.read_csv(MEMORY)

    mod = pd.read_csv(MOD_DP)
    mod["regime"] = "moderate_0.13_0.17"
    strong = pd.read_csv(STR_DP)
    strong["regime"] = "strong_0.17_0.21"
    points = pd.concat([mod, strong], ignore_index=True)

    features = list(frozen["features"])
    scaler = frozen["scaler"]

    rows = []
    for _, r in points.iterrows():
        raw = np.array([float(r[FEATURE_MAP[f]]) for f in features], dtype=float).reshape(1, -1)
        q = scaler.transform(raw)[0]
        pred, d1, dk, conf = weighted_knn(frozen, q)
        rows.append({
            "regime": r["regime"],
            "memory_pred": pred,
            "nearest_memory_distance": d1,
            "mean_k5_distance": dk,
            "memory_vote_confidence": conf,
            **{f: float(r[FEATURE_MAP[f]]) for f in features},
        })

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    critical = memory[memory["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()

    regime_summary = {}
    for regime, sub in out.groupby("regime"):
        regime_summary[regime] = {
            "n": int(len(sub)),
            "nearest_distance_mean": float(sub["nearest_memory_distance"].mean()),
            "nearest_distance_median": float(sub["nearest_memory_distance"].median()),
            "nearest_distance_p95": float(sub["nearest_memory_distance"].quantile(.95)),
            "k5_distance_mean": float(sub["mean_k5_distance"].mean()),
            "vote_confidence_mean": float(sub["memory_vote_confidence"].mean()),
            "prediction_counts": {str(k): int(v) for k, v in sub["memory_pred"].value_counts().items()},
        }

    summary = {
        "experiment": "5A-04",
        "purpose": "Audit whether larger slip severity actually moves decision states away from frozen Stage 4 memory support.",
        "stage4_decision_critical_memory_rows": int(len(critical)),
        "frozen_features": features,
        "regimes": regime_summary,
        "status": "PASS_SHIFT_GEOMETRY_AUDIT",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 110)
    print("STAGE 5A-04: SHIFT-GEOMETRY AUDIT")
    print("=" * 110)
    print("No simulation rerun. No model changes.")
    print()
    for regime, s in regime_summary.items():
        print(regime)
        print(f"  n:                     {s['n']}")
        print(f"  nearest mean:          {s['nearest_distance_mean']:.4f}")
        print(f"  nearest median:        {s['nearest_distance_median']:.4f}")
        print(f"  nearest p95:           {s['nearest_distance_p95']:.4f}")
        print(f"  mean k=5 distance:     {s['k5_distance_mean']:.4f}")
        print(f"  mean vote confidence:  {s['vote_confidence_mean']:.4f}")
        print(f"  predictions:           {s['prediction_counts']}")
        print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_JSON)
    print()
    print("STATUS: PASS_SHIFT_GEOMETRY_AUDIT")

if __name__ == "__main__":
    main()
