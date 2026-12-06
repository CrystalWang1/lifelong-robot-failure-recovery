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

# Persisted decision-point CSVs contain the ORIGINAL flattened snapshot names,
# not the later dp_local_* names used after Stage 3's merge/rename step.
RAW_FEATURE_MAP = {
    "best3_p": "local.best3.p",
    "last_action_changed_state": "local.s2.last_action_changed_state",
    "state_change_magnitude": "local.s2.state_change_magnitude",
    "ik_failed": "local.s2.ik_failed",
    "estimated_shift_m_filled": "local.s2.estimated_shift_m_filled",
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

    if np.isclose(keep_w, replan_w):
        pred = "TIE"
    else:
        pred = "KEEP" if keep_w > replan_w else "REPLAN"

    conf = abs(keep_w - replan_w) / max(keep_w + replan_w, 1e-12)
    return pred, float(d[idx[0]]), float(np.mean(d[idx])), conf

def audit_columns(df: pd.DataFrame, label: str, features):
    missing = [RAW_FEATURE_MAP[f] for f in features if RAW_FEATURE_MAP[f] not in df.columns]
    if missing:
        print(f"{label} is missing expected raw feature columns:")
        for c in missing:
            print("  ", c)

        print("\nAvailable columns containing likely feature terms:")
        terms = ["best3", "state_change", "ik_failed", "estimated_shift", "last_action"]
        for c in df.columns:
            lc = c.lower()
            if any(t in lc for t in terms):
                print("  ", c)

        raise RuntimeError("Raw decision-point feature mapping is incomplete.")

def main():
    for p in [MODEL, MEMORY, MOD_DP, STR_DP]:
        if not p.exists():
            raise FileNotFoundError(p)

    frozen = joblib.load(MODEL)
    memory = pd.read_csv(MEMORY)

    features = list(frozen["features"])
    scaler = frozen["scaler"]

    mod = pd.read_csv(MOD_DP).copy()
    strong = pd.read_csv(STR_DP).copy()

    audit_columns(mod, "Moderate decision points", features)
    audit_columns(strong, "Strong decision points", features)

    # Avoid DataFrame fragmentation warning by assigning after copy.
    mod = mod.assign(regime="moderate_0.13_0.17")
    strong = strong.assign(regime="strong_0.17_0.21")
    points = pd.concat([mod, strong], ignore_index=True)

    rows = []
    for _, r in points.iterrows():
        raw_vals = [float(r[RAW_FEATURE_MAP[f]]) for f in features]
        raw = np.array(raw_vals, dtype=float).reshape(1, -1)
        q = scaler.transform(raw)[0]

        pred, d1, dk, conf = weighted_knn(frozen, q)

        row = {
            "regime": r["regime"],
            "memory_pred": pred,
            "nearest_memory_distance": d1,
            "mean_k5_distance": dk,
            "memory_vote_confidence": conf,
        }

        for f, v in zip(features, raw_vals):
            row[f] = v

        # Analysis-only failure sequence if present.
        for src, dst in [
            ("local.triple[0]", "failure1"),
            ("local.triple[1]", "failure2"),
            ("local.triple[2]", "failure3"),
            ("local.seed", "seed"),
        ]:
            if src in r.index:
                row[dst] = r[src]

        rows.append(row)

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    regime_summary = {}
    for regime, sub in out.groupby("regime"):
        regime_summary[regime] = {
            "n": int(len(sub)),
            "nearest_distance_mean": float(sub["nearest_memory_distance"].mean()),
            "nearest_distance_median": float(sub["nearest_memory_distance"].median()),
            "nearest_distance_p95": float(sub["nearest_memory_distance"].quantile(.95)),
            "nearest_distance_max": float(sub["nearest_memory_distance"].max()),
            "k5_distance_mean": float(sub["mean_k5_distance"].mean()),
            "vote_confidence_mean": float(sub["memory_vote_confidence"].mean()),
            "prediction_counts": {
                str(k): int(v)
                for k, v in sub["memory_pred"].value_counts().items()
            },
        }

    critical = memory[
        memory["oracle_meta_decision"].isin(["KEEP", "REPLAN"])
    ].copy()

    feature_support = {}
    for f in features:
        x = pd.to_numeric(critical[f], errors="coerce")
        feature_support[f] = {
            "min": float(x.min()),
            "max": float(x.max()),
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
        }

    summary = {
        "experiment": "5A-04B",
        "purpose": (
            "Determine whether increasing post-grasp slip severity moves "
            "decision-time states away from the support of frozen Stage 4 memory."
        ),
        "stage4_decision_critical_memory_rows": int(len(critical)),
        "frozen_features": features,
        "raw_snapshot_feature_mapping": RAW_FEATURE_MAP,
        "regimes": regime_summary,
        "historical_feature_support": feature_support,
        "status": "PASS_SHIFT_GEOMETRY_AUDIT",
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 110)
    print("STAGE 5A-04B: SHIFT-GEOMETRY AUDIT")
    print("=" * 110)
    print("No simulation rerun.")
    print("No frozen model changes.")
    print("Raw snapshot feature names mapped successfully.")
    print()

    for regime, s in regime_summary.items():
        print(regime)
        print(f"  n:                     {s['n']}")
        print(f"  nearest mean:          {s['nearest_distance_mean']:.4f}")
        print(f"  nearest median:        {s['nearest_distance_median']:.4f}")
        print(f"  nearest p95:           {s['nearest_distance_p95']:.4f}")
        print(f"  nearest max:           {s['nearest_distance_max']:.4f}")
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
