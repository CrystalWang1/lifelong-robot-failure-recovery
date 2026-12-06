from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

HIST = STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv"
OUT_CSV = STAGE4 / "results" / "experiment08A_observable_only_groupcv.csv"
OUT_JSON = STAGE4 / "results" / "experiment08A_observable_only_groupcv_summary.json"

FEATURES = [
    "dp_local_best3_p",
    "dp_local_s2_state_change_magnitude",
    "dp_local_s2_last_action_changed_state",
    "dp_local_s2_ik_failed",
    "dp_local_s2_estimated_shift_m_filled",
]

K_VALUES = [1, 3, 5, 7, 11]

def label_row(r):
    j = int(float(r["15J_success"]))
    k = int(float(r["15K_v2_success"]))
    if j == 1 and k == 0:
        return "KEEP"
    if j == 0 and k == 1:
        return "REPLAN"
    if j == 1 and k == 1:
        return "EQUIVALENT"
    return "BOTH_FAIL"

def knn(train_x, train_y, qx, k):
    d = np.sqrt(((train_x - qx) ** 2).sum(axis=1))
    idx = np.argsort(d)[:min(k, len(d))]
    w = 1.0 / np.maximum(d[idx], 1e-9)
    yy = np.asarray(train_y)
    kw = float(w[yy[idx] == "KEEP"].sum())
    rw = float(w[yy[idx] == "REPLAN"].sum())
    if np.isclose(kw, rw):
        return "ABSTAIN", 0.0, float(d[idx[0]])
    pred = "KEEP" if kw > rw else "REPLAN"
    conf = abs(kw-rw)/(kw+rw)
    return pred, conf, float(d[idx[0]])

def main():
    if not HIST.exists():
        raise FileNotFoundError(HIST)

    df = pd.read_csv(HIST)
    df["oracle_meta_decision"] = df.apply(label_row, axis=1)

    critical = df[df["oracle_meta_decision"].isin(["KEEP","REPLAN"])].copy()
    if len(critical) != 112:
        raise RuntimeError(f"Expected 112 decision-critical rows; found {len(critical)}")

    seed_bases = sorted(pd.to_numeric(critical["seed_base"], errors="raise").astype(int).unique())
    rows = []

    for heldout in seed_bases:
        train = critical[pd.to_numeric(critical["seed_base"]).astype(int) != heldout].copy()
        test = critical[pd.to_numeric(critical["seed_base"]).astype(int) == heldout].copy()

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(train[FEATURES].to_numpy(float))
        Xte = scaler.transform(test[FEATURES].to_numpy(float))
        ytr = train["oracle_meta_decision"].to_numpy(str)

        for pos, (_, r) in enumerate(test.iterrows()):
            rec = {
                "heldout_seed_base": heldout,
                "seed": int(r["seed"]),
                "failure_sequence": " -> ".join(
                    [str(r["failure1"]), str(r["failure2"]), str(r["failure3"])]
                ),
                "oracle_meta_decision": r["oracle_meta_decision"],
            }
            for k in K_VALUES:
                pred, conf, dist = knn(Xtr, ytr, Xte[pos], k)
                rec[f"k{k}_pred"] = pred
                rec[f"k{k}_confidence"] = conf
                rec[f"k{k}_nearest_distance"] = dist
            rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    overall = {}
    per_fold = {}
    for k in K_VALUES:
        col = f"k{k}_pred"
        valid = out[col].isin(["KEEP","REPLAN"])
        overall[k] = {
            "coverage": float(valid.mean()),
            "accuracy": float(accuracy_score(out.loc[valid,"oracle_meta_decision"], out.loc[valid,col])),
            "balanced_accuracy": float(balanced_accuracy_score(out.loc[valid,"oracle_meta_decision"], out.loc[valid,col])),
        }

        folds = {}
        for sb, g in out.groupby("heldout_seed_base"):
            v = g[col].isin(["KEEP","REPLAN"])
            folds[int(sb)] = {
                "n": int(len(g)),
                "accuracy": float(accuracy_score(g.loc[v,"oracle_meta_decision"], g.loc[v,col])),
                "coverage": float(v.mean()),
            }
        per_fold[k] = folds

    summary = {
        "experiment": "08A",
        "title": "Observable-only episodic retrieval with leave-one-seed-base-out validation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "critical_rows": len(critical),
        "seed_bases": seed_bases,
        "features": FEATURES,
        "explicitly_excluded_from_retrieval": [
            "failure1", "failure2", "failure3", "full ordered failure sequence",
            "future failure identity/order", "oracle outcome"
        ],
        "overall": overall,
        "per_fold": per_fold,
        "scientific_note": (
            "This audit corrects a leakage risk in Experiment 06/07: the full ordered failure "
            "sequence is experimental metadata and should not be assumed observable at the "
            "post-Step-1 decision point. This experiment evaluates retrieval using only the five "
            "frozen Stage 3 decision features."
        ),
        "status": "PASS_OBSERVABILITY_SAFE_DIAGNOSTIC",
    }
    OUT_JSON.write_text(
        json.dumps(
            summary,
            indent=2,
            default=lambda o: (
                int(o) if isinstance(o, np.integer)
                else float(o) if isinstance(o, np.floating)
                else bool(o) if isinstance(o, np.bool_)
                else str(o)
            ),
        ),
        encoding="utf-8",
    )

    print("="*104)
    print("STAGE 4 EXPERIMENT 08A: OBSERVABILITY-SAFE EPISODIC RETRIEVAL")
    print("="*104)
    print(f"Decision-critical rows: {len(critical)}")
    print(f"Held-out seed bases:    {seed_bases}")
    print()
    print("Retrieval uses ONLY the five frozen Stage 3 decision features.")
    print("Full ordered failure sequence is NOT used.")
    print()
    print("Leave-one-seed-base-out results:")
    for k in K_VALUES:
        m = overall[k]
        print(
            f"  k={k:2d} coverage={m['coverage']:.3f} "
            f"acc={m['accuracy']:.6f} bal_acc={m['balanced_accuracy']:.6f}"
        )
    print()
    print("Per-fold 5-NN:")
    for sb, rec in per_fold[5].items():
        print(f"  seed_base={sb} n={rec['n']:3d} acc={rec['accuracy']:.6f} coverage={rec['coverage']:.3f}")
    print()
    print("Results:", OUT_CSV)
    print("Summary:", OUT_JSON)
    print()
    print("STATUS: PASS_OBSERVABILITY_SAFE_DIAGNOSTIC")
    print()
    print("Do NOT treat Experiment 07B as the final Stage 4 efficacy result unless the")
    print("full ordered failure sequence is genuinely available to the controller at decision time.")

if __name__ == "__main__":
    main()
