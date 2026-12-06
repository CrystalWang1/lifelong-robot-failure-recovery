from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
MEMORY_PATH = STAGE4 / "data" / "episodic_memory.csv"

RESULTS_PATH = STAGE4 / "results" / "experiment05_leave_one_triple_out_retrieval.csv"
SUMMARY_PATH = STAGE4 / "results" / "experiment05_leave_one_triple_out_summary.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

K_VALUES = [1, 3, 5, 7, 11]

def weighted_knn_predict(train_x, train_y, qx, k):
    d = np.sqrt(((train_x - qx) ** 2).sum(axis=1))
    order = np.argsort(d)
    take = order[:min(k, len(order))]
    weights = 1.0 / np.maximum(d[take], 1e-9)

    yy = np.asarray(train_y)
    keep_w = float(weights[yy[take] == "KEEP"].sum())
    replan_w = float(weights[yy[take] == "REPLAN"].sum())
    total = keep_w + replan_w

    if total <= 0 or np.isclose(keep_w, replan_w):
        return "ABSTAIN", 0.0, float(d[take[0]]) if len(take) else None

    if replan_w > keep_w:
        pred = "REPLAN"
        conf = (replan_w - keep_w) / total
    else:
        pred = "KEEP"
        conf = (keep_w - replan_w) / total

    return pred, conf, float(d[take[0]])

def metrics(df, pred_col):
    valid = df[pred_col].isin(["KEEP", "REPLAN"])
    if valid.sum() == 0:
        return {
            "coverage": 0.0,
            "accuracy": None,
            "balanced_accuracy": None,
            "confusion_keep_replan": None,
        }
    y = df.loc[valid, "oracle_meta_decision"]
    p = df.loc[valid, pred_col]
    return {
        "coverage": float(valid.mean()),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "confusion_keep_replan": confusion_matrix(
            y, p, labels=["KEEP", "REPLAN"]
        ).tolist(),
    }

def main():
    mem = pd.read_csv(MEMORY_PATH)
    if len(mem) != 300:
        raise RuntimeError(f"Expected 300 historical memory rows, found {len(mem)}.")

    critical = mem[mem["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()
    critical = critical.reset_index(drop=True)

    if len(critical) != 112:
        raise RuntimeError(f"Expected 112 decision-critical rows, found {len(critical)}.")

    for c in FEATURES:
        critical[c] = pd.to_numeric(critical[c], errors="raise")

    triples = sorted(critical["failure_sequence"].unique())
    rows = []

    for heldout in triples:
        train = critical[critical["failure_sequence"] != heldout].copy()
        test = critical[critical["failure_sequence"] == heldout].copy()

        if len(test) == 0:
            continue

        scaler = StandardScaler()
        train_x = scaler.fit_transform(train[FEATURES].to_numpy(float))
        test_x = scaler.transform(test[FEATURES].to_numpy(float))
        train_y = train["oracle_meta_decision"].to_numpy(str)

        for pos, (_, q) in enumerate(test.iterrows()):
            rec = {
                "heldout_failure_sequence": heldout,
                "episode_id": q["episode_id"],
                "seed": int(q["seed"]),
                "oracle_meta_decision": q["oracle_meta_decision"],
                "n_train": len(train),
                "n_test_triple": len(test),
            }

            # Exact-triple retrieval is intentionally impossible here.
            rec["exact_pred"] = "ABSTAIN"
            rec["exact_confidence"] = 0.0

            for k in K_VALUES:
                pred, conf, nearest = weighted_knn_predict(
                    train_x, train_y, test_x[pos], k
                )
                rec[f"knn{k}_pred"] = pred
                rec[f"knn{k}_confidence"] = conf
                rec[f"knn{k}_nearest_distance"] = nearest

            # Pre-specified structural fallback: 5-NN only.
            rec["hybrid_pred"] = rec["knn5_pred"]
            rec["hybrid_confidence"] = rec["knn5_confidence"]
            rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")

    method_cols = ["exact_pred"] + [f"knn{k}_pred" for k in K_VALUES] + ["hybrid_pred"]
    overall = {m: metrics(out, m) for m in method_cols}

    by_triple = {}
    for triple, sub in out.groupby("heldout_failure_sequence"):
        by_triple[triple] = {
            "n": int(len(sub)),
            "oracle_counts": sub["oracle_meta_decision"].value_counts().to_dict(),
            "metrics": {m: metrics(sub, m) for m in method_cols},
        }

    ranking = []
    for k in K_VALUES:
        met = overall[f"knn{k}_pred"]
        ranking.append({
            "k": k,
            "accuracy": met["accuracy"],
            "balanced_accuracy": met["balanced_accuracy"],
            "coverage": met["coverage"],
        })
    ranking.sort(
        key=lambda x: (
            -1 if x["balanced_accuracy"] is None else x["balanced_accuracy"],
            -1 if x["accuracy"] is None else x["accuracy"],
        ),
        reverse=True,
    )

    summary = {
        "experiment": "05",
        "title": "Leave-one-ordered-failure-triple-out episodic retrieval",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "historical_rows": int(len(mem)),
        "decision_critical_rows": int(len(critical)),
        "n_failure_triples": int(len(triples)),
        "retrieval_features": FEATURES,
        "overall_metrics": overall,
        "by_heldout_triple": by_triple,
        "knn_ranking": ranking,
        "scientific_status": "STRUCTURAL_DEVELOPMENT_VALIDATION",
        "interpretation": (
            "Unlike Experiment 04, this test removes all memories with the query episode's "
            "ordered failure triple. Exact-triple memory therefore has zero coverage. "
            "Any kNN success must come from cross-triple similarity in the five frozen "
            "Stage 3 decision features rather than exact triple memorization."
        ),
        "next_rule": (
            "If one simple kNN setting remains robust across held-out triples, freeze it "
            "before generating any fresh Stage 4 prospective episodes."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 05: LEAVE-ONE-FAILURE-TRIPLE-OUT RETRIEVAL")
    print("=" * 100)
    print(f"Decision-critical episodes: {len(critical)}")
    print(f"Ordered failure triples:    {len(triples)}")
    print()
    print("Overall structural-generalization results:")
    for m in method_cols:
        met = overall[m]
        print(
            f"  {m:12s} coverage={met['coverage']:.3f} "
            f"acc={met['accuracy']} bal_acc={met['balanced_accuracy']}"
        )

    print()
    print("Per held-out triple (5-NN):")
    for triple in triples:
        rec = by_triple[triple]
        met = rec["metrics"]["knn5_pred"]
        print(
            f"  n={rec['n']:2d} acc={met['accuracy']} "
            f"oracle={rec['oracle_counts']}  {triple}"
        )

    print()
    print("kNN ranking:")
    for r in ranking:
        print(
            f"  k={r['k']:2d} bal_acc={r['balanced_accuracy']} "
            f"acc={r['accuracy']} coverage={r['coverage']}"
        )

    print()
    print("Results:", RESULTS_PATH)
    print("Summary:", SUMMARY_PATH)
    print()
    print("STATUS: PASS_STRUCTURAL_DIAGNOSTIC")
    print()
    print("Next: if the cross-triple result is robust, freeze the retrieval rule")
    print("before creating fresh Stage 4 prospective test episodes.")

if __name__ == "__main__":
    main()
