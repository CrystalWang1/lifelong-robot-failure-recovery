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

RESULTS_PATH = STAGE4 / "results" / "experiment04_retrieval_leave_one_out.csv"
SUMMARY_PATH = STAGE4 / "results" / "experiment04_retrieval_summary.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

K_VALUES = [1, 3, 5, 7, 11]

HARD_TRIPLE = (
    "TRANSIENT_ACTUATOR_JAM -> "
    "TRANSIENT_IK_FAILURE -> "
    "POST_GRASP_OBJECT_LOSS"
)

MIRROR_TRIPLE = (
    "TRANSIENT_IK_FAILURE -> "
    "TRANSIENT_ACTUATOR_JAM -> "
    "POST_GRASP_OBJECT_LOSS"
)


def normalize_label(v: str) -> str:
    t = str(v).strip().upper()
    if t in {"KEEP", "REPLAN", "EQUIVALENT", "BOTH_FAIL"}:
        return t
    raise ValueError(f"Unexpected oracle label: {v!r}")


def weighted_knn_predict(train_x, train_y, qx, k):
    d = np.sqrt(((train_x - qx) ** 2).sum(axis=1))
    order = np.argsort(d)
    take = order[: min(k, len(order))]

    # Inverse-distance vote. Exact matches receive very large finite weight.
    weights = 1.0 / np.maximum(d[take], 1e-9)

    keep_w = float(weights[np.array(train_y)[take] == "KEEP"].sum())
    replan_w = float(weights[np.array(train_y)[take] == "REPLAN"].sum())
    total = keep_w + replan_w

    if total <= 0 or np.isclose(keep_w, replan_w):
        pred = "ABSTAIN"
        conf = 0.0
    elif keep_w > replan_w:
        pred = "KEEP"
        conf = (keep_w - replan_w) / total
    else:
        pred = "REPLAN"
        conf = (replan_w - keep_w) / total

    neighbors = []
    for rank, idx in enumerate(take, start=1):
        neighbors.append({
            "rank": rank,
            "distance": float(d[idx]),
            "label": str(np.array(train_y)[idx]),
        })
    return pred, conf, neighbors


def exact_triple_predict(train_df, triple):
    sub = train_df[train_df["failure_sequence"] == triple]
    n = len(sub)
    if n == 0:
        return "ABSTAIN", 0.0, 0, 0, 0

    keep_n = int((sub["oracle_meta_decision"] == "KEEP").sum())
    replan_n = int((sub["oracle_meta_decision"] == "REPLAN").sum())

    if keep_n == replan_n:
        return "ABSTAIN", 0.0, n, keep_n, replan_n

    pred = "KEEP" if keep_n > replan_n else "REPLAN"
    conf = abs(keep_n - replan_n) / n
    return pred, conf, n, keep_n, replan_n


def eval_predictions(df, pred_col):
    valid = df[pred_col].isin(["KEEP", "REPLAN"])
    coverage = float(valid.mean())

    if valid.sum() == 0:
        return {
            "coverage": coverage,
            "accuracy_on_covered": None,
            "balanced_accuracy_on_covered": None,
            "n_covered": 0,
            "n_total": len(df),
        }

    y = df.loc[valid, "oracle_meta_decision"]
    p = df.loc[valid, pred_col]

    return {
        "coverage": coverage,
        "accuracy_on_covered": float(accuracy_score(y, p)),
        "balanced_accuracy_on_covered": float(balanced_accuracy_score(y, p)),
        "n_covered": int(valid.sum()),
        "n_total": int(len(df)),
        "confusion_keep_replan": confusion_matrix(
            y, p, labels=["KEEP", "REPLAN"]
        ).tolist(),
    }


def main():
    if not MEMORY_PATH.exists():
        raise FileNotFoundError(MEMORY_PATH)

    mem = pd.read_csv(MEMORY_PATH)

    if len(mem) != 300:
        raise RuntimeError(
            f"Expected 300 historical bootstrap memories, found {len(mem)}."
        )

    if not (pd.to_numeric(mem["memory_eligible"], errors="coerce") == 1).all():
        raise RuntimeError("All historical bootstrap rows must be memory_eligible=1.")

    mem["oracle_meta_decision"] = mem["oracle_meta_decision"].map(normalize_label)

    # Retrieval learning target: only episodes where KEEP and REPLAN differ.
    critical = mem[mem["oracle_meta_decision"].isin(["KEEP", "REPLAN"])].copy()
    critical = critical.reset_index(drop=True)

    if len(critical) != 112:
        raise RuntimeError(
            f"Expected 112 OOD decision-critical historical episodes, found {len(critical)}."
        )

    for c in FEATURES:
        critical[c] = pd.to_numeric(critical[c], errors="raise")

    rows = []

    # Leave-one-out diagnostic. This is DEVELOPMENT ONLY, not Stage 4 efficacy.
    for i in range(len(critical)):
        q = critical.iloc[i]
        train = critical.drop(index=i).reset_index(drop=True)

        # Exact ordered-failure-triple retrieval.
        epred, econf, en, eke, ere = exact_triple_predict(
            train, q["failure_sequence"]
        )

        # Fit scaling only on the current training fold.
        scaler = StandardScaler()
        train_x = scaler.fit_transform(train[FEATURES].to_numpy(float))
        qx = scaler.transform(
            q[FEATURES].to_numpy(float).reshape(1, -1)
        )[0]
        train_y = train["oracle_meta_decision"].to_numpy(str)

        rec = {
            "episode_id": q["episode_id"],
            "seed": int(q["seed"]),
            "failure_sequence": q["failure_sequence"],
            "oracle_meta_decision": q["oracle_meta_decision"],
            "exact_pred": epred,
            "exact_confidence": econf,
            "exact_same_triple_n": en,
            "exact_keep_n": eke,
            "exact_replan_n": ere,
        }

        knn_results = {}
        for k in K_VALUES:
            pred, conf, neighbors = weighted_knn_predict(
                train_x, train_y, qx, k
            )
            rec[f"knn{k}_pred"] = pred
            rec[f"knn{k}_confidence"] = conf
            knn_results[k] = (pred, conf, neighbors)

        # Pre-specified hybrid development rule:
        # use exact ordered-triple evidence only when at least 3 prior
        # decision-critical episodes exist and vote is not tied;
        # otherwise use 5-NN on the five frozen Stage 3 features.
        if en >= 3 and epred in {"KEEP", "REPLAN"}:
            rec["hybrid_pred"] = epred
            rec["hybrid_confidence"] = econf
            rec["hybrid_source"] = "EXACT_TRIPLE"
        else:
            rec["hybrid_pred"] = rec["knn5_pred"]
            rec["hybrid_confidence"] = rec["knn5_confidence"]
            rec["hybrid_source"] = "KNN5"

        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")

    methods = ["exact_pred"] + [f"knn{k}_pred" for k in K_VALUES] + ["hybrid_pred"]
    metrics = {m: eval_predictions(out, m) for m in methods}

    # Regime-specific diagnostics.
    regime_metrics = {}
    for name, triple in [
        ("hard_triple", HARD_TRIPLE),
        ("mirror_triple", MIRROR_TRIPLE),
    ]:
        sub = out[out["failure_sequence"] == triple].copy()
        regime_metrics[name] = {
            "failure_sequence": triple,
            "n": int(len(sub)),
            "oracle_counts": sub["oracle_meta_decision"].value_counts().to_dict(),
            "method_metrics": {
                m: eval_predictions(sub, m) for m in methods
            } if len(sub) else {},
        }

    # Best k by balanced accuracy on covered cases; this is only a
    # development diagnostic and MUST NOT be treated as final test selection.
    knn_rank = []
    for k in K_VALUES:
        met = metrics[f"knn{k}_pred"]
        knn_rank.append({
            "k": k,
            "balanced_accuracy": met["balanced_accuracy_on_covered"],
            "accuracy": met["accuracy_on_covered"],
            "coverage": met["coverage"],
        })
    knn_rank = sorted(
        knn_rank,
        key=lambda x: (
            -1 if x["balanced_accuracy"] is None else x["balanced_accuracy"],
            -1 if x["accuracy"] is None else x["accuracy"],
            x["coverage"],
        ),
        reverse=True,
    )

    summary = {
        "experiment": "04",
        "title": "Leave-one-out episodic retrieval development diagnostic",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "historical_memory_rows": int(len(mem)),
        "decision_critical_rows": int(len(critical)),
        "neutral_equivalent_rows_excluded_from_label_learning": int(
            (mem["oracle_meta_decision"] == "EQUIVALENT").sum()
        ),
        "both_fail_rows_excluded_from_label_learning": int(
            (mem["oracle_meta_decision"] == "BOTH_FAIL").sum()
        ),
        "retrieval_features": FEATURES,
        "methods": {
            "exact": "majority vote among prior decision-critical episodes with identical ordered failure sequence",
            "knn": "inverse-distance weighted kNN on the five frozen Stage 3 decision features; scaler fit within each leave-one-out fold",
            "hybrid": "exact ordered-triple vote if >=3 prior critical episodes and non-tied; otherwise weighted 5-NN",
        },
        "metrics": metrics,
        "regime_metrics": regime_metrics,
        "knn_development_ranking": knn_rank,
        "scientific_status": "DEVELOPMENT_ONLY",
        "interpretation_rule": (
            "Experiment 04 tests whether the historical memory contains retrievable decision signal. "
            "It is not a Stage 4 efficacy test because each query comes from the same historical "
            "Stage 3 OOD memory source. Final Stage 4 claims require fresh episodes."
        ),
        "next_experiment": (
            "Freeze one retrieval rule from Experiment 04, then prospectively test the frozen "
            "memory-augmented policy on fresh Stage 4 episodes with no memory leakage."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 04: EPISODIC RETRIEVAL DEVELOPMENT DIAGNOSTIC")
    print("=" * 100)
    print(f"Historical memory rows:       {len(mem)}")
    print(f"Decision-critical rows:       {len(critical)}")
    print(f"Equivalent rows excluded:     {(mem['oracle_meta_decision'] == 'EQUIVALENT').sum()}")
    print(f"Both-fail rows excluded:      {(mem['oracle_meta_decision'] == 'BOTH_FAIL').sum()}")
    print()
    print("Leave-one-out retrieval results:")
    for m in methods:
        met = metrics[m]
        acc = met["accuracy_on_covered"]
        bacc = met["balanced_accuracy_on_covered"]
        print(
            f"  {m:12s} "
            f"coverage={met['coverage']:.3f} "
            f"acc={acc if acc is not None else 'NA'} "
            f"bal_acc={bacc if bacc is not None else 'NA'}"
        )

    print()
    print("Hard OOD triple:")
    h = regime_metrics["hard_triple"]
    print(f"  n={h['n']} oracle={h['oracle_counts']}")
    for m in methods:
        if h["n"]:
            met = h["method_metrics"][m]
            print(
                f"  {m:12s} coverage={met['coverage']:.3f} "
                f"acc={met['accuracy_on_covered']}"
            )

    print()
    print("Mirror triple:")
    h = regime_metrics["mirror_triple"]
    print(f"  n={h['n']} oracle={h['oracle_counts']}")
    for m in methods:
        if h["n"]:
            met = h["method_metrics"][m]
            print(
                f"  {m:12s} coverage={met['coverage']:.3f} "
                f"acc={met['accuracy_on_covered']}"
            )

    print()
    print("kNN development ranking:")
    for rec in knn_rank:
        print(
            f"  k={rec['k']:2d} balanced_accuracy={rec['balanced_accuracy']} "
            f"accuracy={rec['accuracy']} coverage={rec['coverage']}"
        )

    print()
    print("Results:", RESULTS_PATH)
    print("Summary:", SUMMARY_PATH)
    print()
    print("STATUS: PASS_DEVELOPMENT_DIAGNOSTIC")
    print()
    print("IMPORTANT: no Stage 4 efficacy claim is made here.")
    print("Next: freeze a retrieval rule, then evaluate it prospectively on fresh episodes.")

if __name__ == "__main__":
    main()
