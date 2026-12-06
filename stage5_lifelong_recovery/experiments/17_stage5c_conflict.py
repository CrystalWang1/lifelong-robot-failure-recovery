from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

PAIRED = STAGE5 / "data" / "experiment5B03_final_paired_with_stage3_gate.csv"
EPISODES = STAGE5 / "results" / "experiment5B03_final_bounded_memory_episodes.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

OUT_EP = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic_episodes.csv"
OUT_SUMMARY = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic_summary.csv"
OUT_JSON = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic.json"

FEATURES = [
    "best3_p",
    "last_action_changed_state",
    "state_change_magnitude",
    "ik_failed",
    "estimated_shift_m_filled",
]

DP_FEATURES = {
    "best3_p": "dp_local_best3_p",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MEMORY_BUDGET = 100


def safe_auc(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)

    mask = np.isfinite(score)
    y = y[mask]
    score = score[mask]

    if len(np.unique(y)) < 2:
        return np.nan

    pos = score[y == 1]
    neg = score[y == 0]

    wins = 0.0
    total = len(pos) * len(neg)

    for p in pos:
        wins += np.sum(p > neg)
        wins += 0.5 * np.sum(p == neg)

    return float(wins / total)


def stage4_vote_metrics(model, Xraw, fallback):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], dtype=float)
    ymem = np.asarray(model["y_memory"])
    k = int(model["k"])

    Z = scaler.transform(Xraw)

    pred = []
    confidence = []
    margin = []

    for i, q in enumerate(Z):
        d = np.sqrt(((Xmem - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[:min(k, len(d))]
        w = 1.0 / np.maximum(d[idx], 1e-9)

        keep_w = float(w[ymem[idx] == "KEEP"].sum())
        replan_w = float(w[ymem[idx] == "REPLAN"].sum())
        total = keep_w + replan_w

        conf = abs(keep_w - replan_w) / max(total, 1e-12)
        signed = (replan_w - keep_w) / max(total, 1e-12)

        if np.isclose(keep_w, replan_w):
            p = str(fallback[i])
        else:
            p = "KEEP" if keep_w > replan_w else "REPLAN"

        pred.append(p)
        confidence.append(conf)
        margin.append(signed)

    return (
        np.asarray(pred, dtype=object),
        np.asarray(confidence, dtype=float),
        np.asarray(margin, dtype=float),
        Z,
    )


def local_counts(q, X, actions, rewards, action):
    idx = np.flatnonzero(actions == action)

    if len(idx) == 0:
        return 0, 0, 0

    d = np.sqrt(((X[idx] - q) ** 2).sum(axis=1))
    local = d <= LOCAL_RADIUS

    if not np.any(local):
        return 0, 0, 0

    rr = rewards[idx][local]

    return (
        int(len(rr)),
        int(np.sum(rr == 0)),
        int(np.sum(rr == 1)),
    )


def consolidate(X, actions, rewards, timestamps):
    while len(X) > MEMORY_BUDGET:
        strata = [
            ("KEEP", 0),
            ("KEEP", 1),
            ("REPLAN", 0),
            ("REPLAN", 1),
        ]

        counts = {
            s: int(np.sum((actions == s[0]) & (rewards == s[1])))
            for s in strata
        }

        max_count = max(counts.values())
        largest = [s for s, c in counts.items() if c == max_count]

        candidates = []

        for a, r in largest:
            idx = np.flatnonzero((actions == a) & (rewards == r))
            if len(idx):
                candidates.append(idx[np.argmin(timestamps[idx])])

        evict = min(candidates, key=lambda i: timestamps[i])

        keep = np.ones(len(X), dtype=bool)
        keep[evict] = False

        X = X[keep]
        actions = actions[keep]
        rewards = rewards[keep]
        timestamps = timestamps[keep]

    return X, actions, rewards, timestamps


def main():
    for p in [PAIRED, EPISODES, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    paired = pd.read_csv(PAIRED).copy()
    ep = pd.read_csv(EPISODES).copy()

    if len(paired) != 600 or len(ep) != 600:
        raise RuntimeError("Expected 600 rows in Stage5B final stream.")

    Xraw = np.column_stack([
        pd.to_numeric(
            paired[DP_FEATURES[f]],
            errors="raise",
        ).astype(float).to_numpy()
        for f in FEATURES
    ])

    Xraw[:, 0] = np.clip(
        Xraw[:, 0] + BEST3_OFFSET,
        0.0,
        1.0,
    )

    gate = joblib.load(GATE_MODEL)

    gate_df = pd.DataFrame({
        "dp_local_best3_p": Xraw[:, 0],
        "dp_local_s2_last_action_changed_state": Xraw[:, 1],
        "dp_local_s2_state_change_magnitude": Xraw[:, 2],
        "dp_local_s2_ik_failed": Xraw[:, 3],
        "dp_local_s2_estimated_shift_m_filled": Xraw[:, 4],
    })

    gate_df = gate_df[list(gate["features"])]

    replan_prob = gate["pipeline"].predict_proba(gate_df)[:, 1]

    stage3_choice = np.where(
        replan_prob >= float(gate["decision_threshold"]),
        "REPLAN",
        "KEEP",
    )

    mem = joblib.load(STAGE4_MODEL)

    stage4_choice, stage4_conf, stage4_signed_margin, Z = stage4_vote_metrics(
        mem,
        Xraw,
        stage3_choice,
    )

    X = np.empty((0, len(FEATURES)), dtype=float)
    actions = np.array([], dtype=object)
    rewards = np.array([], dtype=int)
    timestamps = np.array([], dtype=int)

    rows = []

    for i in range(600):
        q = Z[i]

        base = str(stage4_choice[i])
        alt = "REPLAN" if base == "KEEP" else "KEEP"

        bn, bf, bs = local_counts(q, X, actions, rewards, base)
        an, af, ass = local_counts(q, X, actions, rewards, alt)

        bounded_success = int(ep["stage5B_bounded_success"].iloc[i])
        oracle_success = int(ep["oracle_success"].iloc[i])
        s4_success = int(ep["stage4_success"].iloc[i])
        su_success = int(ep["stage5A_unbounded_success"].iloc[i])

        rows.append({
            "episode_index": i + 1,
            "seed_base": ep["seed_base"].iloc[i],

            "recoverable_failure": int(
                bounded_success == 0 and oracle_success == 1
            ),
            "harmful_vs_stage4": int(
                bounded_success == 0 and s4_success == 1
            ),
            "unbounded_only_success": int(
                bounded_success == 0 and su_success == 1
            ),

            "stage3_replan_probability": float(replan_prob[i]),
            "stage3_uncertainty": float(
                1.0 - abs(2.0 * replan_prob[i] - 1.0)
            ),

            "stage4_vote_confidence": float(stage4_conf[i]),
            "stage4_vote_uncertainty": float(1.0 - stage4_conf[i]),
            "stage4_signed_replan_margin": float(stage4_signed_margin[i]),

            "stage3_stage4_disagree": int(
                stage3_choice[i] != stage4_choice[i]
            ),

            "baseline_local_n": bn,
            "baseline_local_failures": bf,
            "baseline_local_successes": bs,

            "alternate_local_n": an,
            "alternate_local_failures": af,
            "alternate_local_successes": ass,

            "local_total_support": bn + an,
            "local_action_support_imbalance": abs(bn - an),

            "baseline_failure_fraction": (
                bf / bn if bn > 0 else np.nan
            ),
            "alternate_failure_fraction": (
                af / an if an > 0 else np.nan
            ),

            "memory_rows_pre_decision": len(X),
        })

        choice = str(ep["stage5B_bounded_choice"].iloc[i])

        X = np.vstack([X, q.reshape(1, -1)])
        actions = np.append(actions, choice)
        rewards = np.append(rewards, bounded_success)
        timestamps = np.append(timestamps, i + 1)

        X, actions, rewards, timestamps = consolidate(
            X, actions, rewards, timestamps
        )

    out = pd.DataFrame(rows)

    # Higher score = more uncertain / more likely insufficient.
    out["score_stage3_uncertainty"] = out["stage3_uncertainty"]
    out["score_stage4_vote_uncertainty"] = out["stage4_vote_uncertainty"]
    out["score_stage3_stage4_disagree"] = out["stage3_stage4_disagree"].astype(float)

    out["score_low_total_local_support"] = (
        1.0 / (1.0 + out["local_total_support"].astype(float))
    )

    out["score_local_action_imbalance"] = (
        out["local_action_support_imbalance"].astype(float)
    )

    out["score_baseline_failure_fraction"] = (
        out["baseline_failure_fraction"].fillna(0.0)
    )

    out["score_local_conflict"] = np.where(
        out["baseline_local_n"] > 0,
        np.minimum(
            out["baseline_local_failures"],
            out["baseline_local_successes"],
        ) / np.maximum(out["baseline_local_n"], 1),
        0.0,
    )

    scores = [
        "score_stage3_uncertainty",
        "score_stage4_vote_uncertainty",
        "score_stage3_stage4_disagree",
        "score_low_total_local_support",
        "score_local_action_imbalance",
        "score_baseline_failure_fraction",
        "score_local_conflict",
    ]

    targets = [
        "recoverable_failure",
        "harmful_vs_stage4",
        "unbounded_only_success",
    ]

    rows_summary = []

    for target in targets:
        for score in scores:
            rows_summary.append({
                "target": target,
                "score": score,
                "auc_higher_means_more_insufficient": safe_auc(
                    out[target],
                    out[score],
                ),
                "target_n": int(out[target].sum()),
                "mean_target": float(
                    out.loc[out[target] == 1, score].mean()
                ),
                "mean_nontarget": float(
                    out.loc[out[target] == 0, score].mean()
                ),
            })

    summary_df = pd.DataFrame(rows_summary)

    best = (
        summary_df[
            summary_df["target"] == "recoverable_failure"
        ]
        .sort_values(
            "auc_higher_means_more_insufficient",
            ascending=False,
        )
        .iloc[0]
    )

    manifest = {
        "experiment": (
            "Stage5 5C-02 decision-conflict / uncertainty diagnostic"
        ),
        "source": (
            "Completed Stage5B final stream reused as Stage5C development data."
        ),
        "new_prospective_seeds_used": False,
        "n_episodes": 600,
        "recoverable_failures": int(
            out["recoverable_failure"].sum()
        ),
        "best_score": {
            "name": str(best["score"]),
            "auc": float(
                best["auc_higher_means_more_insufficient"]
            ),
        },
        "decision_rule": {
            "if_best_auc_ge_0_70": (
                "Proceed to development-only threshold calibration."
            ),
            "if_best_auc_0_60_to_0_70": (
                "Try a small frozen combination of top signals."
            ),
            "if_best_auc_lt_0_60": (
                "Observable uncertainty remains weak; move to explicit "
                "abstention based on repeated verified failure or teacher help."
            ),
        },
        "status": "PASS_5C02_DIAGNOSTIC",
    }

    OUT_EP.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(OUT_EP, index=False)
    summary_df.to_csv(OUT_SUMMARY, index=False)
    OUT_JSON.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("=" * 120)
    print("STAGE 5C-02: DECISION-CONFLICT / UNCERTAINTY DIAGNOSTIC")
    print("=" * 120)
    print("Stage5B final stream reused only as Stage5C development data.")
    print("New Stage5C prospective seeds used: NO")
    print()
    print("DIAGNOSTIC RESULTS")
    print("-" * 120)
    print(summary_df.to_string(index=False))
    print()
    print(
        "BEST RECOVERABLE-FAILURE SIGNAL:",
        best["score"],
        f"AUC={float(best['auc_higher_means_more_insufficient']):.3f}",
    )
    print()
    print("Saved:", OUT_EP)
    print("Saved:", OUT_SUMMARY)
    print("Saved:", OUT_JSON)
    print()
    print("STATUS: PASS_5C02_DIAGNOSTIC")


if __name__ == "__main__":
    main()
