from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

EP = STAGE5 / "results" / "experiment5A07_factual_online_replay_episodes.csv"
OUT_CSV = STAGE5 / "results" / "experiment5A08_factual_learning_failure_diagnostic.csv"
OUT_JSON = STAGE5 / "results" / "experiment5A08_factual_learning_failure_summary.json"

def main():
    if not EP.exists():
        raise FileNotFoundError(EP)

    df = pd.read_csv(EP).copy()

    required = [
        "episode_index",
        "failure1", "failure2", "failure3",
        "static_factual_choice", "static_factual_success",
        "online_factual_choice", "online_factual_success",
        "oracle_success",
        "online_q_keep", "online_q_replan",
        "online_nearest_keep_distance", "online_nearest_replan_distance",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    df["sequence"] = (
        df["failure1"].astype(str) + "->" +
        df["failure2"].astype(str) + "->" +
        df["failure3"].astype(str)
    )

    # Where oracle can do better than online factual policy.
    miss = df[
        (df["online_factual_success"] == 0) &
        (df["oracle_success"] == 1)
    ].copy()

    # Action-value margin from the online learner's own information.
    df["q_margin_replan_minus_keep"] = (
        pd.to_numeric(df["online_q_replan"], errors="coerce") -
        pd.to_numeric(df["online_q_keep"], errors="coerce")
    )
    df["q_abs_margin"] = df["q_margin_replan_minus_keep"].abs()

    # Whether online policy ever changed away from static.
    df["online_changed_vs_static"] = (
        df["online_factual_choice"].astype(str) !=
        df["static_factual_choice"].astype(str)
    )

    # Track prior factual failures of the same chosen action in same sequence.
    prior_fail_same_seq_action = []
    prior_seen_same_seq_action = []

    history = {}
    for _, r in df.sort_values("episode_index").iterrows():
        key = (r["sequence"], r["online_factual_choice"])
        h = history.get(key, {"seen": 0, "fail": 0})
        prior_seen_same_seq_action.append(h["seen"])
        prior_fail_same_seq_action.append(h["fail"])

        h["seen"] += 1
        if int(r["online_factual_success"]) == 0:
            h["fail"] += 1
        history[key] = h

    df["prior_seen_same_sequence_action"] = prior_seen_same_seq_action
    df["prior_failures_same_sequence_action"] = prior_fail_same_seq_action

    # Diagnostic summaries by failure sequence.
    seq = (
        df.groupby("sequence")
        .agg(
            n=("episode_index", "size"),
            online_success=("online_factual_success", "mean"),
            static_success=("static_factual_success", "mean"),
            oracle_success=("oracle_success", "mean"),
            mean_abs_q_margin=("q_abs_margin", "mean"),
            mean_nearest_keep_distance=("online_nearest_keep_distance", "mean"),
            mean_nearest_replan_distance=("online_nearest_replan_distance", "mean"),
            decisions_changed_vs_static=("online_changed_vs_static", "sum"),
        )
        .reset_index()
    )
    seq["headroom_pp"] = 100 * (seq["oracle_success"] - seq["online_success"])

    miss_seq = (
        miss.groupby("sequence")
        .size()
        .rename("missed_oracle_episodes")
        .reset_index()
    )
    seq = seq.merge(miss_seq, on="sequence", how="left")
    seq["missed_oracle_episodes"] = seq["missed_oracle_episodes"].fillna(0).astype(int)

    # How much prior negative evidence existed before missed-oracle episodes?
    if len(miss):
        miss = miss.merge(
            df[
                [
                    "episode_index",
                    "prior_seen_same_sequence_action",
                    "prior_failures_same_sequence_action",
                    "q_margin_replan_minus_keep",
                    "q_abs_margin",
                ]
            ],
            on="episode_index",
            how="left",
            suffixes=("", "_diag"),
        )

    summary = {
        "experiment": "Stage5 5A-08 factual-learning failure diagnostic",
        "n_episodes": int(len(df)),
        "online_success": float(df["online_factual_success"].mean()),
        "static_success": float(df["static_factual_success"].mean()),
        "oracle_success": float(df["oracle_success"].mean()),
        "online_decisions_changed_vs_static": int(df["online_changed_vs_static"].sum()),
        "missed_oracle_episodes": int(len(miss)),
        "episodes_with_prior_failure_same_sequence_action": int(
            (df["prior_failures_same_sequence_action"] > 0).sum()
        ),
        "missed_oracle_with_prior_failure_same_sequence_action": int(
            (miss["prior_failures_same_sequence_action"] > 0).sum()
        ) if len(miss) else 0,
        "mean_abs_q_margin_all": float(df["q_abs_margin"].mean()),
        "mean_abs_q_margin_missed_oracle": float(miss["q_abs_margin"].mean()) if len(miss) else None,
        "sequence_summary": seq.to_dict(orient="records"),
    }

    # Interpret likely failure mode.
    if summary["online_decisions_changed_vs_static"] == 0:
        if summary["missed_oracle_with_prior_failure_same_sequence_action"] > 0:
            diagnosis = (
                "The learner repeatedly observed factual failures of its chosen action "
                "in locally recurring regimes, yet those negative memories were not strong "
                "enough to change the kNN action-value decision. This is evidence of "
                "bootstrap-memory inertia / insufficient update influence."
            )
        else:
            diagnosis = (
                "The learner never changed decisions, and missed-oracle episodes did not "
                "recur with enough same-regime factual failures beforehand. This points to "
                "insufficient recurrence / lack of informative exploration rather than "
                "simple memory-size limitations."
            )
    else:
        diagnosis = (
            "The online learner did change some decisions; inspect whether those changes "
            "were helpful or harmful before modifying the rule."
        )

    summary["diagnosis"] = diagnosis
    summary["status"] = "PASS_FACTUAL_LEARNING_FAILURE_DIAGNOSTIC"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    seq.to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 118)
    print("STAGE 5A-08: FACTUAL-ONLY LEARNING FAILURE DIAGNOSTIC")
    print("=" * 118)
    print(f"Episodes:                                      {len(df)}")
    print(f"Static factual success:                       {df['static_factual_success'].mean():.3%}")
    print(f"Online factual success:                       {df['online_factual_success'].mean():.3%}")
    print(f"Oracle success:                               {df['oracle_success'].mean():.3%}")
    print(f"Online decisions changed vs static:           {df['online_changed_vs_static'].sum()}")
    print(f"Missed-oracle episodes:                       {len(miss)}")
    print(
        "Episodes with prior same-sequence/action failure: "
        f"{(df['prior_failures_same_sequence_action'] > 0).sum()}"
    )
    if len(miss):
        print(
            "Missed-oracle episodes after prior same-seq/action failure: "
            f"{(miss['prior_failures_same_sequence_action'] > 0).sum()}"
        )
        print(f"Mean |Q_REPLAN-Q_KEEP| on missed oracle:      {miss['q_abs_margin'].mean():.4f}")
    print()
    print("BY FAILURE SEQUENCE")
    print("-" * 118)
    print(seq.to_string(index=False))
    print()
    print("DIAGNOSIS")
    print("-" * 118)
    print(diagnosis)
    print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_JSON)
    print()
    print("STATUS: PASS_FACTUAL_LEARNING_FAILURE_DIAGNOSTIC")

if __name__ == "__main__":
    main()
