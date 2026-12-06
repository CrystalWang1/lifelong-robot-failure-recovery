from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

DIAG = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic_episodes.csv"

OUT_SUMMARY = STAGE5 / "results" / "experiment5C04_abstention_family_calibration.csv"
OUT_EP = STAGE5 / "results" / "experiment5C04_abstention_family_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5C04_selected_abstention_rule.json"

FAILURE_THRESHOLDS = [0.50, 0.67, 0.75, 1.00]
MIN_LOCAL_SUPPORT = 3

MIN_RECALL = 0.80
MAX_ABSTENTION_RATE = 0.25
MIN_PRECISION = 0.10


def evaluate_rule(df, name, flag):
    n = len(df)

    total_recoverable = int(df["recoverable_failure"].sum())
    total_harmful = int(df["harmful_vs_stage4"].sum())
    total_unbounded_only = int(df["unbounded_only_success"].sum())

    flagged = int(flag.sum())
    captured = int(
        (flag & (df["recoverable_failure"].astype(int) == 1)).sum()
    )
    harmful_captured = int(
        (flag & (df["harmful_vs_stage4"].astype(int) == 1)).sum()
    )
    unbounded_only_captured = int(
        (flag & (df["unbounded_only_success"].astype(int) == 1)).sum()
    )

    recall = captured / total_recoverable if total_recoverable else 0.0
    precision = captured / flagged if flagged else 0.0
    abstention = flagged / n

    harmful_recall = (
        harmful_captured / total_harmful if total_harmful else 0.0
    )
    unbounded_recall = (
        unbounded_only_captured / total_unbounded_only
        if total_unbounded_only
        else 0.0
    )

    qualifies = bool(
        recall >= MIN_RECALL
        and abstention <= MAX_ABSTENTION_RATE
        and precision >= MIN_PRECISION
    )

    return {
        "rule_name": name,
        "n_episodes": n,
        "flagged_insufficient": flagged,
        "abstention_rate": abstention,
        "recoverable_failures_total": total_recoverable,
        "recoverable_failures_captured": captured,
        "recoverable_failure_recall": recall,
        "precision_for_recoverable_failure": precision,
        "harmful_vs_stage4_total": total_harmful,
        "harmful_vs_stage4_captured": harmful_captured,
        "harmful_vs_stage4_recall": harmful_recall,
        "unbounded_only_total": total_unbounded_only,
        "unbounded_only_captured": unbounded_only_captured,
        "unbounded_only_recall": unbounded_recall,
        "qualifies": qualifies,
    }


def main():
    if not DIAG.exists():
        raise FileNotFoundError(DIAG)

    df = pd.read_csv(DIAG).copy()

    if len(df) != 600:
        raise RuntimeError(f"Expected 600 rows, got {len(df)}")

    required = [
        "recoverable_failure",
        "harmful_vs_stage4",
        "unbounded_only_success",
        "stage3_stage4_disagree",
        "baseline_local_n",
        "baseline_failure_fraction",
        "stage3_uncertainty",
        "local_action_support_imbalance",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    rows = []
    details = []

    # Rule A: disagreement alone.
    flag = df["stage3_stage4_disagree"].astype(int) == 1
    rows.append(evaluate_rule(df, "DISAGREEMENT_ONLY", flag))
    d = df.copy()
    d["rule_name"] = "DISAGREEMENT_ONLY"
    d["memory_insufficient_flag"] = flag.astype(int)
    details.append(d)

    # Rule B: high local failure fraction alone.
    for t in FAILURE_THRESHOLDS:
        flag = (
            (df["baseline_local_n"].astype(int) >= MIN_LOCAL_SUPPORT)
            & (
                pd.to_numeric(
                    df["baseline_failure_fraction"],
                    errors="coerce",
                ).fillna(0.0)
                >= t
            )
        )
        name = f"FAILURE_FRACTION_GE_{t:.2f}"
        rows.append(evaluate_rule(df, name, flag))
        d = df.copy()
        d["rule_name"] = name
        d["memory_insufficient_flag"] = flag.astype(int)
        details.append(d)

    # Rule C: disagreement OR high local failure fraction.
    for t in FAILURE_THRESHOLDS:
        frac = (
            (df["baseline_local_n"].astype(int) >= MIN_LOCAL_SUPPORT)
            & (
                pd.to_numeric(
                    df["baseline_failure_fraction"],
                    errors="coerce",
                ).fillna(0.0)
                >= t
            )
        )
        disagree = df["stage3_stage4_disagree"].astype(int) == 1
        flag = disagree | frac
        name = f"DISAGREE_OR_FAILURE_GE_{t:.2f}"
        rows.append(evaluate_rule(df, name, flag))
        d = df.copy()
        d["rule_name"] = name
        d["memory_insufficient_flag"] = flag.astype(int)
        details.append(d)

    # Rule D: disagreement AND high Stage3 uncertainty.
    # Candidate uncertainty thresholds fixed before evaluation.
    for u in [0.10, 0.20, 0.30]:
        flag = (
            (df["stage3_stage4_disagree"].astype(int) == 1)
            & (
                pd.to_numeric(
                    df["stage3_uncertainty"],
                    errors="coerce",
                ).fillna(0.0)
                >= u
            )
        )
        name = f"DISAGREE_AND_STAGE3_UNCERT_GE_{u:.2f}"
        rows.append(evaluate_rule(df, name, flag))
        d = df.copy()
        d["rule_name"] = name
        d["memory_insufficient_flag"] = flag.astype(int)
        details.append(d)

    # Rule E: disagreement OR high action-support imbalance.
    for a in [5, 8, 10]:
        flag = (
            (df["stage3_stage4_disagree"].astype(int) == 1)
            | (
                pd.to_numeric(
                    df["local_action_support_imbalance"],
                    errors="coerce",
                ).fillna(0.0)
                >= a
            )
        )
        name = f"DISAGREE_OR_ACTION_IMBALANCE_GE_{a}"
        rows.append(evaluate_rule(df, name, flag))
        d = df.copy()
        d["rule_name"] = name
        d["memory_insufficient_flag"] = flag.astype(int)
        details.append(d)

    summary = pd.DataFrame(rows)
    detail = pd.concat(details, ignore_index=True)

    qualifying = summary[summary["qualifies"]].copy()

    selected = None
    if not qualifying.empty:
        qualifying = qualifying.sort_values(
            [
                "abstention_rate",
                "recoverable_failure_recall",
                "precision_for_recoverable_failure",
            ],
            ascending=[True, False, False],
        )

        best = qualifying.iloc[0]

        selected = {
            "rule_name": str(best["rule_name"]),
            "abstention_rate": float(best["abstention_rate"]),
            "recoverable_failure_recall": float(
                best["recoverable_failure_recall"]
            ),
            "precision_for_recoverable_failure": float(
                best["precision_for_recoverable_failure"]
            ),
            "harmful_vs_stage4_recall": float(
                best["harmful_vs_stage4_recall"]
            ),
            "unbounded_only_recall": float(
                best["unbounded_only_recall"]
            ),
        }

    manifest = {
        "experiment": (
            "Stage5 5C-04 abstention signal-family calibration"
        ),
        "development_source": (
            "Completed Stage5B final stream reused only as Stage5C "
            "development data."
        ),
        "new_stage5C_prospective_seeds_used": False,
        "selection_criteria": {
            "min_recoverable_failure_recall": MIN_RECALL,
            "max_abstention_rate": MAX_ABSTENTION_RATE,
            "min_precision": MIN_PRECISION,
            "selection": (
                "lowest abstention rate, then highest recall, "
                "then highest precision"
            ),
        },
        "selected_rule": selected,
        "status": (
            "SELECTED_5C_ABSTENTION_RULE"
            if selected is not None
            else "NO_5C_ABSTENTION_RULE_QUALIFIED"
        ),
        "results": summary.to_dict(orient="records"),
    }

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_SUMMARY, index=False)
    detail.to_csv(OUT_EP, index=False)
    OUT_JSON.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("=" * 126)
    print("STAGE 5C-04: ABSTENTION SIGNAL-FAMILY CALIBRATION")
    print("=" * 126)
    print("Development-only.")
    print("New Stage5C prospective seeds used: NO")
    print()
    print("RESULTS")
    print("-" * 126)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_5C_ABSTENTION_RULE_QUALIFIED")
        print(
            "Next: abandon generic pre-action novelty detection and "
            "use explicit post-failure teacher escalation in Stage5D."
        )
    else:
        print("SELECTED 5C ABSTENTION RULE")
        print(f"  rule:               {selected['rule_name']}")
        print(
            "  recoverable recall: "
            f"{selected['recoverable_failure_recall']:.3%}"
        )
        print(
            "  precision:          "
            f"{selected['precision_for_recoverable_failure']:.3%}"
        )
        print(
            "  abstention rate:    "
            f"{selected['abstention_rate']:.3%}"
        )
        print(
            "  harmful recall:     "
            f"{selected['harmful_vs_stage4_recall']:.3%}"
        )
        print(
            "  unbounded-only rec: "
            f"{selected['unbounded_only_recall']:.3%}"
        )
        print()
        print(
            "Next: freeze this 5C detector and integrate it with "
            "selective teacher assistance in Stage5D."
        )

    print()
    print("Saved:", OUT_SUMMARY)
    print("Saved:", OUT_EP)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
