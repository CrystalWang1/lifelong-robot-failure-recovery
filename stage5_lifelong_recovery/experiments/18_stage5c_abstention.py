from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

DIAG = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic_episodes.csv"

OUT_SUMMARY = STAGE5 / "results" / "experiment5C03_abstention_rule_calibration.csv"
OUT_EP = STAGE5 / "results" / "experiment5C03_abstention_rule_episode_detail.csv"
OUT_JSON = STAGE5 / "config" / "experiment5C03_selected_abstention_rule.json"

# Frozen before evaluating candidate performance.
FAILURE_FRACTION_THRESHOLDS = [0.50, 0.67, 0.75, 1.00]
MIN_LOCAL_SUPPORT = 3

# Frozen selection criteria.
MIN_RECOVERABLE_FAILURE_RECALL = 0.80
MAX_ABSTENTION_RATE = 0.15
MIN_PRECISION = 0.20


def main():
    if not DIAG.exists():
        raise FileNotFoundError(DIAG)

    df = pd.read_csv(DIAG).copy()

    required = [
        "recoverable_failure",
        "harmful_vs_stage4",
        "unbounded_only_success",
        "stage3_stage4_disagree",
        "baseline_local_n",
        "baseline_failure_fraction",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    n = len(df)
    if n != 600:
        raise RuntimeError(f"Expected 600 development episodes; got {n}")

    total_recoverable = int(df["recoverable_failure"].sum())
    total_harmful = int(df["harmful_vs_stage4"].sum())
    total_unbounded_only = int(df["unbounded_only_success"].sum())

    if total_recoverable <= 0:
        raise RuntimeError("No recoverable failures available for calibration.")

    rows = []
    all_details = []

    for threshold in FAILURE_FRACTION_THRESHOLDS:
        flag = (
            (df["stage3_stage4_disagree"].astype(int) == 1)
            & (df["baseline_local_n"].astype(int) >= MIN_LOCAL_SUPPORT)
            & (
                pd.to_numeric(
                    df["baseline_failure_fraction"],
                    errors="coerce",
                ).fillna(0.0)
                >= threshold
            )
        )

        flagged = int(flag.sum())
        captured = int(
            (flag & (df["recoverable_failure"].astype(int) == 1)).sum()
        )
        captured_harmful = int(
            (flag & (df["harmful_vs_stage4"].astype(int) == 1)).sum()
        )
        captured_unbounded_only = int(
            (flag & (df["unbounded_only_success"].astype(int) == 1)).sum()
        )

        false_flags = flagged - captured

        recall = captured / total_recoverable
        precision = captured / flagged if flagged else 0.0
        abstention_rate = flagged / n
        false_positive_rate = (
            false_flags / (n - total_recoverable)
            if n > total_recoverable
            else 0.0
        )

        harmful_recall = (
            captured_harmful / total_harmful
            if total_harmful
            else 0.0
        )
        unbounded_only_recall = (
            captured_unbounded_only / total_unbounded_only
            if total_unbounded_only
            else 0.0
        )

        qualifies = bool(
            recall >= MIN_RECOVERABLE_FAILURE_RECALL
            and abstention_rate <= MAX_ABSTENTION_RATE
            and precision >= MIN_PRECISION
        )

        rows.append({
            "failure_fraction_threshold": threshold,
            "min_local_support": MIN_LOCAL_SUPPORT,
            "require_stage3_stage4_disagreement": True,
            "n_episodes": n,
            "flagged_insufficient": flagged,
            "abstention_rate": abstention_rate,
            "recoverable_failures_total": total_recoverable,
            "recoverable_failures_captured": captured,
            "recoverable_failure_recall": recall,
            "precision_for_recoverable_failure": precision,
            "false_flags": false_flags,
            "false_positive_rate": false_positive_rate,
            "harmful_vs_stage4_total": total_harmful,
            "harmful_vs_stage4_captured": captured_harmful,
            "harmful_vs_stage4_recall": harmful_recall,
            "unbounded_only_total": total_unbounded_only,
            "unbounded_only_captured": captured_unbounded_only,
            "unbounded_only_recall": unbounded_only_recall,
            "qualifies": qualifies,
        })

        detail = df.copy()
        detail["failure_fraction_threshold"] = threshold
        detail["memory_insufficient_flag"] = flag.astype(int)
        all_details.append(detail)

    summary = pd.DataFrame(rows)
    detail = pd.concat(all_details, ignore_index=True)

    qualifying = summary[summary["qualifies"]].copy()

    selected = None
    if not qualifying.empty:
        # Prefer lowest abstention burden, then highest recall,
        # then highest precision, then more conservative threshold.
        qualifying = qualifying.sort_values(
            [
                "abstention_rate",
                "recoverable_failure_recall",
                "precision_for_recoverable_failure",
                "failure_fraction_threshold",
            ],
            ascending=[True, False, False, False],
        )
        best = qualifying.iloc[0]

        selected = {
            "failure_fraction_threshold": float(
                best["failure_fraction_threshold"]
            ),
            "min_local_support": int(best["min_local_support"]),
            "require_stage3_stage4_disagreement": True,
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
            "Stage5 5C-03 development-only memory-insufficiency "
            "abstention-rule calibration"
        ),
        "development_source": (
            "Completed Stage5B prospective stream reused only as "
            "Stage5C development data."
        ),
        "new_stage5C_prospective_seeds_used": False,
        "candidate_rule": (
            "Flag MEMORY_INSUFFICIENT if Stage3 and Stage4 disagree, "
            "baseline local support >= 3, and baseline verified failure "
            "fraction >= threshold."
        ),
        "threshold_candidates_frozen_before_evaluation": (
            FAILURE_FRACTION_THRESHOLDS
        ),
        "min_local_support": MIN_LOCAL_SUPPORT,
        "selection_criteria": {
            "min_recoverable_failure_recall": (
                MIN_RECOVERABLE_FAILURE_RECALL
            ),
            "max_abstention_rate": MAX_ABSTENTION_RATE,
            "min_precision": MIN_PRECISION,
            "selection_tiebreak": (
                "lowest abstention rate, then highest recall, "
                "then highest precision, then highest threshold"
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

    print("=" * 124)
    print("STAGE 5C-03: MEMORY-INSUFFICIENCY ABSTENTION RULE CALIBRATION")
    print("=" * 124)
    print("Development-only.")
    print("New Stage5C prospective seeds used: NO")
    print()
    print("Frozen rule family:")
    print("  require Stage3-Stage4 disagreement: YES")
    print(f"  minimum local support:               {MIN_LOCAL_SUPPORT}")
    print(
        "  failure-fraction thresholds:        "
        f"{FAILURE_FRACTION_THRESHOLDS}"
    )
    print()
    print("CALIBRATION RESULTS")
    print("-" * 124)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_5C_ABSTENTION_RULE_QUALIFIED")
        print(
            "Next: do not use prospective seeds; move to a "
            "different abstention signal family."
        )
    else:
        print("SELECTED 5C ABSTENTION RULE")
        print(
            "  failure fraction threshold: "
            f"{selected['failure_fraction_threshold']:.2f}"
        )
        print(
            "  minimum local support:       "
            f"{selected['min_local_support']}"
        )
        print(
            "  Stage3-Stage4 disagreement:  required"
        )
        print(
            "  recoverable-failure recall:  "
            f"{selected['recoverable_failure_recall']:.3%}"
        )
        print(
            "  precision:                   "
            f"{selected['precision_for_recoverable_failure']:.3%}"
        )
        print(
            "  abstention rate:             "
            f"{selected['abstention_rate']:.3%}"
        )
        print(
            "  harmful-vs-Stage4 recall:    "
            f"{selected['harmful_vs_stage4_recall']:.3%}"
        )
        print(
            "  unbounded-only recall:       "
            f"{selected['unbounded_only_recall']:.3%}"
        )
        print()
        print(
            "Next: freeze the selected 5C detector and reserve "
            "fresh prospective seeds before Stage5D teacher assistance."
        )

    print()
    print("Saved:", OUT_SUMMARY)
    print("Saved:", OUT_EP)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
