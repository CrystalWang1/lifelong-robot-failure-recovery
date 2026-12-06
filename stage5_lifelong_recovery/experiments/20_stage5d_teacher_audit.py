from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

EP = STAGE5 / "results" / "experiment5B03_final_bounded_memory_episodes.csv"
DIAG = STAGE5 / "results" / "experiment5C02_decision_conflict_diagnostic_episodes.csv"

OUT_SUMMARY = STAGE5 / "results" / "experiment5D01_teacher_assistance_audit.csv"
OUT_DETAIL = STAGE5 / "results" / "experiment5D01_teacher_assistance_episode_detail.csv"
OUT_JSON = STAGE5 / "results" / "experiment5D01_teacher_assistance_audit.json"

FAILURE_THRESHOLDS = [0.50, 0.67, 0.75, 1.00]
MIN_LOCAL_SUPPORT = 3

# Development-only design criteria.
MIN_RESCUE_RECALL = 0.80
MAX_CALL_RATE = 0.15
MIN_TEACHER_PRECISION = 0.20


def evaluate(df, name, call):
    bounded_fail = df["stage5B_bounded_success"].astype(int) == 0
    rescue = df["recoverable_failure"].astype(int) == 1

    calls = call & bounded_fail

    n_calls = int(calls.sum())
    rescued = int((calls & rescue).sum())

    total_rescue = int(rescue.sum())
    total_fail = int(bounded_fail.sum())

    recall = rescued / total_rescue if total_rescue else 0.0
    precision = rescued / n_calls if n_calls else 0.0
    call_rate = n_calls / len(df)

    # This is an upper-bound opportunity metric only:
    # if teacher can supply the successful alternate action whenever
    # a recoverable failure is queried.
    bounded_successes = int(df["stage5B_bounded_success"].sum())
    potential_successes = bounded_successes + rescued
    potential_success_rate = potential_successes / len(df)

    qualifies = bool(
        recall >= MIN_RESCUE_RECALL
        and call_rate <= MAX_CALL_RATE
        and precision >= MIN_TEACHER_PRECISION
    )

    return {
        "rule_name": name,
        "n_episodes": len(df),
        "bounded_failures": total_fail,
        "recoverable_failures": total_rescue,
        "teacher_calls": n_calls,
        "teacher_call_rate": call_rate,
        "rescues_captured": rescued,
        "rescue_recall": recall,
        "teacher_precision": precision,
        "potential_success_rate_upper_bound": potential_success_rate,
        "qualifies": qualifies,
    }


def main():
    for p in [EP, DIAG]:
        if not p.exists():
            raise FileNotFoundError(p)

    ep = pd.read_csv(EP).copy()
    diag = pd.read_csv(DIAG).copy()

    if len(ep) != 600 or len(diag) != 600:
        raise RuntimeError("Expected 600 rows in both Stage5B/5C development files.")

    df = ep.merge(
        diag[
            [
                "episode_index",
                "recoverable_failure",
                "harmful_vs_stage4",
                "unbounded_only_success",
                "stage3_stage4_disagree",
                "baseline_local_n",
                "baseline_failure_fraction",
                "stage3_uncertainty",
                "local_action_support_imbalance",
            ]
        ],
        on="episode_index",
        how="left",
        validate="one_to_one",
    )

    bounded_fail = df["stage5B_bounded_success"].astype(int) == 0

    rows = []
    details = []

    # A. Teacher after every verified bounded-policy failure.
    call = bounded_fail.copy()
    rows.append(evaluate(df, "AFTER_EVERY_VERIFIED_FAILURE", call))
    d = df.copy()
    d["rule_name"] = "AFTER_EVERY_VERIFIED_FAILURE"
    d["teacher_call"] = call.astype(int)
    details.append(d)

    # B. After failure, only if Stage3 and Stage4 had disagreed.
    call = bounded_fail & (df["stage3_stage4_disagree"].astype(int) == 1)
    rows.append(evaluate(df, "FAILURE_AND_STAGE3_STAGE4_DISAGREE", call))
    d = df.copy()
    d["rule_name"] = "FAILURE_AND_STAGE3_STAGE4_DISAGREE"
    d["teacher_call"] = call.astype(int)
    details.append(d)

    # C. After failure, use prior local verified failure fraction.
    for t in FAILURE_THRESHOLDS:
        call = (
            bounded_fail
            & (df["baseline_local_n"].astype(int) >= MIN_LOCAL_SUPPORT)
            & (
                pd.to_numeric(
                    df["baseline_failure_fraction"],
                    errors="coerce",
                ).fillna(0.0) >= t
            )
        )
        name = f"FAILURE_AND_PRIOR_FAILURE_FRACTION_GE_{t:.2f}"
        rows.append(evaluate(df, name, call))
        d = df.copy()
        d["rule_name"] = name
        d["teacher_call"] = call.astype(int)
        details.append(d)

    # D. Failure plus disagreement OR prior complete local failure.
    complete_local_failure = (
        (df["baseline_local_n"].astype(int) >= MIN_LOCAL_SUPPORT)
        & (
            pd.to_numeric(
                df["baseline_failure_fraction"],
                errors="coerce",
            ).fillna(0.0) >= 1.0
        )
    )
    call = bounded_fail & (
        (df["stage3_stage4_disagree"].astype(int) == 1)
        | complete_local_failure
    )
    rows.append(
        evaluate(
            df,
            "FAILURE_AND_(DISAGREE_OR_PRIOR_FAILURE_FRAC_1.00)",
            call,
        )
    )
    d = df.copy()
    d["rule_name"] = "FAILURE_AND_(DISAGREE_OR_PRIOR_FAILURE_FRAC_1.00)"
    d["teacher_call"] = call.astype(int)
    details.append(d)

    summary = pd.DataFrame(rows)
    detail = pd.concat(details, ignore_index=True)

    qualifying = summary[summary["qualifies"]].copy()

    selected = None
    if not qualifying.empty:
        qualifying = qualifying.sort_values(
            [
                "teacher_call_rate",
                "rescue_recall",
                "teacher_precision",
            ],
            ascending=[True, False, False],
        )
        best = qualifying.iloc[0]

        selected = {
            "rule_name": str(best["rule_name"]),
            "teacher_call_rate": float(best["teacher_call_rate"]),
            "rescue_recall": float(best["rescue_recall"]),
            "teacher_precision": float(best["teacher_precision"]),
            "potential_success_rate_upper_bound": float(
                best["potential_success_rate_upper_bound"]
            ),
        }

    bounded_rate = float(df["stage5B_bounded_success"].mean())
    oracle_rate = float(df["oracle_success"].mean())
    n_fail = int((df["stage5B_bounded_success"].astype(int) == 0).sum())
    n_recoverable = int(df["recoverable_failure"].sum())

    manifest = {
        "experiment": "Stage5 5D-01 selective teacher-assistance opportunity audit",
        "development_source": (
            "Completed Stage5B final stream reused only as Stage5D development data."
        ),
        "new_stage5D_prospective_seeds_used": False,
        "important_interpretation": (
            "Potential success is an upper-bound rescue-opportunity metric. "
            "It assumes a queried teacher can identify and execute the successful "
            "alternate action for recoverable cases. It is NOT yet a prospective "
            "teacher-performance result."
        ),
        "base_results": {
            "stage5B_bounded_success_rate": bounded_rate,
            "oracle_success_rate": oracle_rate,
            "bounded_failures": n_fail,
            "recoverable_failures": n_recoverable,
        },
        "selection_criteria": {
            "min_rescue_recall": MIN_RESCUE_RECALL,
            "max_teacher_call_rate": MAX_CALL_RATE,
            "min_teacher_precision": MIN_TEACHER_PRECISION,
            "selection": (
                "lowest teacher call rate, then highest rescue recall, "
                "then highest teacher precision"
            ),
        },
        "selected_development_rule": selected,
        "status": (
            "SELECTED_5D_TEACHER_ESCALATION_RULE"
            if selected is not None
            else "NO_5D_TEACHER_ESCALATION_RULE_QUALIFIED"
        ),
        "results": summary.to_dict(orient="records"),
    }

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUT_SUMMARY, index=False)
    detail.to_csv(OUT_DETAIL, index=False)
    OUT_JSON.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("=" * 126)
    print("STAGE 5D-01: SELECTIVE TEACHER-ASSISTANCE OPPORTUNITY AUDIT")
    print("=" * 126)
    print("Development-only.")
    print("New Stage5D prospective seeds used: NO")
    print()
    print(f"Stage5B bounded success: {bounded_rate:.3%}")
    print(f"Oracle ceiling:          {oracle_rate:.3%}")
    print(f"Bounded failures:        {n_fail}")
    print(f"Recoverable failures:    {n_recoverable}")
    print()
    print(
        "NOTE: potential success below is an upper-bound opportunity metric, "
        "not yet a prospective teacher-performance result."
    )
    print()
    print("RESULTS")
    print("-" * 126)
    print(summary.to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_5D_TEACHER_ESCALATION_RULE_QUALIFIED")
        print(
            "Next: design a richer teacher-query trigger before touching "
            "fresh prospective seeds."
        )
    else:
        print("SELECTED DEVELOPMENT ESCALATION RULE")
        print(f"  rule:             {selected['rule_name']}")
        print(
            "  teacher call rate:"
            f" {selected['teacher_call_rate']:.3%}"
        )
        print(
            "  rescue recall:    "
            f" {selected['rescue_recall']:.3%}"
        )
        print(
            "  teacher precision:"
            f" {selected['teacher_precision']:.3%}"
        )
        print(
            "  potential success:"
            f" {selected['potential_success_rate_upper_bound']:.3%}"
        )
        print()
        print(
            "Next: formalize a teacher execution protocol, freeze it, "
            "and reserve fresh prospective Stage5D seeds."
        )

    print()
    print("Saved:", OUT_SUMMARY)
    print("Saved:", OUT_DETAIL)
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
