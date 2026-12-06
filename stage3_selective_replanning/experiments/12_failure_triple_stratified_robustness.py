#!/usr/bin/env python
"""
Stage 3 Experiment 12 — Failure-Triple Stratified Robustness Audit
=================================================================

Purpose
-------
Characterize WHERE the frozen Stage 3 selective-replanning gate succeeds
and fails, without changing the model.

Experiment 11 showed all 5 prospective failures came from the same ordered
failure triple:
    TRANSIENT_ACTUATOR_JAM ->
    TRANSIENT_IK_FAILURE ->
    POST_GRASP_OBJECT_LOSS

This experiment asks:
1. Does the frozen gate perform well across the other failure triples?
2. Is the difficult triple uniquely problematic?
3. Within each triple, how often is KEEP better, REPLAN better, equivalent,
   or both fail?
4. How close is the frozen gate to the per-triple oracle?
5. Are errors concentrated in one structural regime?

Inputs
------
data/experiment10B_prospective_paired_with_gate.csv
data/experiment06_merged_decision_outcomes.csv

Outputs
-------
results/experiment12_prospective_by_failure_triple.csv
results/experiment12_development_by_failure_triple.csv
results/experiment12_cross_dataset_triple_comparison.csv
results/experiment12_summary.json

Run
---
python experiments\\12_failure_triple_stratified_robustness.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]

PROSPECTIVE = ROOT / "data" / "experiment10B_prospective_paired_with_gate.csv"
DEVELOPMENT = ROOT / "data" / "experiment06_merged_decision_outcomes.csv"
RESULTS = ROOT / "results"


def to_binary(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().all():
        return n.astype(int)
    raise RuntimeError(f"Cannot convert {s.name} to binary.")


def add_common_fields(df, prospective=True):
    x = df.copy()
    x["failure_group"] = (
        x["failure1"].astype(str) + " -> " +
        x["failure2"].astype(str) + " -> " +
        x["failure3"].astype(str)
    )

    keep = to_binary(x["15J_success"])
    repl = to_binary(x["15K_v2_success"])
    x["_keep"] = keep
    x["_replan"] = repl
    x["_oracle"] = np.maximum(keep, repl)
    x["_critical"] = (keep != repl).astype(int)

    x["_truth"] = np.select(
        [
            (keep == 1) & (repl == 0),
            (keep == 0) & (repl == 1),
            (keep == 1) & (repl == 1),
        ],
        ["KEEP_BETTER", "REPLAN_BETTER", "EQUIVALENT"],
        default="BOTH_FAIL",
    )

    if prospective:
        gate = to_binary(x["frozen_gate_success"])
        choice = x["frozen_gate_choice"].astype(str).str.upper()
        x["_gate"] = gate
        x["_gate_replan"] = choice.str.contains("REPLAN").astype(int)

        correct_critical = (
            ((x["_truth"] == "KEEP_BETTER") & (x["_gate_replan"] == 0)) |
            ((x["_truth"] == "REPLAN_BETTER") & (x["_gate_replan"] == 1))
        )
        x["_gate_correct_critical"] = np.where(
            x["_critical"] == 1, correct_critical.astype(int), np.nan
        )
        x["_gate_error"] = ((x["_critical"] == 1) & (~correct_critical)).astype(int)
    return x


def summarize(x, prospective=True):
    rows = []
    for triple, g in x.groupby("failure_group", sort=True):
        n = len(g)
        crit = int(g["_critical"].sum())
        row = {
            "failure_group": triple,
            "n": n,
            "keep_better": int((g["_truth"] == "KEEP_BETTER").sum()),
            "replan_better": int((g["_truth"] == "REPLAN_BETTER").sum()),
            "equivalent_success": int((g["_truth"] == "EQUIVALENT").sum()),
            "both_fail": int((g["_truth"] == "BOTH_FAIL").sum()),
            "decision_critical": crit,
            "always_keep_success": float(g["_keep"].mean()),
            "always_replan_success": float(g["_replan"].mean()),
            "oracle_success": float(g["_oracle"].mean()),
        }
        if prospective:
            cc = g.loc[g["_critical"] == 1, "_gate_correct_critical"]
            row.update({
                "frozen_gate_success": float(g["_gate"].mean()),
                "gate_replan_rate": float(g["_gate_replan"].mean()),
                "gate_errors": int(g["_gate_error"].sum()),
                "critical_gate_accuracy": float(cc.mean()) if len(cc) else np.nan,
                "gap_to_oracle_pp": 100.0 * (
                    float(g["_oracle"].mean()) - float(g["_gate"].mean())
                ),
                "gain_vs_keep_pp": 100.0 * (
                    float(g["_gate"].mean()) - float(g["_keep"].mean())
                ),
                "gain_vs_replan_pp": 100.0 * (
                    float(g["_gate"].mean()) - float(g["_replan"].mean())
                ),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    for p in [PROSPECTIVE, DEVELOPMENT]:
        if not p.is_file():
            raise FileNotFoundError(p)

    p = add_common_fields(pd.read_csv(PROSPECTIVE), prospective=True)
    d = add_common_fields(pd.read_csv(DEVELOPMENT), prospective=False)

    ps = summarize(p, prospective=True)
    ds = summarize(d, prospective=False)

    out_p = RESULTS / "experiment12_prospective_by_failure_triple.csv"
    out_d = RESULTS / "experiment12_development_by_failure_triple.csv"
    out_c = RESULTS / "experiment12_cross_dataset_triple_comparison.csv"
    out_j = RESULTS / "experiment12_summary.json"

    ps.to_csv(out_p, index=False)
    ds.to_csv(out_d, index=False)

    comp = ps.merge(
        ds,
        on="failure_group",
        how="outer",
        suffixes=("_prospective", "_development")
    )

    # Key cross-dataset deltas where columns exist.
    if "always_keep_success_prospective" in comp.columns:
        comp["keep_success_delta_pp"] = 100 * (
            comp["always_keep_success_prospective"] -
            comp["always_keep_success_development"]
        )
        comp["replan_success_delta_pp"] = 100 * (
            comp["always_replan_success_prospective"] -
            comp["always_replan_success_development"]
        )
        comp["oracle_success_delta_pp"] = 100 * (
            comp["oracle_success_prospective"] -
            comp["oracle_success_development"]
        )

    comp.to_csv(out_c, index=False)

    # Identify concentration of prospective failures.
    total_gate_errors = int(ps["gate_errors"].sum())
    total_oracle_failures = int(ps["both_fail"].sum())

    worst = ps.sort_values(
        ["gate_errors", "both_fail", "frozen_gate_success"],
        ascending=[False, False, True]
    ).iloc[0]

    problematic = ps[
        (ps["gate_errors"] > 0) | (ps["both_fail"] > 0)
    ].copy()

    clean = ps[
        (ps["gate_errors"] == 0) & (ps["both_fail"] == 0)
    ].copy()

    summary = {
        "experiment": "Stage 3 Experiment 12 — failure-triple stratified robustness audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_prospective_episodes": int(len(p)),
        "n_unique_failure_triples": int(ps["failure_group"].nunique()),
        "total_gate_errors": total_gate_errors,
        "total_oracle_failures": total_oracle_failures,
        "n_triples_with_any_gate_error": int((ps["gate_errors"] > 0).sum()),
        "n_triples_with_any_oracle_failure": int((ps["both_fail"] > 0).sum()),
        "n_clean_triples_no_gate_or_oracle_failure": int(len(clean)),
        "worst_triple": worst["failure_group"],
        "worst_triple_gate_success": float(worst["frozen_gate_success"]),
        "problematic_triples": problematic[
            [
                "failure_group",
                "n",
                "gate_errors",
                "both_fail",
                "frozen_gate_success",
                "oracle_success",
                "critical_gate_accuracy",
            ]
        ].to_dict(orient="records"),
        "interpretation": (
            "This audit is descriptive only. It should be used to characterize "
            "structural concentration of failures, not to tune the frozen gate."
        ),
    }
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 132)
    print("STAGE 3 — EXPERIMENT 12: FAILURE-TRIPLE STRATIFIED ROBUSTNESS AUDIT")
    print("=" * 132)

    print("\nPROSPECTIVE RESULTS BY FAILURE TRIPLE")
    print("-" * 132)
    show = [
        "failure_group", "n",
        "keep_better", "replan_better", "equivalent_success", "both_fail",
        "always_keep_success", "always_replan_success",
        "frozen_gate_success", "oracle_success",
        "gate_errors", "critical_gate_accuracy",
        "gain_vs_keep_pp", "gain_vs_replan_pp", "gap_to_oracle_pp",
    ]
    print(ps[show].to_string(index=False))

    print("\nFAILURE CONCENTRATION")
    print("-" * 132)
    print(f"Unique failure triples:                    {ps['failure_group'].nunique()}")
    print(f"Triples with any gate error:               {(ps['gate_errors'] > 0).sum()}")
    print(f"Triples with any oracle failure:           {(ps['both_fail'] > 0).sum()}")
    print(f"Clean triples (no gate/oracle failures):   {len(clean)}")
    print(f"Total gate errors:                         {total_gate_errors}")
    print(f"Total oracle failures:                     {total_oracle_failures}")

    if len(problematic):
        print("\nPROBLEMATIC TRIPLES ONLY")
        print("-" * 132)
        print(
            problematic[
                [
                    "failure_group", "n", "keep_better", "replan_better",
                    "equivalent_success", "both_fail", "gate_errors",
                    "frozen_gate_success", "oracle_success",
                    "critical_gate_accuracy",
                ]
            ].to_string(index=False)
        )

    print("\nCROSS-DATASET COMPARISON")
    print("-" * 132)
    cols = [
        "failure_group",
        "n_development",
        "n_prospective",
        "always_keep_success_development",
        "always_keep_success_prospective",
        "always_replan_success_development",
        "always_replan_success_prospective",
        "oracle_success_development",
        "oracle_success_prospective",
    ]
    print(comp[[c for c in cols if c in comp.columns]].to_string(index=False))

    print("\nOUTPUTS")
    print("-" * 132)
    print(out_p)
    print(out_d)
    print(out_c)
    print(out_j)

    print("\nIMPORTANT")
    print("-" * 132)
    print("Diagnostic only. Do NOT retune the frozen Stage 3 gate from this analysis.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
