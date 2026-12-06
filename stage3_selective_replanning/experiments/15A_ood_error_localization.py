#!/usr/bin/env python
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREFERRED = ROOT / "data" / "experiment14G_true_ood_paired_with_gate.csv"
FALLBACK = ROOT / "data" / "experiment10B_prospective_paired_with_gate.csv"
OUT = ROOT / "results"
OBJECT_LOSS = "POST_GRASP_OBJECT_LOSS"

def pick_input():
    if PREFERRED.is_file():
        return PREFERRED
    if FALLBACK.is_file():
        return FALLBACK
    raise FileNotFoundError(f"Missing both:\n{PREFERRED}\n{FALLBACK}")

def b(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().all():
        return x.astype(int)
    raise RuntimeError(f"Cannot convert {s.name} to binary")

def prep(df):
    x = df.copy()
    req = ["failure1","failure2","failure3","15J_success","15K_v2_success",
           "frozen_gate_success","frozen_gate_choice"]
    miss = [c for c in req if c not in x.columns]
    if miss:
        raise RuntimeError(f"Missing columns: {miss}")

    x["failure_triple"] = (
        x["failure1"].astype(str)+" -> "+
        x["failure2"].astype(str)+" -> "+
        x["failure3"].astype(str)
    )
    x["object_loss_position"] = np.select(
        [
            x["failure1"].astype(str).eq(OBJECT_LOSS),
            x["failure2"].astype(str).eq(OBJECT_LOSS),
            x["failure3"].astype(str).eq(OBJECT_LOSS),
        ],
        ["first","second","third"],
        default="absent"
    )
    x["_keep"] = b(x["15J_success"])
    x["_replan"] = b(x["15K_v2_success"])
    x["_gate"] = b(x["frozen_gate_success"])
    x["_oracle"] = np.maximum(x["_keep"], x["_replan"])
    x["_gate_replan"] = x["frozen_gate_choice"].astype(str).str.upper().str.contains("REPLAN").astype(int)
    x["_critical"] = (x["_keep"] != x["_replan"]).astype(int)
    x["_true_better"] = np.select(
        [
            (x["_keep"]==1)&(x["_replan"]==0),
            (x["_keep"]==0)&(x["_replan"]==1),
            (x["_keep"]==1)&(x["_replan"]==1),
            (x["_keep"]==0)&(x["_replan"]==0),
        ],
        ["KEEP_BETTER","REPLAN_BETTER","EQUIVALENT_SUCCESS","BOTH_FAIL"],
        default="UNKNOWN"
    )
    x["_gate_error"] = (
        (x["_critical"]==1) &
        (
            ((x["_true_better"]=="KEEP_BETTER")&(x["_gate_replan"]==1)) |
            ((x["_true_better"]=="REPLAN_BETTER")&(x["_gate_replan"]==0))
        )
    ).astype(int)
    x["_gate_only_vs_replan"] = ((x["_gate"]==1)&(x["_replan"]==0)).astype(int)
    x["_replan_only_vs_gate"] = ((x["_gate"]==0)&(x["_replan"]==1)).astype(int)
    x["_oracle_miss"] = ((x["_oracle"]==1)&(x["_gate"]==0)).astype(int)
    return x

def summarize(g):
    crit = int(g["_critical"].sum())
    return pd.Series({
        "n": len(g),
        "keep_success": g["_keep"].mean(),
        "replan_success": g["_replan"].mean(),
        "gate_success": g["_gate"].mean(),
        "oracle_success": g["_oracle"].mean(),
        "gate_replan_rate": g["_gate_replan"].mean(),
        "decision_critical_n": crit,
        "gate_errors_n": int(g["_gate_error"].sum()),
        "critical_gate_accuracy": 1-g["_gate_error"].sum()/crit if crit else np.nan,
        "gate_only_wins_vs_replan": int(g["_gate_only_vs_replan"].sum()),
        "replan_only_wins_vs_gate": int(g["_replan_only_vs_gate"].sum()),
        "oracle_misses_n": int(g["_oracle_miss"].sum()),
        "gate_minus_keep_pp": 100*(g["_gate"].mean()-g["_keep"].mean()),
        "gate_minus_replan_pp": 100*(g["_gate"].mean()-g["_replan"].mean()),
        "oracle_minus_gate_pp": 100*(g["_oracle"].mean()-g["_gate"].mean()),
    })

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inp = pick_input()
    x = prep(pd.read_csv(inp))

    overall = summarize(x).to_frame().T
    overall.insert(0, "source_file", str(inp))

    by_triple = (
        x.groupby("failure_triple", sort=False)
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values(["oracle_misses_n","gate_errors_n","replan_only_wins_vs_gate"],
                     ascending=[False,False,False])
    )

    by_pos = (
        x.groupby("object_loss_position", sort=False)
        .apply(summarize, include_groups=False)
        .reset_index()
    )

    gate_errors = x[x["_gate_error"]==1].copy()
    replan_only = x[x["_replan_only_vs_gate"]==1].copy()
    gate_only = x[x["_gate_only_vs_replan"]==1].copy()

    paths = {
        "overall": OUT/"experiment15A_ood_overall_error_summary.csv",
        "triple": OUT/"experiment15A_ood_by_failure_triple.csv",
        "position": OUT/"experiment15A_ood_by_object_loss_position.csv",
        "errors": OUT/"experiment15A_ood_gate_error_episodes.csv",
        "replan_only": OUT/"experiment15A_ood_replan_only_wins.csv",
        "gate_only": OUT/"experiment15A_ood_gate_only_wins_vs_replan.csv",
        "json": OUT/"experiment15A_ood_summary.json",
    }
    overall.to_csv(paths["overall"], index=False)
    by_triple.to_csv(paths["triple"], index=False)
    by_pos.to_csv(paths["position"], index=False)
    gate_errors.to_csv(paths["errors"], index=False)
    replan_only.to_csv(paths["replan_only"], index=False)
    gate_only.to_csv(paths["gate_only"], index=False)

    summary = {
        "input_file": str(inp),
        "n": int(len(x)),
        "keep_success": float(x["_keep"].mean()),
        "replan_success": float(x["_replan"].mean()),
        "gate_success": float(x["_gate"].mean()),
        "oracle_success": float(x["_oracle"].mean()),
        "decision_critical_n": int(x["_critical"].sum()),
        "gate_errors_n": int(x["_gate_error"].sum()),
        "oracle_misses_n": int(x["_oracle_miss"].sum()),
        "gate_only_wins_vs_replan": int(x["_gate_only_vs_replan"].sum()),
        "replan_only_wins_vs_gate": int(x["_replan_only_vs_gate"].sum()),
        "note": "Diagnostic only; do not retrain or retune the frozen gate."
    }
    paths["json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("="*130)
    print("STAGE 3 — EXPERIMENT 15A: TRUE OOD ERROR LOCALIZATION")
    print("="*130)
    print(f"Input: {inp}")

    print("\nOVERALL OOD ERROR SUMMARY")
    print("-"*130)
    print(overall.to_string(index=False))

    print("\nBY FAILURE TRIPLE")
    print("-"*130)
    print(by_triple.to_string(index=False))

    print("\nBY POST_GRASP_OBJECT_LOSS POSITION")
    print("-"*130)
    print(by_pos.to_string(index=False))

    print("\nGATE ERROR COUNTS")
    print("-"*130)
    print(f"Decision-critical episodes:      {int(x['_critical'].sum())}")
    print(f"Gate decision errors:            {int(x['_gate_error'].sum())}")
    print(f"Oracle-success / gate-fail:      {int(x['_oracle_miss'].sum())}")
    print(f"Gate-only wins vs REPLAN:        {int(x['_gate_only_vs_replan'].sum())}")
    print(f"REPLAN-only wins vs frozen gate: {int(x['_replan_only_vs_gate'].sum())}")

    if len(gate_errors):
        print("\nGATE ERRORS BY FAILURE TRIPLE")
        print("-"*130)
        print(
            gate_errors["failure_triple"]
            .value_counts()
            .rename_axis("failure_triple")
            .reset_index(name="gate_errors")
            .to_string(index=False)
        )

    print("\nOUTPUTS")
    print("-"*130)
    for p in paths.values():
        print(p)

    print("\nIMPORTANT")
    print("-"*130)
    print("Diagnostic only. Do NOT retrain or retune the frozen gate from this analysis.")

if __name__ == "__main__":
    main()
