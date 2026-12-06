#!/usr/bin/env python
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ID_PATH = ROOT / "data" / "experiment10B_prospective_paired_with_gate.csv"
OOD_PATH = ROOT / "data" / "experiment14_ood_paired_with_gate.csv"
RESULTS = ROOT / "results"

OBJECT_LOSS = "POST_GRASP_OBJECT_LOSS"
SHIFT_COL = "dp_local_s2_estimated_shift_m_filled"


def b(s):
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().all():
        return x.astype(int)
    raise RuntimeError(f"Cannot convert {s.name} to binary")


def prep(df, name):
    x = df.copy()
    x["dataset"] = name
    x["object_loss_position"] = np.select(
        [
            x["failure1"].astype(str).eq(OBJECT_LOSS),
            x["failure2"].astype(str).eq(OBJECT_LOSS),
            x["failure3"].astype(str).eq(OBJECT_LOSS),
        ],
        ["first", "second", "third"],
        default="absent",
    )
    x["_keep"] = b(x["15J_success"])
    x["_replan"] = b(x["15K_v2_success"])
    x["_gate"] = b(x["frozen_gate_success"])
    x["_oracle"] = np.maximum(x["_keep"], x["_replan"])
    x["_critical"] = (x["_keep"] != x["_replan"]).astype(int)
    choice = x["frozen_gate_choice"].astype(str).str.upper()
    x["_gate_replan"] = choice.str.contains("REPLAN").astype(int)
    true_replan = (x["_keep"] == 0) & (x["_replan"] == 1)
    true_keep = (x["_keep"] == 1) & (x["_replan"] == 0)
    correct = ((true_replan & (x["_gate_replan"] == 1)) |
               (true_keep & (x["_gate_replan"] == 0)))
    x["_correct_critical"] = np.where(x["_critical"] == 1, correct.astype(int), np.nan)
    return x


def shift_table(x):
    rows = []
    for ds, g in x.groupby("dataset"):
        for pos in ["first", "second", "third", "absent"]:
            sub = g[g["object_loss_position"].eq(pos)]
            v = pd.to_numeric(sub[SHIFT_COL], errors="coerce")
            rows.append({
                "dataset": ds,
                "object_loss_position": pos,
                "n": len(sub),
                "mean_shift_m": float(v.mean()),
                "median_shift_m": float(v.median()),
                "min_shift_m": float(v.min()),
                "max_shift_m": float(v.max()),
            })
    return pd.DataFrame(rows)


def perf_table(x):
    rows = []
    for ds, g in x.groupby("dataset"):
        crit = g[g["_critical"].eq(1)]
        rows.append({
            "dataset": ds,
            "n": len(g),
            "always_keep_success": float(g["_keep"].mean()),
            "always_replan_success": float(g["_replan"].mean()),
            "frozen_gate_success": float(g["_gate"].mean()),
            "oracle_success": float(g["_oracle"].mean()),
            "decision_critical_n": int(g["_critical"].sum()),
            "critical_gate_accuracy": float(crit["_correct_critical"].mean()),
            "gate_replan_rate": float(g["_gate_replan"].mean()),
        })
    return pd.DataFrame(rows)


def by_position(x):
    rows = []
    for (ds, pos), g in x.groupby(["dataset", "object_loss_position"]):
        crit = g[g["_critical"].eq(1)]
        rows.append({
            "dataset": ds,
            "object_loss_position": pos,
            "n": len(g),
            "keep": float(g["_keep"].mean()),
            "replan": float(g["_replan"].mean()),
            "gate": float(g["_gate"].mean()),
            "oracle": float(g["_oracle"].mean()),
            "critical_n": int(g["_critical"].sum()),
            "critical_gate_accuracy": float(crit["_correct_critical"].mean()) if len(crit) else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    id_df = prep(pd.read_csv(ID_PATH), "ID_10B")
    ood_df = prep(pd.read_csv(OOD_PATH), "OOD_14")
    x = pd.concat([id_df, ood_df], ignore_index=True)

    shift = shift_table(x)
    perf = perf_table(x)
    pos = by_position(x)

    shift.to_csv(RESULTS / "experiment15_shift_manipulation_check.csv", index=False)
    perf.to_csv(RESULTS / "experiment15_id_vs_ood_performance.csv", index=False)
    pos.to_csv(RESULTS / "experiment15_id_vs_ood_by_failure_position.csv", index=False)

    first = shift[shift["object_loss_position"].eq("first")].set_index("dataset")
    id_mean = float(first.loc["ID_10B", "mean_shift_m"])
    ood_mean = float(first.loc["OOD_14", "mean_shift_m"])
    p = perf.set_index("dataset")
    gate_id = float(p.loc["ID_10B", "frozen_gate_success"])
    gate_ood = float(p.loc["OOD_14", "frozen_gate_success"])

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "id_slip_range_m": [0.04, 0.08],
        "ood_slip_range_m": [0.09, 0.13],
        "id_mean_shift_object_loss_first": id_mean,
        "ood_mean_shift_object_loss_first": ood_mean,
        "shift_ratio": ood_mean / id_mean if id_mean else None,
        "frozen_gate_id_success": gate_id,
        "frozen_gate_ood_success": gate_ood,
        "ood_minus_id_pp": 100 * (gate_ood - gate_id),
    }
    (RESULTS / "experiment15_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 120)
    print("STAGE 3 — EXPERIMENT 15: OOD MANIPULATION CHECK AND FINAL SYNTHESIS")
    print("=" * 120)
    print("\nSHIFT MANIPULATION CHECK")
    print("-" * 120)
    print(shift.to_string(index=False))
    print("\nOVERALL ID VS OOD PERFORMANCE")
    print("-" * 120)
    print(perf.to_string(index=False))
    print("\nPERFORMANCE BY OBJECT-LOSS POSITION")
    print("-" * 120)
    print(pos.to_string(index=False))
    print("\nFOCUSED RESULT")
    print("-" * 120)
    print(f"ID mean shift, object loss first:  {id_mean:.6f} m")
    print(f"OOD mean shift, object loss first: {ood_mean:.6f} m")
    print(f"Shift ratio:                       {ood_mean / id_mean:.3f}x")
    print(f"Frozen gate ID success:            {gate_id:.3%}")
    print(f"Frozen gate OOD success:           {gate_ood:.3%}")
    print(f"OOD - ID gate success:             {100*(gate_ood-gate_id):+.2f} pp")
    print("\nIMPORTANT")
    print("-" * 120)
    print("Final synthesis only. Do NOT retune the frozen gate from these results.")


if __name__ == "__main__":
    main()
