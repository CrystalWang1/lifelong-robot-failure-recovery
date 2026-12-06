from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

DECISION_PATH = STAGE3 / "data" / "experiment14G_true_ood_decision_points.csv"
PAIRED_PATH = STAGE3 / "data" / "experiment14G_true_ood_paired_with_gate.csv"
OUT = STAGE4 / "results" / "experiment03A_mapping_diagnostic.json"

KEY = ["seed","failure1","failure2","failure3"]

CANDIDATE_RAW = {
    "best3_p": [
        "local.best3.p",
    ],
    "state_change_magnitude": [
        "local.s2.state_change_magnitude",
        "local.ep.context.cur__state_change_magnitude",
        "local.bf3.state__state_change_magnitude",
    ],
    "last_action_changed_state": [
        "local.s2.last_action_changed_state",
        "local.ep.context.cur__last_action_changed_state",
        "local.bf3.state__last_action_changed_state",
    ],
    "ik_failed": [
        "local.s2.ik_failed",
        "local.ep.context.cur__ik_failed",
        "local.bf3.state__ik_failed",
    ],
    "estimated_shift_m_filled": [
        "local.s2.estimated_shift_m_filled",
        "local.ep.context.cur__estimated_shift_m_filled",
        "local.bf3.state__estimated_shift_m_filled",
    ],
}

PAIRED = {
    "best3_p": "dp_local_best3_p",
    "state_change_magnitude": "dp_local_s2_state_change_magnitude",
    "last_action_changed_state": "dp_local_s2_last_action_changed_state",
    "ik_failed": "dp_local_s2_ik_failed",
    "estimated_shift_m_filled": "dp_local_s2_estimated_shift_m_filled",
}

def sv(x):
    return "" if pd.isna(x) else str(x).strip()

def compare_numeric(a, b, atol=1e-12):
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    both_nan = aa.isna() & bb.isna()
    arr = np.isclose(
        aa.fillna(0).to_numpy(float),
        bb.fillna(0).to_numpy(float),
        atol=atol, rtol=0
    ) | both_nan.to_numpy()
    diff = (aa - bb).abs()
    return arr, aa, bb, diff

def main():
    d = pd.read_csv(DECISION_PATH)
    p = pd.read_csv(PAIRED_PATH)

    dkey = pd.DataFrame({
        "seed": pd.to_numeric(d["local.seed"], errors="raise").astype("int64"),
        "failure1": d["local.triple[0]"].map(sv),
        "failure2": d["local.triple[1]"].map(sv),
        "failure3": d["local.triple[2]"].map(sv),
    })
    pkey = pd.DataFrame({
        "seed": pd.to_numeric(p["seed"], errors="raise").astype("int64"),
        "failure1": p["failure1"].map(sv),
        "failure2": p["failure2"].map(sv),
        "failure3": p["failure3"].map(sv),
    })

    # Only keep columns needed for diagnosis, avoiding fragmentation warnings.
    dcols = ["local.seed","local.triple[0]","local.triple[1]","local.triple[2]",
             "local.a1","local.first_match"]
    for vals in CANDIDATE_RAW.values():
        for c in vals:
            if c in d.columns and c not in dcols:
                dcols.append(c)

    pcols = ["seed","failure1","failure2","failure3",
             "15J_step1","15K_v2_step1","frozen_gate_choice"]
    pcols += [c for c in PAIRED.values() if c in p.columns]

    dsmall = pd.concat([dkey, d[dcols].reset_index(drop=True).add_prefix("D::")], axis=1)
    psmall = pd.concat([pkey, p[pcols].reset_index(drop=True).add_prefix("P::")], axis=1)

    m = dsmall.merge(psmall, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if int((m["_merge"] == "both").sum()) != 300:
        raise RuntimeError(f"Merge not 300/300: {m['_merge'].value_counts().to_dict()}")

    report = {
        "merge_counts": m["_merge"].value_counts().to_dict(),
        "feature_candidates": {},
        "first_action": {},
    }

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 03A: MAPPING DIAGNOSTIC")
    print("=" * 100)
    print("Merge:", report["merge_counts"])
    print()

    for logical, raw_candidates in CANDIDATE_RAW.items():
        paired_col = f"P::{PAIRED[logical]}"
        print(f"[{logical}] paired={PAIRED[logical]}")
        results = []
        for raw in raw_candidates:
            if f"D::{raw}" not in m.columns:
                continue
            ok, aa, bb, diff = compare_numeric(m[f"D::{raw}"], m[paired_col])
            mism = int((~ok).sum())
            maxdiff = None if diff.dropna().empty else float(diff.max())
            meandiff = None if diff.dropna().empty else float(diff.mean())
            results.append({
                "raw_candidate": raw,
                "mismatches": mism,
                "max_abs_difference": maxdiff,
                "mean_abs_difference": meandiff,
            })
            print(f"  {raw:50s} mismatches={mism:3d} maxdiff={maxdiff}")
            if mism:
                bad = np.where(~ok)[0][:5]
                for idx in bad:
                    rr = m.iloc[idx]
                    print(
                        f"    seed={rr['seed']} "
                        f"triple={rr['failure1']}->{rr['failure2']}->{rr['failure3']} "
                        f"raw={aa.iloc[idx]} paired={bb.iloc[idx]}"
                    )
        report["feature_candidates"][logical] = results
        print()

    a1 = m["D::local.a1"].map(sv)
    j1 = m["P::15J_step1"].map(sv)
    k1 = m["P::15K_v2_step1"].map(sv)
    fm = pd.to_numeric(m["D::local.first_match"], errors="coerce")

    mj = a1 != j1
    mk = a1 != k1
    report["first_action"] = {
        "local_a1_vs_15J_mismatches": int(mj.sum()),
        "local_a1_vs_15K_v2_mismatches": int(mk.sum()),
        "first_match_value_counts": fm.value_counts(dropna=False).to_dict(),
    }

    print("[first action]")
    print("  local.a1 vs 15J_step1 mismatches:", int(mj.sum()))
    print("  local.a1 vs 15K_v2_step1 mismatches:", int(mk.sum()))
    print("  local.first_match counts:", fm.value_counts(dropna=False).to_dict())

    if mj.any():
        print("  First examples of local.a1 != 15J_step1:")
        for idx in np.where(mj.to_numpy())[0][:10]:
            rr = m.iloc[idx]
            print(
                f"    seed={rr['seed']} "
                f"{rr['failure1']}->{rr['failure2']}->{rr['failure3']} "
                f"local.a1={a1.iloc[idx]} 15J={j1.iloc[idx]} 15K={k1.iloc[idx]} "
                f"first_match={rr['D::local.first_match']}"
            )

    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print()
    print("Diagnostic saved:", OUT)
    print("STATUS: DIAGNOSTIC_COMPLETE")
    print("No episodic-memory rows were modified.")

if __name__ == "__main__":
    main()
