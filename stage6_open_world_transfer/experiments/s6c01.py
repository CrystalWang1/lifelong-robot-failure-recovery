from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

FREEZE6B = STAGE6 / "config" / "STAGE6B_COMPLETE_FREEZE.json"
PAIRED = STAGE6 / "data" / "experiment6B02_fresh_dev_paired.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

OUT_COMP = STAGE6 / "results" / "experiment6C01_composition_policy_audit.csv"
OUT_PAIR = STAGE6 / "results" / "experiment6C01_source_target_candidates.csv"
OUT_SELECT = STAGE6 / "config" / "experiment6C01_selected_source_target_pair.json"
OUT_SUM = STAGE6 / "results" / "experiment6C01_source_target_summary.json"

BEST3_OFFSET = -0.20
MIN_N = 30
MIN_ORACLE = 0.95
MIN_ACTION_MARGIN = 0.50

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

def stage4_predict(model, Xraw, fallback):
    scaler = model["scaler"]
    Xmem = np.asarray(model["X_memory"], float)
    ymem = np.asarray(model["y_memory"])
    k = int(model["k"])
    Z = scaler.transform(Xraw)
    out = []
    for i, q in enumerate(Z):
        d = np.sqrt(((Xmem - q) ** 2).sum(axis=1))
        idx = np.argsort(d)[:min(k, len(d))]
        w = 1.0 / np.maximum(d[idx], 1e-9)
        kw = float(w[ymem[idx] == "KEEP"].sum())
        rw = float(w[ymem[idx] == "REPLAN"].sum())
        if np.isclose(kw, rw):
            out.append(str(fallback[i]))
        else:
            out.append("KEEP" if kw > rw else "REPLAN")
    return np.asarray(out, dtype=object)

def comp_string(r):
    return f"{r['failure1']} -> {r['failure2']} -> {r['failure3']}"

def sig(comp):
    return tuple(sorted(comp.split(" -> ")))

def first(comp):
    return comp.split(" -> ")[0]

def main():
    for p in [FREEZE6B, PAIRED, STAGE4_MODEL, GATE_MODEL]:
        if not p.exists():
            raise FileNotFoundError(p)

    f6b = json.loads(FREEZE6B.read_text(encoding="utf-8"))
    if f6b.get("status") != "STAGE6B_COMPLETE_PASS_NOVEL_COMPOSITION_ADAPTATION":
        raise RuntimeError("Stage6B freeze status mismatch.")
    target = str(f6b["selected_target_composition"])

    df = pd.read_csv(PAIRED)
    Xraw = np.column_stack([
        pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
        for f in FEATURES
    ])
    Xraw[:, 0] = np.clip(Xraw[:, 0] + BEST3_OFFSET, 0, 1)

    keep = pd.to_numeric(df["15J_success"], errors="raise").astype(int).to_numpy()
    replan = pd.to_numeric(df["15K_v2_success"], errors="raise").astype(int).to_numpy()

    gate = joblib.load(GATE_MODEL)
    gdf = pd.DataFrame({
        "dp_local_best3_p": Xraw[:, 0],
        "dp_local_s2_last_action_changed_state": Xraw[:, 1],
        "dp_local_s2_state_change_magnitude": Xraw[:, 2],
        "dp_local_s2_ik_failed": Xraw[:, 3],
        "dp_local_s2_estimated_shift_m_filled": Xraw[:, 4],
    })[list(gate["features"])]
    p = gate["pipeline"].predict_proba(gdf)[:, 1]
    s3 = np.where(p >= float(gate["decision_threshold"]), "REPLAN", "KEEP")

    s4model = joblib.load(STAGE4_MODEL)
    s4 = stage4_predict(s4model, Xraw, s3)

    work = df[["failure1","failure2","failure3"]].copy()
    work["composition"] = work.apply(comp_string, axis=1)
    work["keep_success"] = keep
    work["replan_success"] = replan
    work["oracle_success"] = np.maximum(keep, replan)
    work["stage4_choice"] = s4
    work["stage4_success"] = np.where(s4 == "REPLAN", replan, keep)

    rows = []
    for comp, g in work.groupby("composition"):
        kr = float(g["keep_success"].mean())
        rr = float(g["replan_success"].mean())
        dom = "KEEP" if kr > rr else "REPLAN" if rr > kr else "TIE"
        orc = float(g["oracle_success"].mean())
        s4r = float(g["stage4_success"].mean())
        rows.append({
            "composition": comp,
            "n": len(g),
            "keep_success": kr,
            "replan_success": rr,
            "dominant_action": dom,
            "action_margin_abs": abs(kr-rr),
            "oracle_success": orc,
            "stage4_success": s4r,
            "stage4_to_oracle_headroom_pp": 100*(orc-s4r),
            "first_failure": first(comp),
        })
    comp_df = pd.DataFrame(rows).sort_values("composition").reset_index(drop=True)

    if target not in set(comp_df["composition"]):
        raise RuntimeError("Frozen 6B target missing from 6B02 data.")

    t = comp_df[comp_df["composition"] == target].iloc[0]
    target_dom = str(t["dominant_action"])
    target_sig = sig(target)
    target_first = first(target)

    pairs = []
    for _, s in comp_df.iterrows():
        source = str(s["composition"])
        if source == target:
            continue
        same_multiset = sig(source) == target_sig
        same_first = first(source) == target_first
        opposite = (
            target_dom in {"KEEP","REPLAN"}
            and str(s["dominant_action"]) in {"KEEP","REPLAN"}
            and str(s["dominant_action"]) != target_dom
        )
        qualifies = bool(
            int(s["n"]) >= MIN_N
            and float(s["oracle_success"]) >= MIN_ORACLE
            and float(s["action_margin_abs"]) >= MIN_ACTION_MARGIN
            and same_multiset
        )
        pairs.append({
            "source_composition": source,
            "target_composition": target,
            "source_n": int(s["n"]),
            "source_keep_success": float(s["keep_success"]),
            "source_replan_success": float(s["replan_success"]),
            "source_dominant_action": str(s["dominant_action"]),
            "source_action_margin_abs": float(s["action_margin_abs"]),
            "source_oracle_success": float(s["oracle_success"]),
            "source_stage4_success": float(s["stage4_success"]),
            "target_keep_success": float(t["keep_success"]),
            "target_replan_success": float(t["replan_success"]),
            "target_dominant_action": target_dom,
            "target_oracle_success": float(t["oracle_success"]),
            "target_stage4_success": float(t["stage4_success"]),
            "same_failure_multiset": same_multiset,
            "same_first_failure": same_first,
            "opposite_dominant_action": opposite,
            "qualifies": qualifies,
        })
    pair_df = pd.DataFrame(pairs)

    q = pair_df[pair_df["qualifies"]].copy()
    if q.empty:
        selected = None
        status = "NO_STAGE6C_SOURCE_TARGET_PAIR_QUALIFIED"
    else:
        q = q.sort_values(
            ["same_first_failure","opposite_dominant_action",
             "source_action_margin_abs","source_oracle_success","source_composition"],
            ascending=[False,False,False,False,True]
        )
        selected = q.iloc[0].to_dict()
        for k,v in list(selected.items()):
            if isinstance(v, np.bool_): selected[k] = bool(v)
            elif isinstance(v, np.integer): selected[k] = int(v)
            elif isinstance(v, np.floating): selected[k] = float(v)
        status = "SELECTED_STAGE6C_SOURCE_TARGET_PAIR"

    OUT_COMP.parent.mkdir(parents=True, exist_ok=True)
    OUT_SELECT.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(OUT_COMP, index=False)
    pair_df.to_csv(OUT_PAIR, index=False)

    payload = {
        "experiment": "Stage6 6C-01 selected source-target pair",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "selected_pair": selected,
        "final_stage6_seeds_used": False,
        "no_stage5_or_stage6A_or_stage6B_retuning": True,
    }
    OUT_SELECT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    OUT_SUM.write_text(json.dumps({
        **payload,
        "selection_rule": (
            "Source must use the same three failure families as the frozen 6B target, "
            "have n>=30, oracle>=0.95, and action margin>=0.50. Prefer same first "
            "failure, then opposite dominant action, then larger margin, higher oracle."
        ),
    }, indent=2), encoding="utf-8")

    print("="*126)
    print("STAGE 6C-01: CROSS-COMPOSITION SOURCE-TARGET AUDIT")
    print("="*126)
    print("Development only:             YES")
    print("Final Stage6 seeds touched:   NO")
    print("Frozen 6B target:")
    print(" ", target)
    print()
    print("COMPOSITION POLICY PROFILES")
    print("-"*126)
    print(comp_df[[
        "composition","n","keep_success","replan_success",
        "dominant_action","action_margin_abs","oracle_success",
        "stage4_success","stage4_to_oracle_headroom_pp"
    ]].to_string(index=False))
    print()
    print("SOURCE CANDIDATES")
    print("-"*126)
    print(pair_df[[
        "source_composition","source_n","source_keep_success",
        "source_replan_success","source_dominant_action",
        "same_first_failure","opposite_dominant_action","qualifies"
    ]].to_string(index=False))
    print()

    if selected is None:
        print("STATUS: NO_STAGE6C_SOURCE_TARGET_PAIR_QUALIFIED")
    else:
        print("SELECTED STAGE 6C SOURCE -> TARGET")
        print("SOURCE:")
        print(" ", selected["source_composition"])
        print("TARGET:")
        print(" ", selected["target_composition"])
        print()
        print(f"Source dominant action:       {selected['source_dominant_action']}")
        print(f"Target dominant action:       {selected['target_dominant_action']}")
        print(f"Same first failure:           {selected['same_first_failure']}")
        print(f"Opposite dominant action:     {selected['opposite_dominant_action']}")
        print()
        print("STATUS: SELECTED_STAGE6C_SOURCE_TARGET_PAIR")
        print("Next: 6C-02 compares cold-start vs source-memory transfer after the composition changes.")

    print()
    print("Saved:", OUT_COMP)
    print("Saved:", OUT_PAIR)
    print("Saved:", OUT_SELECT)
    print("Saved:", OUT_SUM)

if __name__ == "__main__":
    main()
