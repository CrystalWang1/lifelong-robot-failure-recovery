from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

BASE10B = STAGE3 / "experiments" / "10B_prospective_frozen_gate_validation.py"
BASE14G = STAGE3 / "experiments" / "14G_true_ood_slip_frozen_gate_validation.py"
TEMP10B = STAGE3 / "experiments" / "_stage6D02_final_10B_TEMP.py"
TEMP14G = STAGE3 / "experiments" / "_stage6D02_final_14G_TEMP.py"

PROTOCOL = STAGE6 / "config" / "experiment6D01_final_prospective_protocol.json"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"

CLONE_ROOT = STAGE6 / "_experiment6D02_final_clone"

JSONL_PATH = STAGE6 / "results" / "experiment6D02_final_snapshots.jsonl"
FLAT_PATH = STAGE6 / "data" / "experiment6D02_final_decision_points.csv"
MERGED_PATH = STAGE6 / "data" / "experiment6D02_final_paired.csv"
PER_SEED_PATH = STAGE6 / "results" / "experiment6D02_final_per_seed.csv"
STATS_PATH = STAGE6 / "results" / "experiment6D02_final_paired_tests.csv"
SUMMARY_PATH = STAGE6 / "results" / "experiment6D02_final_generator_summary.json"
STDOUT_PATH = STAGE6 / "results" / "experiment6D02_final_stdout.txt"
SEED_MANIFEST_PATH = STAGE6 / "results" / "experiment6D02_final_seed_manifest.json"
SLIP_LOG = STAGE6 / "results" / "experiment6D02_final_runtime_slip.jsonl"

OUT_STREAM = STAGE6 / "results" / "experiment6D02_final_deployment_stream.csv"
OUT_EPISODES = STAGE6 / "results" / "experiment6D02_final_open_world_episodes.csv"
OUT_PHASES = STAGE6 / "results" / "experiment6D02_final_phase_summary.csv"
OUT_HARD_CURVE = STAGE6 / "results" / "experiment6D02_final_hard_composition_curve.csv"
OUT_FINAL = STAGE6 / "results" / "experiment6D02_final_open_world_summary.json"

FINAL_SEEDS = [9030027,9130027,9230027,9330027,9430027,9530027,9630027,9730027,9830027,9930027]
TARGET = "TRANSIENT_ACTUATOR_JAM -> POST_GRASP_OBJECT_LOSS -> TRANSIENT_IK_FAILURE"

BEST3_OFFSET = -0.20
LOCAL_RADIUS = 0.50
MIN_VERIFIED_FAILURES = 3
MEMORY_BUDGET = 100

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


def replace_assignment(text, name, expr):
    pat = rf"^{re.escape(name)}\s*=.*$"
    replacement = f"{name} = {expr}"
    text2, n = re.subn(
        pat,
        lambda m: replacement,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(f"Could not patch assignment: {name}")
    return text2


def patch_generator_scripts():
    text = BASE10B.read_text(encoding="utf-8")
    for name, path in [
        ("CLONE_ROOT", CLONE_ROOT),
        ("JSONL_PATH", JSONL_PATH),
        ("FLAT_PATH", FLAT_PATH),
        ("MERGED_PATH", MERGED_PATH),
        ("PER_SEED_PATH", PER_SEED_PATH),
        ("STATS_PATH", STATS_PATH),
        ("SUMMARY_PATH", SUMMARY_PATH),
        ("STDOUT_PATH", STDOUT_PATH),
        ("SEED_MANIFEST_PATH", SEED_MANIFEST_PATH),
    ]:
        text = replace_assignment(text, name, f'Path(r"{path}")')

    text = replace_assignment(text, "NEW_SEED_BASES", str(FINAL_SEEDS))

    swaps = [
        ("300/300", "600/600"),
        ("len(paired) != 300", "len(paired) != 600"),
        ("len(snap) != 300", "len(snap) != 600"),
        ('"planned_n_seed_sets": 5', '"planned_n_seed_sets": 10'),
        ('"planned_total_episodes": 300', '"planned_total_episodes": 600'),
        ('"n_episodes": 300', '"n_episodes": 600'),
    ]
    for old, new in swaps:
        text = text.replace(old, new)

    TEMP10B.write_text(text, encoding="utf-8")

    text = BASE14G.read_text(encoding="utf-8")
    text = text.replace(
        '"10B_prospective_frozen_gate_validation.py"',
        f'"{TEMP10B.name}"',
        1,
    )
    text = replace_assignment(text, "OOD_MIN", "0.17")
    text = replace_assignment(text, "OOD_MAX", "0.21")
    text = replace_assignment(text, "NEW_SEEDS", str(FINAL_SEEDS))
    text = replace_assignment(text, "CLONE", f'Path(r"{CLONE_ROOT}")')
    text = replace_assignment(text, "SLIP_LOG", f'Path(r"{SLIP_LOG}")')

    # Give the temporary 14G wrapper unique final-Stage6D output names.
    # This avoids colliding with the already-completed Stage3 prospective test.
    output_name_swaps = {
        "experiment14G_true_ood_summary.json": "experiment6D02_final_true_ood_summary.json",
        "experiment14G_true_ood_per_seed.csv": "experiment6D02_final_true_ood_per_seed.csv",
        "experiment14G_15L_stdout.txt": "experiment6D02_final_15L_stdout.txt",
        "experiment14G_seed_manifest.json": "experiment6D02_final_14G_seed_manifest.json",
    }
    for old_name, new_name in output_name_swaps.items():
        text = text.replace(old_name, new_name)

    TEMP14G.write_text(text, encoding="utf-8")


def run_generator():
    try:
        patch_generator_scripts()
        result = subprocess.run(
            [sys.executable, str(TEMP14G)],
            cwd=str(STAGE3),
            capture_output=True,
            text=True,
        )
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr, file=sys.stderr)
            raise RuntimeError("Final prospective generator failed.")
    finally:
        for p in [TEMP10B, TEMP14G]:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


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


def consolidate(memory):
    while len(memory) > MEMORY_BUDGET:
        strata = {("KEEP",1):[],("KEEP",0):[],("REPLAN",1):[],("REPLAN",0):[]}
        for i,r in enumerate(memory):
            strata[(r["decision"], int(r["outcome"]))].append(i)
        mx = max(len(v) for v in strata.values())
        tied = [k for k,v in strata.items() if len(v)==mx]
        cand = []
        for k in tied:
            for idx in strata[k]:
                cand.append((memory[idx]["age"], idx))
        _, idx = min(cand)
        memory.pop(idx)


def local_counts(memory, q, scaler, action):
    rows = [r for r in memory if r["decision"] == action]
    if not rows:
        return {"failures":0,"successes":0,"n":0}
    X = np.vstack([r["x"] for r in rows])
    Z = scaler.transform(X)
    qz = scaler.transform(q.reshape(1,-1))[0]
    d = np.sqrt(((Z-qz)**2).sum(axis=1))
    mask = d <= LOCAL_RADIUS
    vals = [rows[i]["outcome"] for i,m in enumerate(mask) if m]
    return {
        "failures": int(sum(v==0 for v in vals)),
        "successes": int(sum(v==1 for v in vals)),
        "n": int(len(vals)),
    }


def continual_choice(memory, q, scaler, baseline):
    alt = "REPLAN" if baseline == "KEEP" else "KEEP"
    b = local_counts(memory, q, scaler, baseline)
    a = local_counts(memory, q, scaler, alt)
    override = (
        b["failures"] >= MIN_VERIFIED_FAILURES
        and b["successes"] == 0
        and a["failures"] < MIN_VERIFIED_FAILURES
    )
    return (alt if override else baseline), override


def prepare_fresh():
    df = pd.read_csv(MERGED_PATH)
    if len(df) != 600:
        raise RuntimeError(f"Expected 600 fresh episodes, got {len(df)}")

    X = np.column_stack([
        pd.to_numeric(df[DP_FEATURES[f]], errors="raise").astype(float).to_numpy()
        for f in FEATURES
    ])
    X[:,0] = np.clip(X[:,0] + BEST3_OFFSET, 0, 1)

    keep = pd.to_numeric(df["15J_success"], errors="raise").astype(int).to_numpy()
    replan = pd.to_numeric(df["15K_v2_success"], errors="raise").astype(int).to_numpy()

    gate = joblib.load(GATE_MODEL)
    gdf = pd.DataFrame({
        "dp_local_best3_p": X[:,0],
        "dp_local_s2_last_action_changed_state": X[:,1],
        "dp_local_s2_state_change_magnitude": X[:,2],
        "dp_local_s2_ik_failed": X[:,3],
        "dp_local_s2_estimated_shift_m_filled": X[:,4],
    })[list(gate["features"])]
    p = gate["pipeline"].predict_proba(gdf)[:,1]
    s3 = np.where(p >= float(gate["decision_threshold"]), "REPLAN", "KEEP")

    s4model = joblib.load(STAGE4_MODEL)
    s4 = stage4_predict(s4model, X, s3)

    w = df[["seed_set","seed_base","seed","trial","failure1","failure2","failure3"]].copy()
    for j,f in enumerate(FEATURES):
        w[f] = X[:,j]
    w["keep_success"] = keep
    w["replan_success"] = replan
    w["oracle_success"] = np.maximum(keep,replan)
    w["stage4_choice"] = s4
    w["stage4_success"] = np.where(s4=="REPLAN", replan, keep)
    w["composition"] = (
        w["failure1"].astype(str)+" -> "+w["failure2"].astype(str)+" -> "+w["failure3"].astype(str)
    )
    return w, s4model["scaler"]


def select_stream(w):
    w = w.sort_values(["seed_set","trial","seed"]).reset_index(drop=True)

    p1 = w[w["failure1"] != "TRANSIENT_ACTUATOR_JAM"].head(100).copy()
    p2 = w[(w["failure1"] == "TRANSIENT_ACTUATOR_JAM") & (w["composition"] != TARGET)].head(150).copy()
    p3 = w[w["composition"] == TARGET].head(50).copy()

    if len(p1) != 100 or len(p2) != 150 or len(p3) != 50:
        raise RuntimeError(
            f"Frozen stream cannot be constructed exactly: phase sizes "
            f"{len(p1)}, {len(p2)}, {len(p3)}"
        )

    p1["phase"]="PHASE1_GENERAL"
    p2["phase"]="PHASE2_JAM_SHIFT"
    p3["phase"]="PHASE3_HARD_COMPOSITION"

    stream = pd.concat([p1,p2,p3],ignore_index=True)
    stream["deployment_episode"] = np.arange(1,len(stream)+1)
    return stream


def run_policy(stream, scaler):
    memory=[]
    age=0
    rows=[]
    for _,r in stream.iterrows():
        q=np.array([float(r[f]) for f in FEATURES],float)
        baseline=str(r["stage4_choice"])
        first_choice, override = continual_choice(memory,q,scaler,baseline)
        first_success = int(r["replan_success"] if first_choice=="REPLAN" else r["keep_success"])

        teacher_called = first_success == 0
        final_choice = first_choice
        final_success = first_success
        teacher_rescue = False

        age += 1
        memory.append({"age":age,"x":q.copy(),"decision":first_choice,"outcome":first_success})
        consolidate(memory)

        if teacher_called:
            teacher_choice = "REPLAN" if first_choice=="KEEP" else "KEEP"
            teacher_success = int(r["replan_success"] if teacher_choice=="REPLAN" else r["keep_success"])
            age += 1
            memory.append({"age":age,"x":q.copy(),"decision":teacher_choice,"outcome":teacher_success})
            consolidate(memory)
            final_choice = teacher_choice
            final_success = teacher_success
            teacher_rescue = teacher_success == 1

        rows.append({
            "deployment_episode":int(r["deployment_episode"]),
            "phase":r["phase"],
            "seed_set":int(r["seed_set"]),
            "seed_base":int(r["seed_base"]),
            "seed":int(r["seed"]),
            "trial":int(r["trial"]),
            "composition":r["composition"],
            "stage4_choice":baseline,
            "stage4_success":int(r["stage4_success"]),
            "stage5d_first_choice":first_choice,
            "stage5d_first_success":first_success,
            "override":bool(override),
            "teacher_called":bool(teacher_called),
            "teacher_rescue":bool(teacher_rescue),
            "stage5d_final_choice":final_choice,
            "stage5d_final_success":final_success,
            "oracle_success":int(r["oracle_success"]),
            "memory_rows":len(memory),
        })
    return pd.DataFrame(rows)


def summarize(ep):
    phase_rows=[]
    for phase,g in ep.groupby("phase",sort=False):
        phase_rows.append({
            "phase":phase,
            "n":len(g),
            "stage4_success":float(g["stage4_success"].mean()),
            "first_success":float(g["stage5d_first_success"].mean()),
            "final_success":float(g["stage5d_final_success"].mean()),
            "oracle_success":float(g["oracle_success"].mean()),
            "teacher_call_rate":float(g["teacher_called"].mean()),
            "teacher_rescue_rate":float(g["teacher_rescue"].mean()),
        })
    phases=pd.DataFrame(phase_rows)

    hard=ep[ep["phase"]=="PHASE3_HARD_COMPOSITION"].copy()
    curve=[]
    for n in [5,10,20,30,40,50]:
        g=hard.head(n)
        curve.append({
            "hard_exposures_seen":n,
            "stage4_cumulative_success":float(g["stage4_success"].mean()),
            "first_cumulative_success":float(g["stage5d_first_success"].mean()),
            "final_cumulative_success":float(g["stage5d_final_success"].mean()),
            "oracle_cumulative_success":float(g["oracle_success"].mean()),
            "teacher_calls":int(g["teacher_called"].sum()),
        })
    return phases,pd.DataFrame(curve)


def main():
    protocol=json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("status")!="STAGE6D01_FINAL_PROTOCOL_FROZEN":
        raise RuntimeError("6D01 protocol not frozen.")

    print("="*126)
    print("STAGE 6D-02 — FINAL PROSPECTIVE OPEN-WORLD RUN")
    print("="*126)
    print("Using reserved final seeds exactly once:")
    print(" ",FINAL_SEEDS)
    print()

    # Resume from the salvaged 600-row final paired file if present.
    # This avoids re-running final reserved seeds after the completed simulator run.
    if MERGED_PATH.exists():
        import pandas as _pd
        _m = _pd.read_csv(MERGED_PATH)
        if len(_m) != 600:
            raise RuntimeError(
                f"Existing salvaged final paired file has {len(_m)} rows, expected 600."
            )
        print("Using salvaged completed 600-episode final run; simulator will NOT be rerun.")
    else:
        run_generator()

    w, scaler = prepare_fresh()
    stream = select_stream(w)
    ep = run_policy(stream, scaler)
    phases, hard_curve = summarize(ep)

    stream.to_csv(OUT_STREAM,index=False)
    ep.to_csv(OUT_EPISODES,index=False)
    phases.to_csv(OUT_PHASES,index=False)
    hard_curve.to_csv(OUT_HARD_CURVE,index=False)

    stage4=float(ep["stage4_success"].mean())
    first=float(ep["stage5d_first_success"].mean())
    final=float(ep["stage5d_final_success"].mean())
    oracle=float(ep["oracle_success"].mean())
    teacher_rate=float(ep["teacher_called"].mean())
    rescues=int(ep["teacher_rescue"].sum())
    max_mem=int(ep["memory_rows"].max())
    hard_final=float(phases.loc[phases["phase"]=="PHASE3_HARD_COMPOSITION","final_success"].iloc[0])
    min_phase=float(phases["final_success"].min())

    crit=protocol["success_criteria"]
    checks={
        "overall_final_recovery": final >= crit["overall_final_recovery_min"],
        "gap_to_oracle": 100*(oracle-final) <= crit["gap_to_oracle_pp_max"],
        "first_action_gain_vs_stage4": 100*(first-stage4) >= crit["first_action_gain_vs_stage4_pp_min"],
        "teacher_call_rate": teacher_rate <= crit["teacher_call_rate_max"],
        "memory_budget": max_mem <= crit["memory_rows_max"],
        "hard_composition_final": hard_final >= crit["hard_composition_final_recovery_min"],
        "phase_floor": min_phase >= crit["each_phase_final_recovery_min"],
    }
    passed=all(checks.values())
    status="PASS_STAGE6D02_FINAL_PROSPECTIVE_OPEN_WORLD" if passed else "QUALIFIED_STAGE6D02_FINAL_PROSPECTIVE_OPEN_WORLD"

    summary={
        "status":status,
        "final_seeds":FINAL_SEEDS,
        "n":len(ep),
        "overall":{
            "stage4_success":stage4,
            "stage5d_first_success":first,
            "stage5d_final_success":final,
            "oracle_success":oracle,
            "first_gain_vs_stage4_pp":100*(first-stage4),
            "final_gain_vs_stage4_pp":100*(final-stage4),
            "gap_to_oracle_pp":100*(oracle-final),
            "teacher_call_rate":teacher_rate,
            "teacher_calls":int(ep["teacher_called"].sum()),
            "successful_teacher_rescues":rescues,
            "max_memory_rows":max_mem,
        },
        "phase_summary":phases.to_dict(orient="records"),
        "hard_curve":hard_curve.to_dict(orient="records"),
        "success_checks":checks,
        "all_success_criteria_met":passed,
    }
    OUT_FINAL.write_text(json.dumps(summary,indent=2),encoding="utf-8")

    print("OVERALL FINAL RESULTS")
    print("-"*126)
    print(f"Frozen Stage4:                  {stage4:.3%}")
    print(f"Stage5D first action:           {first:.3%}")
    print(f"Stage5D final after teacher:    {final:.3%}")
    print(f"Oracle:                         {oracle:.3%}")
    print(f"First gain vs Stage4:           {100*(first-stage4):+.2f} pp")
    print(f"Final gain vs Stage4:           {100*(final-stage4):+.2f} pp")
    print(f"Gap to oracle:                  {100*(oracle-final):.2f} pp")
    print(f"Teacher call rate:              {teacher_rate:.3%}")
    print(f"Successful teacher rescues:     {rescues}")
    print(f"Maximum memory rows:            {max_mem}")
    print()

    print("PHASE SUMMARY")
    print("-"*126)
    print(phases.to_string(index=False))
    print()

    print("HARD-COMPOSITION LEARNING CURVE")
    print("-"*126)
    print(hard_curve.to_string(index=False))
    print()

    print("PREDECLARED SUCCESS CHECKS")
    print("-"*126)
    for k,v in checks.items():
        print(f"{k:35s} {v}")
    print()
    print("ALL SUCCESS CRITERIA MET:", passed)
    print("Saved:",OUT_STREAM)
    print("Saved:",OUT_EPISODES)
    print("Saved:",OUT_PHASES)
    print("Saved:",OUT_HARD_CURVE)
    print("Saved:",OUT_FINAL)
    print()
    print("STATUS:",status)


if __name__=="__main__":
    main()
