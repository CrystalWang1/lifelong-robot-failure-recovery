from __future__ import annotations
import argparse, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP, DATA, RES, MOD = ROOT/"experiments", ROOT/"data", ROOT/"results", ROOT/"models"
V2610 = EXP/"research_v26_10_joint_retention_gate.py"
ARES, ADATA, AMOD = RES/"v26_11_multiseed", DATA/"v26_11_multiseed", MOD/"v26_11_multiseed"
SEED_OUT = RES/"research_v26_11_seed_summary.csv"
ROUND_OUT = RES/"research_v26_11_round_summary.csv"
AGG_OUT = RES/"research_v26_11_aggregate_summary.csv"
CURVE_OUT = RES/"research_v26_11_learning_curve.png"

FILES = {
    "episodes": DATA/"research_v26_10_episodes.csv",
    "memory": DATA/"research_v26_10_new_validated_teacher_memory.csv",
    "training": DATA/"research_v26_10_training_history.csv",
    "kb": DATA/"research_v26_10_validated_recovery_kb.csv",
    "round": RES/"research_v26_10_round_summary.csv",
    "promotion": RES/"research_v26_10_promotion_history.csv",
    "curve": RES/"research_v26_10_learning_curve.png",
    "model": MOD/"open_world_v26_10_joint_retention_adaptive_xgb.joblib",
}

def args():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",default="44027,45027,46027")
    ap.add_argument("--rounds",type=int,default=4)
    ap.add_argument("--episodes-per-round",type=int,default=12)
    ap.add_argument("--model",default="qwen3:8b")
    ap.add_argument("--target-fraction",type=float,default=1.0)
    ap.add_argument("--prior-validated-memory",default=str(DATA/"research_v19_validated_llm_teaching.csv"))
    ap.add_argument("--update-min-new-validated",type=int,default=4)
    ap.add_argument("--augment-per-case",type=int,default=15)
    ap.add_argument("--teacher-weight",type=float,default=8.0)
    ap.add_argument("--replay-weight",type=float,default=1.0)
    ap.add_argument("--min-replay-agreement",type=float,default=0.995)
    ap.add_argument("--min-teaching-fit",type=float,default=0.95)
    ap.add_argument("--min-jam-joint-retention",type=float,default=0.95)
    ap.add_argument("--jam-retention-episodes",type=int,default=20)
    ap.add_argument("--ollama-timeout",type=int,default=600)
    ap.add_argument("--ollama-retries",type=int,default=2)
    return ap.parse_args()

def cp(src,dst):
    if src.exists():
        dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)

def archive(seed):
    rd,dd,md=ARES/f"seed_{seed}",ADATA/f"seed_{seed}",AMOD/f"seed_{seed}"
    for d in (rd,dd,md): d.mkdir(parents=True,exist_ok=True)
    cp(FILES["episodes"],dd/"episodes.csv"); cp(FILES["memory"],dd/"new_validated_teacher_memory.csv")
    cp(FILES["training"],dd/"training_history.csv"); cp(FILES["kb"],dd/"validated_recovery_kb.csv")
    cp(FILES["round"],rd/"round_summary.csv"); cp(FILES["promotion"],rd/"promotion_history.csv")
    cp(FILES["curve"],rd/"learning_curve.png"); cp(FILES["model"],md/"adaptive_xgb.joblib")
    for p in MOD.glob("research_v26_10_student_round_*.joblib"): cp(p,md/p.name)

def run_seed(seed,a):
    cmd=[sys.executable,str(V2610),"--rounds",str(a.rounds),"--episodes-per-round",str(a.episodes_per_round),
         "--seed",str(seed),"--model",a.model,"--target-fraction",str(a.target_fraction),
         "--prior-validated-memory",a.prior_validated_memory,"--update-min-new-validated",str(a.update_min_new_validated),
         "--augment-per-case",str(a.augment_per_case),"--teacher-weight",str(a.teacher_weight),
         "--replay-weight",str(a.replay_weight),"--min-replay-agreement",str(a.min_replay_agreement),
         "--min-teaching-fit",str(a.min_teaching_fit),"--min-jam-joint-retention",str(a.min_jam_joint_retention),
         "--jam-retention-episodes",str(a.jam_retention_episodes),"--ollama-timeout",str(a.ollama_timeout),
         "--ollama-retries",str(a.ollama_retries)]
    print("\n"+"="*140+f"\nV26.11 SEED {seed}\n"+"="*140)
    r=subprocess.run(cmd,cwd=ROOT)
    if r.returncode: raise RuntimeError(f"V26.10 failed for seed {seed}")
    archive(seed)

def summarize(seed):
    rd,dd=ARES/f"seed_{seed}",ADATA/f"seed_{seed}"
    rounds=pd.read_csv(rd/"round_summary.csv"); eps=pd.read_csv(dd/"episodes.csv")
    prom=rounds[rounds["model_promoted_after_round"].fillna(0).eq(1)]
    pr=int(prom.iloc[0]["round"]) if len(prom) else np.nan
    post=rounds[rounds["round"]>pr] if len(prom) else rounds.iloc[0:0]
    def pm(c): return float(prom.iloc[0][c]) if len(prom) else np.nan
    called=eps[eps["teacher_called"].eq(1)].copy()
    err=called["teacher_error_type"].fillna("").astype(str) if len(called) and "teacher_error_type" in called else pd.Series(dtype=str)
    acts=called["teacher_action"].fillna("").astype(str) if len(called) else pd.Series(dtype=str)
    return {
        "seed":seed,"n_episodes":len(eps),"promotion_occurred":int(len(prom)>0),"first_promotion_round":pr,
        "validated_memory_at_promotion":float(prom.iloc[0]["validated_memory_total"]) if len(prom) else np.nan,
        "round1_local_solve_rate":float(rounds.iloc[0]["local_solve_rate"]),
        "round1_teacher_escalation_rate":float(rounds.iloc[0]["teacher_escalation_rate"]),
        "final_local_solve_rate":float(rounds.iloc[-1]["local_solve_rate"]),
        "final_teacher_escalation_rate":float(rounds.iloc[-1]["teacher_escalation_rate"]),
        "final_overall_success_rate":float(rounds.iloc[-1]["overall_success_rate"]),
        "post_promotion_local_solve_rate":float(post["local_solve_rate"].mean()) if len(post) else np.nan,
        "post_promotion_teacher_escalation_rate":float(post["teacher_escalation_rate"].mean()) if len(post) else np.nan,
        "promotion_replay_agreement":pm("promotion_replay_agreement"),
        "promotion_teaching_fit":pm("promotion_teaching_fit"),
        "promotion_jam_task_success":pm("promotion_jam_execution_task_success_rate"),
        "promotion_jam_retry_motion_rate":pm("promotion_jam_execution_retry_motion_rate"),
        "promotion_jam_joint_retention":pm("promotion_jam_execution_joint_retention_rate"),
        "promotion_prior_validated_retention":pm("promotion_prior_validated_retention"),
        "teacher_timeout_count":int(err.eq("TIMEOUT").sum()),
        "teacher_parse_error_count":int(err.eq("PARSE_ERROR").sum()),
        "teacher_wrong_action_count":int((acts.ne("") & acts.ne("REPLAN_ARM_TO_OBSERVED_OBJECT")).sum()),
        "validated_teacher_examples_total":int(eps["teacher_success"].sum())
    }

def curve(df):
    try: import matplotlib.pyplot as plt
    except Exception: return
    g=df.groupby("round").agg(local=("local_solve_rate","mean"),teacher=("teacher_escalation_rate","mean"),overall=("overall_success_rate","mean")).reset_index()
    fig=plt.figure(figsize=(8,5)); ax=fig.add_subplot(111)
    ax.plot(g["round"],g["local"],marker="o",label="Local solve rate")
    ax.plot(g["round"],g["teacher"],marker="o",label="Teacher escalation rate")
    ax.plot(g["round"],g["overall"],marker="o",label="Overall verified success")
    ax.set_ylim(-.05,1.05); ax.set_xlabel("Round"); ax.set_ylabel("Mean rate across seeds")
    ax.set_title("V26.11 Multi-seed Joint-Retention Validation"); ax.legend(); fig.tight_layout(); fig.savefig(CURVE_OUT,dpi=180); plt.close(fig)

def main():
    a=args(); seeds=[int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    if not V2610.exists(): raise FileNotFoundError(V2610)
    for d in (ARES,ADATA,AMOD): d.mkdir(parents=True,exist_ok=True)
    rows=[]; rounds=[]
    for s in seeds:
        run_seed(s,a); rows.append(summarize(s))
        r=pd.read_csv(ARES/f"seed_{s}"/"round_summary.csv"); r.insert(0,"seed",s); rounds.append(r)
    sdf=pd.DataFrame(rows); rdf=pd.concat(rounds,ignore_index=True); sdf.to_csv(SEED_OUT,index=False); rdf.to_csv(ROUND_OUT,index=False)
    p=sdf[sdf["promotion_occurred"].eq(1)]
    agg=pd.DataFrame([{
        "n_seeds":len(sdf),"n_total_episodes":int(sdf["n_episodes"].sum()),"promotion_rate":float(sdf["promotion_occurred"].mean()),
        "mean_first_promotion_round":float(p["first_promotion_round"].mean()) if len(p) else np.nan,
        "mean_validated_memory_at_promotion":float(p["validated_memory_at_promotion"].mean()) if len(p) else np.nan,
        "mean_round1_local_solve_rate":float(sdf["round1_local_solve_rate"].mean()),
        "mean_final_local_solve_rate":float(sdf["final_local_solve_rate"].mean()),
        "mean_round1_teacher_escalation_rate":float(sdf["round1_teacher_escalation_rate"].mean()),
        "mean_final_teacher_escalation_rate":float(sdf["final_teacher_escalation_rate"].mean()),
        "mean_final_overall_success_rate":float(sdf["final_overall_success_rate"].mean()),
        "mean_post_promotion_local_solve_rate":float(p["post_promotion_local_solve_rate"].mean()) if len(p) else np.nan,
        "mean_post_promotion_teacher_escalation_rate":float(p["post_promotion_teacher_escalation_rate"].mean()) if len(p) else np.nan,
        "mean_promotion_replay_agreement":float(p["promotion_replay_agreement"].mean()) if len(p) else np.nan,
        "mean_promotion_teaching_fit":float(p["promotion_teaching_fit"].mean()) if len(p) else np.nan,
        "mean_promotion_jam_joint_retention":float(p["promotion_jam_joint_retention"].mean()) if len(p) else np.nan,
        "mean_promotion_prior_validated_retention":float(p["promotion_prior_validated_retention"].mean()) if len(p) else np.nan,
        "teacher_timeout_count":int(sdf["teacher_timeout_count"].sum()),
        "teacher_parse_error_count":int(sdf["teacher_parse_error_count"].sum()),
        "teacher_wrong_action_count":int(sdf["teacher_wrong_action_count"].sum()),
        "validated_teacher_examples_total":int(sdf["validated_teacher_examples_total"].sum())
    }]); agg.to_csv(AGG_OUT,index=False); curve(rdf)
    print("\n"+"="*150+"\nV26.11 MULTI-SEED JOINT-RETENTION VALIDATION: SEED SUMMARY\n"+"="*150); print(sdf.to_string(index=False))
    print("\n"+"="*150+"\nV26.11 AGGREGATE SUMMARY\n"+"="*150); print(agg.to_string(index=False))
    print("\nSaved:"); [print(" ",p) for p in (SEED_OUT,ROUND_OUT,AGG_OUT,CURVE_OUT,ARES,ADATA,AMOD)]

if __name__=="__main__": main()
