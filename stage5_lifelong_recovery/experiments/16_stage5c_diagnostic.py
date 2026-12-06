from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

PAIRED = STAGE5 / "data" / "experiment5B03_final_paired_with_stage3_gate.csv"
EPISODES = STAGE5 / "results" / "experiment5B03_final_bounded_memory_episodes.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
FREEZE_5B = STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json"

OUT_EP = STAGE5 / "results" / "experiment5C01_novelty_diagnostic_episodes.csv"
OUT_GROUP = STAGE5 / "results" / "experiment5C01_novelty_diagnostic_groups.csv"
OUT_JSON = STAGE5 / "results" / "experiment5C01_novelty_diagnostic_summary.json"

FEATURES = ["best3_p","last_action_changed_state","state_change_magnitude","ik_failed","estimated_shift_m_filled"]
DP_FEATURES = {
    "best3_p":"dp_local_best3_p",
    "last_action_changed_state":"dp_local_s2_last_action_changed_state",
    "state_change_magnitude":"dp_local_s2_state_change_magnitude",
    "ik_failed":"dp_local_s2_ik_failed",
    "estimated_shift_m_filled":"dp_local_s2_estimated_shift_m_filled",
}
BEST3_OFFSET=-0.20
LOCAL_RADIUS=0.50
MEMORY_BUDGET=100

def nearest_stats(q,X,actions):
    if len(X)==0:
        return {"nearest_any":np.nan,"nearest_keep":np.nan,"nearest_replan":np.nan,"count_r050":0,"count_r100":0}
    d=np.sqrt(((X-q)**2).sum(axis=1))
    out={"nearest_any":float(np.min(d)),"nearest_keep":np.nan,"nearest_replan":np.nan,
         "count_r050":int(np.sum(d<=0.50)),"count_r100":int(np.sum(d<=1.00))}
    k=np.flatnonzero(actions=="KEEP"); r=np.flatnonzero(actions=="REPLAN")
    if len(k): out["nearest_keep"]=float(np.min(d[k]))
    if len(r): out["nearest_replan"]=float(np.min(d[r]))
    return out

def local_ev(q,X,actions,rewards,action):
    idx=np.flatnonzero(actions==action)
    if len(idx)==0: return {"n":0,"fail":0,"success":0}
    d=np.sqrt(((X[idx]-q)**2).sum(axis=1)); local=d<=LOCAL_RADIUS
    if not np.any(local): return {"n":0,"fail":0,"success":0}
    rr=rewards[idx][local]
    return {"n":int(len(rr)),"fail":int(np.sum(rr==0)),"success":int(np.sum(rr==1))}

def consolidate(X,actions,rewards,timestamps):
    while len(X)>MEMORY_BUDGET:
        strata=[("KEEP",0),("KEEP",1),("REPLAN",0),("REPLAN",1)]
        counts={s:int(np.sum((actions==s[0])&(rewards==s[1]))) for s in strata}
        m=max(counts.values()); largest=[s for s,c in counts.items() if c==m]
        cand=[]
        for a,r in largest:
            idx=np.flatnonzero((actions==a)&(rewards==r))
            if len(idx): cand.append(idx[np.argmin(timestamps[idx])])
        ev=min(cand,key=lambda i:timestamps[i]); keep=np.ones(len(X),dtype=bool); keep[ev]=False
        X,actions,rewards,timestamps=X[keep],actions[keep],rewards[keep],timestamps[keep]
    return X,actions,rewards,timestamps

def safe_auc(y,s):
    y=np.asarray(y,int); s=np.asarray(s,float); m=np.isfinite(s); y=y[m]; s=s[m]
    if len(np.unique(y))<2:return np.nan
    pos=s[y==1]; neg=s[y==0]; wins=0.0; total=len(pos)*len(neg)
    for p in pos:
        wins += np.sum(p>neg)+0.5*np.sum(p==neg)
    return float(wins/total)

def main():
    for p in [PAIRED,EPISODES,STAGE4_MODEL,FREEZE_5B]:
        if not p.exists(): raise FileNotFoundError(p)
    freeze=json.loads(FREEZE_5B.read_text(encoding="utf-8"))
    if freeze["bounded_memory_rule"]["strategy"]!="STRATIFIED_ACTION_OUTCOME" or int(freeze["bounded_memory_rule"]["memory_budget"])!=100:
        raise RuntimeError("Frozen 5B rule mismatch.")

    paired=pd.read_csv(PAIRED); ep=pd.read_csv(EPISODES)
    if len(paired)!=600 or len(ep)!=600: raise RuntimeError("Expected 600 rows.")

    scaler=joblib.load(STAGE4_MODEL)["scaler"]
    Xraw=np.column_stack([pd.to_numeric(paired[DP_FEATURES[f]],errors="raise").astype(float).to_numpy() for f in FEATURES])
    Xraw[:,0]=np.clip(Xraw[:,0]+BEST3_OFFSET,0.0,1.0)
    Z=scaler.transform(Xraw)

    X=np.empty((0,len(FEATURES))); actions=np.array([],dtype=object); rewards=np.array([],dtype=int); ts=np.array([],dtype=int)
    rows=[]
    for i in range(600):
        q=Z[i]; base=str(ep["stage4_choice"].iloc[i]); alt="REPLAN" if base=="KEEP" else "KEEP"
        g=nearest_stats(q,X,actions); be=local_ev(q,X,actions,rewards,base); ae=local_ev(q,X,actions,rewards,alt)
        bs=int(ep["stage5B_bounded_success"].iloc[i]); os=int(ep["oracle_success"].iloc[i]); s4=int(ep["stage4_success"].iloc[i]); su=int(ep["stage5A_unbounded_success"].iloc[i])
        rows.append({
            "episode_index":i+1,"seed_base":ep["seed_base"].iloc[i],
            "recoverable_failure":int(bs==0 and os==1),
            "harmful_vs_stage4":int(bs==0 and s4==1),
            "unbounded_only_success":int(bs==0 and su==1),
            "nearest_any_distance":g["nearest_any"],"nearest_keep_distance":g["nearest_keep"],"nearest_replan_distance":g["nearest_replan"],
            "memory_count_within_050":g["count_r050"],"memory_count_within_100":g["count_r100"],
            "baseline_local_n":be["n"],"baseline_local_failures":be["fail"],"baseline_local_successes":be["success"],
            "alternate_local_n":ae["n"],"alternate_local_failures":ae["fail"],"alternate_local_successes":ae["success"],
            "memory_rows_pre_decision":len(X)
        })
        choice=str(ep["stage5B_bounded_choice"].iloc[i])
        X=np.vstack([X,q.reshape(1,-1)]); actions=np.append(actions,choice); rewards=np.append(rewards,bs); ts=np.append(ts,i+1)
        X,actions,rewards,ts=consolidate(X,actions,rewards,ts)

    out=pd.DataFrame(rows)
    out["score_nearest_any"]=out["nearest_any_distance"]
    out["score_inverse_local_support"]=1/(1+out["memory_count_within_050"].astype(float))
    out["score_baseline_evidence_scarcity"]=1/(1+out["baseline_local_n"].astype(float))
    out["score_action_distance_max"]=out[["nearest_keep_distance","nearest_replan_distance"]].max(axis=1)

    targets=["recoverable_failure","harmful_vs_stage4","unbounded_only_success"]
    scores=["score_nearest_any","score_inverse_local_support","score_baseline_evidence_scarcity","score_action_distance_max"]
    rr=[]
    for t in targets:
        for s in scores:
            rr.append({"target":t,"score":s,"auc_higher_means_more_insufficient":safe_auc(out[t],out[s]),
                       "target_n":int(out[t].sum()),"score_mean_target":float(out.loc[out[t]==1,s].mean()),
                       "score_mean_nontarget":float(out.loc[out[t]==0,s].mean())})
    group=pd.DataFrame(rr)
    best=group[group.target=="recoverable_failure"].sort_values("auc_higher_means_more_insufficient",ascending=False).iloc[0]
    summary={"experiment":"Stage5 5C-01 novelty diagnostic","n_episodes":600,
             "counts":{"recoverable_failures":int(out.recoverable_failure.sum()),"harmful_vs_stage4":int(out.harmful_vs_stage4.sum()),"unbounded_only_successes":int(out.unbounded_only_success.sum())},
             "best_recoverable_failure_score":{"score":str(best["score"]),"auc":float(best["auc_higher_means_more_insufficient"])},
             "status":"PASS_5C01_DIAGNOSTIC"}
    OUT_EP.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT_EP,index=False); group.to_csv(OUT_GROUP,index=False); OUT_JSON.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("="*110); print("STAGE 5C-01: NOVELTY / MEMORY-INSUFFICIENCY DIAGNOSTIC"); print("="*110)
    print("Counts:",summary["counts"]); print(); print(group.to_string(index=False)); print()
    print("Best recoverable-failure signal:",best["score"],"AUC=",round(float(best["auc_higher_means_more_insufficient"]),3))
    print("Saved:",OUT_EP); print("Saved:",OUT_GROUP); print("Saved:",OUT_JSON)

if __name__=="__main__":
    main()
