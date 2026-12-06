from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

PAIRED = STAGE5 / "data" / "experiment5B03_final_paired_with_stage3_gate.csv"
EP5B = STAGE5 / "results" / "experiment5B03_final_bounded_memory_episodes.csv"
STAGE4_MODEL = STAGE4 / "models" / "experiment09_frozen_observable_knn5.joblib"
GATE_MODEL = STAGE3 / "models" / "experiment10A_frozen_compact_gate.joblib"
FREEZE5B = STAGE5 / "config" / "experiment5B02_final_memory_rule_freeze.json"

OUT_EP = STAGE5 / "results" / "experiment5D02_teacher_execution_development_episodes.csv"
OUT_CURVE = STAGE5 / "results" / "experiment5D02_teacher_execution_development_curve.csv"
OUT_JSON = STAGE5 / "results" / "experiment5D02_teacher_execution_development_summary.json"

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
MIN_FAILURES=3
MEMORY_BUDGET=100
CHECKPOINTS=[0,10,25,50,100,200,300,450,600]

def opposite(a):
    return "REPLAN" if a=="KEEP" else "KEEP"

def stage4_predict(model,Xraw,fallback):
    scaler=model["scaler"]; Xmem=np.asarray(model["X_memory"],float); ymem=np.asarray(model["y_memory"]); k=int(model["k"])
    Z=scaler.transform(Xraw); pred=[]
    for i,q in enumerate(Z):
        d=np.sqrt(((Xmem-q)**2).sum(axis=1)); idx=np.argsort(d)[:min(k,len(d))]; w=1/np.maximum(d[idx],1e-9)
        kw=float(w[ymem[idx]=="KEEP"].sum()); rw=float(w[ymem[idx]=="REPLAN"].sum())
        pred.append(str(fallback[i]) if np.isclose(kw,rw) else ("KEEP" if kw>rw else "REPLAN"))
    return np.asarray(pred,dtype=object),Z

def local_evidence(q,X,actions,rewards,action):
    idx=np.flatnonzero(actions==action)
    if len(idx)==0:return 0,0,0
    d=np.sqrt(((X[idx]-q)**2).sum(axis=1)); local=d<=LOCAL_RADIUS
    if not np.any(local):return 0,0,0
    rr=rewards[idx][local]
    return int(len(rr)),int(np.sum(rr==0)),int(np.sum(rr==1))

def append_and_consolidate(X,actions,rewards,timestamps,q,action,reward,stamp):
    X=np.vstack([X,q.reshape(1,-1)]); actions=np.append(actions,action); rewards=np.append(rewards,int(reward)); timestamps=np.append(timestamps,int(stamp))
    while len(X)>MEMORY_BUDGET:
        strata=[("KEEP",0),("KEEP",1),("REPLAN",0),("REPLAN",1)]
        counts={s:int(np.sum((actions==s[0])&(rewards==s[1]))) for s in strata}
        m=max(counts.values()); largest=[s for s,c in counts.items() if c==m]; cand=[]
        for a,r in largest:
            idx=np.flatnonzero((actions==a)&(rewards==r))
            if len(idx): cand.append(idx[np.argmin(timestamps[idx])])
        ev=min(cand,key=lambda i:timestamps[i]); keep=np.ones(len(X),dtype=bool); keep[ev]=False
        X,actions,rewards,timestamps=X[keep],actions[keep],rewards[keep],timestamps[keep]
    return X,actions,rewards,timestamps

def main():
    for p in [PAIRED,EP5B,STAGE4_MODEL,GATE_MODEL,FREEZE5B]:
        if not p.exists(): raise FileNotFoundError(p)
    freeze=json.loads(FREEZE5B.read_text(encoding="utf-8"))
    br=freeze["bounded_memory_rule"]
    if br["strategy"]!="STRATIFIED_ACTION_OUTCOME" or int(br["memory_budget"])!=100:
        raise RuntimeError("Frozen 5B rule mismatch.")

    paired=pd.read_csv(PAIRED); ep5b=pd.read_csv(EP5B)
    if len(paired)!=600 or len(ep5b)!=600: raise RuntimeError("Expected 600 development episodes.")

    keep=pd.to_numeric(paired["15J_success"],errors="raise").astype(int).to_numpy()
    replan=pd.to_numeric(paired["15K_v2_success"],errors="raise").astype(int).to_numpy()
    oracle=np.maximum(keep,replan)

    Xraw=np.column_stack([pd.to_numeric(paired[DP_FEATURES[f]],errors="raise").astype(float).to_numpy() for f in FEATURES])
    Xraw[:,0]=np.clip(Xraw[:,0]+BEST3_OFFSET,0.0,1.0)

    gate=joblib.load(GATE_MODEL)
    gate_df=pd.DataFrame({
        "dp_local_best3_p":Xraw[:,0],
        "dp_local_s2_last_action_changed_state":Xraw[:,1],
        "dp_local_s2_state_change_magnitude":Xraw[:,2],
        "dp_local_s2_ik_failed":Xraw[:,3],
        "dp_local_s2_estimated_shift_m_filled":Xraw[:,4],
    })[list(gate["features"])]
    gp=gate["pipeline"].predict_proba(gate_df)[:,1]
    stage3_choice=np.where(gp>=float(gate["decision_threshold"]),"REPLAN","KEEP")

    mem=joblib.load(STAGE4_MODEL)
    stage4_choice,Z=stage4_predict(mem,Xraw,stage3_choice)

    X=np.empty((0,len(FEATURES)),float); actions=np.array([],dtype=object); rewards=np.array([],dtype=int); timestamps=np.array([],dtype=int)

    rows=[]; total_teacher_calls=0; teacher_successes=0; cumulative_successes=0; c_stage4=0; c_oracle=0; stamp=0
    curve=[{"episodes_seen":0,"stage4_success":np.nan,"stage5D_success":np.nan,"oracle_success":np.nan,"teacher_calls":0,"teacher_call_rate":np.nan,"teacher_successes":0,"memory_rows":0}]

    for i in range(600):
        q=Z[i]; baseline=str(stage4_choice[i]); alt_baseline=opposite(baseline)
        _,base_fail,base_successes=local_evidence(q,X,actions,rewards,baseline)
        _,alt_fail,_=local_evidence(q,X,actions,rewards,alt_baseline)
        override=(base_fail>=MIN_FAILURES and base_successes==0 and alt_fail<MIN_FAILURES)
        first_action=alt_baseline if override else baseline
        first_success=int(replan[i] if first_action=="REPLAN" else keep[i])

        stamp+=1
        X,actions,rewards,timestamps=append_and_consolidate(X,actions,rewards,timestamps,q,first_action,first_success,stamp)

        teacher_called=False; teacher_action=None; teacher_success=None
        if first_success==0:
            teacher_called=True; total_teacher_calls+=1
            teacher_action=opposite(first_action)
            teacher_success=int(replan[i] if teacher_action=="REPLAN" else keep[i])
            stamp+=1
            X,actions,rewards,timestamps=append_and_consolidate(X,actions,rewards,timestamps,q,teacher_action,teacher_success,stamp)
            teacher_successes+=teacher_success
            episode_success=teacher_success
        else:
            episode_success=1

        cumulative_successes+=episode_success
        stage4_success=int(replan[i] if baseline=="REPLAN" else keep[i])
        c_stage4+=stage4_success; c_oracle+=int(oracle[i])

        rows.append({
            "episode_index":i+1,
            "seed_base":paired["seed_base"].iloc[i],
            "stage4_choice":baseline,
            "stage4_success":stage4_success,
            "stage5D_first_action":first_action,
            "stage5D_first_action_success":first_success,
            "stage5D_override":bool(override),
            "teacher_called":bool(teacher_called),
            "teacher_action":teacher_action,
            "teacher_action_success":teacher_success,
            "stage5D_episode_success":int(episode_success),
            "oracle_success":int(oracle[i]),
            "memory_rows_after_episode":int(len(X)),
            "teacher_calls_cumulative":int(total_teacher_calls),
        })

        n=i+1
        if n in CHECKPOINTS:
            curve.append({
                "episodes_seen":n,
                "stage4_success":c_stage4/n,
                "stage5D_success":cumulative_successes/n,
                "oracle_success":c_oracle/n,
                "teacher_calls":total_teacher_calls,
                "teacher_call_rate":total_teacher_calls/n,
                "teacher_successes":teacher_successes,
                "memory_rows":int(len(X)),
            })

    out=pd.DataFrame(rows); curve_df=pd.DataFrame(curve)
    stage5d_rate=float(out["stage5D_episode_success"].mean())
    stage4_rate=float(out["stage4_success"].mean())
    oracle_rate=float(out["oracle_success"].mean())
    call_rate=float(out["teacher_called"].mean())
    first_action_rate=float(out["stage5D_first_action_success"].mean())
    teacher_precision=teacher_successes/total_teacher_calls if total_teacher_calls else 0.0

    thirds=[]
    for label,lo,hi in [("early_1_200",0,200),("middle_201_400",200,400),("late_401_600",400,600)]:
        sub=out.iloc[lo:hi]
        thirds.append({"segment":label,"episodes":len(sub),"teacher_calls":int(sub["teacher_called"].sum()),"teacher_call_rate":float(sub["teacher_called"].mean()),"stage5D_success":float(sub["stage5D_episode_success"].mean())})

    summary={
        "experiment":"Stage5 5D-02 executable teacher protocol development replay",
        "development_source":"Completed Stage5B final stream reused only as Stage5D development data.",
        "new_stage5D_prospective_seeds_used":False,
        "teacher_protocol":{
            "trigger":"after every verified first-action failure",
            "teacher_proposal":"opposite recovery decision from failed first action",
            "proposal_is_executed":True,
            "teacher_outcome_verified":True,
            "memory_update":"store both verified first-action outcome and verified teacher-action outcome, then apply frozen 100-record stratified consolidation",
            "counterfactual_used_before_teacher_call":False,
        },
        "results":{
            "stage4_success_rate":stage4_rate,
            "stage5D_first_action_success_rate":first_action_rate,
            "stage5D_final_success_rate":stage5d_rate,
            "oracle_success_rate":oracle_rate,
            "teacher_calls":int(total_teacher_calls),
            "teacher_call_rate":call_rate,
            "teacher_successes":int(teacher_successes),
            "teacher_precision":teacher_precision,
            "final_memory_rows":int(len(X)),
            "teacher_dependence_by_segment":thirds,
        },
        "status":"PASS_5D02_DEVELOPMENT_REPLAY",
    }

    OUT_EP.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT_EP,index=False); curve_df.to_csv(OUT_CURVE,index=False); OUT_JSON.write_text(json.dumps(summary,indent=2),encoding="utf-8")

    print("="*124); print("STAGE 5D-02: EXECUTABLE TEACHER PROTOCOL — DEVELOPMENT REPLAY"); print("="*124)
    print("Development-only."); print("New Stage5D prospective seeds used: NO"); print()
    print("Teacher protocol:")
    print("  trigger:          after verified first-action failure")
    print("  teacher proposal: opposite recovery decision")
    print("  proposal executed and verified: YES")
    print("  teacher outcome retained as factual memory: YES")
    print("  pre-call counterfactual lookup: NO"); print()
    print("RESULTS"); print("-"*124)
    print(f"Stage4 success:               {stage4_rate:.3%}")
    print(f"Stage5D first-action success: {first_action_rate:.3%}")
    print(f"Stage5D final success:        {stage5d_rate:.3%}")
    print(f"Oracle ceiling:               {oracle_rate:.3%}")
    print(f"Teacher calls:                {total_teacher_calls}")
    print(f"Teacher call rate:            {call_rate:.3%}")
    print(f"Teacher successful rescues:   {teacher_successes}")
    print(f"Teacher precision:            {teacher_precision:.3%}")
    print(f"Final bounded memory rows:    {len(X)}"); print()
    print("TEACHER DEPENDENCE BY DEPLOYMENT SEGMENT"); print("-"*124)
    print(pd.DataFrame(thirds).to_string(index=False)); print()
    print("LEARNING CURVE"); print("-"*124); print(curve_df.to_string(index=False)); print()
    print("Saved:",OUT_EP); print("Saved:",OUT_CURVE); print("Saved:",OUT_JSON); print()
    print("STATUS: PASS_5D02_DEVELOPMENT_REPLAY")

if __name__=="__main__":
    main()
