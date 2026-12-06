from pathlib import Path
import json, joblib, numpy as np, pandas as pd

S3=Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
S4=Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")
S5=Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
P=S5/"data"/"experiment5B03_final_paired_with_stage3_gate.csv"
M4=S4/"models"/"experiment09_frozen_observable_knn5.joblib"
G=S3/"models"/"experiment10A_frozen_compact_gate.joblib"
OUT1=S5/"results"/"experiment5D03_teacher_memory_ablation_episodes.csv"
OUT2=S5/"results"/"experiment5D03_teacher_memory_ablation_summary.csv"
OUT3=S5/"results"/"experiment5D03_teacher_memory_ablation.json"
F=["best3_p","last_action_changed_state","state_change_magnitude","ik_failed","estimated_shift_m_filled"]
C={"best3_p":"dp_local_best3_p","last_action_changed_state":"dp_local_s2_last_action_changed_state","state_change_magnitude":"dp_local_s2_state_change_magnitude","ik_failed":"dp_local_s2_ik_failed","estimated_shift_m_filled":"dp_local_s2_estimated_shift_m_filled"}
R=.50; B=100; TH=3

def opp(a): return "REPLAN" if a=="KEEP" else "KEEP"

def s4pred(model,X,fallback):
    sc=model["scaler"]; Xm=np.asarray(model["X_memory"],float); ym=np.asarray(model["y_memory"]); k=int(model["k"])
    Z=sc.transform(X); out=[]
    for i,q in enumerate(Z):
        d=np.sqrt(((Xm-q)**2).sum(1)); ix=np.argsort(d)[:k]; w=1/np.maximum(d[ix],1e-9)
        kw=w[ym[ix]=="KEEP"].sum(); rw=w[ym[ix]=="REPLAN"].sum()
        out.append(str(fallback[i]) if np.isclose(kw,rw) else ("KEEP" if kw>rw else "REPLAN"))
    return np.array(out,dtype=object),Z

def ev(q,X,A,Y,a):
    ix=np.flatnonzero(A==a)
    if len(ix)==0:return 0,0,0
    d=np.sqrt(((X[ix]-q)**2).sum(1)); m=d<=R
    if not m.any():return 0,0,0
    y=Y[ix][m]; return len(y),int((y==0).sum()),int((y==1).sum())

def add(X,A,Y,T,q,a,y,t):
    X=np.vstack([X,q]); A=np.append(A,a); Y=np.append(Y,y); T=np.append(T,t)
    while len(X)>B:
        strata=[("KEEP",0),("KEEP",1),("REPLAN",0),("REPLAN",1)]
        cnt={s:int(((A==s[0])&(Y==s[1])).sum()) for s in strata}; mx=max(cnt.values())
        cand=[]
        for s in strata:
            if cnt[s]==mx:
                ix=np.flatnonzero((A==s[0])&(Y==s[1]))
                if len(ix): cand.append(ix[np.argmin(T[ix])])
        j=min(cand,key=lambda z:T[z]); m=np.ones(len(X),bool); m[j]=False
        X,A,Y,T=X[m],A[m],Y[m],T[m]
    return X,A,Y,T

def run(name,retain,K,Rp,S4c,Z,seeds):
    X=np.empty((0,5)); A=np.array([],object); Y=np.array([],int); T=np.array([],int); t=0; rows=[]
    for i,q in enumerate(Z):
        base=S4c[i]; alt=opp(base); _,bf,bs=ev(q,X,A,Y,base); _,af,_=ev(q,X,A,Y,alt)
        override=bf>=TH and bs==0 and af<TH
        first=alt if override else base
        fs=int(Rp[i] if first=="REPLAN" else K[i])
        t+=1; X,A,Y,T=add(X,A,Y,T,q,first,fs,t)
        call=fs==0; ta=None; ts=None
        if call:
            ta=opp(first); ts=int(Rp[i] if ta=="REPLAN" else K[i])
            if retain:
                t+=1; X,A,Y,T=add(X,A,Y,T,q,ta,ts,t)
            final=ts
        else: final=1
        rows.append([name,i+1,seeds[i],int(retain),first,fs,int(override),int(call),ta,ts,int(final),len(X)])
    df=pd.DataFrame(rows,columns=["policy","episode_index","seed_base","retain_teacher_outcome","first_action","first_action_success","override","teacher_called","teacher_action","teacher_success","final_success","memory_rows"])
    seg=[]
    for lab,lo,hi in [("early_1_200",0,200),("middle_201_400",200,400),("late_401_600",400,600)]:
        z=df.iloc[lo:hi]; seg.append({"policy":name,"segment":lab,"teacher_call_rate":z.teacher_called.mean(),"first_action_success_rate":z.first_action_success.mean(),"final_success_rate":z.final_success.mean()})
    s={"policy":name,"retain_teacher_outcome":retain,"first_action_success_rate":df.first_action_success.mean(),"final_success_rate":df.final_success.mean(),"teacher_calls":int(df.teacher_called.sum()),"teacher_call_rate":df.teacher_called.mean(),"teacher_successes":int(pd.to_numeric(df.teacher_success,errors="coerce").fillna(0).sum()),"final_memory_rows":int(df.memory_rows.iloc[-1])}
    return df,s,seg

def main():
    p=pd.read_csv(P); K=pd.to_numeric(p["15J_success"]).astype(int).to_numpy(); Rp=pd.to_numeric(p["15K_v2_success"]).astype(int).to_numpy()
    X=np.column_stack([pd.to_numeric(p[C[f]]).astype(float).to_numpy() for f in F]); X[:,0]=np.clip(X[:,0]-.20,0,1)
    g=joblib.load(G); gd=pd.DataFrame({"dp_local_best3_p":X[:,0],"dp_local_s2_last_action_changed_state":X[:,1],"dp_local_s2_state_change_magnitude":X[:,2],"dp_local_s2_ik_failed":X[:,3],"dp_local_s2_estimated_shift_m_filled":X[:,4]})[list(g["features"])]
    prob=g["pipeline"].predict_proba(gd)[:,1]; s3=np.where(prob>=float(g["decision_threshold"]),"REPLAN","KEEP")
    s4,Z=s4pred(joblib.load(M4),X,s3); seeds=p.seed_base.to_numpy()
    d1,s1,g1=run("RETAIN_TEACHER_MEMORY",True,K,Rp,s4,Z,seeds)
    d2,s2,g2=run("NO_TEACHER_MEMORY",False,K,Rp,s4,Z,seeds)
    summ=pd.DataFrame([s1,s2]); allp=pd.concat([d1,d2],ignore_index=True)
    saved=s2["teacher_calls"]-s1["teacher_calls"]; callpp=100*(s2["teacher_call_rate"]-s1["teacher_call_rate"]); firstpp=100*(s1["first_action_success_rate"]-s2["first_action_success_rate"])
    OUT1.parent.mkdir(parents=True,exist_ok=True); allp.to_csv(OUT1,index=False); summ.to_csv(OUT2,index=False)
    OUT3.write_text(json.dumps({"experiment":"Stage5 5D-03 teacher-memory retention ablation","development_only":True,"new_stage5D_prospective_seeds_used":False,"retain_teacher_memory":s1,"no_teacher_memory":s2,"teacher_calls_saved_by_retention":saved,"teacher_call_rate_reduction_pp":callpp,"first_action_success_gain_pp":firstpp,"segments":g1+g2,"status":"PASS_5D03_TEACHER_MEMORY_ABLATION"},indent=2),encoding="utf-8")
    print("="*120); print("STAGE 5D-03: TEACHER-MEMORY RETENTION ABLATION"); print("="*120); print("Development-only. New Stage5D prospective seeds used: NO\n")
    print(summ.to_string(index=False)); print("\nRETENTION EFFECT")
    print(f"Teacher calls saved by retaining teacher memory: {saved:+d}")
    print(f"Teacher call-rate reduction: {callpp:+.2f} pp")
    print(f"First-action success gain: {firstpp:+.2f} pp\n")
    print(pd.DataFrame(g1+g2).to_string(index=False))
    print("\nSaved:",OUT1); print("Saved:",OUT2); print("Saved:",OUT3); print("\nSTATUS: PASS_5D03_TEACHER_MEMORY_ABLATION")
if __name__=="__main__": main()
