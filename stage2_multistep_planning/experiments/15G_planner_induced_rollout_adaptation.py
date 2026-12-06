
from __future__ import annotations
import argparse, copy, importlib.util, math, os, subprocess, sys, time, traceback
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT=Path(__file__).resolve().parents[1]; RESULTS=ROOT/"results"; MODELS=ROOT/"models"; DATA=ROOT/"data"
EXP07_PATH=ROOT/"experiments"/"07_live_compound_execution.py"
EXP09_PATH=ROOT/"experiments"/"09_history_aware_search.py"
EXP15A_PATH=ROOT/"experiments"/"15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH=ROOT/"experiments"/"15D_decision_critical_feature_repair_diagnostic_v4.py"
STAGE1_ROOT=ROOT.parent/"pybullet_failure_recover_mir250_ur5"
BASE_TRANSITION_PATH=MODELS/"stage2_rollout_adapted_transition_exp15B.joblib"
ADAPTED_BURDEN_PATH=MODELS/"stage2_residual_burden_model_exp15A.joblib"
ORIGINAL_ROWS_PATH=DATA/"experiment15B_combined_transition_training_rows.csv"
OUT_MODEL_PATH=MODELS/"stage2_planner_induced_transition_exp15G.joblib"
OUT_DAGGER_ROWS=DATA/"experiment15G_planner_induced_rollout_rows.csv"
OUT_COMBINED_ROWS=DATA/"experiment15G_combined_training_rows.csv"

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-seeds-per-triple",type=int,default=1)
    p.add_argument("--train-seed-base",type=int,default=310027)
    p.add_argument("--test-trials-per-triple",type=int,default=5)
    p.add_argument("--test-seed-base",type=int,default=130027)
    p.add_argument("--n-estimators",type=int,default=600)
    p.add_argument("--gui",action="store_true"); p.add_argument("--skip-live",action="store_true")
    return p.parse_args()

def ensure_pybullet():
    try: import pybullet; return
    except Exception: pass
    py=STAGE1_ROOT/".venv"/"Scripts"/"python.exe"
    if not py.exists(): raise RuntimeError(f"Stage1 Python missing: {py}")
    if os.environ.get("EXP15G_REEXEC")=="1": raise RuntimeError("PyBullet unavailable after re-exec.")
    env=os.environ.copy(); env["EXP15G_REEXEC"]="1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r=subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env)
    raise SystemExit(r.returncode)

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise RuntimeError(f"Could not import {path}")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def get_predictor(a):
    if isinstance(a,dict):
        for k in ("pipeline","model","transition","estimator"):
            o=a.get(k)
            if hasattr(o,"predict"): return o
    if hasattr(a,"predict"): return a
    raise RuntimeError("No predict-capable model")

def feature_names(M):
    f=M["features"]; return list(f.keys()) if isinstance(f,dict) else list(f)

def load_models(base):
    M=base.load_models(); M["transition"]=get_predictor(joblib.load(BASE_TRANSITION_PATH))
    b=joblib.load(ADAPTED_BURDEN_PATH); burden=b.get("model",b.get("pipeline")) if isinstance(b,dict) else b
    return M,burden

def resolve_base_input_columns(df,pipeline):
    names=getattr(pipeline,"feature_names_in_",None)
    if names is not None and all(c in df.columns for c in names): return list(names)
    if hasattr(pipeline,"named_steps"):
        for s in pipeline.named_steps.values():
            names=getattr(s,"feature_names_in_",None)
            if names is not None and all(c in df.columns for c in names): return list(names)
    return [c for c in df.columns if c.startswith("ctx__") or c.startswith("s__") or c=="action"]

def predict_base_matrix(pipeline,df,input_cols,nf):
    pred=np.asarray(pipeline.predict(df[input_cols]),dtype=float)
    if pred.ndim==1: pred=pred.reshape(-1,1)
    if pred.shape[1]!=nf: raise RuntimeError(f"Expected {nf} outputs, got {pred.shape[1]}")
    return pred

def require_schema(df,fn):
    miss=[]
    for f in fn:
        if f"s__{f}" not in df.columns: miss.append(f"s__{f}")
        if f"sp__{f}" not in df.columns: miss.append(f"sp__{f}")
    if "action" not in df.columns: miss.append("action")
    if miss: raise RuntimeError("Missing schema columns:\n  "+"\n  ".join(miss))

def native_vec(v4,state,fn):
    return np.asarray([v4.get_feature(state,f,i,fn) for i,f in enumerate(fn)],dtype=float)

def set_native(v4,state,f,i,val,fn):
    out=copy.deepcopy(state)
    if isinstance(out,tuple):
        items=list(out)
        for j in range(len(items)-1,-1,-1):
            c=copy.deepcopy(items[j])
            if v4._set_in_container(c,f,i,val,fn): items[j]=c; return type(out)(items)
        raise KeyError(f)
    if not v4._set_in_container(out,f,i,val,fn): raise KeyError(f)
    return out

def correction_frame(cur,bp,fn,actions):
    X=pd.DataFrame()
    for j,f in enumerate(fn): X[f"cur__{f}"]=cur[:,j]
    for j,f in enumerate(fn): X[f"base_next__{f}"]=bp[:,j]
    X["action"]=pd.Series(actions).astype(str).values
    return X

def build_planner_rows(base,e07,e09,v4,mod,args,M,triples,seeds_per,seed_base):
    fn=feature_names(M); actions=list(base.ACTIONS); rows=[]; total=len(triples)*seeds_per; done=0
    for ti,triple in enumerate(triples):
        for si in range(seeds_per):
            seed=seed_base+ti*10000+si; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
                exact=v4.build_exact_tree(base,e07,mod,args,M,ep["episode_state"]); ctx=ep["context"]; root=ep["h3"]
                level=[((),root)]
                for depth in (1,2,3):
                    nxt=[]
                    for prefix,pstate in level:
                        for a in actions:
                            newp=prefix+(a,); bnext=base.predict_next(M,ctx,pstate,a)
                            row={"source":"planner_induced","train_seed":seed,"depth":depth,"prefix":"|".join(newp),"action":a,
                                 "failure1":triple[0],"failure2":triple[1],"failure3":triple[2]}
                            cv=native_vec(v4,pstate,fn); bv=native_vec(v4,bnext,fn); tv=native_vec(v4,exact[newp][1],fn)
                            for j,f in enumerate(fn):
                                row[f"cur__{f}"]=cv[j]; row[f"base_next__{f}"]=bv[j]; row[f"target__{f}"]=tv[j]
                            rows.append(row); nxt.append((newp,bnext))
                    level=nxt
            finally:
                e07.safe_disconnect()
            done+=1; print(f"Planner-induced training worlds: {done}/{total} (rows={len(rows)})",flush=True)
    return pd.DataFrame(rows)

def rehearsal_rows(df,M,input_cols,fn):
    require_schema(df,fn); bp=predict_base_matrix(M["transition"],df,input_cols,len(fn))
    cur=np.column_stack([df[f"s__{f}"].astype(float).values for f in fn]); tar=np.column_stack([df[f"sp__{f}"].astype(float).values for f in fn])
    out=pd.DataFrame({"source":"original_verified_rehearsal","train_seed":-1,"depth":0,"prefix":"","action":df["action"].astype(str),
                      "failure1":"","failure2":"","failure3":""})
    for j,f in enumerate(fn):
        out[f"cur__{f}"]=cur[:,j]; out[f"base_next__{f}"]=bp[:,j]; out[f"target__{f}"]=tar[:,j]
    return out

def train_corrector(df,fn,n):
    inputs=[f"cur__{f}" for f in fn]+[f"base_next__{f}" for f in fn]+["action"]; targets=[f"target__{f}" for f in fn]
    pre=ColumnTransformer([("action",OneHotEncoder(handle_unknown="ignore"),["action"])],remainder="passthrough")
    model=Pipeline([("pre",pre),("rf",RandomForestRegressor(n_estimators=n,min_samples_leaf=1,random_state=150727,n_jobs=-1,max_features=1.0))])
    model.fit(df[inputs],df[targets].astype(float).values); return model,inputs,targets

def postprocess(v,fn):
    x=np.asarray(v,dtype=float).copy()
    for f in ("shift_measurement_available","ik_failed","last_action_changed_state","repeated_no_progress_flag"):
        if f in fn: j=fn.index(f); x[j]=float(np.clip(np.rint(x[j]),0,1))
    for f in ("no_progress_count","same_action_count"):
        if f in fn: j=fn.index(f); x[j]=float(max(0,np.rint(x[j])))
    for f in ("estimated_shift_m_filled","observed_base_error_m","state_change_magnitude","front_min_clearance_m","front_blockage_fraction","lidar_best_margin_m","lidar_confidence","visibility_fraction","valid_depth_fraction","perception_confidence"):
        if f in fn: j=fn.index(f); x[j]=float(max(0.0,x[j]))
    return x

def corrected_step(base,v4,M,corr,ctx,state,a,fn):
    b=base.predict_next(M,ctx,state,a); cur=native_vec(v4,state,fn).reshape(1,-1); bp=native_vec(v4,b,fn).reshape(1,-1)
    pred=postprocess(np.asarray(corr.predict(correction_frame(cur,bp,fn,[a])),dtype=float).reshape(-1),fn)
    out=b
    for j,f in enumerate(fn): out=set_native(v4,out,f,j,pred[j],fn)
    return out

def search(base,v4,M,burden,corr,ctx,root,exact,mode):
    eps=1e-12; acts=list(base.ACTIONS); fn=feature_names(M); cand=[]; v1=base.value_scores(M,root)
    for a1 in acts:
        s1=exact[(a1,)][1] if mode=="exact" else corrected_step(base,v4,M,corr,ctx,root,a1,fn) if mode=="corrected" else base.predict_next(M,ctx,root,a1)
        b1=base.predict_burden(M,burden,ctx,s1); v2=base.value_scores(M,s1)
        for a2 in acts:
            s2=exact[(a1,a2)][1] if mode=="exact" else corrected_step(base,v4,M,corr,ctx,s1,a2,fn) if mode=="corrected" else base.predict_next(M,ctx,s1,a2)
            b2=base.predict_burden(M,burden,ctx,s2); v3=base.value_scores(M,s2)
            for a3 in acts:
                s3=exact[(a1,a2,a3)][1] if mode=="exact" else corrected_step(base,v4,M,corr,ctx,s2,a3,fn) if mode=="corrected" else base.predict_next(M,ctx,s2,a3)
                b3=base.predict_burden(M,burden,ctx,s3); score=sum([math.log(max(v1[a1],eps)),math.log(max(v2[a2],eps)),math.log(max(v3[a3],eps))])
                cand.append({"a1":a1,"a2":a2,"a3":a3,"b1":float(b1),"b2":float(b2),"b3":float(b3),"value_log_score":float(score)})
    cand.sort(key=lambda r:(r["b3"],r["b2"],r["b1"],-r["value_log_score"],r["a1"],r["a2"],r["a3"]))
    z=cand[0]; return [z["a1"],z["a2"],z["a3"]],cand

def find_rank(cand,oracle):
    for i,r in enumerate(cand,1):
        if [r["a1"],r["a2"],r["a3"]]==list(oracle): return i,r
    raise RuntimeError("Oracle plan not found")

def retention(df,M,input_cols,corr,fn):
    bp=predict_base_matrix(M["transition"],df,input_cols,len(fn)); cur=np.column_stack([df[f"s__{f}"].astype(float).values for f in fn]); y=np.column_stack([df[f"sp__{f}"].astype(float).values for f in fn])
    cp=np.asarray(corr.predict(correction_frame(cur,bp,fn,df["action"].astype(str).values)),dtype=float)
    for i in range(len(cp)): cp[i]=postprocess(cp[i],fn)
    rows=[]
    for name,p in (("base_exp15B",bp),("rollout_corrected_exp15G",cp)):
        ae=np.abs(p-y); rows.append({"model":name,"n":len(df),"mean_feature_mae":float(ae.mean()),"median_row_mae":float(np.median(ae.mean(axis=1))),"p90_row_mae":float(np.quantile(ae.mean(axis=1),.90))})
    return pd.DataFrame(rows)

def eval_rank(base,e07,e09,v4,mod,args,M,burden,corr,triples,trials,seed_base):
    rows=[]; errs=[]; total=len(triples)*trials; done=0
    for ti,t in enumerate(triples):
        for k in range(trials):
            seed=seed_base+ti*10000+k; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,args,M["features"],t,seed); exact=v4.build_exact_tree(base,e07,mod,args,M,ep["episode_state"]); oracle=[e07.FAILURE_TO_ACTION[f] for f in t]
                for mode in ("base","corrected","exact"):
                    plan,c=search(base,v4,M,burden,corr,ep["context"],ep["h3"],exact,mode); rank,orr=find_rank(c,oracle); ch=c[0]
                    rows.append({"selector":{"base":"base_exp15B","corrected":"rollout_corrected_exp15G","exact":"exact_semantic_ceiling"}[mode],"seed":seed,
                                 "failure1":t[0],"failure2":t[1],"failure3":t[2],"oracle_rank":rank,"oracle_top1":int(rank<=1),"oracle_top3":int(rank<=3),"oracle_top5":int(rank<=5),"oracle_top10":int(rank<=10),
                                 "mean_oracle_b3":orr["b3"],"mean_chosen_b3":ch["b3"],"chosen_a1":plan[0],"chosen_a2":plan[1],"chosen_a3":plan[2]})
            except Exception as ex: errs.append({"seed":seed,"error":f"{type(ex).__name__}: {ex}","traceback":traceback.format_exc()})
            finally: e07.safe_disconnect()
            done+=1; print(f"Held-out depth-3 ranking: {done}/{total}",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(errs)

def rank_summary(df):
    return df.groupby("selector").agg(n=("oracle_rank","size"),oracle_top1_rate=("oracle_top1","mean"),oracle_top3_rate=("oracle_top3","mean"),oracle_top5_rate=("oracle_top5","mean"),oracle_top10_rate=("oracle_top10","mean"),mean_oracle_rank=("oracle_rank","mean"),median_oracle_rank=("oracle_rank","median"),mean_oracle_b3=("mean_oracle_b3","mean"),mean_chosen_b3=("mean_chosen_b3","mean")).reset_index()

def live_one(sel,base,e07,e09,v4,mod,args,M,burden,corr,t,seed):
    e07.safe_disconnect(); t0=time.perf_counter()
    try:
        ep=base.build_triple_episode(e07,e09,mod,args,M["features"],t,seed); exact=v4.build_exact_tree(base,e07,mod,args,M,ep["episode_state"])
        mode={"base_exp15B":"base","rollout_corrected_exp15G":"corrected","exact_semantic_ceiling":"exact"}[sel]
        plan,_=search(base,v4,M,burden,corr,ep["context"],ep["h3"],exact,mode); clears=[]
        for a in plan: clears.append(int(e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a,args)["fault_cleared"]))
        return {"run_ok":1,"error":"","selector":sel,"seed":seed,"failure1":t[0],"failure2":t[1],"failure3":t[2],"step1_clear":clears[0],"step2_clear":clears[1],"step3_clear":clears[2],"live_triple_success":int(len(ep["episode_state"]["active_failures"])==0),"runtime_s":time.perf_counter()-t0}
    except Exception as ex:
        return {"run_ok":0,"error":f"{type(ex).__name__}: {ex}","selector":sel,"seed":seed,"failure1":t[0],"failure2":t[1],"failure3":t[2],"step1_clear":np.nan,"step2_clear":np.nan,"step3_clear":np.nan,"live_triple_success":np.nan,"runtime_s":time.perf_counter()-t0}
    finally: e07.safe_disconnect()

def eval_live(base,e07,e09,v4,mod,args,M,burden,corr,triples,trials,seed_base):
    sels=["base_exp15B","rollout_corrected_exp15G","exact_semantic_ceiling"]; rows=[]; total=len(sels)*len(triples)*trials; done=0
    for s in sels:
        for ti,t in enumerate(triples):
            for k in range(trials):
                rows.append(live_one(s,base,e07,e09,v4,mod,args,M,burden,corr,t,seed_base+ti*10000+k)); done+=1
                if done%20==0 or done==total: print(f"Held-out depth-3 live: {done}/{total}",flush=True)
    return pd.DataFrame(rows)

def live_summary(df):
    g=df[df["run_ok"].eq(1)]
    return g.groupby("selector").agg(n=("live_triple_success","size"),live_triple_success=("live_triple_success","mean"),step1_clear_rate=("step1_clear","mean"),step2_clear_rate=("step2_clear","mean"),step3_clear_rate=("step3_clear","mean"),mean_runtime_s=("runtime_s","mean")).reset_index()

def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    base=load_module(EXP15A_PATH,"e15a"); e07=load_module(EXP07_PATH,"e07"); e09=load_module(EXP09_PATH,"e09"); v4=load_module(EXP15D_PATH,"e15d")
    mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui); M,burden=load_models(base); fn=feature_names(M); triples=base.triple_families()
    odf=pd.read_csv(ORIGINAL_ROWS_PATH); require_schema(odf,fn); base_inputs=resolve_base_input_columns(odf,M["transition"])
    print("="*150); print("STAGE 2 — EXPERIMENT 15G: PLANNER-INDUCED ROLLOUT ADAPTATION"); print("="*150)
    print(f"Training seeds/triple: {cli.train_seeds_per_triple}; training base={cli.train_seed_base}; test base={cli.test_seed_base}")
    dagger=build_planner_rows(base,e07,e09,v4,mod,args,M,triples,cli.train_seeds_per_triple,cli.train_seed_base); dagger.to_csv(OUT_DAGGER_ROWS,index=False)
    rehearsal=rehearsal_rows(odf,M,base_inputs,fn); combined=pd.concat([rehearsal,dagger],ignore_index=True,sort=False); combined.to_csv(OUT_COMBINED_ROWS,index=False)
    print(f"Training rows: rehearsal={len(rehearsal)}, planner-induced={len(dagger)}, combined={len(combined)}")
    corr,inputs,targets=train_corrector(combined,fn,cli.n_estimators)
    joblib.dump({"experiment":"15G","corrector":corr,"feature_names":fn,"input_columns":inputs,"target_columns":targets,"train_seed_base":cli.train_seed_base,"test_seed_base":cli.test_seed_base,"oracle_used_at_inference":False},OUT_MODEL_PATH)
    ret=retention(odf,M,base_inputs,corr,fn); rp=RESULTS/"experiment15G_transition_retention_summary.csv"; ret.to_csv(rp,index=False)
    rd,re=eval_rank(base,e07,e09,v4,mod,args,M,burden,corr,triples,cli.test_trials_per_triple,cli.test_seed_base); rs=rank_summary(rd)
    rdp=RESULTS/"experiment15G_depth3_ranking_detail.csv"; rsp=RESULTS/"experiment15G_depth3_ranking_summary.csv"; rep=RESULTS/"experiment15G_depth3_ranking_errors.csv"
    rd.to_csv(rdp,index=False); rs.to_csv(rsp,index=False); re.to_csv(rep,index=False)
    if len(re): raise RuntimeError("15G ranking errors; inspect CSV")
    ls=pd.DataFrame()
    if not cli.skip_live:
        ld=eval_live(base,e07,e09,v4,mod,args,M,burden,corr,triples,cli.test_trials_per_triple,cli.test_seed_base); lp=RESULTS/"experiment15G_live_depth3_episodes.csv"; lsp=RESULTS/"experiment15G_live_depth3_summary.csv"; lep=RESULTS/"experiment15G_live_depth3_errors.csv"
        ld.to_csv(lp,index=False); le=ld[~ld["run_ok"].eq(1)]; le.to_csv(lep,index=False)
        if len(le): raise RuntimeError("15G live errors; inspect CSV")
        ls=live_summary(ld); ls.to_csv(lsp,index=False)
    print("\n"+"="*150); print("EXPERIMENT 15G SUMMARY"); print("="*150)
    print(f"\n1) TRAINING DATA\noriginal_verified_rehearsal = {len(rehearsal)}\nplanner_induced_rollout     = {len(dagger)}\ncombined                    = {len(combined)}")
    print("\n2) ORIGINAL-DISTRIBUTION TRANSITION RETENTION"); print(ret.to_string(index=False))
    print("\n3) HELD-OUT DEPTH-3 ORACLE-PLAN RANKING"); print(rs.to_string(index=False))
    if not cli.skip_live: print("\n4) HELD-OUT LIVE DEPTH-3 RECOVERY"); print(ls.to_string(index=False))
    print("\nInterpretation: improvement of rollout_corrected_exp15G over base_exp15B supports planner-induced exposure bias as the remaining mechanism. Exact semantic is diagnostic ceiling only.")

if __name__=="__main__": main()
