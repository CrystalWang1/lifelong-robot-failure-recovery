
from __future__ import annotations
import argparse, copy, importlib.util, itertools, math, os, subprocess, sys, time, traceback
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"; MODELS=ROOT/"models"
EXP07_PATH=ROOT/"experiments"/"07_live_compound_execution.py"
EXP09_PATH=ROOT/"experiments"/"09_history_aware_search.py"
EXP15A_PATH=ROOT/"experiments"/"15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH=ROOT/"experiments"/"15D_decision_critical_feature_repair_diagnostic_v4.py"
EXP15G_PATH=ROOT/"experiments"/"15G_planner_induced_rollout_adaptation.py"
STAGE1_ROOT=ROOT.parent/"pybullet_failure_recover_mir250_ur5"
BASE_TRANSITION_PATH=MODELS/"stage2_rollout_adapted_transition_exp15B.joblib"
ADAPTED_BURDEN_PATH=MODELS/"stage2_residual_burden_model_exp15A.joblib"
EXP15G_MODEL_PATH=MODELS/"stage2_planner_induced_transition_exp15G.joblib"
EXP15G_LIVE_PATH=RESULTS/"experiment15G_live_depth3_episodes.csv"
EXP15H_LIVE_PATH=RESULTS/"experiment15H_closed_loop_episodes.csv"

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trials-per-triple",type=int,default=5)
    p.add_argument("--test-seed-base",type=int,default=130027)
    p.add_argument("--max-actions",type=int,default=3)
    p.add_argument("--gui",action="store_true")
    return p.parse_args()

def ensure_pybullet():
    try:
        import pybullet
        return
    except Exception:
        pass
    py=STAGE1_ROOT/".venv"/"Scripts"/"python.exe"
    if not py.exists(): raise RuntimeError(f"Stage1 Python missing: {py}")
    if os.environ.get("EXP15I_REEXEC")=="1": raise RuntimeError("PyBullet unavailable after re-exec.")
    env=os.environ.copy(); env["EXP15I_REEXEC"]="1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r=subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env)
    raise SystemExit(r.returncode)

def load_module(path,name):
    if not path.exists(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise RuntimeError(f"Could not import {path}")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def get_predictor(a):
    if isinstance(a,dict):
        for k in ("pipeline","model","transition","estimator"):
            o=a.get(k)
            if hasattr(o,"predict"): return o
    if hasattr(a,"predict"): return a
    raise RuntimeError("Could not locate transition predictor")

def feature_names(M):
    f=M["features"]; return list(f.keys()) if isinstance(f,dict) else list(f)

def load_models(base):
    M=base.load_models()
    M["transition"]=get_predictor(joblib.load(BASE_TRANSITION_PATH))
    b=joblib.load(ADAPTED_BURDEN_PATH)
    burden=b.get("model",b.get("pipeline")) if isinstance(b,dict) else b
    g=joblib.load(EXP15G_MODEL_PATH)
    corr=g.get("corrector") if isinstance(g,dict) else None
    if burden is None or corr is None: raise RuntimeError("Missing burden or Exp15G corrector")
    return M,burden,corr

def get_feature(v4,state,f,fn):
    return float(v4.get_feature(state,f,fn.index(f),fn))

def set_feature(v4,state,f,val,fn):
    idx=fn.index(f); out=copy.deepcopy(state)
    if isinstance(out,tuple):
        items=list(out)
        for j in range(len(items)-1,-1,-1):
            c=copy.deepcopy(items[j])
            if v4._set_in_container(c,f,idx,float(val),fn):
                items[j]=c; return type(out)(items)
        raise KeyError(f)
    if not v4._set_in_container(out,f,idx,float(val),fn): raise KeyError(f)
    return out

def update_history(v4,exact_next,prev_state,action,prev_action,cleared,fn):
    state=copy.deepcopy(exact_next)
    old_np=int(round(get_feature(v4,prev_state,"no_progress_count",fn))) if "no_progress_count" in fn else 0
    old_same=int(round(get_feature(v4,prev_state,"same_action_count",fn))) if "same_action_count" in fn else 0
    changed=int(bool(cleared))
    np_count=0 if changed else old_np+1
    same_count=1 if prev_action is None or action!=prev_action else old_same+1
    updates={
        "last_action_changed_state":changed,
        "no_progress_count":np_count,
        "repeated_no_progress_flag":int(np_count>=2),
        "same_action_count":same_count,
    }
    for f,v in updates.items():
        if f in fn: state=set_feature(v4,state,f,v,fn)
    return state,updates

def transition_step(mode,g15,v4,base,M,corr,ctx,state,action):
    if mode=="base": return base.predict_next(M,ctx,state,action)
    if mode=="exp15G":
        return g15.corrected_step(base,v4,M,corr,ctx,state,action,g15.feature_names(M))
    raise ValueError(mode)

def plan(mode,horizon,g15,v4,base,M,burden,corr,ctx,root):
    acts=list(base.ACTIONS); eps=1e-12; rows=[]
    for seq in itertools.product(acts,repeat=horizon):
        s=root; burdens=[]; logv=0.0
        for a in seq:
            vals=base.value_scores(M,s); logv+=math.log(max(vals[a],eps))
            s=transition_step(mode,g15,v4,base,M,corr,ctx,s,a)
            burdens.append(float(base.predict_burden(M,burden,ctx,s)))
        key=tuple(reversed(burdens))+(-logv,)+tuple(seq)
        rows.append({"sequence":list(seq),"burdens":burdens,"sort_key":key})
    rows.sort(key=lambda r:r["sort_key"])
    return rows[0]

def run_episode(selector,mode,base,e07,e09,v4,g15,mod,args,M,burden,corr,triple,seed,max_actions):
    e07.safe_disconnect(); t0=time.perf_counter()
    try:
        ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
        fn=feature_names(M); current=ep["h3"]; ctx=ep["context"]; prev_action=None; steps=[]
        for step in range(1,max_actions+1):
            remaining_before=len(ep["episode_state"]["active_failures"])
            if remaining_before==0: break
            horizon=min(3,remaining_before)
            exact=v4.build_exact_tree(base,e07,mod,args,M,ep["episode_state"])
            best=plan(mode,horizon,g15,v4,base,M,burden,corr,ctx,current)
            action=best["sequence"][0]
            result=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],action,args)
            cleared=int(result["fault_cleared"])
            exact_next=exact[(action,)][1]
            current,hist=update_history(v4,exact_next,current,action,prev_action,cleared,fn)
            steps.append({
                "step":step,"horizon":horizon,"selected_action":action,
                "predicted_sequence":"|".join(best["sequence"]),
                "predicted_terminal_burden":best["burdens"][-1],
                "fault_cleared":cleared,
                "remaining_before":remaining_before,
                "remaining_after":len(ep["episode_state"]["active_failures"]),
                **{f"history__{k}":v for k,v in hist.items()}
            })
            prev_action=action
        return {
            "run_ok":1,"error":"","selector":selector,"seed":seed,
            "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
            "live_triple_success":int(len(ep["episode_state"]["active_failures"])==0),
            "actions_executed":len(steps),
            "remaining_after_final":len(ep["episode_state"]["active_failures"]),
            "step1_clear":steps[0]["fault_cleared"] if len(steps)>=1 else np.nan,
            "step2_clear":steps[1]["fault_cleared"] if len(steps)>=2 else np.nan,
            "step3_clear":steps[2]["fault_cleared"] if len(steps)>=3 else np.nan,
            "selected_actions":"|".join(x["selected_action"] for x in steps),
            "runtime_s":time.perf_counter()-t0,
        },steps
    except Exception as ex:
        return {
            "run_ok":0,"error":f"{type(ex).__name__}: {ex}",
            "traceback":traceback.format_exc(),"selector":selector,"seed":seed,
            "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
            "live_triple_success":np.nan,"actions_executed":0,
            "runtime_s":time.perf_counter()-t0,
        },[]
    finally:
        e07.safe_disconnect()

def evaluate(base,e07,e09,v4,g15,mod,args,M,burden,corr,triples,trials,seed_base,max_actions):
    configs=[("history_consistent_base","base"),("history_consistent_exp15G","exp15G")]
    eps=[]; steps=[]; total=len(configs)*len(triples)*trials; done=0
    for sel,mode in configs:
        for ti,triple in enumerate(triples):
            for k in range(trials):
                seed=seed_base+ti*10000+k
                row,srows=run_episode(sel,mode,base,e07,e09,v4,g15,mod,args,M,burden,corr,triple,seed,max_actions)
                eps.append(row)
                for s in srows: steps.append({"selector":sel,"seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],**s})
                done+=1; print(f"History-consistent closed-loop live: {done}/{total}",flush=True)
    return pd.DataFrame(eps),pd.DataFrame(steps)

def summarize(df):
    g=df[df["run_ok"].eq(1)]
    return g.groupby("selector").agg(
        n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),
        mean_actions_executed=("actions_executed","mean"),
        mean_remaining_after_final=("remaining_after_final","mean"),
        mean_runtime_s=("runtime_s","mean")
    ).reset_index()

def summarize_prior(path,label):
    if not path.exists(): return pd.DataFrame()
    df=pd.read_csv(path)
    if "run_ok" in df.columns: df=df[df["run_ok"].eq(1)]
    if "selector" not in df.columns or "live_triple_success" not in df.columns: return pd.DataFrame()
    out=df.groupby("selector").agg(
        n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),
        mean_runtime_s=("runtime_s","mean")
    ).reset_index()
    out["source_experiment"]=label
    return out

def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True)
    base=load_module(EXP15A_PATH,"e15a_i"); e07=load_module(EXP07_PATH,"e07_i"); e09=load_module(EXP09_PATH,"e09_i")
    v4=load_module(EXP15D_PATH,"e15d_i"); g15=load_module(EXP15G_PATH,"e15g_i")
    mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui)
    M,burden,corr=load_models(base); triples=base.triple_families()
    print("="*150); print("STAGE 2 — EXPERIMENT 15I: HISTORY-CONSISTENT VERIFIED REPLANNING"); print("="*150)
    print(f"Triple orders: {len(triples)} | trials/order: {cli.trials_per_triple} | seed base: {cli.test_seed_base}")
    episode_df,step_df=evaluate(base,e07,e09,v4,g15,mod,args,M,burden,corr,triples,cli.trials_per_triple,cli.test_seed_base,cli.max_actions)
    errors=episode_df[~episode_df["run_ok"].eq(1)]
    ep_path=RESULTS/"experiment15I_history_consistent_episodes.csv"
    st_path=RESULTS/"experiment15I_history_consistent_steps.csv"
    er_path=RESULTS/"experiment15I_history_consistent_errors.csv"
    su_path=RESULTS/"experiment15I_history_consistent_summary.csv"
    co_path=RESULTS/"experiment15I_comparison_summary.csv"
    episode_df.to_csv(ep_path,index=False); step_df.to_csv(st_path,index=False); errors.to_csv(er_path,index=False)
    if len(errors):
        print(errors[["selector","seed","error"]].to_string(index=False))
        raise RuntimeError("15I execution errors; inspect error CSV")
    cur=summarize(episode_df); cur["source_experiment"]="15I"; cur.to_csv(su_path,index=False)
    g=summarize_prior(EXP15G_LIVE_PATH,"15G_open_loop")
    h=summarize_prior(EXP15H_LIVE_PATH,"15H_state_only_closed_loop")
    comp=pd.concat([g,h,cur],ignore_index=True,sort=False); comp.to_csv(co_path,index=False)
    print("\n"+"="*150); print("EXPERIMENT 15I SUMMARY"); print("="*150)
    if len(g): print("\n1) PRIOR OPEN-LOOP EXP15G\n"+g.to_string(index=False))
    if len(h): print("\n2) PRIOR STATE-ONLY CLOSED-LOOP EXP15H\n"+h.to_string(index=False))
    print("\n3) HISTORY-CONSISTENT CLOSED-LOOP REPLANNING\n"+cur.to_string(index=False))
    print("\n4) COMPARISON\n"+comp.to_string(index=False))
    print("\nInterpretation: if 15I materially exceeds 15H, stale/incomplete temporal history was causal. If it remains near 15H/15G, closed-loop re-grounding alone is insufficient and the next target should be plan scoring/uncertainty rather than more history patching.")

if __name__=="__main__":
    main()
