"""
Stage 2 Experiment 14 — Horizon-Failure Diagnostic
Run:
    py experiments\14_horizon_failure_diagnostic.py
"""
from __future__ import annotations
import argparse, importlib.util, os, subprocess, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
EXP07 = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09 = ROOT / "experiments" / "09_history_aware_search.py"
EXP13 = ROOT / "experiments" / "13_three_step_learned_search.py"
STAGE1 = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
VALUE = MODELS / "stage2_transition_adapted_value_exp10.joblib"
TRANS = MODELS / "stage2_learned_transition_model_exp12.joblib"
BURDEN = MODELS / "stage2_residual_burden_model_exp12.joblib"
ACTIONS = ["RETRY_MOTION","REPLAN_ARM_TO_OBSERVED_OBJECT","RETRY_ARM_IK","REACQUIRE_OBJECT"]

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--trials-per-triple",type=int,default=5)
    p.add_argument("--seed",type=int,default=130027)
    p.add_argument("--gui",action="store_true")
    return p.parse_args()

def ensure_pybullet():
    try:
        import pybullet
        return
    except Exception:
        pass
    py=STAGE1/".venv"/"Scripts"/"python.exe"
    if not py.exists():
        raise RuntimeError(f"Stage1 Python missing: {py}")
    if os.environ.get("EXP14_REEXEC")=="1":
        raise RuntimeError("PyBullet still unavailable after re-exec.")
    env=os.environ.copy(); env["EXP14_REEXEC"]="1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r=subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env)
    raise SystemExit(r.returncode)

def load_script(path,name):
    s=importlib.util.spec_from_file_location(name,path)
    if s is None or s.loader is None: raise RuntimeError(path)
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def load_models():
    vb=joblib.load(VALUE); tb=joblib.load(TRANS); bb=joblib.load(BURDEN)
    return {
        "value":vb["pipeline"],"features":list(vb["features"]),
        "transition":tb["pipeline"],
        "transition_ctx_cols":list(tb["context_columns"]),
        "transition_state_cols":list(tb["state_columns"]),
        "burden":bb["model"],
        "burden_ctx_cols":list(bb["context_columns"]),
        "burden_state_cols":list(bb["state_columns"]),
    }

def mae(a,b,features):
    return float(np.mean([abs(float(a[f])-float(b[f])) for f in features]))

def pred_next(e13,M,ctx,state,action):
    return e13.batch_predict_next(M["transition"],[ctx],[state],[action],M["features"],M["transition_ctx_cols"],M["transition_state_cols"])[0]

def pred_burden(e13,M,ctx,state):
    return float(e13.batch_predict_burden(M["burden"],[ctx],[state],M["features"],M["burden_ctx_cols"],M["burden_state_cols"])[0])

def fresh(e13,e07,e09,mod,args,M,triple,seed):
    return e13.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)

def root_action_diag(e13,e07,e09,mod,args,M,triple,seed):
    rows=[]
    expected=e07.FAILURE_TO_ACTION[triple[0]]
    for action in ACTIONS:
        e07.safe_disconnect()
        try:
            ep=fresh(e13,e07,e09,mod,args,M,triple,seed)
            pred=pred_next(e13,M,ep["context"],ep["h3"],action)
            res=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],action,args)
            true=e07.observe_state(mod,ep["ctx"],ep["episode_state"],M["features"],args)
            rows.append({
                "run_ok":1,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                "matched_seed":seed,"action":action,"is_oracle_first_action":int(action==expected),
                "fault_cleared":int(res["fault_cleared"]),"transition_mae":mae(pred,true,M["features"])
            })
        except Exception as ex:
            rows.append({"run_ok":0,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                         "matched_seed":seed,"action":action,"error":f"{type(ex).__name__}: {ex}"})
        finally:
            e07.safe_disconnect()
    return rows

def rollout_diag(e13,e07,e09,mod,args,M,triple,seed):
    e07.safe_disconnect()
    ep=fresh(e13,e07,e09,mod,args,M,triple,seed)
    try:
        ctx,st,context=ep["ctx"],ep["episode_state"],ep["context"]
        oracle=[e07.FAILURE_TO_ACTION[f] for f in triple]
        chosen, plans=e13.learned_depth3_search(M,context,ep["h3"])
        oracle_rank=next(i for i,r in enumerate(plans,1) if (r["a1"],r["a2"],r["a3"])==tuple(oracle))
        true_states=[ep["h3"]]
        for a in oracle:
            e07.execute_credited_action(mod,ctx,st,a,args)
            true_states.append(e07.observe_state(mod,ctx,st,M["features"],args))
        burden=[]
        for d,s in enumerate(true_states):
            tr=3-d; pb=pred_burden(e13,M,context,s)
            burden.append({"depth":d,"true_remaining":tr,"predicted_burden":pb,"abs_burden_error":abs(pb-tr),
                           "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],"matched_seed":seed})
        tf=[]; rec=[]; imagined=true_states[0]
        for d,a in enumerate(oracle,1):
            p1=pred_next(e13,M,context,true_states[d-1],a)
            tf.append({"depth":d,"teacher_forced_mae":mae(p1,true_states[d],M["features"]),
                       "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],"matched_seed":seed})
            imagined=pred_next(e13,M,context,imagined,a)
            rec.append({"depth":d,"recursive_mae":mae(imagined,true_states[d],M["features"]),
                        "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],"matched_seed":seed})
        rank={"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],"matched_seed":seed,
              "oracle_rank":oracle_rank,"oracle_top1":int(oracle_rank==1),"oracle_top3":int(oracle_rank<=3),
              "oracle_top5":int(oracle_rank<=5),"oracle_top10":int(oracle_rank<=10),
              "selected_action1":chosen[0],"selected_action2":chosen[1],"selected_action3":chosen[2]}
        return burden,tf,rec,rank
    finally:
        e07.safe_disconnect()

def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True)
    e07=load_script(EXP07,"e07x14"); e09=load_script(EXP09,"e09x14"); e13=load_script(EXP13,"e13x14")
    mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui); M=load_models()
    triples=e13.triple_families()
    root=[]; burden=[]; tf=[]; rec=[]; ranks=[]; errs=[]
    total=len(triples)*cli.trials_per_triple
    print("="*120); print("STAGE 2 — EXPERIMENT 14: HORIZON-FAILURE DIAGNOSTIC"); print("="*120)
    print(f"Diagnostic triple tasks: {total}\nNo model retraining occurs.\n")
    k=0
    for ti,triple in enumerate(triples):
        for trial in range(cli.trials_per_triple):
            seed=cli.seed+ti*10000+trial
            rr=root_action_diag(e13,e07,e09,mod,args,M,triple,seed); root.extend(rr)
            errs.extend([dict(diagnostic="root_action",**r) for r in rr if not r.get("run_ok",0)])
            try:
                b,t,r,rank=rollout_diag(e13,e07,e09,mod,args,M,triple,seed)
                burden+=b; tf+=t; rec+=r; ranks.append(rank)
            except Exception as ex:
                errs.append({"diagnostic":"rollout","failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                             "matched_seed":seed,"error":f"{type(ex).__name__}: {ex}"})
            k+=1; print(f"completed {k}/{total}: {triple[0]} -> {triple[1]} -> {triple[2]} seed={seed}")
    rdf=pd.DataFrame(root); bdf=pd.DataFrame(burden); tdf=pd.DataFrame(tf); rcdf=pd.DataFrame(rec); rkdf=pd.DataFrame(ranks); edf=pd.DataFrame(errs)
    rsum=(rdf[rdf.run_ok.eq(1)].groupby("is_oracle_first_action")
          .agg(n=("transition_mae","size"),mean_transition_mae=("transition_mae","mean"),
               median_transition_mae=("transition_mae","median"),actual_clear_rate=("fault_cleared","mean")).reset_index())
    rsum["group"]=rsum.is_oracle_first_action.map({0:"wrong_candidate_actions",1:"oracle_first_action"})
    bsum=(bdf.groupby("true_remaining").agg(n=("predicted_burden","size"),mean_predicted_burden=("predicted_burden","mean"),
           mean_abs_error=("abs_burden_error","mean")).reset_index().sort_values("true_remaining",ascending=False))
    tsum=tdf.groupby("depth").agg(teacher_forced_mae=("teacher_forced_mae","mean")).reset_index()
    rcsum=rcdf.groupby("depth").agg(recursive_mae=("recursive_mae","mean")).reset_index()
    rolsum=tsum.merge(rcsum,on="depth"); rolsum["recursive_minus_teacher_forced"]=rolsum.recursive_mae-rolsum.teacher_forced_mae
    sk=pd.DataFrame([{"n":len(rkdf),"oracle_top1_rate":rkdf.oracle_top1.mean(),"oracle_top3_rate":rkdf.oracle_top3.mean(),
                      "oracle_top5_rate":rkdf.oracle_top5.mean(),"oracle_top10_rate":rkdf.oracle_top10.mean(),
                      "mean_oracle_rank":rkdf.oracle_rank.mean(),"median_oracle_rank":rkdf.oracle_rank.median()}])
    files={
      "root":RESULTS/"experiment14_root_all_action_transitions.csv",
      "burden":RESULTS/"experiment14_burden_diagnostic.csv",
      "teacher":RESULTS/"experiment14_teacher_forced_rollout.csv",
      "recursive":RESULTS/"experiment14_recursive_rollout.csv",
      "rank":RESULTS/"experiment14_search_ranking.csv",
      "errors":RESULTS/"experiment14_errors.csv",
      "root_summary":RESULTS/"experiment14_root_transition_summary.csv",
      "burden_summary":RESULTS/"experiment14_burden_summary.csv",
      "rollout_summary":RESULTS/"experiment14_rollout_summary.csv",
      "rank_summary":RESULTS/"experiment14_search_ranking_summary.csv",
    }
    for df,p in [(rdf,files["root"]),(bdf,files["burden"]),(tdf,files["teacher"]),(rcdf,files["recursive"]),
                 (rkdf,files["rank"]),(edf,files["errors"]),(rsum,files["root_summary"]),(bsum,files["burden_summary"]),
                 (rolsum,files["rollout_summary"]),(sk,files["rank_summary"])]: df.to_csv(p,index=False)
    print("\n"+"="*120); print("EXPERIMENT 14 DIAGNOSTIC SUMMARY"); print("="*120)
    print("\n1) TRIPLE-ROOT ONE-STEP TRANSITION EXTRAPOLATION\n",rsum.to_string(index=False))
    print("\n2) RESIDUAL-BURDEN EXTRAPOLATION\n",bsum.to_string(index=False))
    print("\n3) TEACHER-FORCED VS RECURSIVE ROLLOUT ERROR\n",rolsum.to_string(index=False))
    print("\n4) ORACLE-SEQUENCE SEARCH RANKING\n",sk.to_string(index=False))
    print(f"\nDiagnostic backend errors: {len(edf)}")
    print("\nSaved:"); [print(" ",p) for p in files.values()]
    print("\nInterpretation:")
    print(" High root MAE => triple-state dynamics extrapolation problem.")
    print(" Burden 3/2/1/0 collapse => burden extrapolation problem.")
    print(" Recursive MAE >> teacher-forced MAE => recursive rollout compounding.")
    print(" Good prediction metrics but poor oracle rank => search objective/ranking problem.")

if __name__=="__main__":
    main()
