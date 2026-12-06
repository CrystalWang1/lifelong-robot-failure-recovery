"""
Stage 2 Experiment 15D — Decision-Critical Feature Repair Diagnostic

Question: Which learned transition-state feature errors are causally responsible
for the remaining depth-3 search failures found in Exp15C?

This is an ORACLE COUNTERFACTUAL diagnostic, not a deployable planner.
It freezes Exp15B transition, Exp15A adapted burden, Exp10 value, history,
action set, and search objective. During search it repairs ONE learned state
feature at a time using the exact semantic simulator value, then re-ranks all
4^3 plans. It also live-validates baseline, the best 3 single-feature repairs,
and the exact-transition ceiling.
"""
from __future__ import annotations

import argparse, importlib.util, math, os, subprocess, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
EXP15C_PATH = ROOT / "experiments" / "15C_search_objective_exact_transition_diagnostic.py"
EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"
ADAPTED_TRANSITION_PATH = MODELS / "stage2_rollout_adapted_transition_exp15B.joblib"
ADAPTED_BURDEN_PATH = MODELS / "stage2_residual_burden_model_exp15A.joblib"


def args():
    p=argparse.ArgumentParser()
    p.add_argument("--trials-per-triple", type=int, default=5)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--top-k-live", type=int, default=3)
    p.add_argument("--skip-live", action="store_true")
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa
        return
    except Exception:
        pass
    py=STAGE1_ROOT/".venv"/"Scripts"/"python.exe"
    if not py.exists(): raise RuntimeError(f"Stage1 Python missing: {py}")
    if os.environ.get("EXP15D_REEXEC")=="1": raise RuntimeError("PyBullet unavailable after re-exec")
    env=os.environ.copy(); env["EXP15D_REEXEC"]="1"
    r=subprocess.run([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT), env=env)
    raise SystemExit(r.returncode)


def load(path, name):
    spec=importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None: raise RuntimeError(f"Cannot import {path}")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def load_models(base):
    M=base.load_models()
    if not ADAPTED_TRANSITION_PATH.exists(): raise FileNotFoundError(ADAPTED_TRANSITION_PATH)
    if not ADAPTED_BURDEN_PATH.exists(): raise FileNotFoundError(ADAPTED_BURDEN_PATH)
    M["transition"] = joblib.load(ADAPTED_TRANSITION_PATH)["pipeline"]
    burden = joblib.load(ADAPTED_BURDEN_PATH)["model"]
    return M, burden


def repair(pred, exact, idx):
    x=np.asarray(pred,dtype=float).copy()
    if idx is not None: x[idx]=np.asarray(exact,dtype=float)[idx]
    return x


def hybrid_search(base,e07,mod,sargs,M,burden,context,root_ep,root_state,feature_idx=None,exact_all=False):
    """Depth-3 search with identical Exp15C lexicographic objective."""
    A=list(base.ACTIONS); eps=1e-12; C=[]
    v1=base.value_scores(M,root_state)
    for a1 in A:
        ep1,x1=e07.simulate_state_after_action(mod,root_ep,a1,M["features"],sargs)
        p1=base.predict_next(M,context,root_state,a1)
        s1=np.asarray(x1,float) if exact_all else repair(p1,x1,feature_idx)
        b1=base.predict_burden(M,burden,context,s1); v2=base.value_scores(M,s1)
        for a2 in A:
            ep2,x2=e07.simulate_state_after_action(mod,ep1,a2,M["features"],sargs)
            p2=base.predict_next(M,context,s1,a2)
            s2=np.asarray(x2,float) if exact_all else repair(p2,x2,feature_idx)
            b2=base.predict_burden(M,burden,context,s2); v3=base.value_scores(M,s2)
            for a3 in A:
                ep3,x3=e07.simulate_state_after_action(mod,ep2,a3,M["features"],sargs)
                p3=base.predict_next(M,context,s2,a3)
                s3=np.asarray(x3,float) if exact_all else repair(p3,x3,feature_idx)
                b3=base.predict_burden(M,burden,context,s3)
                vs=math.log(max(v1[a1],eps))+math.log(max(v2[a2],eps))+math.log(max(v3[a3],eps))
                C.append(dict(a1=a1,a2=a2,a3=a3,b1=float(b1),b2=float(b2),b3=float(b3),value_log_score=float(vs)))
    C.sort(key=lambda r:(r["b3"],r["b2"],r["b1"],-r["value_log_score"],r["a1"],r["a2"],r["a3"]))
    q=C[0]; return [q["a1"],q["a2"],q["a3"]],C


def rank_of(C,plan):
    for i,r in enumerate(C,1):
        if [r["a1"],r["a2"],r["a3"]]==list(plan): return i,r
    raise RuntimeError("oracle plan missing")


def oracle_recursive_errors(base,e07,mod,sargs,M,context,root_ep,root_state,oracle):
    ep=root_ep; pred=np.asarray(root_state,float); rows=[]
    for depth,a in enumerate(oracle,1):
        ep,exact=e07.simulate_state_after_action(mod,ep,a,M["features"],sargs)
        nxt=np.asarray(base.predict_next(M,context,pred,a),float); ex=np.asarray(exact,float)
        for j,f in enumerate(M["features"]):
            rows.append(dict(depth=depth,action=a,feature=f,predicted=float(nxt[j]),exact=float(ex[j]),abs_error=float(abs(nxt[j]-ex[j]))))
        pred=nxt
    return rows


def eval_rank(base,e07,e09,mod,sargs,M,burden,triples,ntrials,seed0):
    selectors=[("baseline_learned",None,False)]+[("repair__"+f,i,False) for i,f in enumerate(M["features"])]+[("exact_semantic_transition",None,True)]
    rows=[]; ferr=[]; errs=[]; total=len(triples)*ntrials; done=0
    for ti,triple in enumerate(triples):
        for trial in range(ntrials):
            seed=seed0+ti*10000+trial; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,sargs,M["features"],triple,seed)
                oracle=[e07.FAILURE_TO_ACTION[f] for f in triple]
                er=oracle_recursive_errors(base,e07,mod,sargs,M,ep["context"],ep["episode_state"],ep["h3"],oracle)
                for r in er: r.update(seed=seed,failure1=triple[0],failure2=triple[1],failure3=triple[2])
                ferr.extend(er)
                for sel,idx,exact_all in selectors:
                    plan,C=hybrid_search(base,e07,mod,sargs,M,burden,ep["context"],ep["episode_state"],ep["h3"],idx,exact_all)
                    rk,oro=rank_of(C,oracle); ch=C[0]
                    rows.append(dict(selector=sel,repaired_feature=(M["features"][idx] if idx is not None else ""),seed=seed,
                        failure1=triple[0],failure2=triple[1],failure3=triple[2],oracle_rank=rk,
                        oracle_top1=int(rk<=1),oracle_top3=int(rk<=3),oracle_top5=int(rk<=5),oracle_top10=int(rk<=10),
                        oracle_b1=oro["b1"],oracle_b2=oro["b2"],oracle_b3=oro["b3"],oracle_value_log_score=oro["value_log_score"],
                        chosen_b1=ch["b1"],chosen_b2=ch["b2"],chosen_b3=ch["b3"],chosen_value_log_score=ch["value_log_score"],
                        chosen_a1=plan[0],chosen_a2=plan[1],chosen_a3=plan[2],oracle_a1=oracle[0],oracle_a2=oracle[1],oracle_a3=oracle[2]))
            except Exception as ex:
                errs.append(dict(seed=seed,failure1=triple[0],failure2=triple[1],failure3=triple[2],error=f"{type(ex).__name__}: {ex}"))
            finally: e07.safe_disconnect()
            done+=1
            if done%10==0 or done==total: print(f"Ranking/feature diagnostic: {done}/{total}")
    return pd.DataFrame(rows),pd.DataFrame(ferr),pd.DataFrame(errs)


def rank_summary(df):
    return df.groupby(["selector","repaired_feature"],dropna=False).agg(n=("oracle_rank","size"),oracle_top1_rate=("oracle_top1","mean"),oracle_top3_rate=("oracle_top3","mean"),oracle_top5_rate=("oracle_top5","mean"),oracle_top10_rate=("oracle_top10","mean"),mean_oracle_rank=("oracle_rank","mean"),median_oracle_rank=("oracle_rank","median"),mean_oracle_b3=("oracle_b3","mean"),mean_chosen_b3=("chosen_b3","mean")).reset_index()


def feature_error_summary(df):
    return df.groupby(["feature","depth"]).agg(n=("abs_error","size"),mean_abs_error=("abs_error","mean"),median_abs_error=("abs_error","median"),p90_abs_error=("abs_error",lambda x:float(np.quantile(x,.9))),max_abs_error=("abs_error","max")).reset_index()


def params_for(sel,features):
    if sel=="baseline_learned": return None,False
    if sel=="exact_semantic_transition": return None,True
    f=sel.replace("repair__","",1); return features.index(f),False


def live_one(sel,base,e07,e09,mod,sargs,M,burden,triple,seed):
    e07.safe_disconnect(); t=time.perf_counter()
    try:
        ep=base.build_triple_episode(e07,e09,mod,sargs,M["features"],triple,seed)
        idx,exact_all=params_for(sel,M["features"])
        plan,_=hybrid_search(base,e07,mod,sargs,M,burden,ep["context"],ep["episode_state"],ep["h3"],idx,exact_all)
        clear=[]
        for a in plan:
            rr=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a,sargs); clear.append(int(rr["fault_cleared"]))
        return dict(run_ok=1,error="",selector=sel,seed=seed,failure1=triple[0],failure2=triple[1],failure3=triple[2],selected_action1=plan[0],selected_action2=plan[1],selected_action3=plan[2],step1_clear=clear[0],step2_clear=clear[1],step3_clear=clear[2],live_triple_success=int(len(ep["episode_state"]["active_failures"])==0),runtime_s=time.perf_counter()-t)
    except Exception as ex:
        return dict(run_ok=0,error=f"{type(ex).__name__}: {ex}",selector=sel,seed=seed,failure1=triple[0],failure2=triple[1],failure3=triple[2],runtime_s=time.perf_counter()-t)
    finally: e07.safe_disconnect()


def eval_live(selectors,base,e07,e09,mod,sargs,M,burden,triples,ntrials,seed0):
    rows=[]; total=len(selectors)*len(triples)*ntrials; done=0
    for sel in selectors:
        for ti,triple in enumerate(triples):
            for trial in range(ntrials):
                seed=seed0+ti*10000+trial
                rows.append(live_one(sel,base,e07,e09,mod,sargs,M,burden,triple,seed)); done+=1
                if done%20==0 or done==total: print(f"Live validation: {done}/{total}")
    return pd.DataFrame(rows)


def main():
    a=args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True)
    if not EXP15C_PATH.exists(): raise FileNotFoundError(f"15C script required: {EXP15C_PATH}")
    base=load(EXP15A_PATH,"exp15A_for_15D"); e07=load(EXP07_PATH,"exp07_for_15D"); e09=load(EXP09_PATH,"exp09_for_15D")
    mod=e07.load_stage1_module(); sargs=e07.stage1_args(mod,a.gui); M,burden=load_models(base); triples=base.triple_families()
    print("="*150); print("EXPERIMENT 15D — DECISION-CRITICAL FEATURE REPAIR DIAGNOSTIC"); print("="*150)
    print(f"features={len(M['features'])}, triples={len(triples)}, trials/triple={a.trials_per_triple}")
    rank,ferr,errs=eval_rank(base,e07,e09,mod,sargs,M,burden,triples,a.trials_per_triple,a.test_seed)
    paths={
      "rank_detail":RESULTS/"experiment15D_feature_repair_ranking_detail.csv",
      "rank_summary":RESULTS/"experiment15D_feature_repair_ranking_summary.csv",
      "ferr_detail":RESULTS/"experiment15D_oracle_rollout_feature_error_detail.csv",
      "ferr_summary":RESULTS/"experiment15D_oracle_rollout_feature_error_summary.csv",
      "errors":RESULTS/"experiment15D_errors.csv"}
    rank.to_csv(paths["rank_detail"],index=False); ferr.to_csv(paths["ferr_detail"],index=False); errs.to_csv(paths["errors"],index=False)
    if len(errs): print(errs.to_string(index=False)); raise RuntimeError("15D ranking diagnostic errors")
    rs=rank_summary(rank); fs=feature_error_summary(ferr); rs.to_csv(paths["rank_summary"],index=False); fs.to_csv(paths["ferr_summary"],index=False)
    repairs=rs[rs.selector.str.startswith("repair__")].sort_values(["oracle_top1_rate","oracle_top3_rate","mean_oracle_rank"],ascending=[False,False,True])
    best=repairs.head(a.top_k_live).selector.tolist()
    print("\n1) BASELINE"); print(rs[rs.selector.eq("baseline_learned")].to_string(index=False))
    print("\n2) SINGLE-FEATURE REPAIRS (sorted)"); print(repairs.to_string(index=False))
    print("\n3) EXACT-TRANSITION CEILING"); print(rs[rs.selector.eq("exact_semantic_transition")].to_string(index=False))
    overall=ferr.groupby("feature").agg(n=("abs_error","size"),mean_abs_error=("abs_error","mean"),median_abs_error=("abs_error","median"),p90_abs_error=("abs_error",lambda x:float(np.quantile(x,.9))),max_abs_error=("abs_error","max")).reset_index().sort_values("mean_abs_error",ascending=False)
    print("\n4) RECURSIVE ORACLE-PLAN FEATURE ERROR"); print(overall.to_string(index=False))
    if not a.skip_live:
        sels=list(dict.fromkeys(["baseline_learned",*best,"exact_semantic_transition"]))
        print("\nLive selectors:", *sels, sep="\n  ")
        live=eval_live(sels,base,e07,e09,mod,sargs,M,burden,triples,a.trials_per_triple,a.test_seed)
        lp=RESULTS/"experiment15D_live_depth3_episodes.csv"; le=RESULTS/"experiment15D_live_depth3_errors.csv"; ls=RESULTS/"experiment15D_live_depth3_summary.csv"
        live.to_csv(lp,index=False); bad=live[~live.run_ok.eq(1)].copy(); bad.to_csv(le,index=False)
        if len(bad): print(bad.to_string(index=False)); raise RuntimeError("15D live errors")
        sm=live.groupby("selector").agg(n=("live_triple_success","size"),live_triple_success=("live_triple_success","mean"),step1_clear_rate=("step1_clear","mean"),step2_clear_rate=("step2_clear","mean"),step3_clear_rate=("step3_clear","mean"),mean_runtime_s=("runtime_s","mean")).reset_index(); sm.to_csv(ls,index=False)
        print("\n5) LIVE DEPTH-3 VALIDATION"); print(sm.to_string(index=False)); paths.update(live=lp,live_summary=ls,live_errors=le)
    print("\nBest repairs selected:"); [print(" ",x) for x in best]
    print("\nSaved:"); [print(" ",p) for p in paths.values()]
    print("\nInterpretation boundary: feature repair uses oracle simulator values only as a causal diagnostic. Rank/live improvement identifies decision-critical dimensions; it is not a deployable recovery method.")

if __name__=="__main__": main()
