
from __future__ import annotations
import argparse, importlib.util, itertools, os, subprocess, sys, time, traceback, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd

warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used with `sklearn\.utils\.parallel\.Parallel`.*",
    category=UserWarning,
)

from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"; MODELS=ROOT/"models"
EXP07_PATH=ROOT/"experiments"/"07_live_compound_execution.py"
EXP09_PATH=ROOT/"experiments"/"09_history_aware_search.py"
EXP15A_PATH=ROOT/"experiments"/"15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH=ROOT/"experiments"/"15D_decision_critical_feature_repair_diagnostic_v4.py"
STAGE1_ROOT=ROOT.parent/"pybullet_failure_recover_mir250_ur5"
EXP15G_LIVE_PATH=RESULTS/"experiment15G_live_depth3_episodes.csv"
EXP15H_LIVE_PATH=RESULTS/"experiment15H_closed_loop_episodes.csv"
EXP15I_LIVE_PATH=RESULTS/"experiment15I_history_consistent_episodes.csv"
OUT_MODEL=MODELS/"stage2_direct_sequence_outcome_exp15J.joblib"

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-seeds-per-triple",type=int,default=3)
    p.add_argument("--train-seed-base",type=int,default=410027)
    p.add_argument("--test-trials-per-triple",type=int,default=5)
    p.add_argument("--test-seed-base",type=int,default=130027)
    p.add_argument("--n-estimators",type=int,default=700)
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
    if os.environ.get("EXP15J_REEXEC")=="1": raise RuntimeError("PyBullet unavailable after re-exec.")
    env=os.environ.copy(); env["EXP15J_REEXEC"]="1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r=subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env)
    raise SystemExit(r.returncode)

def load_module(path,name):
    if not path.exists(): raise FileNotFoundError(path)
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None: raise RuntimeError(f"Could not import {path}")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def feature_names(M):
    f=M["features"]; return list(f.keys()) if isinstance(f,dict) else list(f)

def native_vec(v4,state,fn):
    return np.asarray([v4.get_feature(state,f,i,fn) for i,f in enumerate(fn)],dtype=float)

def flatten_numeric(obj,prefix="ctx",out=None,depth=0,max_depth=4):
    if out is None: out={}
    if depth>max_depth or obj is None: return out
    if isinstance(obj,(bool,int,float,np.integer,np.floating)):
        val=float(obj)
        if np.isfinite(val): out[prefix]=val
        return out
    if isinstance(obj,dict):
        for k,v in obj.items(): flatten_numeric(v,f"{prefix}__{k}",out,depth+1,max_depth)
        return out
    if isinstance(obj,(list,tuple)):
        if len(obj)<=64:
            for i,v in enumerate(obj): flatten_numeric(v,f"{prefix}__{i}",out,depth+1,max_depth)
        return out
    if isinstance(obj,np.ndarray):
        a=np.asarray(obj)
        if a.size<=64 and np.issubdtype(a.dtype,np.number):
            for i,v in enumerate(a.reshape(-1)):
                val=float(v)
                if np.isfinite(val): out[f"{prefix}__{i}"]=val
        return out
    return out

def episode_base_features(v4,ep,M):
    fn=feature_names(M); vec=native_vec(v4,ep["h3"],fn)
    d={f"state__{f}":float(vec[i]) for i,f in enumerate(fn)}
    flatten_numeric(ep.get("context"),"context",d)
    for hname in ("h0","h1","h2"):
        if hname in ep:
            try:
                hv=native_vec(v4,ep[hname],fn)
                for i,f in enumerate(fn): d[f"{hname}__{f}"]=float(hv[i])
            except Exception:
                pass
    return d

def sequence_sample(base_features,seq):
    d=dict(base_features)
    d["a1"]=str(seq[0]); d["a2"]=str(seq[1]); d["a3"]=str(seq[2])
    d["a1_a2"]=f"{seq[0]}->{seq[1]}"
    d["a2_a3"]=f"{seq[1]}->{seq[2]}"
    d["a1_a2_a3"]=f"{seq[0]}->{seq[1]}->{seq[2]}"
    return d

def build_training_data(base,e07,e09,v4,mod,args,M,triples,seeds_per,seed_base):
    actions=list(base.ACTIONS); seqs=list(itertools.product(actions,repeat=3))
    X=[]; y=[]; meta=[]; total=len(triples)*seeds_per; done=0
    for ti,triple in enumerate(triples):
        oracle=tuple(e07.FAILURE_TO_ACTION[f] for f in triple)
        for si in range(seeds_per):
            seed=seed_base+ti*10000+si; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
                bf=episode_base_features(v4,ep,M)
                for seq in seqs:
                    label=int(tuple(seq)==oracle)
                    X.append(sequence_sample(bf,seq)); y.append(label)
                    meta.append({"seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                                 "a1":seq[0],"a2":seq[1],"a3":seq[2],"full_recovery":label})
            finally:
                e07.safe_disconnect()
            done+=1
            print(f"15J training worlds: {done}/{total} (sequence rows={len(X)})",flush=True)
    return X,np.asarray(y,dtype=int),pd.DataFrame(meta)

def train_model(X,y,n):
    model=Pipeline([
        ("vec",DictVectorizer(sparse=True)),
        ("rf",RandomForestClassifier(
            n_estimators=n,random_state=150827,n_jobs=-1,
            class_weight="balanced_subsample",min_samples_leaf=1,max_features="sqrt"
        ))
    ])
    model.fit(X,y); return model

def score_sequences(model,bf,actions):
    seqs=list(itertools.product(actions,repeat=3))
    samples=[sequence_sample(bf,s) for s in seqs]
    p=model.predict_proba(samples)
    classes=list(model.named_steps["rf"].classes_); pos=classes.index(1)
    rows=[{"a1":s[0],"a2":s[1],"a3":s[2],"p_full_recovery":float(prob)}
          for s,prob in zip(seqs,p[:,pos])]
    rows.sort(key=lambda r:(-r["p_full_recovery"],r["a1"],r["a2"],r["a3"]))
    return rows

def find_rank(rows,oracle):
    for i,r in enumerate(rows,1):
        if (r["a1"],r["a2"],r["a3"])==tuple(oracle): return i,r
    raise RuntimeError("Oracle sequence not found")

def eval_rank(model,base,e07,e09,v4,mod,args,M,triples,trials,seed_base):
    actions=list(base.ACTIONS); rows=[]; errs=[]; total=len(triples)*trials; done=0
    for ti,triple in enumerate(triples):
        oracle=tuple(e07.FAILURE_TO_ACTION[f] for f in triple)
        for k in range(trials):
            seed=seed_base+ti*10000+k; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
                ranked=score_sequences(model,episode_base_features(v4,ep,M),actions)
                rank,orr=find_rank(ranked,oracle); best=ranked[0]
                rows.append({"selector":"direct_outcome_exp15J","seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                             "oracle_rank":rank,"oracle_top1":int(rank<=1),"oracle_top3":int(rank<=3),"oracle_top5":int(rank<=5),"oracle_top10":int(rank<=10),
                             "oracle_probability":orr["p_full_recovery"],"chosen_probability":best["p_full_recovery"],
                             "chosen_a1":best["a1"],"chosen_a2":best["a2"],"chosen_a3":best["a3"]})
            except Exception as ex:
                errs.append({"seed":seed,"error":f"{type(ex).__name__}: {ex}","traceback":traceback.format_exc()})
            finally:
                e07.safe_disconnect()
            done+=1; print(f"15J held-out ranking: {done}/{total}",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(errs)

def rank_summary(df):
    return df.groupby("selector").agg(
        n=("oracle_rank","size"),oracle_top1_rate=("oracle_top1","mean"),
        oracle_top3_rate=("oracle_top3","mean"),oracle_top5_rate=("oracle_top5","mean"),
        oracle_top10_rate=("oracle_top10","mean"),mean_oracle_rank=("oracle_rank","mean"),
        median_oracle_rank=("oracle_rank","median"),mean_oracle_probability=("oracle_probability","mean"),
        mean_chosen_probability=("chosen_probability","mean")
    ).reset_index()

def live_one(model,base,e07,e09,v4,mod,args,M,triple,seed):
    t0=time.perf_counter(); e07.safe_disconnect()
    try:
        ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
        ranked=score_sequences(model,episode_base_features(v4,ep,M),list(base.ACTIONS))
        best=ranked[0]; plan=[best["a1"],best["a2"],best["a3"]]; clears=[]
        for a in plan:
            clears.append(int(e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a,args)["fault_cleared"]))
        return {"run_ok":1,"error":"","selector":"direct_outcome_exp15J","seed":seed,
                "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                "predicted_full_recovery_probability":best["p_full_recovery"],
                "step1_clear":clears[0],"step2_clear":clears[1],"step3_clear":clears[2],
                "live_triple_success":int(len(ep["episode_state"]["active_failures"])==0),
                "runtime_s":time.perf_counter()-t0}
    except Exception as ex:
        return {"run_ok":0,"error":f"{type(ex).__name__}: {ex}","traceback":traceback.format_exc(),
                "selector":"direct_outcome_exp15J","seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                "live_triple_success":np.nan,"runtime_s":time.perf_counter()-t0}
    finally:
        e07.safe_disconnect()

def eval_live(model,base,e07,e09,v4,mod,args,M,triples,trials,seed_base):
    rows=[]; total=len(triples)*trials; done=0
    for ti,triple in enumerate(triples):
        for k in range(trials):
            rows.append(live_one(model,base,e07,e09,v4,mod,args,M,triple,seed_base+ti*10000+k))
            done+=1; print(f"15J held-out live: {done}/{total}",flush=True)
    return pd.DataFrame(rows)

def live_summary(df):
    g=df[df["run_ok"].eq(1)]
    return g.groupby("selector").agg(
        n=("live_triple_success","size"),live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),mean_runtime_s=("runtime_s","mean"),
        mean_predicted_success=("predicted_full_recovery_probability","mean")
    ).reset_index()

def prior_summary(path,label):
    if not path.exists(): return pd.DataFrame()
    df=pd.read_csv(path)
    if "run_ok" in df.columns: df=df[df["run_ok"].eq(1)]
    if "selector" not in df.columns or "live_triple_success" not in df.columns: return pd.DataFrame()
    out=df.groupby("selector").agg(
        n=("live_triple_success","size"),live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),mean_runtime_s=("runtime_s","mean")
    ).reset_index()
    out["source_experiment"]=label
    return out

def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    base=load_module(EXP15A_PATH,"e15a_j"); e07=load_module(EXP07_PATH,"e07_j"); e09=load_module(EXP09_PATH,"e09_j"); v4=load_module(EXP15D_PATH,"e15d_j")
    mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui); M=base.load_models(); triples=base.triple_families()
    print("="*150); print("STAGE 2 — EXPERIMENT 15J: DIRECT MULTI-STEP RECOVERY OUTCOME MODEL"); print("="*150)
    print(f"Training seeds/order: {cli.train_seeds_per_triple}; test seeds/order: {cli.test_trials_per_triple}; candidate sequences: {len(base.ACTIONS)**3}")
    print("Transition rollout during scoring: NOT USED")
    print("Selective sklearn warning suppression: ON")
    X,y,meta=build_training_data(base,e07,e09,v4,mod,args,M,triples,cli.train_seeds_per_triple,cli.train_seed_base)
    model=train_model(X,y,cli.n_estimators)
    joblib.dump({"experiment":"15J","model":model,"horizon":3,"train_seed_base":cli.train_seed_base,
                 "test_seed_base":cli.test_seed_base,"uses_transition_rollout_at_inference":False,
                 "target":"full_recovery_within_3_actions"},OUT_MODEL)
    train_path=RESULTS/"experiment15J_training_sequence_labels.csv"; meta.to_csv(train_path,index=False)
    rd,re=eval_rank(model,base,e07,e09,v4,mod,args,M,triples,cli.test_trials_per_triple,cli.test_seed_base); rs=rank_summary(rd)
    rdp=RESULTS/"experiment15J_depth3_ranking_detail.csv"; rsp=RESULTS/"experiment15J_depth3_ranking_summary.csv"; rep=RESULTS/"experiment15J_depth3_ranking_errors.csv"
    rd.to_csv(rdp,index=False); rs.to_csv(rsp,index=False); re.to_csv(rep,index=False)
    if len(re): raise RuntimeError("15J ranking errors; inspect CSV")
    ld=eval_live(model,base,e07,e09,v4,mod,args,M,triples,cli.test_trials_per_triple,cli.test_seed_base); le=ld[~ld["run_ok"].eq(1)]; ls=live_summary(ld)
    lp=RESULTS/"experiment15J_live_depth3_episodes.csv"; lsp=RESULTS/"experiment15J_live_depth3_summary.csv"; lep=RESULTS/"experiment15J_live_depth3_errors.csv"
    ld.to_csv(lp,index=False); ls.to_csv(lsp,index=False); le.to_csv(lep,index=False)
    if len(le): raise RuntimeError("15J live errors; inspect CSV")
    pg=prior_summary(EXP15G_LIVE_PATH,"15G_open_loop"); ph=prior_summary(EXP15H_LIVE_PATH,"15H_closed_loop"); pi=prior_summary(EXP15I_LIVE_PATH,"15I_history_closed_loop")
    cur=ls.copy(); cur["source_experiment"]="15J_direct_outcome"
    comp=pd.concat([pg,ph,pi,cur],ignore_index=True,sort=False); cp=RESULTS/"experiment15J_comparison_summary.csv"; comp.to_csv(cp,index=False)
    print("\n"+"="*150); print("EXPERIMENT 15J SUMMARY"); print("="*150)
    print(f"\n1) TRAINING\ntraining worlds = {len(triples)*cli.train_seeds_per_triple}\nsequence rows = {len(meta)}\npositive rows = {int(y.sum())}\nnegative rows = {int((1-y).sum())}")
    print("\n2) HELD-OUT DEPTH-3 ORACLE-PLAN RANKING"); print(rs.to_string(index=False))
    print("\n3) HELD-OUT LIVE DEPTH-3 RECOVERY"); print(ls.to_string(index=False))
    if len(comp): print("\n4) COMPARISON WITH PRIOR METHODS"); print(comp.to_string(index=False))
    print("\nNote: suppressing the sklearn warning removes console noise but does not itself materially speed execution. 15J should be faster mainly because it avoids recursive transition rollouts when scoring plans and RF training uses n_jobs=-1.")

if __name__=="__main__":
    main()
