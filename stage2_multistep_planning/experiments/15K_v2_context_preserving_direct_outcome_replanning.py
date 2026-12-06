
from __future__ import annotations
import argparse, importlib.util, itertools, os, subprocess, sys, time, traceback, warnings, copy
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
EXP15J_MODEL=MODELS/"stage2_direct_sequence_outcome_exp15J.joblib"
EXP15J_LIVE=RESULTS/"experiment15J_live_depth3_episodes.csv"
OUT_MODEL=MODELS/"stage2_context_preserving_direct_outcome_exp15K_v2.joblib"

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-seeds-per-triple",type=int,default=3)
    p.add_argument("--train-seed-base",type=int,default=610027)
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
    if os.environ.get("EXP15K_V2_REEXEC")=="1": raise RuntimeError("PyBullet unavailable after re-exec")
    env=os.environ.copy(); env["EXP15K_V2_REEXEC"]="1"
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

def base_features_like_15J(v4,ep,M,state_override=None,executed_prefix=()):
    fn=feature_names(M)
    root=state_override if state_override is not None else ep["h3"]
    vec=native_vec(v4,root,fn)
    d={f"state__{f}":float(vec[i]) for i,f in enumerate(fn)}
    flatten_numeric(ep.get("context"),"context",d)
    for hname in ("h0","h1","h2"):
        if hname in ep:
            try:
                hv=native_vec(v4,ep[hname],fn)
                for i,f in enumerate(fn): d[f"{hname}__{f}"]=float(hv[i])
            except Exception:
                pass
    if executed_prefix is not None:
        d["executed_count"]=float(len(executed_prefix))
        d["prev1"]=str(executed_prefix[-1]) if len(executed_prefix)>=1 else "NONE"
        d["prev2"]=str(executed_prefix[-2]) if len(executed_prefix)>=2 else "NONE"
        d["executed_prefix"]="->".join(executed_prefix) if executed_prefix else "START"
    return d

def candidate_sample(base_features,seq,horizon):
    d=dict(base_features)
    d["horizon"]=float(horizon)
    for i in range(3):
        d[f"a{i+1}"]=str(seq[i]) if i<len(seq) else "PAD"
    d["a1_a2"]=f"{seq[0]}->{seq[1]}" if len(seq)>=2 else "PAD"
    d["a2_a3"]=f"{seq[1]}->{seq[2]}" if len(seq)>=3 else "PAD"
    d["a1_a2_a3"]=f"{seq[0]}->{seq[1]}->{seq[2]}" if len(seq)>=3 else "PAD"
    return d

def score_sequences(model,bf,actions,horizon):
    seqs=list(itertools.product(actions,repeat=horizon))
    X=[candidate_sample(bf,s,horizon) for s in seqs]
    proba=model.predict_proba(X)
    rf=model.named_steps["rf"]; pos=list(rf.classes_).index(1)
    rows=[{"sequence":tuple(s),"p":float(v)} for s,v in zip(seqs,proba[:,pos])]
    rows.sort(key=lambda r:(-r["p"],*r["sequence"]))
    return rows

def train_rf(X,y,n,seed):
    m=Pipeline([
        ("vec",DictVectorizer(sparse=True)),
        ("rf",RandomForestClassifier(n_estimators=n,random_state=seed,n_jobs=-1,
                                     class_weight="balanced_subsample",min_samples_leaf=1,max_features="sqrt"))
    ])
    m.fit(X,y); return m

def build_h2_h1_training(base,e07,e09,v4,mod,args,M,triples,seeds_per,seed_base):
    actions=list(base.ACTIONS)
    X2=[]; y2=[]; X1=[]; y1=[]; meta=[]; total=len(triples)*seeds_per; done=0
    for ti,triple in enumerate(triples):
        oracle=tuple(e07.FAILURE_TO_ACTION[f] for f in triple)
        for si in range(seeds_per):
            seed=seed_base+ti*10000+si; e07.safe_disconnect()
            try:
                ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
                exact=v4.build_exact_tree(base,e07,mod,args,M,ep["episode_state"])
                s2=copy.deepcopy(exact[(oracle[0],)][1])
                bf2=base_features_like_15J(v4,ep,M,state_override=s2,executed_prefix=(oracle[0],))
                for seq in itertools.product(actions,repeat=2):
                    label=int(tuple(seq)==oracle[1:])
                    X2.append(candidate_sample(bf2,seq,2)); y2.append(label)
                    meta.append({"horizon":2,"seed":seed,"candidate":"|".join(seq),"label":label})
                s1=copy.deepcopy(exact[(oracle[0],oracle[1])][1])
                bf1=base_features_like_15J(v4,ep,M,state_override=s1,executed_prefix=(oracle[0],oracle[1]))
                for seq in itertools.product(actions,repeat=1):
                    label=int(tuple(seq)==oracle[2:])
                    X1.append(candidate_sample(bf1,seq,1)); y1.append(label)
                    meta.append({"horizon":1,"seed":seed,"candidate":"|".join(seq),"label":label})
            finally:
                e07.safe_disconnect()
            done+=1; print(f"15K-v2 training worlds: {done}/{total}",flush=True)
    return X2,np.asarray(y2),X1,np.asarray(y1),pd.DataFrame(meta)

def get_exact_next(base,e07,v4,mod,args,M,episode_state,action):
    tree=v4.build_exact_tree(base,e07,mod,args,M,episode_state)
    return copy.deepcopy(tree[(action,)][1])

def load_15j_model():
    art=joblib.load(EXP15J_MODEL)
    m=art.get("model") if isinstance(art,dict) else None
    if m is None: raise RuntimeError("Could not load frozen Exp15J H=3 model")
    return m

def load_15j_first_actions():
    if not EXP15J_LIVE.exists(): return {}
    df=pd.read_csv(EXP15J_LIVE)
    if not {"seed","selected_action1"}.issubset(df.columns): return {}
    return {int(r.seed):str(r.selected_action1) for r in df.itertuples()}

def score_h3_exact_15j(model,bf,actions):
    seqs=list(itertools.product(actions,repeat=3))
    X=[]
    for s in seqs:
        d=dict(bf)
        d["a1"]=str(s[0]); d["a2"]=str(s[1]); d["a3"]=str(s[2])
        d["a1_a2"]=f"{s[0]}->{s[1]}"
        d["a2_a3"]=f"{s[1]}->{s[2]}"
        d["a1_a2_a3"]=f"{s[0]}->{s[1]}->{s[2]}"
        X.append(d)
    proba=model.predict_proba(X)
    pos=list(model.named_steps["rf"].classes_).index(1)
    rows=[{"sequence":tuple(s),"p":float(v)} for s,v in zip(seqs,proba[:,pos])]
    rows.sort(key=lambda r:(-r["p"],*r["sequence"]))
    return rows

def run_episode(h3,h2,h1,base,e07,e09,v4,mod,args,M,triple,seed,expected_first=None):
    e07.safe_disconnect(); t0=time.perf_counter()
    try:
        ep=base.build_triple_episode(e07,e09,mod,args,M["features"],triple,seed)
        actions=list(base.ACTIONS); steps=[]; executed=[]

        bf3=base_features_like_15J(v4,ep,M,state_override=ep["h3"],executed_prefix=None)
        best3=score_h3_exact_15j(h3,bf3,actions)[0]
        a1=best3["sequence"][0]
        first_match=np.nan if expected_first is None else int(a1==expected_first)

        s2=get_exact_next(base,e07,v4,mod,args,M,ep["episode_state"],a1)
        r1=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a1,args)
        steps.append({"step":1,"horizon":3,"selected_action":a1,"predicted_sequence":"|".join(best3["sequence"]),
                      "p":best3["p"],"fault_cleared":int(r1["fault_cleared"])})
        executed=[a1]

        bf2=base_features_like_15J(v4,ep,M,state_override=s2,executed_prefix=tuple(executed))
        best2=score_sequences(h2,bf2,actions,2)[0]
        a2=best2["sequence"][0]
        s1=get_exact_next(base,e07,v4,mod,args,M,ep["episode_state"],a2)
        r2=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a2,args)
        steps.append({"step":2,"horizon":2,"selected_action":a2,"predicted_sequence":"|".join(best2["sequence"]),
                      "p":best2["p"],"fault_cleared":int(r2["fault_cleared"])})
        executed.append(a2)

        bf1=base_features_like_15J(v4,ep,M,state_override=s1,executed_prefix=tuple(executed))
        best1=score_sequences(h1,bf1,actions,1)[0]
        a3=best1["sequence"][0]
        r3=e07.execute_credited_action(mod,ep["ctx"],ep["episode_state"],a3,args)
        steps.append({"step":3,"horizon":1,"selected_action":a3,"predicted_sequence":"|".join(best1["sequence"]),
                      "p":best1["p"],"fault_cleared":int(r3["fault_cleared"])})

        return {
            "run_ok":1,"error":"","selector":"context_preserving_direct_outcome_exp15K_v2","seed":seed,
            "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
            "live_triple_success":int(len(ep["episode_state"]["active_failures"])==0),
            "step1_clear":steps[0]["fault_cleared"],"step2_clear":steps[1]["fault_cleared"],"step3_clear":steps[2]["fault_cleared"],
            "selected_action1":a1,"selected_action2":a2,"selected_action3":a3,
            "matches_15J_first_action":first_match,
            "mean_selected_plan_probability":float(np.mean([s["p"] for s in steps])),
            "runtime_s":time.perf_counter()-t0,
        },steps
    except Exception as ex:
        return {"run_ok":0,"error":f"{type(ex).__name__}: {ex}","traceback":traceback.format_exc(),
                "selector":"context_preserving_direct_outcome_exp15K_v2","seed":seed,
                "failure1":triple[0],"failure2":triple[1],"failure3":triple[2],
                "live_triple_success":np.nan,"runtime_s":time.perf_counter()-t0},[]
    finally:
        e07.safe_disconnect()

def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    base=load_module(EXP15A_PATH,"e15a_k2"); e07=load_module(EXP07_PATH,"e07_k2"); e09=load_module(EXP09_PATH,"e09_k2"); v4=load_module(EXP15D_PATH,"e15d_k2")
    mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui); M=base.load_models(); triples=base.triple_families()

    print("="*150); print("STAGE 2 — EXPERIMENT 15K-v2: CONTEXT-PRESERVING DIRECT OUTCOME REPLANNING"); print("="*150)
    print("H=3: frozen Exp15J model + exact Exp15J feature construction")
    print("H=2/H=1: Exp15J context/history + verified state + executed prefix")
    print("Sanity gate: H=3 first action must match Exp15J on same held-out seeds\n")

    h3=load_15j_model()
    X2,y2,X1,y1,meta=build_h2_h1_training(base,e07,e09,v4,mod,args,M,triples,cli.train_seeds_per_triple,cli.train_seed_base)
    h2=train_rf(X2,y2,cli.n_estimators,152002)
    h1=train_rf(X1,y1,cli.n_estimators,152001)
    joblib.dump({"experiment":"15K-v2","h3_model_source":"frozen_15J","h3_model":h3,"h2_model":h2,"h1_model":h1},OUT_MODEL)
    meta.to_csv(RESULTS/"experiment15K_v2_training_sequence_labels.csv",index=False)

    expected=load_15j_first_actions()
    rows=[]; step_rows=[]; total=len(triples)*cli.test_trials_per_triple; done=0
    for ti,triple in enumerate(triples):
        for k in range(cli.test_trials_per_triple):
            seed=cli.test_seed_base+ti*10000+k
            row,steps=run_episode(h3,h2,h1,base,e07,e09,v4,mod,args,M,triple,seed,expected.get(seed))
            rows.append(row)
            for s in steps: step_rows.append({"seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],**s})
            done+=1; print(f"15K-v2 held-out live: {done}/{total}",flush=True)

    df=pd.DataFrame(rows); sdf=pd.DataFrame(step_rows); errs=df[~df["run_ok"].eq(1)]
    df.to_csv(RESULTS/"experiment15K_v2_live_episodes.csv",index=False)
    sdf.to_csv(RESULTS/"experiment15K_v2_live_steps.csv",index=False)
    errs.to_csv(RESULTS/"experiment15K_v2_live_errors.csv",index=False)
    if len(errs):
        print(errs[["seed","error"]].to_string(index=False)); raise RuntimeError("15K-v2 execution errors")

    good=df[df["run_ok"].eq(1)]
    summary=good.groupby("selector").agg(
        n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),
        first_action_match_15J=("matches_15J_first_action","mean"),
        mean_selected_plan_probability=("mean_selected_plan_probability","mean"),
        mean_runtime_s=("runtime_s","mean"),
    ).reset_index()
    summary.to_csv(RESULTS/"experiment15K_v2_live_summary.csv",index=False)

    print("\n"+"="*150); print("EXPERIMENT 15K-v2 SUMMARY"); print("="*150)
    print(f"\nTraining H=2: rows={len(X2)}, positive={int(y2.sum())}, negative={int((1-y2).sum())}")
    print(f"Training H=1: rows={len(X1)}, positive={int(y1.sum())}, negative={int((1-y1).sum())}")
    print("\nHeld-out live result:"); print(summary.to_string(index=False))
    if len(expected):
        match=float(good["matches_15J_first_action"].mean())
        print(f"\nSANITY GATE — first-action agreement with frozen Exp15J: {match:.6f}")
        print("PASS" if match>=0.999999 else "FAIL — do not interpret closed-loop performance until mismatch is debugged")
    print("\nInterpretation: Step1 should reproduce Exp15J. Any later gain/loss is attributable to H=2/H=1 context-preserving replanning.")

if __name__=="__main__":
    main()
