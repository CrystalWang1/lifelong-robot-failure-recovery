
from __future__ import annotations
import argparse, importlib.util, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, pybullet as p
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/"experiments"; DATA=ROOT/"data"; RES=ROOT/"results"; MOD=ROOT/"models"
V8_PATH=EXP/"open_world_selective_llm_pilot_v8.py"
BASE_TRAIN=DATA/"emergent_v6_augmented_training.csv"
TEACH=DATA/"open_world_v8_validated_llm_teaching.csv"
ORIG_MODEL=MOD/"emergent_v6_transition_xgb.joblib"
OUT_MODEL=MOD/"open_world_v9_transfer_xgb.joblib"
OUT_TRAIN=DATA/"open_world_v9_transfer_training.csv"
OUT_TEST=DATA/"open_world_v9_novel_test.csv"
OUT_SUM=RES/"open_world_v9_transfer_summary.csv"
OUT_TYPE=RES/"open_world_v9_by_novel_type.csv"
OUT_FAM=RES/"open_world_v9_familiar_closed_loop.csv"

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod

def args():
    ap=argparse.ArgumentParser()
    ap.add_argument("--familiar-test",type=int,default=200)
    ap.add_argument("--novel-per-type",type=int,default=50)
    ap.add_argument("--seed",type=int,default=10027)
    ap.add_argument("--max-steps",type=int,default=8)
    return ap.parse_args()

def predict(model,features,inv,s):
    X=pd.DataFrame([[s[f] for f in features]],columns=features).astype(float)
    return inv[int(model.predict(X)[0])]

def train_xgb(df,features,actions,seed):
    mp={a:i for i,a in enumerate(actions)}; inv={i:a for a,i in mp.items()}
    X=df[features].astype(float)
    y=np.array([mp[a] for a in df["expert_action"].astype(str)],dtype=int)
    m=XGBClassifier(n_estimators=280,max_depth=5,learning_rate=.05,subsample=.9,
                    colsample_bytree=.9,objective="multi:softprob",num_class=len(actions),
                    eval_metric="mlogloss",random_state=seed,n_jobs=4)
    m.fit(X,y); return m,mp,inv

def run_closed_loop(name,specs,v5,v3,env,model,features,inv,max_steps):
    rows=[]
    for spec in specs:
        world,occ=v5.build_randomized_world(v3,env,spec)
        init=v3.sense(env,world); actions=[]
        for _ in range(max_steps):
            s=v3.sense(env,world)
            if v5.task_complete(s): break
            a=predict(model,features,inv,s); actions.append(a)
            _,occ=v5.execute_action(v3,env,world,occ,a)
        fin=v3.sense(env,world)
        rows.append({"policy":name,"episode":spec.episode,
                     "initial_emergent_failure":v5.emergent_failure_signature(init),
                     "task_success":int(v5.task_complete(fin)),"steps":len(actions),
                     "final_emergent_failure":v5.emergent_failure_signature(fin),
                     "action_sequence":" -> ".join(actions)})
    return pd.DataFrame(rows)

def main():
    a=args()
    for f in [V8_PATH,BASE_TRAIN,TEACH,ORIG_MODEL]:
        if not f.exists(): raise FileNotFoundError(f"Missing required file: {f}")
    v8=load_module(V8_PATH,"v9_v8"); v5=load_module(v8.V5_PATH,"v9_v5")
    v3=load_module(v5.V3_PATH,"v9_v3"); env=load_module(v3.ENV_PATH,"v9_env")
    b=joblib.load(ORIG_MODEL); orig=b["model"]; features=b["features"]
    orig_inv={int(v):k for k,v in b["action_mapping"].items()}
    base=pd.read_csv(BASE_TRAIN)[features+["expert_action"]].copy()
    teach=pd.read_csv(TEACH)
    teach=teach[teach["case_type"]=="OPEN_WORLD"].copy()
    if len(teach)==0: raise RuntimeError("No validated OPEN_WORLD teaching rows found.")
    teach2=teach[features+["validated_action"]].rename(columns={"validated_action":"expert_action"})
    transfer_train=pd.concat([base,teach2],ignore_index=True)
    transfer_train.to_csv(OUT_TRAIN,index=False)
    trans,mp,trans_inv=train_xgb(transfer_train,features,v8.ACTIONS,a.seed)
    joblib.dump({"model":trans,"features":features,"action_mapping":mp,
                 "n_llm_teaching_rows":len(teach2)},OUT_MODEL)

    p.connect(p.DIRECT)
    try:
        familiar_specs=v5.sample_specs(a.familiar_test,a.seed+1)
        fam0=run_closed_loop("Original_Transition_XGB",familiar_specs,v5,v3,env,orig,features,orig_inv,a.max_steps)
        fam1=run_closed_loop("Transfer_XGB",familiar_specs,v5,v3,env,trans,features,trans_inv,a.max_steps)
        fam=pd.concat([fam0,fam1],ignore_index=True); fam.to_csv(OUT_FAM,index=False)

        rng=np.random.default_rng(a.seed)
        total=a.novel_per_type*len(v8.NOVEL_TYPES)
        specs=v5.sample_specs(max(total*2,total+100),a.seed)
        states=[]
        for spec in specs:
            world,_=v5.build_randomized_world(v3,env,spec)
            s=dict(v3.sense(env,world)); s["oracle_action"]=v5.oracle_action(s)
            s["object_detected"]=int(s["object_detected"]); s["movement_known"]=int(s["movement_known"])
            s["lidar_est_traversable"]=int(s["lidar_est_traversable"]); states.append(s)
            if len(states)>=total: break
        rows=[]; k=0
        for t in v8.NOVEL_TYPES:
            for _ in range(a.novel_per_type):
                s,expected,adm=v8.make_novel_state(states[k],t,rng); k+=1
                s["case_type"]="OPEN_WORLD"; s["novel_type"]=t; s["expected_action"]=expected
                s["admissible_actions"]="|".join(sorted(adm)); rows.append(s)
        test=pd.DataFrame(rows).sample(frac=1,random_state=a.seed).reset_index(drop=True)
    finally:
        p.disconnect()

    a0=[]; a1=[]; ok0=[]; ok1=[]
    for _,r in test.iterrows():
        s=r.to_dict(); x0=predict(orig,features,orig_inv,s); x1=predict(trans,features,trans_inv,s)
        allowed=set(str(r["admissible_actions"]).split("|"))
        a0.append(x0); a1.append(x1); ok0.append(int(x0 in allowed)); ok1.append(int(x1 in allowed))
    test["Original_action"]=a0; test["Original_admissible"]=ok0
    test["Transfer_action"]=a1; test["Transfer_admissible"]=ok1
    test.to_csv(OUT_TEST,index=False)

    fam_sum=fam.groupby("policy").agg(
        familiar_n=("task_success","size"),
        familiar_success=("task_success","mean"),
        familiar_mean_steps=("steps","mean")).reset_index()
    novel_sum=pd.DataFrame([
        {"policy":"Original_Transition_XGB","novel_n":len(test),"novel_admissible":np.mean(ok0)},
        {"policy":"Transfer_XGB","novel_n":len(test),"novel_admissible":np.mean(ok1)}])
    summary=fam_sum.merge(novel_sum,on="policy"); summary.to_csv(OUT_SUM,index=False)
    by=[]
    for t,d in test.groupby("novel_type"):
        by.append({"novel_type":t,"n":len(d),
                   "Original_admissible":d["Original_admissible"].mean(),
                   "Transfer_admissible":d["Transfer_admissible"].mean()})
    by=pd.DataFrame(by); by.to_csv(OUT_TYPE,index=False)

    print("\n"+"="*120+"\nOPEN-WORLD V9: LLM -> XGB KNOWLEDGE TRANSFER\n"+"="*120)
    print(f"Base training rows: {len(base)}")
    print(f"Validated OPEN_WORLD LLM teaching rows: {len(teach2)}")
    print(f"Transfer training rows: {len(transfer_train)}")
    print("\nFAMILIAR CLOSED-LOOP PRESERVATION")
    for _,r in fam_sum.iterrows():
        print(f"{r['policy']:<24} | success={r['familiar_success']*100:6.2f}% | mean_steps={r['familiar_mean_steps']:.2f}")
    print("\nHELD-OUT OPEN-WORLD TEST — NO LLM CALLS")
    for _,r in novel_sum.iterrows():
        print(f"{r['policy']:<24} | admissible={r['novel_admissible']*100:6.2f}% | n={int(r['novel_n'])}")
    print("\nBY NOVEL FAILURE TYPE")
    print(by.to_string(index=False))
    gain=(np.mean(ok1)-np.mean(ok0))*100
    print(f"\nOpen-world gain after validated LLM knowledge transfer: {gain:+.2f} percentage points")
    print("\nSaved:")
    for f in [OUT_TRAIN,OUT_TEST,OUT_SUM,OUT_TYPE,OUT_FAM,OUT_MODEL]: print(f"  {f}")

if __name__=="__main__":
    main()
