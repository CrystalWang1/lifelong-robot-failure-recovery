"""Audit raw V07A archive, derive paired checkpoint-to-recovery outcomes, train grouped OOF models."""
import argparse,io,json,zipfile,hashlib,platform,math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import sklearn,xgboost
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,mean_absolute_error,mean_squared_error
from xgboost import XGBClassifier,XGBRegressor
from paired_advantage_v07b import fit_pair_model,PARAMS as PAIRED_PARAMS
from carp_v07b_model import FIELDS,CONTINUOUS,STATES,STRATEGY_PAIRS,features,FrozenRecoveryModels

SEED=707
FOLDS=5
FAMILIES={"yaw":"grasp_choice","perception":"perception_choice","dock":"dock_choice"}
ALTS={"yaw":"yaw","perception":"burst","dock":"redock"}
CHECKPOINT={"yaw":("RETRY_GRASP","RETRY_GRASP_YAW_ALIGNED"),"perception":("REACQUIRE_OBJECT","REACQUIRE_BURST"),"dock":("REACQUIRE_OBJECT","REDOCK_BASE")}
PARAMS=dict(n_estimators=110,max_depth=2,learning_rate=.045,min_child_weight=3,subsample=.9,colsample_bytree=.85,reg_lambda=6,reg_alpha=.1,n_jobs=2,tree_method="hist",random_state=SEED)

class Archive:
    def __init__(self,path):
        self.path=path;self.z=zipfile.ZipFile(path)
        self.paths={n.replace("\\","/").strip("/"):n for n in self.z.namelist() if not n.endswith(("/","\\"))}
        conf=[k for k in self.paths if k.endswith("/benchmark_config.json")]
        if len(conf)!=1:raise ValueError("Expected one benchmark manifest")
        self.prefix=conf[0].rsplit("/",1)[0]+"/";self.cfg=json.loads(self.get("benchmark_config.json"))
    def get(self,name):return self.z.read(self.paths[self.prefix+name])
    def csv(self,name):return pd.read_csv(io.BytesIO(self.get(name)))
    def lines(self,folder,name):
        try:raw=self.get(folder+"/"+name)
        except KeyError:return []
        return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    def episodes(self,folder):
        pre=self.prefix+folder+"/"
        paths=[k for k in self.paths if k.startswith(pre+"episodes_") and k.endswith(".jsonl")]
        return [json.loads(l) for k in paths for l in self.z.read(self.paths[k]).decode("utf-8").splitlines() if l.strip()]

def snapshot(a):
    g=a["geometry_before"]
    return {**{k:g[k] for k in CONTINUOUS},**{k:a["before"][k.removeprefix("state_")] for k in STATES}}

def audit_dataset(path):
    a=Archive(path);cfg=a.cfg
    if cfg["version"]!="0.7A" or cfg["backend"]!="pybullet":raise ValueError("Wrong benchmark")
    ac=a.csv("local_actions_v07a.csv");mc=a.csv("mission_comparison_v07a.csv");pc=a.csv("paired_checkpoints_v07a.csv")
    raw_actions=[];seq=[];audits=[];groups=[]
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["seed"]+10000*("yaw","perception","dock").index(f)+i
            group=f"{f}:{seed}";groups.append((group,f));arms=[]
            for index,policy in enumerate(("legacy",ALTS[f])):
                folder=f"{f}/seed_{seed}/{policy}"
                status=json.loads(a.get(folder+"/status.json"))
                if (status["family"],status["seed"],status["policy"],status["exit_code"])!=(f,seed,policy,0):raise ValueError(f"Invalid process {folder}")
                trial=a.lines(folder,"trials.jsonl");scene=a.lines(folder,"scenes.jsonl");eps=a.episodes(folder);acts=a.lines(folder,"actions.jsonl")
                if len(trial)!=1 or len(scene)!=1 or len(eps)>1:raise ValueError(f"Unsupported trial or episode multiplicity {folder}")
                met=trial[0]["metrics"]
                if met["seed"]!=seed or scene[0]["seed"]!=seed:raise ValueError("Seed mismatch")
                selected=mc[(mc.family==f)&(mc.seed==seed)&(mc.policy==policy)]
                if len(selected)!=1 or not bool(selected.iloc[0].valid):raise ValueError("Missing/invalid mission summary")
                if bool(selected.iloc[0].success)!=bool(met["success"] and met["collisions_total"]==0 and met["transfers_ok"]==met["transfers_planned"]):raise ValueError("Mission outcome mismatch")
                if bool(acts)!=bool(eps):raise ValueError("Action/episode mismatch")
                initial=eps[0]["initial_failure"] if eps else None
                valid_success=bool(eps and eps[0]["result"]=="SUCCESS")
                if eps and len({x["episode"] for x in acts})!=1:raise ValueError("Multiple recovery IDs")
                for act in acts:
                    if act["injected_action"] or act["cell"]!=3 or act["seed"]!=seed:raise ValueError("Unexpected action")
                    raw_actions.append({"scene_group":group,"family":f,"seed":seed,"policy":policy,"episode":act["episode"],"step":act["step"],"action":act["action"],
                                       "initial_failure":initial,**snapshot(act),"verified":int(act["verified"] and act["safe_after"]),
                                       "safe_after":int(act["safe_after"]),"sim_seconds":float(act["sim_seconds"])})
                ck=next((j for j,x in enumerate(acts) if x["action"]==CHECKPOINT[f][index]),None)
                arms.append({"offsets":scene[0]["offsets"],"acts":acts,"checkpoint":ck,"initial":initial,"success":valid_success,
                             "mission_success":bool(selected.iloc[0].success),"policy":policy})
            if arms[0]["offsets"]!=arms[1]["offsets"]:raise ValueError("Scene mismatch")
            ck=[x["checkpoint"] for x in arms]
            if all(x is None for x in ck):
                audits.append({"scene_group":group,"status":"no matched checkpoint"});continue
            if any(x is None for x in ck):
                audits.append({"scene_group":group,"status":"one checkpoint absent"});continue
            x,y=(arm["acts"][k] for arm,k in zip(arms,ck))
            sx,sy=snapshot(x),snapshot(y)
            same=(arms[0]["initial"]==arms[1]["initial"] and x["before"]==y["before"] and
                  all(math.isclose(float(sx[k]),float(sy[k]),rel_tol=1e-5,abs_tol=1e-5) for k in FIELDS) and
                  np.allclose(x["geometry_before"]["arm_q"],y["geometry_before"]["arm_q"],rtol=1e-5,atol=1e-5))
            chk=pc[(pc.family==f)&(pc.seed==seed)&(pc.cell==3)]
            if len(chk)!=1 or bool(chk.iloc[0].same_checkpoint)!=same:raise ValueError("Checkpoint audit mismatch")
            if not same:
                audits.append({"scene_group":group,"status":"checkpoint mismatch"});continue
            audits.append({"scene_group":group,"status":"matched"})
            for idx,(run,k) in enumerate(zip(arms,ck)):
                # Both candidate rows use exactly the same measured checkpoint. Remaining action time includes failed attempts.
                remaining=run["acts"][k:]
                seq.append({"scene_group":group,"family":f,"seed":seed,"policy":run["policy"],
                            "decision_type":FAMILIES[f],"strategy":STRATEGY_PAIRS[FAMILIES[f]][idx],
                            "initial_failure":run["initial"],**sx,
                            "success":int(run["success"] and all(r["safe_after"] for r in remaining)),
                            "mission_success":int(run["mission_success"]),"remaining_seconds":sum(float(r["sim_seconds"]) for r in remaining),
                            "remaining_actions":len(remaining),"first_verified":int(remaining[0]["verified"])})
    l=pd.DataFrame(raw_actions);s=pd.DataFrame(seq)
    if len(l)!=len(ac) or l.verified.sum()!=((ac.verified==1)&(ac.safe_after==1)).sum():raise ValueError("CSV/raw count mismatch")
    lk=["scene_group","policy","episode","step","action"]
    check=l.merge(ac[lk+["verified","safe_after","sim_seconds"]],on=lk,suffixes=("","_export"),validate="one_to_one")
    if len(check)!=len(l) or not (check.verified==(check.verified_export&check.safe_after_export)).all() or not np.allclose(check.sim_seconds,check.sim_seconds_export):raise ValueError("Raw action export mismatch")
    return l,s,pd.DataFrame(audits),pd.DataFrame(groups,columns=["scene_group","family"]),hashlib.sha256(path.read_bytes()).hexdigest()

def folds(groups):
    rng=np.random.default_rng(SEED);m={}
    for _,g in groups.groupby("family",sort=True):
        ids=np.array(sorted(g.scene_group));rng.shuffle(ids)
        m.update({x:i%FOLDS for i,x in enumerate(ids)})
    return m

def clf():return XGBClassifier(**PARAMS,objective="binary:logistic",eval_metric="logloss")
def reg():return XGBRegressor(**PARAMS,objective="reg:squarederror")
def baseline(train,test,label,cat):
    g=train.groupby(cat)[label].agg(["sum","count"]);prior=(g["sum"]+1)/(g["count"]+2)
    return test[cat].map(prior).fillna((train[label].sum()+1)/(len(train)+2)).to_numpy()
def metrics(y,p):
    return {"n":len(y),"successes":int(sum(y)),"auc":float(roc_auc_score(y,p)),"failure_ap":float(average_precision_score(1-y,1-p)),
            "brier":float(brier_score_loss(y,p)),"logloss":float(log_loss(y,p,labels=[0,1]))}
def costs(y,p):
    return {"n":len(y),"mae":float(mean_absolute_error(y,p)),"rmse":float(np.sqrt(mean_squared_error(y,p)))}
def cv(d,kind,fs):
    local=kind=="local";label="verified" if local else "success";cat="action" if local else "strategy"
    x=features(d,kind);o=d.copy();o["fold"]=o.scene_group.map(fs);o["p_xgb"]=np.nan;o["p_prior"]=np.nan
    if not local:o["t_xgb"]=np.nan;o["t_prior"]=np.nan
    for i in range(FOLDS):
        test=o.fold.eq(i);train=~test
        assert not set(o.loc[train,"scene_group"])&set(o.loc[test,"scene_group"])
        tr=d.loc[train];te=d.loc[test]
        model=clf().fit(x.loc[train],tr[label])
        o.loc[test,"p_xgb"]=model.predict_proba(x.loc[test])[:,1]
        o.loc[test,"p_prior"]=baseline(tr,te,label,cat)
        if not local:
            m=reg().fit(x.loc[train],tr.remaining_seconds)
            o.loc[test,"t_xgb"]=np.maximum(0,m.predict(x.loc[test]))
            o.loc[test,"t_prior"]=te[cat].map(tr.groupby(cat).remaining_seconds.mean()).fillna(tr.remaining_seconds.mean()).to_numpy()
    result={k:metrics(o[label].to_numpy(),o[p].to_numpy()) for k,p in (("xgb","p_xgb"),("frequency","p_prior"))}
    result["by_candidate"]={a:{"n":len(g),"successes":int(g[label].sum()),"brier_xgb":float(brier_score_loss(g[label],g.p_xgb)),"brier_prior":float(brier_score_loss(g[label],g.p_prior))} for a,g in o.groupby(cat)}
    if not local:result["cost"]={k:costs(o.remaining_seconds,o[p]) for k,p in (("xgb","t_xgb"),("mean","t_prior"))}
    return o,result

def policy_replay(o):
    result={}
    for penalty in (10,30,60):
        d=o.copy();d["loss_xgb"]=d.t_xgb+penalty*(1-d.p_xgb);d["loss_prior"]=d.t_prior+penalty*(1-d.p_prior)
        d["observed_loss"]=d.remaining_seconds+penalty*(1-d.success)
        picks={"xgb":d.loc[d.groupby("scene_group").loss_xgb.idxmin()],
               "action_prior":d.loc[d.groupby("scene_group").loss_prior.idxmin()],
               "always_legacy":d[d.policy.eq("legacy")],"always_alternative":d[~d.policy.eq("legacy")],
               "retrospective_oracle":d.loc[d.groupby("scene_group").observed_loss.idxmin()]}
        # Illustrative prespecified geometry rule: not trained and not a general controller.
        choose_alt=((d.decision_type.eq("grasp_choice")&d.grasp_yaw_error_rad.abs().ge(np.deg2rad(15)))|
                    (d.decision_type.eq("dock_choice")&(d.dock_error_m.ge(.045)|d.dock_yaw_error_rad.abs().ge(np.deg2rad(10))))|
                    d.decision_type.eq("perception_choice"))
        picks["geometry_rule"]=d[choose_alt==~d.policy.eq("legacy")]
        def stats(f):
            return {"pairs":len(f),"recovery_successes":int(f.success.sum()),"mission_successes":int(f.mission_success.sum()),
                    "mean_remaining_seconds":float(f.remaining_seconds.mean()),"mean_loss":float(f.observed_loss.mean()),"alternative_selected":int((f.policy!="legacy").sum())}
        result[str(penalty)]={k:{"overall":stats(v),"by_family":{f:stats(g) for f,g in v.groupby("family")}} for k,v in picks.items()}
    return result

def ranges(d,cat,label):
    return {str(name):{"n":len(g),"successes":int(g[label].sum()),"initial_failure_kinds":sorted(g.initial_failure.unique().tolist()),
        "ranges":{k:[float(g[k].min()),float(g[k].max())] for k in FIELDS}} for name,g in d.groupby(cat)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--dataset",required=True,type=Path);ap.add_argument("--out",required=True,type=Path);args=ap.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    l,s,a,g,digest=audit_dataset(args.dataset)
    print("Audited",len(g),"scenes",len(l),"local actions",len(s)//2,"matched checkpoints",flush=True)
    fs=folds(g);lo,lm=cv(l,"local",fs);so,sm=cv(s,"strategy",fs);policy=policy_replay(so)
    paired=fit_pair_model(so,out)
    for pen,v in paired.items():policy[pen]["paired_advantage_exploratory"]=v
    report={"counts":{"initial_scenes":len(g),"recovery_scenes":s.scene_group.nunique(),"local_actions":len(l),"verified_local":int(l.verified.sum()),"unsafe_after":int((l.safe_after==0).sum()),
        "sequence_rows":len(s),"sequence_successes":int(s.success.sum())},"local":lm,"sequence":sm,"policy_replay":policy,
        "audit_status":a.status.value_counts().to_dict()}
    lx=features(l,"local");sx=features(s,"strategy")
    clf().fit(lx,l.verified).save_model(out/"local_success.json");clf().fit(sx,s.success).save_model(out/"sequence_success.json")
    reg().fit(sx,s.remaining_seconds).save_model(out/"sequence_elapsed.json")
    manifest={"version":"0.7B","status":"preliminary_simulator_only","source_zip_sha256":digest,"seed":SEED,"folds":FOLDS,"parameters":PARAMS,"paired_exploratory_parameters":PAIRED_PARAMS,
        "columns":{"local":list(lx.columns),"strategy":list(sx.columns)},"support":{"local":ranges(l,"action","verified"),"strategy":ranges(s,"strategy","success")},
        "scope":"Only V07A data; no hardware; no claims of general cross-family transfer. Choice-set assignment restricted by experimental design. Marginal ranges are not joint support.",
        "versions":{"python":platform.python_version(),"xgboost":xgboost.__version__,"pandas":pd.__version__,"numpy":np.__version__,"scikit_learn":sklearn.__version__}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8");(out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    lo.to_csv(out/"local_oof.csv",index=False);so.to_csv(out/"sequence_oof.csv",index=False);a.to_csv(out/"checkpoint_audit.csv",index=False)
    pd.DataFrame(sorted(fs.items()),columns=["scene_group","fold"]).to_csv(out/"scene_folds.csv",index=False)
    fm=FrozenRecoveryModels(out);assert len(fm.local_estimate(l.iloc[:1].to_dict("records")))==1
    print(json.dumps({"counts":report["counts"],"local":{k:v for k,v in lm.items() if k!="by_candidate"},"sequence":{k:v for k,v in sm.items() if k!="by_candidate"},"policy30":{k:v["overall"] for k,v in policy["30"].items()}},indent=2))
if __name__=="__main__":main()
