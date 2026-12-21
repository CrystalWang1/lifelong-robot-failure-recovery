"""Train simulator v0.6B. Grouped out-of-fold evaluation before final frozen refit."""
import argparse, hashlib, io, json, platform, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             brier_score_loss, accuracy_score, balanced_accuracy_score,
                             mean_absolute_error, mean_squared_error)
from xgboost import XGBClassifier, XGBRegressor
from carp_v06b_model import features, SCHEMAS, LOCAL_ACTIONS, STRATEGIES, FrozenModels

SEED = 608
FOLDS = 5
COMMON = dict(n_estimators=120, max_depth=3, learning_rate=0.045,
              min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
              reg_lambda=6, reg_alpha=0.1, random_state=SEED,
              n_jobs=2, tree_method="hist")

def read_dataset(path):
    names = ["collection_audit.csv","local_actions.csv","mission_strategies.csv"]
    data, hashes = {}, {}
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            for name in names:
                hits = [n for n in z.namelist() if n.replace("\\","/").split("/")[-1] == name]
                if len(hits)!=1: raise ValueError(f"Expected exactly one {name}, found {len(hits)}")
                raw = z.read(hits[0]); data[name] = pd.read_csv(io.BytesIO(raw)); hashes[name] = hashlib.sha256(raw).hexdigest()
    else:
        for name in names:
            hits = list(path.rglob(name))
            if len(hits)!=1: raise ValueError(f"Expected exactly one {name}, found {len(hits)}")
            raw=hits[0].read_bytes(); data[name]=pd.read_csv(io.BytesIO(raw)); hashes[name]=hashlib.sha256(raw).hexdigest()
    return data, hashes

def fold_map(audit):
    # One shared assignment across model tiers, stratified by scene family.
    rng = np.random.default_rng(SEED)
    out = {}
    for family, g in audit[["family","scene_group"]].drop_duplicates().groupby("family",sort=True):
        ids = np.array(sorted(g.scene_group)); rng.shuffle(ids)
        for i, group in enumerate(ids): out[group] = i % FOLDS
    return out

def classifier():
    return XGBClassifier(**COMMON, objective="binary:logistic", eval_metric="logloss")

def regressor():
    return XGBRegressor(**COMMON, objective="reg:squarederror")

def prob_baseline(train, test, cat, label):
    rates = train.groupby(cat)[label].agg(["sum","count"])
    rates = (rates["sum"]+1)/(rates["count"]+2)
    return test[cat].map(rates).fillna((train[label].sum()+1)/(len(train)+2)).to_numpy()

def cost_baseline(train,test):
    d=train[train.success.eq(1)]
    return test.strategy.map(d.groupby("strategy").cycle_seconds.median()).fillna(d.cycle_seconds.median()).to_numpy()

def classification(y,p):
    p=np.asarray(p); y=np.asarray(y); yh=(p>=.5).astype(int)
    return dict(rows=len(y),success_rate=float(y.mean()),accuracy=accuracy_score(y,yh),
                balanced_accuracy=balanced_accuracy_score(y,yh),roc_auc=roc_auc_score(y,p),
                failure_average_precision=average_precision_score(1-y,1-p),
                brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),
                failures_detected_at_0_5=int(((y==0)&(yh==0)).sum()),
                failure_count=int((y==0).sum()))

def regression(y,p):
    return dict(rows=len(y),mae_seconds=mean_absolute_error(y,p),rmse_seconds=float(np.sqrt(mean_squared_error(y,p))))

def subset_groups(frame, groups, fraction, fold):
    rng = np.random.default_rng(SEED+fold)
    ids = frame[["family","scene_group"]].drop_duplicates()
    selected=[]
    for _, g in ids[ids.scene_group.isin(groups)].groupby("family",sort=True):
        a=np.array(sorted(g.scene_group)); rng.shuffle(a)
        selected.extend(a[:max(1,int(np.ceil(len(a)*fraction)))])
    return frame.scene_group.isin(selected)

def cv(frame, kind, frac, fold_ids):
    label = "verified" if kind=="local" else "success"
    cat = SCHEMAS[kind]["category"]; x=features(frame,kind)
    output=frame[["scene_group","family",cat,label]].copy()
    if kind=="mission": output["cycle_seconds"]=frame.cycle_seconds
    output["fold"]=frame.scene_group.map(fold_ids)
    if output.fold.isna().any(): raise ValueError("Unassigned scene")
    output["xgb_probability"]=np.nan; output["baseline_probability"]=np.nan
    if kind=="mission": output["xgb_cost_seconds"]=np.nan; output["baseline_cost_seconds"]=np.nan
    train_sizes=[]
    for fold in range(FOLDS):
        test=output.fold.eq(fold)
        groups=set(frame.loc[~test,"scene_group"])
        train=(~test)&subset_groups(frame,groups,frac,fold)
        assert not set(frame.loc[train,"scene_group"]) & set(frame.loc[test,"scene_group"])
        tr=frame.loc[train]; te=frame.loc[test]
        if tr[label].nunique()!=2: raise ValueError("Training fold needs both labels")
        model=classifier().fit(x.loc[train],tr[label])
        output.loc[test,"xgb_probability"]=model.predict_proba(x.loc[test])[:,1]
        output.loc[test,"baseline_probability"]=prob_baseline(tr,te,cat,label)
        if kind=="mission":
            ok=train&frame.success.eq(1)
            c=regressor().fit(x.loc[ok],frame.loc[ok,"cycle_seconds"])
            output.loc[test,"xgb_cost_seconds"]=np.maximum(0,c.predict(x.loc[test]))
            output.loc[test,"baseline_cost_seconds"]=cost_baseline(tr,te)
        train_sizes.append({"fold":fold,"rows":int(train.sum()),"scene_groups":tr.scene_group.nunique()})
    scores={"xgb":classification(output[label],output.xgb_probability),
            "baseline":classification(output[label],output.baseline_probability),"train_sizes":train_sizes}
    if kind=="mission":
        ok=output.success.eq(1)
        scores["cost"]={name:regression(output.loc[ok,"cycle_seconds"],output.loc[ok,col]) for name,col in
                        [("xgb","xgb_cost_seconds"),("baseline","baseline_cost_seconds")]}
    return output,scores

def paired_policy(oof, original):
    d=oof.copy(); d["free_fraction"]=original.free_fraction
    pairs=d.groupby("scene_group").filter(lambda g: len(g)==2 and set(g.strategy)==set(STRATEGIES))
    # No outcome information in the selector, except explicitly retrospective oracle.
    def summarize(chosen, penalty):
        return {"scenes":len(chosen),"successes":int(chosen.success.sum()),
                "success_rate":float(chosen.success.mean()),
                "mean_cycle_seconds_if_success":float(chosen.loc[chosen.success.eq(1),"cycle_seconds"].mean()),
                "observed_mean_loss":float(np.where(chosen.success.eq(1),chosen.cycle_seconds,penalty).mean()),
                "restore_selected":int(chosen.strategy.eq("restore_nominal").sum())}
    results={}
    for penalty in (90,120,180):
        d=pairs.copy()
        for prefix in ("xgb","baseline"):
            p=d[f"{prefix}_probability"]; t=d[f"{prefix}_cost_seconds"]
            d[f"{prefix}_loss"]=p*t+(1-p)*penalty
        d["oracle_loss"]=np.where(d.success.eq(1),d.cycle_seconds,penalty)
        choices={
            "xgb":d.loc[d.groupby("scene_group").xgb_loss.idxmin()],
            "frequency_cost_baseline":d.loc[d.groupby("scene_group").baseline_loss.idxmin()],
            "xgb_success_only":d.loc[d.groupby("scene_group").xgb_probability.idxmax()],
            "always_adjust":d[d.strategy.eq("adjust")],
            "always_restore":d[d.strategy.eq("restore_nominal")],
            "heuristic_free_fraction":d[((3-3*np.log(d.free_fraction.clip(lower=1e-9))<=7.1)&d.strategy.eq("adjust"))|((3-3*np.log(d.free_fraction.clip(lower=1e-9))>7.1)&d.strategy.eq("restore_nominal"))],
            "retrospective_min_loss_oracle":d.loc[d.groupby("scene_group").oracle_loss.idxmin()]
        }
        results[str(penalty)]={k:summarize(v,penalty) for k,v in choices.items()}
    return pairs,results

def main():
    p=argparse.ArgumentParser(); p.add_argument("--dataset",required=True,type=Path); p.add_argument("--out",required=True,type=Path); args=p.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    data,hashes=read_dataset(args.dataset); audit=data["collection_audit.csv"]; local=data["local_actions.csv"]; mission=data["mission_strategies.csv"]
    if not (audit.exit_code.eq(0)&audit.trial_records.eq(1)&audit.decisions.eq(1)).all(): raise ValueError("Collection audit incomplete")
    for data_,label in [(local,"verified"),(mission,"success")]:
        if not data_[label].isin([0,1]).all(): raise ValueError("Invalid binary label")
        if data_.scene_group.isna().any(): raise ValueError("Missing group")
    if not (set(local.scene_group) | set(mission.scene_group)) <= set(audit.scene_group): raise ValueError("Rows outside collection audit")
    fold_ids=fold_map(audit); pd.DataFrame(sorted(fold_ids.items()),columns=["scene_group","fold"]).to_csv(out/"scene_folds.csv",index=False)
    metrics={"counts":{"missions":len(mission),"mission_success":int(mission.success.sum()),
        "reported_collisions":int(mission.collisions.sum()),"local_actions":len(local),"local_verified":int(local.verified.sum()),
        "local_scene_groups":local.scene_group.nunique(),"mission_scene_groups":mission.scene_group.nunique(),
        "local_unsafe_after":int((local.safe_after==0).sum())},
        "local_action_support":local.groupby("action").verified.agg(["count","sum"]).to_dict("index"),
        "mission_family_support":mission.groupby("family").success.agg(["count","sum"]).to_dict("index"),
        "learning_curves":{}}
    for frac in (.25,.5,1.0):
        print("Evaluating train fraction",frac,flush=True)
        l,ls=cv(local,"local",frac,fold_ids); m,ms=cv(mission,"mission",frac,fold_ids)
        metrics["learning_curves"][str(frac)]={"local":ls,"mission":ms}
    l.to_csv(out/"local_oof.csv",index=False); m.to_csv(out/"mission_oof.csv",index=False)
    metrics["local_per_action_oof"]={a:{"rows":len(g),"successes":int(g.verified.sum()),"brier_xgb":brier_score_loss(g.verified,g.xgb_probability),"brier_baseline":brier_score_loss(g.verified,g.baseline_probability)} for a,g in l.groupby("action")}
    pairs,metrics["paired_policy"]=paired_policy(m,mission)
    pairs.to_csv(out/"paired_oof.csv",index=False)
    lx=features(local,"local"); mx=features(mission,"mission")
    classifier().fit(lx,local.verified).save_model(out/"local_success.json")
    classifier().fit(mx,mission.success).save_model(out/"mission_success.json")
    ok=mission.success.eq(1); regressor().fit(mx.loc[ok],mission.loc[ok,"cycle_seconds"]).save_model(out/"mission_success_cost.json")
    manifest={"version":"0.6B","status":"preliminary_simulator_only","random_seed":SEED,"folds":FOLDS,
              "source_csv_sha256":hashes,"training_parameters":COMMON,
              "feature_columns":{"local":lx.columns.tolist(),"mission":mx.columns.tolist()},
              "schemas":SCHEMAS,"local_action_support":metrics["local_action_support"],
              "versions":{"python":platform.python_version(),"xgboost":xgboost.__version__,"numpy":np.__version__,"pandas":pd.__version__,"scikit-learn":sklearn.__version__},
              "limits":["No REDOCK_BASE training samples","REPLAN_ARM has no negative examples",
                        "Simulator geometry uses ground truth; hardware sensors need an equivalent contract",
                        "Cost is conditional on mission success, not expected elapsed cost of failures",
                        "Scores uncalibrated; no safety authority; no hardware validation"]}
    (out/"model_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    # Reload actual saved models and exercise scorer with observed rows.
    frozen=FrozenModels(out)
    assert np.isfinite(frozen.local_probabilities(local.head(4).to_dict("records"))).all()
    estimates=frozen.mission_estimates(mission.head(4).to_dict("records"))
    assert all(0<=v["estimated_success"]<=1 and v["estimated_seconds_if_success"]>=0 for v in estimates)
    print("Saved three models and grouped evaluation to",out)
    print(json.dumps({"counts":metrics["counts"],"full_cv":metrics["learning_curves"]["1.0"],"paired_policy_120":metrics["paired_policy"]["120"]},indent=2))
if __name__=="__main__": main()
