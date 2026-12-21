"""Exploratory paired difference model; uses exact matched pre-action snapshots."""
from pathlib import Path
import numpy as np
import pandas as pd
from carp_v07b_model import features,STRATEGY_PAIRS
from xgboost import XGBRegressor

PARAMS=dict(n_estimators=90,max_depth=2,learning_rate=.045,min_child_weight=3,subsample=1.,colsample_bytree=.9,reg_lambda=8,reg_alpha=.1,n_jobs=2,tree_method="hist",random_state=707,objective="reg:squarederror")

def fit_pair_model(sequence_oof,out):
    """Regress paired differences, rather than independently estimate each treatment."""
    d=sequence_oof
    legacy=d[d.policy.eq("legacy")].set_index("scene_group").sort_index()
    alt=d[~d.policy.eq("legacy")].set_index("scene_group").sort_index()
    if not legacy.index.equals(alt.index):raise ValueError("Unmatched pair")
    a=alt.copy();a["delta_success"]=alt.success-legacy.success
    a["delta_seconds"]=alt.remaining_seconds-legacy.remaining_seconds
    x=features(a,"strategy")
    a["pred_delta_success"]=np.nan;a["pred_delta_seconds"]=np.nan
    for fold in sorted(a.fold.unique()):
        test=a.fold.eq(fold);train=~test
        for target,pred in (("delta_success","pred_delta_success"),("delta_seconds","pred_delta_seconds")):
            model=XGBRegressor(**PARAMS).fit(x.loc[train],a.loc[train,target])
            value=model.predict(x.loc[test])
            a.loc[test,pred]=np.clip(value,-1,1) if target=="delta_success" else value
    results={}
    def stats(v,pen):
        return {"pairs":len(v),"recovery_successes":int(v.success.sum()),"mission_successes":int(v.mission_success.sum()),
                "mean_remaining_seconds":float(v.remaining_seconds.mean()),"mean_loss":float((v.remaining_seconds+pen*(1-v.success)).mean()),
                "alternative_selected":int((v.policy!="legacy").sum())}
    for pen in (10,30,60):
        choice=a.pred_delta_seconds-pen*a.pred_delta_success<0
        chosen=pd.concat([legacy.loc[~choice],alt.loc[choice]])
        results[str(pen)]={"overall":stats(chosen,pen),"by_family":{f:stats(g,pen) for f,g in chosen.groupby("family")}}
    for target,filename in (("delta_success","paired_delta_success.json"),("delta_seconds","paired_delta_elapsed.json")):
        XGBRegressor(**PARAMS).fit(x,a[target]).save_model(Path(out)/filename)
    a.to_csv(Path(out)/"paired_advantage_oof.csv")
    return results
