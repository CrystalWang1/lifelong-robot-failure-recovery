from __future__ import annotations
import argparse, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text
try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError("XGBoost is not installed. Run: py -m pip install xgboost") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT/'data'/'mir250_ur5_dynamic_supervised_validated.csv'
RESULTS_DIR = PROJECT_ROOT/'results'; RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = PROJECT_ROOT/'models'; MODELS_DIR.mkdir(parents=True, exist_ok=True)
FEATURES = ['base_at_pose','base_xy_error_m','base_yaw_error_deg','path_blocked','alternate_path_available','object_detected','perception_confident','object_displaced','object_displacement_m','arm_reachable','ik_feasible','motion_blocked','motion_blocked_transient','motion_blocked_persistent','retry_remaining']
TARGET='recovery_action'; GROUP='episode_id'

def latency_us(model,X,repeats=100):
    X=X.reset_index(drop=True)
    _=model.predict(X.iloc[:min(10,len(X))])
    t=time.perf_counter()
    for _ in range(repeats): model.predict(X)
    return (time.perf_counter()-t)/(repeats*len(X))*1e6

def save_cm(y,pred,labels,path):
    cm=confusion_matrix(y,pred,labels=labels)
    pd.DataFrame(cm,index=[f'true_{x}' for x in labels],columns=[f'pred_{x}' for x in labels]).to_csv(path)

def fi_df(names,vals):
    return pd.DataFrame({'feature':names,'importance':vals}).sort_values('importance',ascending=False).reset_index(drop=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--test-size',type=float,default=.25); ap.add_argument('--dt-max-depth',type=int,default=5)
    args=ap.parse_args()
    if not DATA_PATH.exists(): raise FileNotFoundError(DATA_PATH)
    df=pd.read_csv(DATA_PATH)
    missing=[c for c in FEATURES+[TARGET,GROUP] if c not in df.columns]
    if missing: raise ValueError(f'Missing columns: {missing}')
    print('\n'+'='*100+'\nSUPERVISED RECOVERY MODEL TRAINING\n'+'='*100)
    print(f'Rows: {len(df)} | Episodes: {df[GROUP].nunique()} | Actions: {sorted(df[TARGET].unique())}')
    print('\nAction distribution:\n'+df[TARGET].value_counts().to_string())
    splitter=GroupShuffleSplit(n_splits=1,test_size=args.test_size,random_state=args.seed)
    tr,te=next(splitter.split(df[FEATURES],df[TARGET],groups=df[GROUP]))
    train=df.iloc[tr].copy(); test=df.iloc[te].copy()
    Xtr=train[FEATURES]; ytr=train[TARGET]; Xte=test[FEATURES]; yte=test[TARGET]
    overlap=set(train[GROUP]) & set(test[GROUP])
    if overlap: raise RuntimeError(f'Episode leakage: {len(overlap)}')
    labels=sorted(df[TARGET].unique())
    print(f'\nTrain rows: {len(train)} | Train episodes: {train[GROUP].nunique()}')
    print(f'Test rows: {len(test)} | Test episodes: {test[GROUP].nunique()} | Episode leakage: 0\n')

    dt=DecisionTreeClassifier(max_depth=args.dt_max_depth,class_weight='balanced',random_state=args.seed)
    dt.fit(Xtr,ytr); dtp=dt.predict(Xte)
    dtacc=accuracy_score(yte,dtp); dtf=f1_score(yte,dtp,average='macro',zero_division=0); dtlat=latency_us(dt,Xte)

    l2i={l:i for i,l in enumerate(labels)}; i2l={i:l for l,i in l2i.items()}
    xgb=XGBClassifier(n_estimators=250,max_depth=4,learning_rate=.05,subsample=.9,colsample_bytree=.9,objective='multi:softprob',eval_metric='mlogloss',random_state=args.seed,n_jobs=-1)
    xgb.fit(Xtr,ytr.map(l2i)); xp_i=xgb.predict(Xte); xp=np.array([i2l[int(i)] for i in xp_i])
    xacc=accuracy_score(yte,xp); xf=f1_score(yte,xp,average='macro',zero_division=0); xlat=latency_us(xgb,Xte)

    rows=[]
    for name,pred,acc,mf,lat in [('DecisionTree',dtp,dtacc,dtf,dtlat),('XGBoost',xp,xacc,xf,xlat)]:
        rows.append({'model':name,'scope':'OVERALL','class':'','accuracy':acc,'macro_f1':mf,'precision':'','recall':'','f1':'','support':len(yte),'mean_inference_latency_us_per_row':lat,'train_rows':len(train),'test_rows':len(test),'train_episodes':train[GROUP].nunique(),'test_episodes':test[GROUP].nunique(),'episode_leakage':0})
        p_,r_,f_,s_=precision_recall_fscore_support(yte,pred,labels=labels,zero_division=0)
        for lab,pv,rv,fv,sv in zip(labels,p_,r_,f_,s_):
            rows.append({'model':name,'scope':'CLASS','class':lab,'accuracy':'','macro_f1':'','precision':pv,'recall':rv,'f1':fv,'support':int(sv),'mean_inference_latency_us_per_row':'','train_rows':'','test_rows':'','train_episodes':'','test_episodes':'','episode_leakage':''})
    pd.DataFrame(rows).to_csv(RESULTS_DIR/'supervised_recovery_metrics.csv',index=False)

    pred=test[[GROUP,'scenario_family','step',TARGET]+FEATURES].copy().rename(columns={TARGET:'true_action'})
    pred['decision_tree_pred']=dtp; pred['decision_tree_correct']=(pred.true_action==pred.decision_tree_pred).astype(int)
    pred['xgboost_pred']=xp; pred['xgboost_correct']=(pred.true_action==pred.xgboost_pred).astype(int)
    pred.to_csv(RESULTS_DIR/'supervised_recovery_predictions.csv',index=False)
    save_cm(yte,dtp,labels,RESULTS_DIR/'decision_tree_confusion_matrix.csv'); save_cm(yte,xp,labels,RESULTS_DIR/'xgboost_confusion_matrix.csv')
    dfi=fi_df(FEATURES,dt.feature_importances_); xfi=fi_df(FEATURES,xgb.feature_importances_)
    dfi.to_csv(RESULTS_DIR/'decision_tree_feature_importance.csv',index=False); xfi.to_csv(RESULTS_DIR/'xgboost_feature_importance.csv',index=False)
    (RESULTS_DIR/'decision_tree_rules.txt').write_text(export_text(dt,feature_names=FEATURES),encoding='utf-8')
    joblib.dump({'model':dt,'features':FEATURES,'labels':labels},MODELS_DIR/'decision_tree_recovery.joblib')
    joblib.dump({'model':xgb,'features':FEATURES,'labels':labels,'label_to_int':l2i,'int_to_label':i2l},MODELS_DIR/'xgboost_recovery.joblib')
    print('='*100+'\nMODEL RESULTS\n'+'='*100)
    print(f'Decision Tree | accuracy={dtacc*100:.2f}% | macro_F1={dtf:.4f} | latency={dtlat:.3f} us/row')
    print(f'XGBoost      | accuracy={xacc*100:.2f}% | macro_F1={xf:.4f} | latency={xlat:.3f} us/row')
    print('\nDecision Tree feature importance:\n'+dfi.head(10).to_string(index=False))
    print('\nXGBoost feature importance:\n'+xfi.head(10).to_string(index=False))
    print('\nDecision Tree classification report:\n'+classification_report(yte,dtp,labels=labels,zero_division=0))
    print('XGBoost classification report:\n'+classification_report(yte,xp,labels=labels,zero_division=0))
    print('Saved models and results under models/ and results/.')

if __name__=='__main__': main()
