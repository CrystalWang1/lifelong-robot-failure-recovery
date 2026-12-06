from __future__ import annotations
import argparse, importlib.util, itertools, math, os, subprocess, sys, time, traceback
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]; RESULTS=ROOT/'results'; MODELS=ROOT/'models'
EXP07=ROOT/'experiments'/'07_live_compound_execution.py'
EXP09=ROOT/'experiments'/'09_history_aware_search.py'
EXP15A=ROOT/'experiments'/'15A_burden_horizon_adaptation_v2.py'
EXP15D=ROOT/'experiments'/'15D_decision_critical_feature_repair_diagnostic_v4.py'
EXP15G=ROOT/'experiments'/'15G_planner_induced_rollout_adaptation.py'
STAGE1=ROOT.parent/'pybullet_failure_recover_mir250_ur5'
BASE_TRANS=MODELS/'stage2_rollout_adapted_transition_exp15B.joblib'
BURDEN=MODELS/'stage2_residual_burden_model_exp15A.joblib'
G_MODEL=MODELS/'stage2_planner_induced_transition_exp15G.joblib'
G_LIVE=RESULTS/'experiment15G_live_depth3_episodes.csv'

def args():
    p=argparse.ArgumentParser(); p.add_argument('--trials-per-triple',type=int,default=5); p.add_argument('--test-seed-base',type=int,default=130027); p.add_argument('--max-actions',type=int,default=3); p.add_argument('--gui',action='store_true'); return p.parse_args()

def ensure_pybullet():
    try: import pybullet; return
    except Exception: pass
    py=STAGE1/'.venv'/'Scripts'/'python.exe'
    if os.environ.get('EXP15H_REEXEC')=='1': raise RuntimeError('PyBullet unavailable after re-exec')
    env=os.environ.copy(); env['EXP15H_REEXEC']='1'; print(f'Re-running under Stage1 Python:\n  {py}\n')
    raise SystemExit(subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env).returncode)

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def predictor(a):
    if isinstance(a,dict):
        for k in ('pipeline','model','transition','estimator'):
            o=a.get(k)
            if hasattr(o,'predict'): return o
    if hasattr(a,'predict'): return a
    raise RuntimeError('No predictor found')

def load_models(base):
    M=base.load_models(); M['transition']=predictor(joblib.load(BASE_TRANS))
    b=joblib.load(BURDEN); burden=b.get('model',b.get('pipeline')) if isinstance(b,dict) else b
    g=joblib.load(G_MODEL); corr=g.get('corrector') if isinstance(g,dict) else None
    if burden is None or corr is None: raise RuntimeError('Could not load burden or Exp15G corrector')
    return M,burden,corr

def step(mode,g15,v4,base,M,corr,ctx,state,action):
    if mode=='base': return base.predict_next(M,ctx,state,action)
    return g15.corrected_step(base,v4,M,corr,ctx,state,action,g15.feature_names(M))

def plan(mode,horizon,g15,v4,base,M,burden,corr,ctx,root):
    acts=list(base.ACTIONS); eps=1e-12; rows=[]
    for seq in itertools.product(acts,repeat=horizon):
        s=root; bs=[]; lv=0.0
        for a in seq:
            vals=base.value_scores(M,s); lv+=math.log(max(vals[a],eps)); s=step(mode,g15,v4,base,M,corr,ctx,s,a); bs.append(float(base.predict_burden(M,burden,ctx,s)))
        rows.append((tuple(reversed(bs))+(-lv,)+tuple(seq),list(seq),bs,lv))
    rows.sort(key=lambda x:x[0]); return rows[0]

def run_episode(selector,mode,base,e07,e09,v4,g15,mod,sargs,M,burden,corr,triple,seed,max_actions):
    e07.safe_disconnect(); t0=time.perf_counter()
    try:
        ep=base.build_triple_episode(e07,e09,mod,sargs,M['features'],triple,seed); current=ep['h3']; ctx=ep['context']; steps=[]
        for k in range(1,max_actions+1):
            rb=len(ep['episode_state']['active_failures'])
            if rb==0: break
            horizon=min(3,rb)
            exact=v4.build_exact_tree(base,e07,mod,sargs,M,ep['episode_state'])
            _,seq,bs,_=plan(mode,horizon,g15,v4,base,M,burden,corr,ctx,current)
            a=seq[0]; r=e07.execute_credited_action(mod,ep['ctx'],ep['episode_state'],a,sargs); ra=len(ep['episode_state']['active_failures'])
            steps.append({'step':k,'horizon':horizon,'selected_action':a,'predicted_sequence':'|'.join(seq),'predicted_terminal_burden':bs[-1],'fault_cleared':int(r['fault_cleared']),'remaining_before':rb,'remaining_after':ra})
            current=exact[(a,)][1]
        return {'run_ok':1,'error':'','selector':selector,'seed':seed,'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'actions_executed':len(steps),'live_triple_success':int(len(ep['episode_state']['active_failures'])==0),'step1_clear':steps[0]['fault_cleared'] if len(steps)>0 else np.nan,'step2_clear':steps[1]['fault_cleared'] if len(steps)>1 else np.nan,'step3_clear':steps[2]['fault_cleared'] if len(steps)>2 else np.nan,'remaining_after_final':len(ep['episode_state']['active_failures']),'selected_actions':'|'.join(x['selected_action'] for x in steps),'runtime_s':time.perf_counter()-t0},steps
    except Exception as ex:
        return {'run_ok':0,'error':f'{type(ex).__name__}: {ex}','traceback':traceback.format_exc(),'selector':selector,'seed':seed,'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'live_triple_success':np.nan,'runtime_s':time.perf_counter()-t0},[]
    finally: e07.safe_disconnect()

def summarize(df):
    g=df[df.run_ok.eq(1)]
    return g.groupby('selector').agg(n=('live_triple_success','size'),live_triple_success=('live_triple_success','mean'),step1_clear_rate=('step1_clear','mean'),step2_clear_rate=('step2_clear','mean'),step3_clear_rate=('step3_clear','mean'),mean_actions_executed=('actions_executed','mean'),mean_remaining_after_final=('remaining_after_final','mean'),mean_runtime_s=('runtime_s','mean')).reset_index()

def open_summary():
    if not G_LIVE.exists(): return pd.DataFrame()
    d=pd.read_csv(G_LIVE); d=d[d.run_ok.eq(1)] if 'run_ok' in d.columns else d
    return d.groupby('selector').agg(n=('live_triple_success','size'),live_triple_success=('live_triple_success','mean'),step1_clear_rate=('step1_clear','mean'),step2_clear_rate=('step2_clear','mean'),step3_clear_rate=('step3_clear','mean'),mean_runtime_s=('runtime_s','mean')).reset_index()

def main():
    a=args(); ensure_pybullet(); RESULTS.mkdir(exist_ok=True)
    base=load(EXP15A,'e15a'); e07=load(EXP07,'e07'); e09=load(EXP09,'e09'); v4=load(EXP15D,'e15d'); g15=load(EXP15G,'e15g')
    mod=e07.load_stage1_module(); sargs=e07.stage1_args(mod,a.gui); M,burden,corr=load_models(base); triples=base.triple_families()
    print('='*150); print('STAGE 2 — EXPERIMENT 15H: CLOSED-LOOP VERIFIED-STATE REPLANNING'); print('='*150)
    rows=[]; srows=[]; sels=[('closed_loop_base_verified_feedback','base'),('closed_loop_exp15G_verified_feedback','exp15G')]; total=len(sels)*len(triples)*a.trials_per_triple; done=0
    for sel,mode in sels:
        for ti,t in enumerate(triples):
            for k in range(a.trials_per_triple):
                seed=a.test_seed_base+ti*10000+k; r,ss=run_episode(sel,mode,base,e07,e09,v4,g15,mod,sargs,M,burden,corr,t,seed,a.max_actions); rows.append(r)
                for z in ss: srows.append({'selector':sel,'seed':seed,'failure1':t[0],'failure2':t[1],'failure3':t[2],**z})
                done+=1; print(f'Closed-loop held-out live: {done}/{total}',flush=True)
    df=pd.DataFrame(rows); sd=pd.DataFrame(srows); err=df[~df.run_ok.eq(1)]; summ=summarize(df); op=open_summary()
    ep=RESULTS/'experiment15H_closed_loop_episodes.csv'; sp=RESULTS/'experiment15H_closed_loop_steps.csv'; erp=RESULTS/'experiment15H_closed_loop_errors.csv'; sump=RESULTS/'experiment15H_closed_loop_summary.csv'; cp=RESULTS/'experiment15H_open_vs_closed_summary.csv'
    df.to_csv(ep,index=False); sd.to_csv(sp,index=False); err.to_csv(erp,index=False); summ.to_csv(sump,index=False)
    if len(err): print(err[['selector','seed','error']].to_string(index=False)); raise RuntimeError('15H errors; inspect error CSV')
    if len(op):
        op=op.copy(); op['control_mode']='open_loop'; sc=summ.copy(); sc['control_mode']='closed_loop_verified_feedback'; comp=pd.concat([op,sc],ignore_index=True,sort=False)
    else: comp=summ.assign(control_mode='closed_loop_verified_feedback')
    comp.to_csv(cp,index=False)
    print('\n'+'='*150); print('EXPERIMENT 15H SUMMARY'); print('='*150)
    if len(op): print('\n1) PRIOR OPEN-LOOP EXP15G RESULTS'); print(op.to_string(index=False))
    print('\n2) CLOSED-LOOP VERIFIED-STATE REPLANNING'); print(summ.to_string(index=False))
    print('\n3) OPEN VS CLOSED'); print(comp.to_string(index=False))
    print('\nInterpretation boundary: exact simulator semantic feedback is used only AFTER execution to re-ground the next planning root. It is not used to select the learned action. This isolates receding-horizon benefit but is not yet noisy sensor/hardware validation.')

if __name__=='__main__': main()
