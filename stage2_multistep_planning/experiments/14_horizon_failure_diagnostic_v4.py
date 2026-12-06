"""
Stage 2 Experiment 14 v4 — Horizon-Failure Diagnostic

Self-contained with respect to Experiment 13: imports only Experiment 07 and 09.
No model retraining occurs.

Run:
    py experiments\\14_horizon_failure_diagnostic_v4.py
"""
from __future__ import annotations
import argparse, importlib.util, itertools, math, os, subprocess, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'; MODELS=ROOT/'models'
EXP07=ROOT/'experiments'/'07_live_compound_execution.py'
EXP09=ROOT/'experiments'/'09_history_aware_search.py'
STAGE1=ROOT.parent/'pybullet_failure_recover_mir250_ur5'
VALUE=MODELS/'stage2_transition_adapted_value_exp10.joblib'
TRANS=MODELS/'stage2_learned_transition_model_exp12.joblib'
BURDEN=MODELS/'stage2_residual_burden_model_exp12.joblib'
ACTIONS=['RETRY_MOTION','REPLAN_ARM_TO_OBSERVED_OBJECT','RETRY_ARM_IK','REACQUIRE_OBJECT']
JAM='TRANSIENT_ACTUATOR_JAM'; IK='TRANSIENT_IK_FAILURE'; TARGET='POST_PLAN_TARGET_DISPLACEMENT'; LOSS='POST_GRASP_OBJECT_LOSS'

def args_parse():
    p=argparse.ArgumentParser(); p.add_argument('--trials-per-triple',type=int,default=5); p.add_argument('--seed',type=int,default=130027); p.add_argument('--gui',action='store_true'); return p.parse_args()

def ensure_pybullet():
    try:
        import pybullet; return
    except Exception: pass
    py=STAGE1/'.venv'/'Scripts'/'python.exe'
    if os.environ.get('EXP14V4_REEXEC')=='1': raise RuntimeError('PyBullet unavailable after re-exec')
    env=os.environ.copy(); env['EXP14V4_REEXEC']='1'; print(f'Re-running under Stage1 Python:\n  {py}\n')
    r=subprocess.run([str(py),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=str(ROOT),env=env); raise SystemExit(r.returncode)

def load_script(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def load_models():
    vb=joblib.load(VALUE); tb=joblib.load(TRANS); bb=joblib.load(BURDEN)
    return {'value':vb['pipeline'],'features':list(vb['features']),'transition':tb['pipeline'],'tctx':list(tb['context_columns']),'tstate':list(tb['state_columns']),'burden':bb['model'],'bctx':list(bb['context_columns']),'bstate':list(bb['state_columns'])}

def triples():
    return list(itertools.permutations((JAM,IK,TARGET),3))+list(itertools.permutations((JAM,IK,LOSS),3))

def build_triple(e07,e09,mod,args,features,triple,seed):
    e07.safe_disconnect(); rng=np.random.default_rng(seed); ctx=mod.setup_episode(args)
    h0=e09.observe_baseline(e07,mod,ctx,features,args)
    s1=e09.inject_single_cue(e07,mod,ctx,triple[0],rng,args); h1=e07.observe_state(mod,ctx,s1,features,args)
    s2=e09.extend_to_compound(e07,mod,ctx,s1,triple[1],rng,args); h2=e07.observe_state(mod,ctx,s2,features,args)
    s3=e09.extend_to_compound(e07,mod,ctx,s2,triple[2],rng,args); h3=e07.observe_state(mod,ctx,s3,features,args)
    context=e09.history_vector(h0,h1,h3,features)
    return {'ctx':ctx,'episode_state':s3,'h0':h0,'h1':h1,'h2':h2,'h3':h3,'context':context}

def value_scores(M,state):
    rows=[]
    for a in ACTIONS:
        r={f:float(state[f]) for f in M['features']}; r['recovery_skill']=a; rows.append(r)
    X=pd.DataFrame(rows); probs=M['value'].predict_proba(X); pos=list(M['value'].classes_).index(1)
    return {a:float(p) for a,p in zip(ACTIONS,probs[:,pos])}

def pred_next(M,context,state,action):
    r={}
    for c in M['tctx']:
        k=c[5:] if c.startswith('ctx__') else c; r[c]=float(context[k])
    for c in M['tstate']:
        k=c[3:] if c.startswith('s__') else c; r[c]=float(state[k])
    r['action']=action; X=pd.DataFrame([r],columns=M['tctx']+M['tstate']+['action']); y=M['transition'].predict(X)[0]
    return {f:float(v) for f,v in zip(M['features'],y)}

def pred_burden(M,context,state):
    r={}
    for c in M['bctx']:
        k=c[5:] if c.startswith('ctx__') else c; r[c]=float(context[k])
    for c in M['bstate']:
        k=c[3:] if c.startswith('s__') else c; r[c]=float(state[k])
    X=pd.DataFrame([r],columns=M['bctx']+M['bstate']); return float(M['burden'].predict(X)[0])

def learned_search(M,context,root):
    eps=1e-12; rv=value_scores(M,root); cand=[]
    for a1 in ACTIONS:
        s1=pred_next(M,context,root,a1); b1=pred_burden(M,context,s1); v2=value_scores(M,s1)
        for a2 in ACTIONS:
            s2=pred_next(M,context,s1,a2); b2=pred_burden(M,context,s2); v3=value_scores(M,s2)
            for a3 in ACTIONS:
                s3=pred_next(M,context,s2,a3); b3=pred_burden(M,context,s3)
                score=math.log(max(rv[a1],eps))+math.log(max(v2[a2],eps))+math.log(max(v3[a3],eps))
                cand.append({'a1':a1,'a2':a2,'a3':a3,'b1':b1,'b2':b2,'b3':b3,'value_log_score':score})
    cand.sort(key=lambda r:(r['b3'],r['b2'],r['b1'],-r['value_log_score'],r['a1'],r['a2'],r['a3']))
    b=cand[0]; return [b['a1'],b['a2'],b['a3']],cand

def mae(a,b,features): return float(np.mean([abs(float(a[f])-float(b[f])) for f in features]))

def root_diag(e07,e09,mod,args,M,triple,seed):
    out=[]; expected=e07.FAILURE_TO_ACTION[triple[0]]
    for action in ACTIONS:
        base={'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'action':action,'is_oracle_first_action':int(action==expected)}
        e07.safe_disconnect()
        try:
            ep=build_triple(e07,e09,mod,args,M['features'],triple,seed); p=pred_next(M,ep['context'],ep['h3'],action)
            res=e07.execute_credited_action(mod,ep['ctx'],ep['episode_state'],action,args); true=e07.observe_state(mod,ep['ctx'],ep['episode_state'],M['features'],args)
            row={**base,'run_ok':1,'error':'','fault_cleared':int(res['fault_cleared']),'transition_mae':mae(p,true,M['features'])}
            for f in M['features']: row['abs_err__'+f]=abs(float(p[f])-float(true[f]))
            out.append(row)
        except Exception as ex: out.append({**base,'run_ok':0,'error':f'{type(ex).__name__}: {ex}','fault_cleared':np.nan,'transition_mae':np.nan})
        finally: e07.safe_disconnect()
    return out

def rollout_diag(e07,e09,mod,args,M,triple,seed):
    e07.safe_disconnect(); ep=build_triple(e07,e09,mod,args,M['features'],triple,seed)
    try:
        ctx,st,context=ep['ctx'],ep['episode_state'],ep['context']; oracle=[e07.FAILURE_TO_ACTION[f] for f in triple]
        chosen,plans=learned_search(M,context,ep['h3']); oracle_rec=None; oracle_rank=None
        for i,r in enumerate(plans,1):
            if (r['a1'],r['a2'],r['a3'])==tuple(oracle): oracle_rank=i; oracle_rec=r; break
        true=[ep['h3']]
        for a in oracle:
            res=e07.execute_credited_action(mod,ctx,st,a,args)
            if int(res['fault_cleared'])!=1: raise RuntimeError(f'Oracle action did not clear: {a}')
            true.append(e07.observe_state(mod,ctx,st,M['features'],args))
        burden=[]
        for d,s in enumerate(true):
            tr=3-d; pb=pred_burden(M,context,s); burden.append({'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'depth':d,'true_remaining':tr,'predicted_burden':pb,'abs_burden_error':abs(pb-tr)})
        teacher=[]; recursive=[]; imagined=true[0]
        for d,a in enumerate(oracle,1):
            pt=pred_next(M,context,true[d-1],a); teacher.append({'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'depth':d,'action':a,'teacher_forced_mae':mae(pt,true[d],M['features'])})
            imagined=pred_next(M,context,imagined,a); recursive.append({'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'depth':d,'action':a,'recursive_mae':mae(imagined,true[d],M['features'])})
        rank={'failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'oracle_rank':oracle_rank,'oracle_top1':int(oracle_rank==1),'oracle_top3':int(oracle_rank<=3),'oracle_top5':int(oracle_rank<=5),'oracle_top10':int(oracle_rank<=10),'selected_action1':chosen[0],'selected_action2':chosen[1],'selected_action3':chosen[2],'oracle_pred_burden1':oracle_rec['b1'],'oracle_pred_burden2':oracle_rec['b2'],'oracle_pred_burden3':oracle_rec['b3']}
        return burden,teacher,recursive,rank
    finally: e07.safe_disconnect()

def main():
    cli=args_parse(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True)
    e07=load_script(EXP07,'e07x14v4'); e09=load_script(EXP09,'e09x14v4'); mod=e07.load_stage1_module(); args=e07.stage1_args(mod,cli.gui); M=load_models(); T=triples(); total=len(T)*cli.trials_per_triple
    print('='*126); print('STAGE 2 — EXPERIMENT 14 v4: HORIZON-FAILURE DIAGNOSTIC'); print('='*126); print(f'Diagnostic triple tasks: {total}\nExperiment 13 is NOT imported.\nNo model retraining occurs.\n')
    rr=[]; bb=[]; tt=[]; rc=[]; rk=[]; ee=[]; k=0
    for ti,triple in enumerate(T):
        for trial in range(cli.trials_per_triple):
            seed=cli.seed+ti*10000+trial
            rows=root_diag(e07,e09,mod,args,M,triple,seed)
            for r in rows:
                r['trial']=trial; rr.append(r)
                if not r['run_ok']: ee.append({'diagnostic':'root_action',**r})
            try:
                b,t,c,rank=rollout_diag(e07,e09,mod,args,M,triple,seed)
                for x in b: x['trial']=trial; bb.append(x)
                for x in t: x['trial']=trial; tt.append(x)
                for x in c: x['trial']=trial; rc.append(x)
                rank['trial']=trial; rk.append(rank)
            except Exception as ex: ee.append({'diagnostic':'oracle_rollout','failure1':triple[0],'failure2':triple[1],'failure3':triple[2],'matched_seed':seed,'trial':trial,'error':f'{type(ex).__name__}: {ex}'})
            k+=1; print(f'completed {k}/{total}: {triple[0]} -> {triple[1]} -> {triple[2]} seed={seed}')
    rdf=pd.DataFrame(rr); bdf=pd.DataFrame(bb); tdf=pd.DataFrame(tt); rcdf=pd.DataFrame(rc); rkdf=pd.DataFrame(rk); edf=pd.DataFrame(ee)
    paths={'root':RESULTS/'experiment14_v4_root_all_action_transitions.csv','burden':RESULTS/'experiment14_v4_burden_diagnostic.csv','teacher':RESULTS/'experiment14_v4_teacher_forced_rollout.csv','recursive':RESULTS/'experiment14_v4_recursive_rollout.csv','rank':RESULTS/'experiment14_v4_search_ranking.csv','errors':RESULTS/'experiment14_v4_errors.csv'}
    for df,p in [(rdf,paths['root']),(bdf,paths['burden']),(tdf,paths['teacher']),(rcdf,paths['recursive']),(rkdf,paths['rank']),(edf,paths['errors'])]: df.to_csv(p,index=False)
    good=rdf[rdf.run_ok.eq(1)].copy() if not rdf.empty else pd.DataFrame()
    rsum=(good.groupby('is_oracle_first_action').agg(n=('transition_mae','size'),mean_transition_mae=('transition_mae','mean'),median_transition_mae=('transition_mae','median'),actual_clear_rate=('fault_cleared','mean')).reset_index()) if not good.empty else pd.DataFrame()
    if not rsum.empty: rsum['group']=rsum.is_oracle_first_action.map({0:'wrong_candidate_actions',1:'oracle_first_action'}); rsum=rsum[['group','n','mean_transition_mae','median_transition_mae','actual_clear_rate']]
    fcols=[c for c in good.columns if c.startswith('abs_err__')] if not good.empty else []
    fsum=pd.DataFrame([{'feature':c[9:],'mean_abs_error':good[c].mean()} for c in fcols]).sort_values('mean_abs_error',ascending=False).head(10) if fcols else pd.DataFrame()
    bsum=(bdf.groupby('true_remaining').agg(n=('predicted_burden','size'),mean_predicted_burden=('predicted_burden','mean'),mean_abs_error=('abs_burden_error','mean'),median_abs_error=('abs_burden_error','median')).reset_index().sort_values('true_remaining',ascending=False)) if not bdf.empty else pd.DataFrame()
    if not tdf.empty and not rcdf.empty:
        a=tdf.groupby('depth').agg(teacher_forced_mae=('teacher_forced_mae','mean')).reset_index(); b=rcdf.groupby('depth').agg(recursive_mae=('recursive_mae','mean')).reset_index(); rolsum=a.merge(b,on='depth'); rolsum['recursive_minus_teacher_forced']=rolsum.recursive_mae-rolsum.teacher_forced_mae
    else: rolsum=pd.DataFrame()
    sk=pd.DataFrame([{'n':len(rkdf),'oracle_top1_rate':rkdf.oracle_top1.mean(),'oracle_top3_rate':rkdf.oracle_top3.mean(),'oracle_top5_rate':rkdf.oracle_top5.mean(),'oracle_top10_rate':rkdf.oracle_top10.mean(),'mean_oracle_rank':rkdf.oracle_rank.mean(),'median_oracle_rank':rkdf.oracle_rank.median()}]) if not rkdf.empty else pd.DataFrame()
    spaths={'root_summary':RESULTS/'experiment14_v4_root_transition_summary.csv','feature_summary':RESULTS/'experiment14_v4_root_feature_error_summary.csv','burden_summary':RESULTS/'experiment14_v4_burden_summary.csv','rollout_summary':RESULTS/'experiment14_v4_rollout_summary.csv','rank_summary':RESULTS/'experiment14_v4_search_ranking_summary.csv'}
    for df,p in [(rsum,spaths['root_summary']),(fsum,spaths['feature_summary']),(bsum,spaths['burden_summary']),(rolsum,spaths['rollout_summary']),(sk,spaths['rank_summary'])]: df.to_csv(p,index=False)
    print('\n'+'='*126); print('EXPERIMENT 14 v4 DIAGNOSTIC SUMMARY'); print('='*126); print(f'\nRoot diagnostic successes: {len(good)}/{len(rdf)}')
    if len(good)==0 and not rdf.empty: print('\nFirst unique root errors:\n'+rdf.error.dropna().drop_duplicates().head(10).to_string(index=False))
    print('\n1) TRIPLE-ROOT ONE-STEP TRANSITION EXTRAPOLATION\n'+(rsum.to_string(index=False) if not rsum.empty else 'No successful root diagnostics.'))
    print('\nLargest root one-step feature errors\n'+(fsum.to_string(index=False) if not fsum.empty else 'No feature-error summary.'))
    print('\n2) RESIDUAL-BURDEN EXTRAPOLATION\n'+(bsum.to_string(index=False) if not bsum.empty else 'No burden diagnostics.'))
    print('\n3) TEACHER-FORCED VS RECURSIVE ROLLOUT ERROR\n'+(rolsum.to_string(index=False) if not rolsum.empty else 'No rollout diagnostics.'))
    print('\n4) ORACLE-SEQUENCE SEARCH RANKING\n'+(sk.to_string(index=False) if not sk.empty else 'No ranking diagnostics.'))
    print(f'\nDiagnostic backend errors: {len(edf)}')
    print('\nSaved:'); [print(' ',p) for p in list(paths.values())+list(spaths.values())]

if __name__=='__main__': main()
