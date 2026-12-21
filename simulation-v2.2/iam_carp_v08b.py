"""Compare stable checkpoint predictors with/without cross-mission strategy memory."""
import argparse,sys,json,hashlib
from pathlib import Path
from carp_v08b_memory import StrategyMemory

def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--memory-file',type=Path,required=True);p.add_argument('--adaptive',action='store_true')
    a,rest=p.parse_known_args()
    def val(k):return rest[rest.index(k)+1]
    import iam_carp_v07c as c
    from carp_v07c_policy import STRATEGY_PAIRS,PENALTY,CHECKPOINT_ACTIONS
    family=val('--scenario');root=Path(val('--dataset'));here=Path(__file__).resolve().parent
    if family=='perception':
        from carp_v07d_skills import make_adapter
        c.make_adapter=make_adapter
    scope={'version':'0.8B','family':family,'hashes':{str(x.relative_to(here)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((here/'models_v07b').glob('*.json'))}}
    mem=StrategyMemory(a.memory_file,scope,a.adaptive); original=c.decide; before=len(mem.records)
    def decide(models,family,policy,obs,alternative_available=True):
        row=original(models,family,policy,obs,alternative_available)
        pair=list(STRATEGY_PAIRS[row['decision_type']]); seq=row['sequence_scores']
        if family=='perception':pair[1]='sequential9_then_fallback_sequence'
        candidates=[]
        for i,name in enumerate(pair):
            # No original-burst model prediction is used for the new sequential skill.
            supported=seq['status']=='scored' and not (family=='perception' and i==1)
            pred=seq['candidates'][i] if supported else {}
            p0=pred.get('estimated_recovery_success',.5);t0=pred.get('estimated_remaining_action_seconds',8.)
            est=mem.estimate(family,name,obs,p0,t0)
            candidates.append({'strategy':name,'prior_p':p0,'prior_t':t0,'source':'SPC' if supported else 'fallback_prior',**est,'loss':est['t']+PENALTY*(1-est['p'])})
        base=bool(alternative_available and candidates[1]['prior_t']+PENALTY*(1-candidates[1]['prior_p'])<=candidates[0]['prior_t']+PENALTY*(1-candidates[0]['prior_p']))
        pick=bool(alternative_available and candidates[1]['loss']<=candidates[0]['loss'])
        row.update(selected_alternative=pick,selected_strategy=STRATEGY_PAIRS[row['decision_type']][int(pick)],expected_first_action=CHECKPOINT_ACTIONS[family][int(pick)],fallback_expanded=False,aem={'candidates':candidates,'selected_identity':pair[int(pick)],'baseline_alternative':base,'changed':pick!=base,'before':before})
        return row
    c.decide=decide
    sys.argv=[sys.argv[0],*rest];c.main()
    def read(n):
        p=root/n;return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    trials=read('trials.jsonl'); outcomes={r['episode']:r for r in read('episode_outcomes_v07c.jsonl')};actions=read('actions.jsonl'); records=[]
    if len(trials)!=1:raise RuntimeError('Incomplete mission; memory not committed')
    for d in read('decisions_v07c.jsonl'):
        aa=[r for r in actions if r['episode']==d['episode'] and r['step']>d['step_before']]
        if not aa or aa[0]['action']!=d['expected_first_action'] or d['episode'] not in outcomes:continue
        records.append({'family':family,'strategy':d['aem']['selected_identity'],'observation':d['observation'],'success':int(outcomes[d['episode']]['result']=='SUCCESS' and all(r['safe_after'] for r in aa)),'seconds':sum(float(r['sim_seconds']) for r in aa)})
    mem.retain(records)
    print('[V08B MEMORY]',json.dumps({'before':before,'after':len(mem.records),'verified_outcomes':len(records)}),flush=True)
if __name__=='__main__':main()
