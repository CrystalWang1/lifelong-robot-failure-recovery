"""Export observed outcomes only; no counterfactual labels or post-state features."""
import argparse,json,csv
from pathlib import Path

def read(p):
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()] if p.exists() else []
def write(p,rows):
    keys=sorted({k for r in rows for k in r})
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); a=p.parse_args(); root=Path(a.dataset); local=[]; mission=[]; audit=[]
    for status in sorted(root.rglob('status.json')):
        s=json.loads(status.read_text()); folder=status.parent; ident={'family':s['family'],'seed':s['seed'],'explore':s['explore'],'local_variant':s.get('local_variant','default'),'scene_group':f"{s['family']}:{s['seed']}"}; t=read(folder/'trials.jsonl'); events=read(folder/'task_search.jsonl'); decisions=[e for e in events if e['event']=='decision']; calls=read(folder/'perception_calls.jsonl'); audit.append({**ident,'perception_calls':len(calls),'perception_misses':sum(not c['success'] for c in calls),'exit_code':s['exit_code'],'trial_records':len(t),'decisions':len(decisions)})
        if len(t)==1 and len(decisions)==1 and decisions[0]['selected']:
            d=decisions[0]; g=d['assessment']; m=t[0]['metrics']; mission.append({**ident,'strategy':d['selected']['strategy'],'free_fraction':g['free_candidates']/max(1,g['evaluated']),'blocker_count':len(g['blockers']),'relocation_available':bool(g['relocation_candidates']),'candidate_plans':len(d['candidates']),'success':int(m['success'] and m['collisions_total']==0),'cycle_seconds':m['cycle_time_s'],'collisions':m['collisions_total']}); gs=read(folder/'mission_geometry.jsonl'); initial=next((g for g in gs if g['allow']),None);
            if initial:
                for obj in ('blocker','target'):
                    mission[-1].update({obj+'_'+k:v for k,v in initial[obj].items()})
        for r in read(folder/'actions.jsonl'):
            if r.get('injected_action'): continue
            geo=r['geometry_before']; row={**ident,'action':r['action'],'cell':r['cell'],'episode':r['episode'],'step':r['step'],**{'state_'+k:v for k,v in r['before'].items()},'dock_error_m':geo.get('dock_error_m'),'dock_yaw_error_rad':geo.get('dock_yaw_error_rad'),'verified':int(r['verified']),'safe_after':int(r['safe_after']),'sim_seconds':r['sim_seconds']}; row.update({f'joint_{i}':v for i,v in enumerate(geo.get('arm_q') or [])}); row.update({k:geo.get(k) for k in ('object_displacement_norm','nearest_aabb_gap_norm','nearest_center_norm','tcp_grasp_distance_norm','target_error_norm','held')}); row['failure_kind']=r.get('last_failure') if not r['verified'] else None; row['error']=r.get('error'); local.append(row)
    for name,rows in [('local_actions',local),('mission_strategies',mission),('collection_audit',audit)]: write(root/(name+'.csv'),rows); print(name,len(rows))
if __name__=='__main__': main()
