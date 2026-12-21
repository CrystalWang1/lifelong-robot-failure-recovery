"""Sequential resumable collection, paired initial seeds, explicit process status."""
import argparse,json,subprocess,sys,random
from pathlib import Path
FAMILIES=['object','dock','perception','partial','constrained','blocked','combined']
def settings(f,seed):
    r=random.Random(seed+48121); level=r.choice([.6,.8,1.])
    xy=.10*level if f in ('object','combined') else .10 if f in ('partial','constrained','blocked') else 0.
    dock=.08*level if f in ('dock','combined','partial','constrained','blocked') else 0.
    yaw=15*level if dock else 0.
    miss=.25*level if f in ('perception','combined') else 0.
    return ['--part-noise-xy',str(xy),'--dock-noise-xy',str(dock),'--dock-noise-yaw',str(yaw),'--det-miss-rate',str(miss),'--det-noise-px',str(3*level if miss else 0.)]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--iam-root',required=True); p.add_argument('--dataset',required=True); p.add_argument('--per-family',type=int,default=4); p.add_argument('--seed',type=int,default=10000); p.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES); p.add_argument('--timeout',type=int,default=300); a=p.parse_args()
    if not 1<=a.per_family<=1000: p.error('per-family must be 1..1000')
    root=Path(a.dataset).resolve(); root.mkdir(parents=True,exist_ok=True)
    for f in a.families:
        paired=f in ('partial','constrained')
        local_paired=f in ('object','dock','perception','combined')
        variants=3 if local_paired else 2 if paired else 1
        for i in range((a.per_family+variants-1)//variants):
            seed=a.seed+10000*FAMILIES.index(f)+i
            for explore in range(variants):
                if variants*i+explore>=a.per_family: continue
                folder=root/f/f'seed_{seed}_explore_{explore}'; folder.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,'-u',str(Path(__file__).with_name('iam_carp_v06a2.py')),'--dataset',str(folder),'--scenario',f,'--seed',str(seed),'--trials','1','--scene-policy','valid','--scene-max-draws','5000','--allow-relocate-cell1','--task-risk-weight','3','--task-explore',str(explore if paired else 0),'--local-explore',(['default','high','higher'][explore] if local_paired else 'default'),'--iam-root',a.iam_root,'--backend','pybullet','--command','transfer3','--mode','fixed','--detector','oracle','--direct','--no-log','--no-track',*settings(f,seed)]
                if f in ('perception','combined'): cmd.append('--measure-perception')
                meta={'local_variant':(['default','high','higher'][explore] if local_paired else 'default'),'family':f,'seed':seed,'explore':explore,'argv':cmd}; status=folder/'status.json'
                if status.exists():
                    old=json.loads(status.read_text());
                    if old['argv']!=cmd: raise RuntimeError(f'Configuration mismatch: {folder}')
                    continue
                if (folder/'console.txt').exists(): raise RuntimeError(f'Incomplete previous run; move folder before retry: {folder}')
                with (folder/'console.txt').open('w',encoding='utf-8') as log:
                    try: meta['exit_code']=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
                    except subprocess.TimeoutExpired: meta['exit_code']=None; meta['timeout']=True
                meta['has_trial']=(folder/'trials.jsonl').exists(); status.write_text(json.dumps(meta,indent=2),encoding='utf-8'); print(f,seed,explore,meta['exit_code'],meta['has_trial'],flush=True)
if __name__=='__main__': main()
