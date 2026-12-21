import argparse, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--iam-root',required=True); p.add_argument('--dataset',default='dataset_v05'); p.add_argument('--trials',type=int,default=10); p.add_argument('--seed',type=int,default=100); args=p.parse_args()
out=Path(args.dataset).resolve(); out.mkdir(parents=True,exist_ok=True)
scenarios=[('object60',['--part-noise-xy','0.060']),('object100',['--part-noise-xy','0.100']),('dock',['--dock-noise-xy','0.050','--dock-noise-yaw','10']),('combined',['--part-noise-xy','0.060','--dock-noise-xy','0.050','--dock-noise-yaw','10']),('perception',['--part-noise-xy','0.060','--det-miss-rate','0.25','--det-noise-px','3'])]
failed=[]
for name,flags in scenarios:
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('iam_carp_v05.py')),'--dataset',str(out),'--scenario',name,'--iam-root',args.iam_root,'--backend','pybullet','--command','transfer3','--mode','fixed','--detector','oracle','--seed',str(args.seed),'--trials',str(args.trials),'--direct','--no-log','--no-track',*flags]
    print('Running',name,flush=True)
    with open(out/f'{name}.txt','a',encoding='utf-8') as f:
        r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    print(name,'exit',r.returncode,flush=True)
    if r.returncode: failed.append(name)
if failed: print('Process failures:',failed); sys.exit(1)
