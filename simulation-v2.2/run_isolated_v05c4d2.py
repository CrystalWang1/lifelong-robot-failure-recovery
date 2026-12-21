"""Run each seed in a fresh process, with independent logs and dataset folders."""
import argparse, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument('--dataset',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--trials',type=int,required=True)
a,rest=p.parse_known_args(); root=Path(a.dataset); root.mkdir(parents=True,exist_ok=True)
for seed in range(a.seed,a.seed+a.trials):
    dest=root/f'seed_{seed}'; dest.mkdir(exist_ok=False)
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('iam_carp_v05c4d2.py')),'--dataset',str(dest),'--seed',str(seed),'--trials','1',*rest]
    with (dest/'console.txt').open('w',encoding='utf-8') as log:
        r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    print(f'Seed {seed}: exit={r.returncode}; {dest}',flush=True)
