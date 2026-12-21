"""Integrated simulation entrypoint for one mission. Reuses validated engine modules."""
import argparse,importlib,sys,json
from pathlib import Path
from carp_v09c_release import ARMS,FAMILIES,child_args

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--scenario",choices=FAMILIES,required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--memory-file",type=Path,required=True)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    a=p.parse_args()
    if a.seed<0:p.error("Nonnegative seed required")
    folder=a.dataset.resolve();folder.mkdir(parents=True,exist_ok=True)
    # status/console is managed by parent, and may already exist.
    receipt=folder/"release.json"
    if receipt.exists():p.error("Mission directory already initialized")
    mod,args=child_args(a.arm,a.scenario,a.seed,a.iam_root.resolve(),folder,a.memory_file.resolve(),a.backend)
    receipt.write_text(json.dumps({"version":"0.9C","arm":a.arm,"family":a.scenario,"seed":a.seed,
                       "backend":a.backend,"engine":mod,"engine_argv":args},indent=2),encoding="utf-8")
    print("[V09C RELEASE]",a.arm,mod,a.scenario,a.seed,flush=True)
    sys.argv=[mod+".py",*args]
    importlib.import_module(mod).main()
if __name__=="__main__":main()
