"""One simulation process. Restricted novel scene sampler; unchanged V09B execution."""
import argparse,sys,json
from pathlib import Path
from carp_v10n_experiment import ARMS,FAMILIES,YAW_BAND,PROFILES,choose_novel,engine_args

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--scenario",choices=FAMILIES,required=True)
    p.add_argument("--seed",type=int,required=True)
    for key in ("iam-root","dataset","memory-file"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    a=p.parse_args()
    folder=a.dataset.resolve();folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"novel_release.json"
    if receipt.exists():p.error("Mission directory already initialized")
    mod,args=engine_args(a.arm,a.scenario,a.seed,a.iam_root.resolve(),folder,a.memory_file.resolve(),a.backend)
    receipt.write_text(json.dumps({"version":"1.0N","arm":a.arm,"family":a.scenario,"seed":a.seed,
        "backend":a.backend,"engine":mod,"engine_argv":args,"yaw_band_deg":YAW_BAND,
        "profile":PROFILES[a.scenario]},indent=2),encoding="utf-8")
    import iam_carp_v05c3 as sampler
    import iam_carp_v09b as engine
    sampler.choose=choose_novel
    print("[V10N] Held-out Cell 3 yaw band:",YAW_BAND,"family:",a.scenario,"arm:",a.arm,flush=True)
    sys.argv=[mod+".py",*args]
    engine.main()
if __name__=="__main__":main()
