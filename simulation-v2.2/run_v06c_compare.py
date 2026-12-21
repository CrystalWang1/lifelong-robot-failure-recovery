"""Paired held-out policies; one clean PyBullet process per mission."""
import argparse,csv,hashlib,json,subprocess,sys,time
from pathlib import Path
from collect_v06a2 import FAMILIES,settings

HERE=Path(__file__).resolve().parent
POLICIES=("rule","heuristic","ml")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def training_seeds(model_dir):
    with (model_dir/"scene_folds.csv").open(newline="",encoding="utf-8") as f:
        return {int(r["scene_group"].rsplit(":",1)[1]) for r in csv.DictReader(f)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--per-family",type=int,default=2,help="unique held-out scenes per family, 3 runs per scene")
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=FAMILIES)
    p.add_argument("--seed",type=int,default=1000000)
    p.add_argument("--timeout",type=int,default=300)
    p.add_argument("--empirical-model-dir",type=Path,default=HERE/"models_v06b")
    p.add_argument("--backend",choices=["pybullet","stub"],default="pybullet")
    a=p.parse_args()
    if not 1<=a.per_family<=1000 or a.timeout<1: p.error("Invalid per-family or timeout")
    if len(set(a.families))!=len(a.families): p.error("Duplicate family")
    iam=a.iam_root.resolve(); script=iam/"tools"/("pybullet_run.py" if a.backend=="pybullet" else "dry_run.py")
    if not script.is_file(): p.error(f"IAM root incorrect; missing {script}")
    md=a.empirical_model_dir.resolve(); support=HERE/"grasp_support_v06c.json"
    from carp_v06c_policy import GraspRanker
    GraspRanker(md,support)  # fail before expensive collection if frozen files mismatch
    seen=training_seeds(md); seeds=[a.seed+10000*FAMILIES.index(f)+i for f in a.families for i in range(a.per_family)]
    if set(seeds)&seen: p.error("Selected seeds overlap V0.6B training scenes")
    if min(seeds)<0: p.error("Seeds must be non-negative")
    root=a.dataset.resolve(); root.mkdir(parents=True,exist_ok=True)
    config={"version":"0.6C","backend":a.backend,"policies":list(POLICIES),"families":a.families,"base_seed":a.seed,
            "per_family":a.per_family,"timeout":a.timeout,"iam_root":str(iam),"python":sys.executable,
            "model_hashes":{n:sha(md/n) for n in ("local_success.json","mission_success.json","mission_success_cost.json","model_manifest.json","scene_folds.csv")},
            "patch_hashes":{n:sha(HERE/n) for n in ("iam_carp_v06c.py","carp_v06c_policy.py","grasp_support_v06c.json","run_v06c_compare.py","collect_v06a2.py","iam_carp_v06a2.py","iam_carp_v06a.py","iam_carp_v05d.py","task_search_v05d.py","iam_carp_v05c4d1.py","iam_carp_v05c4c.py","iam_carp_v05c4b.py","iam_carp_v05c4a.py","iam_carp_v05c3.py","iam_carp_v05c2.py","iam_carp_v05c.py","iam_carp_v05.py","iam_carp_v04.py","carp.py","model.json","carp_v06b_model.py")}}
    configpath=root/"benchmark_config.json"
    if configpath.exists():
        if json.loads(configpath.read_text(encoding="utf-8"))!=config: raise RuntimeError("Dataset configuration differs; use new dataset folder")
    else:
        if any(root.iterdir()): raise RuntimeError("Dataset folder exists without manifest. Use new empty folder.")
        configpath.write_text(json.dumps(config,indent=2),encoding="utf-8")
    for f in a.families:
        for i in range(a.per_family):
            seed=a.seed+10000*FAMILIES.index(f)+i
            # Rotate execution order to avoid systematic wall-clock load effects.
            order=POLICIES[i%3:]+POLICIES[:i%3]
            for policy in order:
                folder=root/f/f"seed_{seed}"/policy; folder.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,"-u",str(HERE/"iam_carp_v06c.py"),"--dataset",str(folder),"--scenario",f,
                     "--local-policy",policy,"--empirical-model-dir",str(md),"--grasp-support",str(support),
                     "--seed",str(seed),"--trials","1","--scene-policy","valid","--scene-max-draws","5000",
                     "--allow-relocate-cell1","--task-risk-weight","3","--task-explore","0","--local-explore","default",
                     "--iam-root",str(iam),"--backend",a.backend,"--command","transfer3","--mode","fixed","--detector","oracle",
                     "--solver","waypoint","--collision-filter","on","--no-log","--no-track",*settings(f,seed)]
                if a.backend=="pybullet": cmd.append("--direct")
                if f in ("perception","combined"): cmd.append("--measure-perception")
                status=folder/"status.json"
                if status.exists():
                    prior=json.loads(status.read_text(encoding="utf-8"))
                    if prior["argv"]!=cmd: raise RuntimeError(f"Existing run config differs: {folder}")
                    print("Already recorded",f,seed,policy,prior["exit_code"],flush=True); continue
                if any(folder.iterdir()): raise RuntimeError(f"Incomplete run; move {folder} aside before resuming")
                meta={"family":f,"seed":seed,"policy":policy,"argv":cmd,"exit_code":None,"timeout":False}
                start=time.perf_counter()
                with (folder/"console.txt").open("w",encoding="utf-8") as log:
                    try: meta["exit_code"]=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
                    except subprocess.TimeoutExpired: meta["timeout"]=True
                meta["has_trial"]=(folder/"trials.jsonl").exists()
                meta["wall_seconds"]=time.perf_counter()-start
                tmp=folder/"status.tmp"; tmp.write_text(json.dumps(meta,indent=2),encoding="utf-8"); tmp.replace(status)
                print(f"{f} {seed} {policy}: exit={meta['exit_code']} trial={meta['has_trial']}",flush=True)
if __name__=="__main__": main()
