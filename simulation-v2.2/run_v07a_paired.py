"""Natural-failure comparative data collection. One process per scene/arm."""
import argparse,json,subprocess,sys,time,hashlib,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
FAMILIES=("yaw","perception","dock")
ALT={"yaw":"yaw","perception":"burst","dock":"redock"}
def settings(f):
    # Deliberately challenging but bounded simulated perturbations; valid starting scenes only.
    config={
       "yaw":(.06,32,.035,8,0,0),
       "perception":(.05,0,.035,8,.30,8),
       "dock":(.06,10,.10,20,0,0),
    }[f]
    xyz,yaw,dock,dyaw,miss,px=config
    return ["--part-noise-xy",str(xyz),"--part-noise-yaw",str(yaw),"--dock-noise-xy",str(dock),"--dock-noise-yaw",str(dyaw),"--det-miss-rate",str(miss),"--det-noise-px",str(px)]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=FAMILIES)
    p.add_argument("--per-family",type=int,default=2);p.add_argument("--seed",type=int,default=1500000)
    p.add_argument("--timeout",type=int,default=450);p.add_argument("--backend",choices=["pybullet","stub"],default="pybullet")
    a=p.parse_args()
    if not 1<=a.per_family<=1000 or a.seed<0 or a.timeout<1 or len(set(a.families))!=len(a.families):p.error("Invalid experiment options")
    iam=a.iam_root.resolve(); script=iam/"tools"/("pybullet_run.py" if a.backend=="pybullet" else "dry_run.py")
    if not script.is_file():p.error(f"Missing {script}")
    seeds={a.seed+10000*FAMILIES.index(f)+i for f in a.families for i in range(a.per_family)}
    # V06B training scene IDs are not eligible for independent V07A experiments.
    foldpath=HERE/"models_v06b"/"scene_folds.csv"
    if foldpath.is_file():
        with foldpath.open(newline="",encoding="utf-8") as file:
            old={int(r["scene_group"].rsplit(":",1)[1]) for r in csv.DictReader(file)}
        if seeds&old:p.error("Seed overlaps previous training dataset")
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    files=["iam_carp_v07a.py","carp_v07a_skills.py","run_v07a_paired.py","iam_carp_v06a2.py","iam_carp_v06a.py",
           "iam_carp_v05d.py","task_search_v05d.py","iam_carp_v05c4d1.py","iam_carp_v05c4c.py","iam_carp_v05c4b.py",
           "iam_carp_v05c4a.py","iam_carp_v05c3.py","iam_carp_v05c2.py","iam_carp_v05c.py","iam_carp_v05.py","iam_carp_v04.py","carp.py","model.json"]
    config={"version":"0.7A","backend":a.backend,"families":a.families,"seed":a.seed,"per_family":a.per_family,
            "timeout":a.timeout,"iam_root":str(iam),"python":sys.executable,"settings":{f:settings(f) for f in a.families},
            "hashes":{n:sha(HERE/n) for n in files}}
    cp=root/"benchmark_config.json"
    if cp.exists():
        if json.loads(cp.read_text(encoding="utf-8"))!=config:raise RuntimeError("Configuration changed; use new dataset")
    else:
        if any(root.iterdir()):raise RuntimeError("Use new dataset folder")
        cp.write_text(json.dumps(config,indent=2),encoding="utf-8")
    for f in a.families:
        for i in range(a.per_family):
            seed=a.seed+10000*FAMILIES.index(f)+i
            arms=["legacy",ALT[f]]
            if i%2:arms.reverse()
            for policy in arms:
                folder=root/f/f"seed_{seed}"/policy;folder.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,"-u",str(HERE/"iam_carp_v07a.py"),"--dataset",str(folder),"--scenario",f,
                     "--recovery-policy",policy,"--seed",str(seed),"--trials","1","--scene-policy","valid","--scene-max-draws","5000",
                     "--allow-relocate-cell1","--task-risk-weight","3","--task-explore","0","--local-explore","default",
                     "--iam-root",str(iam),"--backend",a.backend,"--command","transfer3","--mode","fixed","--detector","oracle",
                     "--solver","waypoint","--collision-filter","on","--no-log","--no-track",*settings(f)]
                if a.backend=="pybullet":cmd.append("--direct")
                if f=="perception":cmd.append("--measure-perception")
                status=folder/"status.json"
                if status.exists():
                    old=json.loads(status.read_text(encoding="utf-8"))
                    if old["argv"]!=cmd:raise RuntimeError(f"Existing run config differs: {folder}")
                    print("Already recorded",f,seed,policy,old["exit_code"],flush=True);continue
                if any(folder.iterdir()):raise RuntimeError(f"Incomplete run; move {folder} aside before resuming")
                st={"family":f,"seed":seed,"policy":policy,"argv":cmd,"exit_code":None,"timeout":False}; t=time.perf_counter()
                with (folder/"console.txt").open("w",encoding="utf-8") as log:
                    try:st["exit_code"]=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
                    except subprocess.TimeoutExpired:st["timeout"]=True
                st["has_trial"]=(folder/"trials.jsonl").exists();st["wall_seconds"]=time.perf_counter()-t
                tmp=folder/"status.tmp";tmp.write_text(json.dumps(st,indent=2),encoding="utf-8");tmp.replace(status)
                print(f"{f} {seed} {policy}: exit={st['exit_code']} trial={st['has_trial']}",flush=True)
if __name__=="__main__":main()
