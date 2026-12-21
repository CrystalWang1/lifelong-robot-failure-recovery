"""Six-mission regression pilot; separate from the V1.0 evaluation."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from carp_v09c_release import FAMILIES,preflight,scenes,sha
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    p.add_argument("--per-family",type=int,default=2);p.add_argument("--seed",type=int,default=2300000)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--policy",choices=("aem","spc"),default="aem");p.add_argument("--timeout",type=int,default=450)
    a=p.parse_args()
    if a.timeout<1:p.error("Invalid timeout")
    try:
        schedule=scenes(a.families,a.seed,a.per_family)
        mf=preflight(HERE,a.iam_root.resolve(),a.backend,schedule)
    except ValueError as exc:p.error(str(exc))
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a fresh empty dataset, not a V1.0 result or interrupted stream")
    mf["hashes"].update({name:sha(HERE/name) for name in ("carp_v11a_coordinator.py","iam_carp_v11a.py","run_v11a.py","summarize_v11a.py","test_v11a.py")})
    cfg={"version":"1.1A","backend":a.backend,"policy":a.policy,"families":a.families,"seed":a.seed,
        "per_family":a.per_family,"schedule":[list(x) for x in schedule],**mf}
    (root/"benchmark_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    for i,(family,seed) in enumerate(schedule,1):
        folder=root/family/f"seed_{seed}"/a.policy;folder.mkdir(parents=True)
        args=[sys.executable,"-u",str(HERE/"iam_carp_v11a.py"),"--scenario",family,
            "--seed",str(seed),"--iam-root",str(a.iam_root.resolve()),"--dataset",str(folder),
            "--memory-file",str(root/family/a.policy/"memory.json"),"--backend",a.backend,"--policy",a.policy]
        st={"family":family,"seed":seed,"policy":"expanded","experiment_arm":a.policy,"argv":args,"exit_code":None,"timeout":False}
        t=time.perf_counter()
        with (folder/"console.txt").open("w",encoding="utf-8") as fp:
            try:st["exit_code"]=subprocess.run(args,stdout=fp,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:st["timeout"]=True
        try:
            rows=[json.loads(x) for x in (folder/"trials.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            st["has_trial"]=len(rows)==1 and isinstance(rows[0]["metrics"],dict)
        except (OSError,ValueError,KeyError,TypeError):st["has_trial"]=False
        st["wall_seconds"]=time.perf_counter()-t
        (folder/"status.json").write_text(json.dumps(st,indent=2),encoding="utf-8")
        print(f"[{i}/{len(schedule)}] {family} {seed}: exit={st['exit_code']} trial={st['has_trial']}",flush=True)
        if st["exit_code"]!=0 or not st["has_trial"]:
            print("\n".join((folder/"console.txt").read_text(encoding="utf-8",errors="replace").splitlines()[-70:]))
            raise RuntimeError("Incomplete pilot; preserve logs and use fresh dataset after fixing")
    print("Run summarize_v11a.py",root)
if __name__=="__main__":main()
