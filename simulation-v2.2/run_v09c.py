"""Controlled matched simulation release. Sequential adaptive streams, fresh starts."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from carp_v09c_release import ARMS,FAMILIES,PROFILES,DISPATCH,preflight,scenes
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--phase",choices=("pilot","evaluation"),default="pilot")
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    p.add_argument("--per-family",type=int);p.add_argument("--seed",type=int)
    p.add_argument("--timeout",type=int,default=450);p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    a=p.parse_args()
    per=a.per_family if a.per_family is not None else (1 if a.phase=="pilot" else 10)
    seed=a.seed if a.seed is not None else (2300000 if a.phase=="pilot" else 2500000)
    if len(set(a.arms))!=len(a.arms) or a.timeout<1:p.error("Invalid arm/timeout options")
    if a.phase=="evaluation" and (seed<2500000 or a.backend!="pybullet"):p.error("Evaluation requires PyBullet and a fresh seed block >= 2500000")
    try:
        schedule=scenes(a.families,seed,per)
        manifest=preflight(HERE,a.iam_root.resolve(),a.backend,schedule)
    except ValueError as exc:p.error(str(exc))
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a new empty dataset; no partial-stream continuation")
    cfg={"version":"0.9C","phase":a.phase,"backend":a.backend,"arms":a.arms,"families":a.families,
         "per_family":per,"seed":seed,"schedule":[list(s) for s in schedule],
         "iam_root":str(a.iam_root.resolve()),"timeout":a.timeout,"settings":{f:PROFILES[f] for f in a.families},
         "memory_initialization":"empty, separate per family and arm; sequential online updates",**manifest}
    (root/"benchmark_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    total=len(schedule)*len(a.arms);n=0
    for i,(family,s) in enumerate(schedule):
        # Rotate only across arms within the same scene; preserve chronology within every stream.
        k=i%len(a.arms);ordered=a.arms[k:]+a.arms[:k]
        for arm in ordered:
            n+=1;folder=root/family/f"seed_{s}"/arm;folder.mkdir(parents=True,exist_ok=False)
            memory=root/family/arm/"memory.json"
            cmd=[sys.executable,"-u",str(HERE/"iam_carp_v09c.py"),"--arm",arm,"--scenario",family,
                 "--seed",str(s),"--iam-root",str(a.iam_root.resolve()),"--dataset",str(folder),
                 "--memory-file",str(memory),"--backend",a.backend]
            st={"family":family,"seed":s,"policy":DISPATCH[arm][1],"experiment_arm":arm,
                "argv":cmd,"exit_code":None,"timeout":False}
            t=time.perf_counter()
            with (folder/"console.txt").open("w",encoding="utf-8") as fp:
                try:st["exit_code"]=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
                except subprocess.TimeoutExpired:st["timeout"]=True
            try:
                rr=[json.loads(l) for l in (folder/"trials.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                st["has_trial"]=len(rr)==1 and isinstance(rr[0]["metrics"],dict)
            except (OSError,ValueError,TypeError,KeyError):st["has_trial"]=False
            st["wall_seconds"]=time.perf_counter()-t
            tmp=folder/"status.tmp";tmp.write_text(json.dumps(st,indent=2),encoding="utf-8");tmp.replace(folder/"status.json")
            print(f"[{n}/{total}] {family} {s} {arm}: exit={st['exit_code']} trial={st['has_trial']}",flush=True)
            if st["exit_code"]!=0 or not st["has_trial"]:
                print("Child log:",folder/"console.txt",file=sys.stderr)
                print("\n".join((folder/"console.txt").read_text(encoding="utf-8",errors="replace").splitlines()[-80:]),file=sys.stderr)
                raise RuntimeError("Incomplete experiment. Preserve log; fix and use a fresh dataset.")
    print("All mission processes completed. Run summarize_v09c.py",root,flush=True)
if __name__=="__main__":main()
