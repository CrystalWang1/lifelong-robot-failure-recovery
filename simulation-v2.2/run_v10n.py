"""Chronological AEM/SPC matched experiment. Never resume a partial memory stream."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from carp_v09c_release import preflight,sha
from carp_v10n_experiment import ARMS,FAMILIES,PROFILES,YAW_BAND,FILE_NAMES,global_bounds,verify_band_novel,schedule,block
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--phase",choices=("pilot","evaluation"),default="pilot")
    p.add_argument("--per-family",type=int)
    p.add_argument("--seed",type=int)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--timeout",type=int,default=450)
    a=p.parse_args()
    per=a.per_family if a.per_family is not None else (2 if a.phase=="pilot" else 20)
    seed=a.seed if a.seed is not None else (2600000 if a.phase=="pilot" else 2700000)
    if a.phase=="evaluation" and (seed<2700000 or a.backend!="pybullet" or per<20):
        p.error("Evaluation requires PyBullet, >=20 scenes/family and fresh seeds >=2700000")
    if a.timeout<1:p.error("Positive timeout required")
    try:
        pairs=schedule(seed,per);iam=a.iam_root.resolve()
        prov=preflight(HERE,iam,a.backend,pairs)
        bounds=global_bounds(json.loads((HERE/"models_v07b/manifest.json").read_text(encoding="utf-8")))
        verify_band_novel(bounds)
        prov["hashes"].update({f:sha(HERE/f) for f in FILE_NAMES})
        # V09B memory identity includes every JSON in the model directory, including metrics.
        prov["hashes"].update({x.relative_to(HERE).as_posix():sha(x) for x in (HERE/"models_v07b").glob("*.json")})
    except (ValueError,OSError) as exc:p.error(str(exc))
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a new empty dataset (no partial stream continuation)")
    cfg={"version":"1.0N","phase":a.phase,"backend":a.backend,"arms":ARMS,"families":FAMILIES,
         "seed":seed,"per_family":per,"schedule":pairs,"settings":PROFILES,"yaw_band_deg":YAW_BAND,
         "padded_empirical_envelope":bounds,"iam_root":str(iam),"timeout":a.timeout,
         "memory_initialization":"Empty; AEM independently accumulates per family, SPC resets every mission; both update within mission.",
         "blocks":"First half early; second half late; no reset/retuning between blocks",**prov}
    (root/"benchmark_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    total=len(pairs)*len(ARMS);n=0
    for idx,(family,s) in enumerate(pairs):
        i=idx%per
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            n+=1;folder=root/family/f"seed_{s}"/arm;folder.mkdir(parents=True,exist_ok=False)
            memory=root/family/arm/"memory.json"
            cmd=[sys.executable,"-u",str(HERE/"iam_carp_v10n.py"),"--arm",arm,"--scenario",family,
                 "--seed",str(s),"--iam-root",str(iam),"--dataset",str(folder),
                 "--memory-file",str(memory),"--backend",a.backend]
            st={"family":family,"seed":s,"policy":"expanded","experiment_arm":arm,"block":block(i,per),
                "index":i,"argv":cmd,"exit_code":None,"timeout":False}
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
            print(f"[{n}/{total}] {family} {s} {arm} {st['block']}: exit={st['exit_code']} trial={st['has_trial']}",flush=True)
            if st["exit_code"]!=0 or not st["has_trial"]:
                print("Child log:",folder/"console.txt",file=sys.stderr)
                print("\n".join((folder/"console.txt").read_text(encoding="utf-8",errors="replace").splitlines()[-60:]),file=sys.stderr)
                raise RuntimeError("Incomplete experiment. Preserve log; fix and use a fresh dataset.")
    # Prevent unnoticed changes to the immutable planner/model inputs.
    if any(sha(HERE/f)!=h for f,h in cfg["hashes"].items()):
        raise RuntimeError("Code/model changed during experiment; do not use results")
    print("All processes completed. Run summarize_v10n.py",root,flush=True)
if __name__=="__main__":main()
