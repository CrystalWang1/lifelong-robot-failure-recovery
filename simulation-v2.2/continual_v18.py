"""V1.8 experiment controller; V1.7 remains the only robot execution engine."""
import argparse,csv,contextlib,io,json,math,subprocess,sys,time
from pathlib import Path
from carp_v17_library import load_registry,digest,promote
from verify_v17 import verify
from carp_v09c_release import child_args
from summarize_v07a import one

HERE=Path(__file__).resolve().parent
EMPTY={"schema":"v15-composites","records":[]}
METRICS=("mission_success","collisions","placement_transfers_ok","assistance_requests","llm_calls",
         "mean_llm_latency_ms","library_selections","functional_library_success","cross_seed_library_success",
         "beyond_v16_geometry_success","fallback_llm_calls","fallback_llm_success","assisted_actions",
         "verified_assisted_actions","llm_derived_selections","library_no_match_requests","cycle_time_s","scene_offsets_digest")

def read_json(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p,data):Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def hash_library(p):return digest(load_registry(p))

def schedule(plan):
    rows=[]
    for phase,seeds in (("train",plan["train_seeds"]),("test",plan["test_seeds"])):
        for i,seed in enumerate(seeds):
            # Counterbalance ordering, never select cases based on outcomes.
            arms=("frozen","continual") if i%2==0 else ("continual","frozen")
            for arm in arms:
                rows.append({"phase":phase,"seed":seed,"arm":arm,"dataset":f"{phase}_{seed}_{arm}",
                             "promotion_allowed":phase=="train" and arm=="continual"})
    return rows

def seed_check(seeds,here=HERE):
    checked=[];missing=[];overlap=set()
    for version in ("v06b","v07b"):
        path=here/f"models_{version}"/"scene_folds.csv"
        if not path.is_file():missing.append(str(path));continue
        with path.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                seed=int(row["scene_group"].rsplit(":",1)[1])
                if seed in seeds:overlap.add(seed)
        checked.append(str(path))
    if overlap:raise ValueError(f"Seeds overlap frozen-model folds: {sorted(overlap)}")
    return {"checked":checked,"missing":missing,"overlap":[]}

def make_plan(train,test,initial,iam_root,model,timeout,scenario="yaw",backend="pybullet",check_folds=True):
    if not train or not test or len(train)+len(test)>100 or any(type(s) is not int or s<0 for s in [*train,*test]):
        raise ValueError("Require 1–100 total nonnegative train and test seeds, each phase nonempty")
    seeds=[*train,*test]
    if len(set(seeds))!=len(seeds):raise ValueError("Train/test seeds must be distinct")
    if set(seeds)&{r["scope"]["seed"] for r in initial["records"]}:
        raise ValueError("Seed already in initial library; choose unseen seeds")
    if scenario not in ("yaw","dock","perception") or backend not in ("stub","pybullet") or not model.strip() or not 1<=timeout<=120:
        raise ValueError("Invalid bounded simulation configuration")
    return {"version":"1.8","train_seeds":list(train),"test_seeds":list(test),"initial_digest":digest(initial),
            "initial_records":len(initial["records"]),"iam_root":str(Path(iam_root).resolve()),"scenario":scenario,
            "backend":backend,"llm_model":model,"llm_timeout":timeout,"provider":"auto","fallback_provider":"ollama",
            "reuse_policy":"functional","assist_after":0,"assist_rounds":2,"arbitration_mode":"intent-only",
            "model_fold_check":seed_check(set(seeds)) if check_folds else {"checked":[],"missing":["not checked (test)"],"overlap":[]}}

def launch(plan,row,dataset,library,log_path):
    argv=[sys.executable,"-u",str(HERE/"iam_carp_v17.py"),"--iam-root",plan["iam_root"],"--dataset",str(dataset),
          "--scenario",plan["scenario"],"--backend",plan["backend"],"--seed",str(row["seed"]),
          "--assist-after","0","--assist-rounds","2","--arbitration-mode","intent-only","--provider","auto",
          "--reuse-policy","functional","--skill-library",str(library),"--fallback-provider","ollama",
          "--llm-model",plan["llm_model"],"--llm-timeout",str(plan["llm_timeout"])]
    with log_path.open("w",encoding="utf-8") as log:
        # No shell, no actuator overrides. Each trial gets its own default memory.
        p=subprocess.Popen(argv,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,encoding="utf-8",errors="replace")
        try:
            for line in p.stdout:
                log.write(line);log.flush()
                if line.startswith(("[Trial]","[Summary]","[V09B MEMORY]")):print(line.rstrip(),flush=True)
            return p.wait()
        except BaseException:
            p.terminate();p.wait();raise

def verified_run(plan,row,dataset,expected_library):
    cfg=read_json(dataset/"release_v17.json")
    expected={"version":"1.7","seed":row["seed"],"family":plan["scenario"],"backend":plan["backend"],
              "provider":"auto","fallback_provider":"ollama","reuse_policy":"functional","assist_after":0,
              "max_assistance_rounds":2,"arbitration_mode":"intent-only","candidate_context":"hidden",
              "mode":"simulation_only","llm_model":plan["llm_model"],"llm_timeout":plan["llm_timeout"],
              "memory_initially_exists":False,"library_sha256":digest(expected_library)}
    for k,v in expected.items():
        if cfg.get(k)!=v:raise ValueError(f"Trial config mismatch: {k}")
    if Path(cfg["memory_file"]).resolve()!=(dataset/"memory.json").resolve():raise ValueError("Trial did not use fresh isolated memory")
    if load_registry(dataset/"library_snapshot_v17.json")!=expected_library:raise ValueError("Input library snapshot mismatch")
    _,args=child_args("dynamic_aem",plan["scenario"],row["seed"],Path(plan["iam_root"]),dataset,dataset/"memory.json",plan["backend"])
    if cfg["engine_argv"]!=args:raise ValueError("Native engine configuration mismatch")
    trial=one(dataset/"trials.jsonl")["metrics"]
    scene_digest=None;cycle=trial.get("cycle_time_s")
    if plan["backend"]=="pybullet":
        scene=one(dataset/"scenes.jsonl")
        if scene["seed"]!=row["seed"] or scene["scenario"]!=plan["scenario"] or trial["seed"]!=row["seed"]:
            raise ValueError("Actual simulator scene identity mismatch")
        scene_digest=digest(scene["offsets"])
        if type(cycle) not in (int,float) or not math.isfinite(cycle) or cycle<0:raise ValueError("Invalid cycle time")
    with contextlib.redirect_stdout(io.StringIO()):report=verify(dataset)
    report.update(cycle_time_s=cycle,scene_offsets_digest=scene_digest)
    return {k:report[k] for k in METRICS}

def eligible(metrics):
    return bool(metrics and metrics["mission_success"] and metrics["collisions"]==0 and metrics["fallback_llm_success"]>0)

def promote_verified(dataset,library,metrics):
    before=load_registry(library)
    if not eligible(metrics):return []
    with contextlib.redirect_stdout(io.StringIO()):receipt=promote(dataset,library)
    after=load_registry(library)
    added=receipt["promoted"]
    if after["records"][:len(before["records"])]!=before["records"] or [r["skill_id"] for r in after["records"][len(before["records"]):]]!=added:
        raise ValueError("Non-append-only promotion")
    return added

def run_experiment(root,plan,initial,launcher=launch):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    if digest(initial)!=plan["initial_digest"]:raise ValueError("Initial library digest mismatch")
    write_json(root/"plan.json",plan)
    frozen=root/"frozen_library.json";evolving=root/"continual_library.json"
    write_json(frozen,initial);write_json(evolving,initial)
    rows=[]
    for row in schedule(plan):
        library=evolving if row["arm"]=="continual" else frozen
        before=load_registry(library)
        dataset=root/row["dataset"];log=root/(row["dataset"]+".log")
        result={**row,"input_digest":digest(before),"records_before":len(before["records"]),"metrics":None,
                "engine_exit":None,"status":"engine_error","promoted":[],"promotion_status":"not_allowed"}
        print(f"=== {row['dataset']} | library records={len(before['records'])} ===",flush=True)
        start=time.perf_counter()
        try:
            result["engine_exit"]=launcher(plan,row,dataset,library,log)
            if result["engine_exit"]==0:
                result["status"]="audit_error"
                result["metrics"]=verified_run(plan,row,dataset,before)
                result["status"]="verified"
        except Exception as exc:
            result["error"]=f"{type(exc).__name__}: {exc}"
        result["elapsed_wall_s"]=round(time.perf_counter()-start,3)
        # The trial must not write the registry. Any unexpected change aborts.
        if load_registry(library)!=before or hash_library(frozen)!=plan["initial_digest"]:
            raise ValueError("Registry changed during simulation")
        if row["promotion_allowed"]:
            result["promotion_status"]="ineligible"
            if eligible(result["metrics"]):
                try:
                    result["promoted"]=promote_verified(dataset,library,result["metrics"])
                    result["promotion_status"]="promoted" if result["promoted"] else "no_new_record"
                except Exception as exc:
                    if load_registry(library)!=before:raise
                    result["promotion_status"]="error"
                    result["promotion_error"]=f"{type(exc).__name__}: {exc}"
        after=load_registry(library)
        result.update(output_digest=digest(after),records_after=len(after["records"]))
        with (root/"runs.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(result,allow_nan=False)+"\n");f.flush()
        rows.append(result);write_csv(root/"results.csv",rows)
        print(f"  {result['status']}; metrics={result['metrics']}; promoted={len(result['promoted'])}",flush=True)
    from verify_v18 import verify_experiment
    return verify_experiment(root)

def write_csv(path,rows):
    fields=["phase","seed","arm","dataset","status","engine_exit","promotion_status","records_before","records_after","promoted_count","elapsed_wall_s",*METRICS]
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({**{k:r.get(k) for k in fields if k not in METRICS},**(r["metrics"] or {}),"promoted_count":len(r["promoted"])})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--experiment",type=Path,required=True)
    p.add_argument("--seed-library",type=Path,help="Optional warm start: copied, never modified. Default empty library.")
    p.add_argument("--train-seeds",nargs="+",type=int,default=[2300020,2300021,2300022,2300023])
    p.add_argument("--test-seeds",nargs="+",type=int,default=[2300024,2300025,2300026])
    p.add_argument("--scenario",choices=("yaw","dock","perception"),default="yaw")
    p.add_argument("--llm-model",default="qwen2.5:7b");p.add_argument("--llm-timeout",type=float,default=120)
    a=p.parse_args()
    if not a.iam_root.is_dir():p.error("IAM root must exist")
    initial=load_registry(a.seed_library) if a.seed_library else EMPTY
    plan=make_plan(a.train_seeds,a.test_seeds,initial,a.iam_root,a.llm_model,a.llm_timeout,a.scenario)
    if plan["model_fold_check"]["missing"]:print("WARNING: model fold files missing; unseen-training status not established.")
    if a.seed_library and a.experiment.resolve() in a.seed_library.resolve().parents:p.error("Experiment directory cannot contain source library")
    summary=run_experiment(a.experiment,plan,initial)
    print(json.dumps(summary,indent=2))
    if not summary["complete_and_verified"]:sys.exit(2)
if __name__=="__main__":main()
