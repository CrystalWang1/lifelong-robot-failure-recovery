"""V2.2 matched three-arm study over unchanged V2.1 simulation runtime."""
import argparse,csv,json,sys,time
from collections import Counter
from pathlib import Path
from continual_v18 import EMPTY,METRICS as BASE_METRICS,read_json,write_json,hash_library,seed_check
from carp_v21_library import promote
from verify_v21 import verify
from carp_v09c_release import child_args
from summarize_v07a import one
import contextlib,io,subprocess,math
from carp_v21_library import load_registry,digest
from carp_v09c_release import FAMILIES
from carp_v15_capabilities import MECHANISMS,SUPPORTS
from summarize_v07a import read

HERE=Path(__file__).resolve().parent
METRICS=(*BASE_METRICS,"observed_failure_counts","verified_library_skill_ids","diagnostic_intents","diagnostic_only_success","fallback_diagnostic_success","diagnostic_derived_success","diagnostic_stage_counts","local_requests","safe_failed_perception_replan_triggers","successful_perception_repairs","invalid_llm_local_selections")
DEFAULT_FAMILIES=("yaw","dock","perception")
ARMS=("local_only","llm_frozen","llm_continual")
EXTRA=("llm_status_counts","verified_llm_paths","llm_incremental_path_successes","llm_shared_path_successes","llm_attempted_missions","llm_failure_recovered_missions")
METRICS=(*METRICS,*EXTRA)


def make_plan(families,base,train_n,test_n,initial,iam_root,model,timeout,backend="pybullet",check_folds=True,consultation_policy="consult-first"):
    if initial!=EMPTY:raise ValueError("V2.2 requires identical empty start libraries")
    if consultation_policy not in ("local-first","consult-first"):raise ValueError("Invalid consultation policy")
    if not families or len(set(families))!=len(families) or any(f not in FAMILIES for f in families):
        raise ValueError("Require distinct supported scenario families")
    if any(type(x) is not int for x in (base,train_n,test_n)) or base<0 or train_n<1 or test_n<1 or (train_n+test_n)*len(families)>100:
        raise ValueError("Require positive per-family counts, nonnegative base, at most 100 scene seeds")
    if backend not in ("pybullet","stub") or not model.strip() or not 1<=timeout<=120:
        raise ValueError("Invalid bounded simulation configuration")
    schedule=[]
    seed=base
    # Each block contains all families. Rotate order across blocks; family
    # assignment and all phase/seed pairs are fixed before running.
    for phase,n in (("train",train_n),("test",test_n)):
        for block in range(n):
            order=list(families[block%len(families):])+list(families[:block%len(families)])
            for family in order:
                schedule.append({"phase":phase,"family":family,"seed":seed,"block":block+1})
                seed+=1
    seeds={r["seed"] for r in schedule}
    if seeds&{r["scope"]["seed"] for r in initial["records"]}:raise ValueError("Seed already in initial library")
    return {"version":"2.2","arms":list(ARMS),"families":list(families),"seed_base":base,"train_per_family":train_n,"test_per_family":test_n,
            "scenes":schedule,"initial_digest":digest(initial),"initial_records":len(initial["records"]),
            "iam_root":str(Path(iam_root).resolve()),"backend":backend,"llm_model":model,"llm_timeout":timeout,
            "provider":"auto","fallback_provider":"ollama","reuse_policy":"functional","assist_after":0,
            "assist_rounds":2,"arbitration_mode":"intent-only","consultation_policy":consultation_policy,
            "model_fold_check":seed_check(seeds) if check_folds else {"checked":[],"missing":["not checked (test)"],"overlap":[]}}

def schedule(plan):
    rows=[]
    for i,scene in enumerate(plan["scenes"]):
        # Rotate all three positions to balance arm order; predeclared scene seeds.
        arms=ARMS[i%3:]+ARMS[:i%3]
        for arm in arms:
            rows.append({**scene,"arm":arm,"dataset":f"{scene['phase']}_{scene['family']}_{scene['seed']}_{arm}",
                         "promotion_allowed":scene["phase"]=="train" and arm=="llm_continual"})
    return rows

def child_command(plan,row,dataset,library):
    argv=[sys.executable,"-u",str(HERE/"iam_carp_v21.py"),"--iam-root",plan["iam_root"],"--dataset",str(dataset),
          "--scenario",row["family"],"--backend",plan["backend"],"--seed",str(row["seed"]),
          "--assist-after","0","--assist-rounds","2","--arbitration-mode","intent-only",
          "--llm-model",plan["llm_model"],"--llm-timeout",str(plan["llm_timeout"])]
    if row["arm"]=="local_only":
        argv+=["--provider","local","--consultation-policy","local-first"]
    else:
        argv+=["--provider","auto","--reuse-policy","functional","--skill-library",str(library),
               "--fallback-provider","ollama","--consultation-policy",plan["consultation_policy"]]
    return argv

def launch(plan,row,dataset,library,log_path):
    argv=child_command(plan,row,dataset,library)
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

def verified_base(plan,row,dataset,expected_library):
    cfg=read_json(dataset/"release_v21.json")
    expected={"version":"2.1","seed":row["seed"],"family":row["family"],"backend":plan["backend"],
              "provider":"auto","fallback_provider":"ollama","reuse_policy":"functional","assist_after":0,
              "max_assistance_rounds":2,"arbitration_mode":"intent-only","candidate_context":"hidden",
              "mode":"simulation_only","consultation_policy":plan["consultation_policy"],"llm_model":plan["llm_model"],"llm_timeout":plan["llm_timeout"],
              "memory_initially_exists":False,"library_sha256":digest(expected_library)}
    if row["arm"]=="local_only":
        expected.update(provider="local",fallback_provider=None,reuse_policy="exact",
                        consultation_policy="local-first",library_sha256=None)
        if expected_library["records"]:raise ValueError("Local-only control cannot load learned records")
    for k,v in expected.items():
        if cfg.get(k)!=v:raise ValueError(f"Trial config mismatch: {k}")
    if Path(cfg["memory_file"]).resolve()!=(dataset/"memory.json").resolve():raise ValueError("Trial did not use fresh isolated memory")
    if row["arm"]=="local_only":
        if (dataset/"library_snapshot_v21.json").exists():raise ValueError("Local-only control unexpectedly used library")
    elif load_registry(dataset/"library_snapshot_v21.json")!=expected_library:raise ValueError("Input library snapshot mismatch")
    _,args=child_args("dynamic_aem",row["family"],row["seed"],Path(plan["iam_root"]),dataset,dataset/"memory.json",plan["backend"])
    if cfg["engine_argv"]!=args:raise ValueError("Native engine configuration mismatch")
    trial=one(dataset/"trials.jsonl")["metrics"]
    scene_digest=None;cycle=trial.get("cycle_time_s")
    if plan["backend"]=="pybullet":
        scene=one(dataset/"scenes.jsonl")
        if scene["seed"]!=row["seed"] or scene["scenario"]!=row["family"] or trial["seed"]!=row["seed"]:
            raise ValueError("Actual simulator scene identity mismatch")
        scene_digest=digest(scene["offsets"])
        if type(cycle) not in (int,float) or not math.isfinite(cycle) or cycle<0:raise ValueError("Invalid cycle time")
    with contextlib.redirect_stdout(io.StringIO()):report=verify(dataset)
    report.update(cycle_time_s=cycle,scene_offsets_digest=scene_digest)
    return {k:report[k] for k in BASE_METRICS}

def verified_run(plan,row,dataset,expected_library):
    metrics=verified_base(plan,row,dataset,expected_library)
    report=read_json(dataset/"summary_v21.json")
    failures=Counter(o["initial_failure"] for o in read(dataset/"episode_outcomes_v07c.jsonl"))
    ids=sorted({m["skill_id"] for m in report["library_selection_evidence"] if m["verified_success"]})
    records={r["skill_id"]:r for r in expected_library["records"]}
    if any(i not in records or records[i]["scope"]["family"]!=row["family"] for i in ids):raise ValueError("Verified skill provenance outside scenario family")
    metrics.update(observed_failure_counts=dict(sorted(failures.items())),verified_library_skill_ids=ids)
    metrics.update({k:report[k] for k in ("diagnostic_intents","diagnostic_only_success","fallback_diagnostic_success","diagnostic_derived_success","diagnostic_stage_counts","local_requests","safe_failed_perception_replan_triggers","successful_perception_repairs","invalid_llm_local_selections")})
    metrics.update(llm_status_counts=report["llm_status_counts"])
    if row["arm"]=="local_only" and metrics["llm_calls"]:raise ValueError("Local-only called LLM")
    evidence=incremental_evidence(dataset,report)
    metrics.update(verified_llm_paths=evidence,
                   llm_incremental_path_successes=sum(x["outside_independent_local_pool"] for x in evidence),
                   llm_shared_path_successes=sum(not x["outside_independent_local_pool"] for x in evidence),
                   llm_attempted_missions=int(metrics["llm_calls"]>0),
                   llm_failure_recovered_missions=int(metrics["mission_success"] and metrics["collisions"]==0 and
                    sum(report["llm_status_counts"].get(k,0) for k in ("rejected","unavailable","declined"))>0))
    return metrics

def incremental_evidence(dataset,report):
    """Rebuild independent local compiler pool at the SAME recorded state.
    This establishes path novelty relative to bounded local search, not causal
    necessity, learned neural skill, or physical execution of a counterfactual.
    """
    from carp_v21_policy import local_intents
    from carp_v146_symbolic import complete
    events=read(dataset/"assistance_v21.jsonl")
    requests={e["request"]["request_id"]:e["request"] for e in events if e["kind"]=="NEEDS_ASSISTANCE"}
    receipts=[e for e in events if e["kind"]=="ASSIST_ACTION_RESULT"]
    ends={e["episode"]:e for e in events if e["kind"]=="ASSIST_EPISODE_RESULT"}
    results=[]
    if not report["mission_success"] or report["collisions"]!=0:return results
    for e in events:
        if e["kind"]!="ASSIST_SELECTED" or not e["llm_indices"]:continue
        rid=e["request_id"];q=requests[rid]
        done=[r for r in receipts if r["request_id"]==rid]
        if [r["action"] for r in done]!=e["actions"] or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if ends[e["episode"]]["result"]!="SUCCESS":continue
        pool=sorted({tuple(path) for intent in local_intents(q) for path in complete(q,intent["actions"])})
        results.append({"request_id":rid,"actions":e["actions"],"local_pool_size":len(pool),
                        "outside_independent_local_pool":tuple(e["actions"]) not in pool})
    return results

def eligible(metrics):
    return bool(metrics and metrics["mission_success"] and metrics["collisions"]==0 and (metrics["fallback_llm_success"]>0 or metrics["fallback_diagnostic_success"]>0))

def promote_verified(dataset,library,metrics):
    before=load_registry(library)
    if not eligible(metrics):return []
    with contextlib.redirect_stdout(io.StringIO()):receipt=promote(dataset,library)
    after=load_registry(library)
    added=receipt["promoted"]
    if after["records"][:len(before["records"])]!=before["records"] or [r["skill_id"] for r in after["records"][len(before["records"]):]]!=added:
        raise ValueError("Non-append-only promotion")
    return added

def semantic_profile(record):
    actions=record["actions"]
    mechanisms=sorted(k for k,v in MECHANISMS.items() if actions[-1] in v[0])
    supports=sorted(k for k,v in SUPPORTS.items() if any(a in v[0] for a in actions))
    if "REPLAN_ARM" in actions:supports.append("ARM_PATH_CHECK")
    return {"grasp_mechanism":mechanisms[0] if mechanisms else "unclassified",
            "support_capabilities":sorted(supports)}

def catalog(data):
    rows=[]
    for r in data["records"]:
        rows.append({"skill_id":r["skill_id"],"family":r["scope"]["family"],"source_seed":r["scope"]["seed"],
                     "initial_failure":r["observation"].get("initial_failure"),"origin":r.get("source",{}).get("origin","legacy_or_unspecified"),"actions":r["actions"],**semantic_profile(r)})
    return rows

def write_csv(path,rows):
    fields=["phase","family","block","seed","arm","dataset","status","engine_exit","promotion_status","records_before","records_after","promoted_count","elapsed_wall_s",*METRICS]
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            metrics=dict(r["metrics"] or {})
            for key in ("observed_failure_counts","verified_library_skill_ids","diagnostic_stage_counts","llm_status_counts","verified_llm_paths"):
                if key in metrics:metrics[key]=json.dumps(metrics[key],sort_keys=True)
            w.writerow({**{k:r.get(k) for k in fields if k not in METRICS},**metrics,"promoted_count":len(r["promoted"])})

def run_experiment(root,plan,initial,launcher=launch):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    if digest(initial)!=plan["initial_digest"]:raise ValueError("Initial library digest mismatch")
    write_json(root/"plan.json",plan)
    frozen=root/"frozen_library.json";evolving=root/"continual_library.json"
    write_json(frozen,initial);write_json(evolving,initial)
    rows=[]
    for row in schedule(plan):
        library=evolving if row["arm"]=="llm_continual" else frozen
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
        except Exception as exc:result["error"]=f"{type(exc).__name__}: {exc}"
        result["elapsed_wall_s"]=round(time.perf_counter()-start,3)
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
    from verify_continual_v22 import verify_experiment
    return verify_experiment(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--experiment",type=Path,required=True)
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(DEFAULT_FAMILIES))
    p.add_argument("--seed-base",type=int,default=2300500)
    p.add_argument("--train-per-family",type=int,default=2);p.add_argument("--test-per-family",type=int,default=1)
    p.add_argument("--llm-model",default="qwen2.5:7b");p.add_argument("--llm-timeout",type=float,default=120)
    p.add_argument("--consultation-policy",choices=("local-first","consult-first"),default="consult-first")
    a=p.parse_args()
    if not a.iam_root.is_dir():p.error("IAM root must exist")
    initial=EMPTY
    plan=make_plan(a.families,a.seed_base,a.train_per_family,a.test_per_family,initial,a.iam_root,a.llm_model,a.llm_timeout,consultation_policy=a.consultation_policy)
    if plan["model_fold_check"]["missing"]:print("WARNING: model fold files missing; unseen-training status not established.")
    summary=run_experiment(a.experiment,plan,initial)
    print(json.dumps(summary,indent=2))
    if not summary["complete_and_verified"]:sys.exit(2)
if __name__=="__main__":main()
