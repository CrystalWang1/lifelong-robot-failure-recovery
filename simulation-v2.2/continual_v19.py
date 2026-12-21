"""V1.9 multi-family continual experiment over unchanged V1.7 simulation."""
import argparse,csv,json,sys,time
from collections import Counter
from pathlib import Path
from continual_v18 import (EMPTY,METRICS as BASE_METRICS,read_json,write_json,hash_library,seed_check,
                           launch as launch_v18,verified_run as verified_v18,eligible,promote_verified)
from carp_v17_library import load_registry,digest
from carp_v09c_release import FAMILIES
from carp_v15_capabilities import MECHANISMS,SUPPORTS
from summarize_v07a import read

HERE=Path(__file__).resolve().parent
METRICS=(*BASE_METRICS,"observed_failure_counts","verified_library_skill_ids")
DEFAULT_FAMILIES=("yaw","dock","perception")

def make_plan(families,base,train_n,test_n,initial,iam_root,model,timeout,backend="pybullet",check_folds=True):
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
    return {"version":"1.9","families":list(families),"seed_base":base,"train_per_family":train_n,"test_per_family":test_n,
            "scenes":schedule,"initial_digest":digest(initial),"initial_records":len(initial["records"]),
            "iam_root":str(Path(iam_root).resolve()),"backend":backend,"llm_model":model,"llm_timeout":timeout,
            "provider":"auto","fallback_provider":"ollama","reuse_policy":"functional","assist_after":0,
            "assist_rounds":2,"arbitration_mode":"intent-only",
            "model_fold_check":seed_check(seeds) if check_folds else {"checked":[],"missing":["not checked (test)"],"overlap":[]}}

def schedule(plan):
    rows=[]
    for i,scene in enumerate(plan["scenes"]):
        arms=("frozen","continual") if i%2==0 else ("continual","frozen")
        for arm in arms:
            rows.append({**scene,"arm":arm,"dataset":f"{scene['phase']}_{scene['family']}_{scene['seed']}_{arm}",
                         "promotion_allowed":scene["phase"]=="train" and arm=="continual"})
    return rows

def one_family(plan,row):return {**plan,"scenario":row["family"]}

def launch(plan,row,dataset,library,log):
    return launch_v18(one_family(plan,row),row,dataset,library,log)

def verified_run(plan,row,dataset,expected_library):
    metrics=verified_v18(one_family(plan,row),row,dataset,expected_library)
    report=read_json(dataset/"summary_v17.json")
    # Distinguish a perturbation scenario from the actually observed recovery
    # failure label; several profiles can produce the same initial failure.
    failures=Counter(o["initial_failure"] for o in read(dataset/"episode_outcomes_v07c.jsonl"))
    verified_ids=sorted({m["skill_id"] for m in report["library_selection_evidence"] if m["verified_success"]})
    records={r["skill_id"]:r for r in expected_library["records"]}
    if any(i not in records or records[i]["scope"]["family"]!=row["family"] for i in verified_ids):
        raise ValueError("Verified skill provenance outside scenario family")
    metrics.update(observed_failure_counts=dict(sorted(failures.items())),verified_library_skill_ids=verified_ids)
    return metrics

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
                     "initial_failure":r["observation"].get("initial_failure"),"actions":r["actions"],**semantic_profile(r)})
    return rows

def write_csv(path,rows):
    fields=["phase","family","block","seed","arm","dataset","status","engine_exit","promotion_status","records_before","records_after","promoted_count","elapsed_wall_s",*METRICS]
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            metrics=dict(r["metrics"] or {})
            for key in ("observed_failure_counts","verified_library_skill_ids"):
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
    from verify_v19 import verify_experiment
    return verify_experiment(root)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iam-root",type=Path,required=True);p.add_argument("--experiment",type=Path,required=True)
    p.add_argument("--seed-library",type=Path,help="Optional initial library copied into both arms. Default empty.")
    p.add_argument("--families",nargs="+",choices=FAMILIES,default=list(DEFAULT_FAMILIES))
    p.add_argument("--seed-base",type=int,default=2300100)
    p.add_argument("--train-per-family",type=int,default=2);p.add_argument("--test-per-family",type=int,default=1)
    p.add_argument("--llm-model",default="qwen2.5:7b");p.add_argument("--llm-timeout",type=float,default=120)
    a=p.parse_args()
    if not a.iam_root.is_dir():p.error("IAM root must exist")
    initial=load_registry(a.seed_library) if a.seed_library else EMPTY
    plan=make_plan(a.families,a.seed_base,a.train_per_family,a.test_per_family,initial,a.iam_root,a.llm_model,a.llm_timeout)
    if plan["model_fold_check"]["missing"]:print("WARNING: model fold files missing; unseen-training status not established.")
    if a.seed_library and a.experiment.resolve() in a.seed_library.resolve().parents:p.error("Experiment directory cannot contain source library")
    summary=run_experiment(a.experiment,plan,initial)
    print(json.dumps(summary,indent=2))
    if not summary["complete_and_verified"]:sys.exit(2)
if __name__=="__main__":main()
