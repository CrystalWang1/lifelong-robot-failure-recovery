"""V2.2 three-arm audit: reverify traces, replay promotion and compare matched scenes."""
import argparse,json,tempfile,math
from pathlib import Path
from continual_v22 import (ARMS,EMPTY,read_json,write_json,schedule,make_plan,verified_run,promote_verified,eligible,load_registry,digest,catalog)
from collections import Counter

def require(ok,msg):
    if not ok:raise ValueError(msg)

def mean(values):return sum(values)/len(values) if values else None

from verify_continual_v21 import totals as v21_totals

def totals(rows):
    result=v21_totals(rows)
    good=[r for r in rows if r["status"]=="verified"]
    metrics=[r["metrics"] for r in good]
    statuses=Counter()
    for m in metrics:statuses.update(m["llm_status_counts"])
    result.update(llm_status_counts=dict(sorted(statuses.items())),
                  llm_attempted_missions=sum(m["llm_attempted_missions"] for m in metrics),
                  llm_failure_recovered_missions=sum(m["llm_failure_recovered_missions"] for m in metrics),
                  llm_incremental_path_successes=sum(m["llm_incremental_path_successes"] for m in metrics),
                  llm_shared_path_successes=sum(m["llm_shared_path_successes"] for m in metrics),
                  mean_trial_wall_s=mean([r["elapsed_wall_s"] for r in good]))
    return result

CONTRASTS=(("llm_incremental","local_only","llm_frozen"),
           ("continual_incremental","llm_frozen","llm_continual"),
           ("combined","local_only","llm_continual"))

def paired(rows,baseline,treatment):
    pairs={}
    for r in rows:pairs.setdefault((r["family"],r["seed"]),{})[r["arm"]]=r
    matched=[(p[baseline],p[treatment]) for p in pairs.values() if baseline in p and treatment in p
             and all(p[a]["status"]=="verified" for a in (baseline,treatment))]
    good=[(a["metrics"],b["metrics"]) for a,b in matched]
    require(all(a["scene_offsets_digest"]==b["scene_offsets_digest"] for a,b in good),"Paired scene offsets differ")
    calls_a=sum(a["llm_calls"] for a,b in good);calls_b=sum(b["llm_calls"] for a,b in good)
    a_only=sum(a["mission_success"] and not b["mission_success"] for a,b in good)
    b_only=sum(b["mission_success"] and not a["mission_success"] for a,b in good)
    return {"baseline":baseline,"treatment":treatment,"verified_pairs":len(good),
            "baseline_successes":sum(a["mission_success"] for a,b in good),
            "treatment_successes":sum(b["mission_success"] for a,b in good),
            "mission_success_delta_count":b_only-a_only,
            "mission_success_delta_percentage_points":100*(b_only-a_only)/len(good) if good else None,
            "baseline_only_successes":a_only,"treatment_only_successes":b_only,
            "baseline_llm_calls":calls_a,"treatment_llm_calls":calls_b,
            "llm_calls_saved":calls_a-calls_b,
            "llm_call_reduction_fraction":(calls_a-calls_b)/calls_a if calls_a else None,
            "mean_cycle_delta_both_success_s":mean([b["cycle_time_s"]-a["cycle_time_s"] for a,b in good
                 if a["mission_success"] and b["mission_success"] and a["cycle_time_s"] is not None and b["cycle_time_s"] is not None]),
            "mean_wall_delta_both_success_s":mean([b["elapsed_wall_s"]-a["elapsed_wall_s"] for a,b in matched
                 if a["metrics"]["mission_success"] and b["metrics"]["mission_success"]])}

def group(rows):
    return {**{arm:totals([r for r in rows if r["arm"]==arm]) for arm in ARMS},
            "paired_comparisons":{name:paired(rows,a,b) for name,a,b in CONTRASTS}}

def verify_experiment(root):
    root=Path(root).resolve()
    plan=read_json(root/"plan.json");initial=load_registry(root/"frozen_library.json")
    canonical=make_plan(plan["families"],plan["seed_base"],plan["train_per_family"],plan["test_per_family"],initial,plan["iam_root"],plan["llm_model"],
                        plan["llm_timeout"],plan["backend"],check_folds=False,consultation_policy=plan["consultation_policy"])
    require(all(plan.get(k)==v for k,v in canonical.items() if k!="model_fold_check"),"Invalid plan or frozen library changed")
    expected=schedule(plan)
    ledger=root/"runs.jsonl"
    rows=[json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] if ledger.exists() else []
    require(len(rows)<=len(expected),"Unexpected extra trial")
    with tempfile.TemporaryDirectory(prefix="v22-audit-") as tmp:
        evolving=Path(tmp)/"library.json";write_json(evolving,initial)
        for r,s in zip(rows,expected):
            require(all(r.get(k)==v for k,v in s.items()),"Trial order, seed, arm, or promotion permission changed")
            lib=load_registry(evolving) if s["arm"]=="llm_continual" else initial
            require(r["input_digest"]==digest(lib) and r["records_before"]==len(lib["records"]),"Library input chain mismatch")
            require(type(r["elapsed_wall_s"]) in (int,float) and math.isfinite(r["elapsed_wall_s"]) and r["elapsed_wall_s"]>=0,"Invalid measured wall time")
            metrics=r["metrics"]
            if r["status"]=="verified":
                require(r["engine_exit"]==0 and metrics==verified_run(plan,s,root/s["dataset"],lib),"Trial metrics mismatch")
            else:
                require(r["status"] in ("engine_error","audit_error") and metrics is None,"Invalid trial status")
            added=[]
            status="not_allowed" if not s["promotion_allowed"] else "ineligible"
            if s["promotion_allowed"] and eligible(metrics):
                if r["promotion_status"]=="error":
                    require(not r["promoted"] and bool(r.get("promotion_error")),"Missing promotion error")
                    status="error" # no write; incomplete experiment, never claim complete verification
                else:
                    added=promote_verified(root/s["dataset"],evolving,metrics)
                    status="promoted" if added else "no_new_record"
            require(r["promoted"]==added and r["promotion_status"]==status,"Promotion ledger mismatch")
            after=load_registry(evolving) if s["arm"]=="llm_continual" else initial
            require(r["output_digest"]==digest(after) and r["records_after"]==len(after["records"]),"Library output chain mismatch")
        final=load_registry(root/"continual_library.json")
        require(final==load_registry(evolving),"Final evolving library differs from replayed verified promotions")
    complete=len(rows)==len(expected) and all(r["status"]=="verified" and r["promotion_status"]!="error" for r in rows)
    report={"version":"2.2","consultation_policy":plan["consultation_policy"],"complete_and_verified":complete,"planned_trials":len(expected),"attempted_trials":len(rows),
            "initial_records":len(initial["records"]),"final_continual_records":len(final["records"]),
            "initial_digest":digest(initial),"final_continual_digest":digest(final),
            "promotion_errors":sum(r["promotion_status"]=="error" for r in rows),
            "model_fold_check":plan["model_fold_check"],"phases":{}}
    report["arms"]=list(ARMS)
    report["phases"]={phase:group([r for r in rows if r["phase"]==phase]) for phase in ("train","test")}
    report["per_family"]={family:{phase:group([r for r in rows if r["family"]==family and r["phase"]==phase])
                           for phase in ("train","test")} for family in plan["families"]}
    source_catalog=catalog(initial);final_catalog=catalog(final)
    old_ids={r["skill_id"] for r in source_catalog}
    learned=[r for r in final_catalog if r["skill_id"] not in old_ids]
    test_reuse={i for r in rows if r["phase"]=="test" and r["arm"]=="llm_continual" and r["status"]=="verified" for i in r["metrics"]["verified_library_skill_ids"]}
    def signatures(records):
        return {(r["grasp_mechanism"],tuple(r["support_capabilities"])) for r in records}
    report["capability_diversity"]={
        "learned_records":len(learned),"families_with_new_records":sorted({r["family"] for r in learned}),
        "distinct_new_action_paths_global":len({tuple(r["actions"]) for r in final_catalog}-{tuple(r["actions"]) for r in source_catalog}),
        "distinct_new_semantic_profiles_global":len(signatures(final_catalog)-signatures(source_catalog)),
        "distinct_final_action_paths_global":len({tuple(r["actions"]) for r in final_catalog}),
        "distinct_final_grasp_mechanisms":sorted({r["grasp_mechanism"] for r in final_catalog}),
        "distinct_final_support_capabilities":sorted({k for r in final_catalog for k in r["support_capabilities"]}),
        "distinct_final_semantic_profiles_global":len(signatures(final_catalog)),
        "newly_acquired_skill_ids_verified_in_test":sorted(test_reuse&{r["skill_id"] for r in learned}),
        "families_with_new_skill_reuse_in_test":sorted({r["family"] for r in learned if r["skill_id"] in test_reuse}),
        "new_skill_catalog":learned,"final_skill_catalog":final_catalog
    }
    novel_requests={x["request_id"] for r in rows if r["phase"]=="train" and r["arm"]=="llm_continual" and r["status"]=="verified"
                    for x in r["metrics"]["verified_llm_paths"] if x["outside_independent_local_pool"]}
    source_novel={r["skill_id"] for r in final["records"] if r["source"]["request_id"] in novel_requests}
    origins=Counter(r["origin"] for r in learned)
    report["capability_diversity"].update(acquired_records_by_origin=dict(origins),
        records_outside_source_local_pool=sorted(source_novel),
        reused_records_outside_source_local_pool=sorted(source_novel&test_reuse))
    write_json(root/"skill_catalog_v22.json",report["capability_diversity"])
    write_json(root/"summary_continual_v22.json",report)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("experiment",type=Path);a=p.parse_args()
    result=verify_experiment(a.experiment);print(json.dumps(result,indent=2))
    if not result["complete_and_verified"]:raise SystemExit(2)
if __name__=="__main__":main()
