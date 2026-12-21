"""Audit V2.1 paired multi-family trials and replay verified promotion."""
import argparse,json,tempfile
from pathlib import Path
from continual_v21 import (read_json,write_json,schedule,make_plan,verified_run,promote_verified,eligible,load_registry,digest,catalog)
from collections import Counter

def require(ok,msg):
    if not ok:raise ValueError(msg)

def mean(values):return sum(values)/len(values) if values else None

def totals(rows):
    valid=[r for r in rows if r["status"]=="verified"]
    m=[r["metrics"] for r in valid]
    assisted=[x for x in m if x["assistance_requests"]>0]
    calls=sum(x["llm_calls"] for x in m)
    successes=sum(x["mission_success"] for x in m)
    failures=Counter();stages=Counter()
    for x in m:
        failures.update(x.get("observed_failure_counts",{}));stages.update(x.get("diagnostic_stage_counts",{}))
    return {"local_requests":sum(x["local_requests"] for x in m),"safe_failed_perception_replan_triggers":sum(x["safe_failed_perception_replan_triggers"] for x in m),"successful_perception_repairs":sum(x["successful_perception_repairs"] for x in m),"invalid_llm_local_selections":sum(x["invalid_llm_local_selections"] for x in m),"diagnostic_stage_counts":dict(sorted(stages.items())),"diagnostic_intents":sum(x.get("diagnostic_intents",0) for x in m),"diagnostic_only_successes":sum(x.get("diagnostic_only_success",0) for x in m),"fallback_diagnostic_successes":sum(x.get("fallback_diagnostic_success",0) for x in m),"observed_failure_counts":dict(sorted(failures.items())),"verified_library_skill_ids":sorted({i for x in m for i in x.get("verified_library_skill_ids",[])}),"attempted":len(rows),"verified":len(valid),"invalid_or_incomplete":len(rows)-len(valid),
        "mission_successes":successes,"mission_success_rate_verified":successes/len(m) if m else None,
        "collisions":sum(x["collisions"] for x in m),
        "native_only_trials":sum(x["assistance_requests"]==0 for x in m),
        "assistance_requiring_trials":len(assisted),
        "assisted_mission_successes":sum(x["mission_success"] for x in assisted),
        "assisted_mission_success_rate":sum(x["mission_success"] for x in assisted)/len(assisted) if assisted else None,
        "llm_calls":calls,"llm_calls_per_assistance_requiring_trial":sum(x["llm_calls"] for x in assisted)/len(assisted) if assisted else None,
        "llm_free_assisted_successes":sum(x["llm_calls"]==0 and x["mission_success"] and x["collisions"]==0 for x in assisted),
        "functional_library_successes":sum(x["functional_library_success"] for x in m),
        "cross_seed_library_successes":sum(x["cross_seed_library_success"] for x in m),
        "beyond_v16_geometry_successes":sum(x["beyond_v16_geometry_success"] for x in m),
        "fallback_llm_successes":sum(x["fallback_llm_success"] for x in m),
        "mean_llm_latency_ms":sum(x["llm_calls"]*(x["mean_llm_latency_ms"] or 0) for x in m)/calls if calls else None,
        "mean_success_cycle_time_s":mean([x["cycle_time_s"] for x in m if x["mission_success"] and x.get("cycle_time_s") is not None]),
        "promoted_records":sum(len(r["promoted"]) for r in rows)}

def paired(rows,phase):
    pairs={}
    for r in rows:
        if r["phase"]==phase:pairs.setdefault((r.get("family"),r["seed"]),{})[r["arm"]]=r
    good=[(p["frozen"]["metrics"],p["continual"]["metrics"]) for p in pairs.values() if len(p)==2 and all(r["status"]=="verified" for r in p.values())]
    assisted=[(a,b) for a,b in good if a["assistance_requests"]>0 and b["assistance_requests"]>0]
    require(all(a.get("scene_offsets_digest")==b.get("scene_offsets_digest") for a,b in good),"Paired simulator scene offsets differ")
    base=sum(a["llm_calls"] for a,b in good);new=sum(b["llm_calls"] for a,b in good)
    return {"verified_pairs":len(good),"both_assistance_requiring_pairs":len(assisted),
            "frozen_llm_calls":base,"continual_llm_calls":new,
            "llm_calls_saved":base-new,"llm_call_reduction_fraction":(base-new)/base if base else None,
            "mission_success_delta_count":sum(int(b["mission_success"])-int(a["mission_success"]) for a,b in good),
            "frozen_only_mission_successes":sum(a["mission_success"] and not b["mission_success"] for a,b in good),
            "continual_only_mission_successes":sum(b["mission_success"] and not a["mission_success"] for a,b in good),
            "both_assisted_llm_calls_saved":sum(a["llm_calls"]-b["llm_calls"] for a,b in assisted),
            "both_assisted_success_delta_count":sum(int(b["mission_success"])-int(a["mission_success"]) for a,b in assisted),
            "mean_cycle_delta_both_success_s":mean([b["cycle_time_s"]-a["cycle_time_s"] for a,b in good if a["mission_success"] and b["mission_success"] and a.get("cycle_time_s") is not None and b.get("cycle_time_s") is not None])}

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
    with tempfile.TemporaryDirectory(prefix="v21-audit-") as tmp:
        evolving=Path(tmp)/"library.json";write_json(evolving,initial)
        for r,s in zip(rows,expected):
            require(all(r.get(k)==v for k,v in s.items()),"Trial order, seed, arm, or promotion permission changed")
            lib=load_registry(evolving) if s["arm"]=="continual" else initial
            require(r["input_digest"]==digest(lib) and r["records_before"]==len(lib["records"]),"Library input chain mismatch")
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
            after=load_registry(evolving) if s["arm"]=="continual" else initial
            require(r["output_digest"]==digest(after) and r["records_after"]==len(after["records"]),"Library output chain mismatch")
        final=load_registry(root/"continual_library.json")
        require(final==load_registry(evolving),"Final evolving library differs from replayed verified promotions")
    complete=len(rows)==len(expected) and all(r["status"]=="verified" and r["promotion_status"]!="error" for r in rows)
    report={"version":"2.1","consultation_policy":plan["consultation_policy"],"complete_and_verified":complete,"planned_trials":len(expected),"attempted_trials":len(rows),
            "initial_records":len(initial["records"]),"final_continual_records":len(final["records"]),
            "initial_digest":digest(initial),"final_continual_digest":digest(final),
            "promotion_errors":sum(r["promotion_status"]=="error" for r in rows),
            "model_fold_check":plan["model_fold_check"],"phases":{}}
    for phase in ("train","test"):
        report["phases"][phase]={arm:totals([r for r in rows if r["phase"]==phase and r["arm"]==arm]) for arm in ("frozen","continual")}
        report["phases"][phase]["paired_comparison"]=paired(rows,phase)
    report["per_family"]={}
    for family in plan["families"]:
        selected=[r for r in rows if r["family"]==family]
        report["per_family"][family]={}
        for phase in ("train","test"):
            report["per_family"][family][phase]={arm:totals([r for r in selected if r["phase"]==phase and r["arm"]==arm]) for arm in ("frozen","continual")}
            report["per_family"][family][phase]["paired_comparison"]=paired(selected,phase)
    source_catalog=catalog(initial);final_catalog=catalog(final)
    old_ids={r["skill_id"] for r in source_catalog}
    learned=[r for r in final_catalog if r["skill_id"] not in old_ids]
    test_reuse={i for r in rows if r["phase"]=="test" and r["arm"]=="continual" and r["status"]=="verified" for i in r["metrics"]["verified_library_skill_ids"]}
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
    write_json(root/"skill_catalog_v21.json",report["capability_diversity"])
    write_json(root/"summary_continual_v21.json",report)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("experiment",type=Path);a=p.parse_args()
    result=verify_experiment(a.experiment);print(json.dumps(result,indent=2))
    if not result["complete_and_verified"]:raise SystemExit(2)
if __name__=="__main__":main()
