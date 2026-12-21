"""Audit the V1.8 prequential experiment by re-verifying V1.7 traces and replaying promotion."""
import argparse,json,tempfile
from pathlib import Path
from continual_v18 import (read_json,write_json,schedule,make_plan,verified_run,promote_verified,eligible,load_registry,digest)

def require(ok,msg):
    if not ok:raise ValueError(msg)

def mean(values):return sum(values)/len(values) if values else None

def totals(rows):
    valid=[r for r in rows if r["status"]=="verified"]
    m=[r["metrics"] for r in valid]
    assisted=[x for x in m if x["assistance_requests"]>0]
    calls=sum(x["llm_calls"] for x in m)
    successes=sum(x["mission_success"] for x in m)
    return {"attempted":len(rows),"verified":len(valid),"invalid_or_incomplete":len(rows)-len(valid),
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
        if r["phase"]==phase:pairs.setdefault(r["seed"],{})[r["arm"]]=r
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
    canonical=make_plan(plan["train_seeds"],plan["test_seeds"],initial,plan["iam_root"],plan["llm_model"],
                        plan["llm_timeout"],plan["scenario"],plan["backend"],check_folds=False)
    require(all(plan.get(k)==v for k,v in canonical.items() if k!="model_fold_check"),"Invalid plan or frozen library changed")
    expected=schedule(plan)
    ledger=root/"runs.jsonl"
    rows=[json.loads(l) for l in ledger.read_text(encoding="utf-8").splitlines() if l.strip()] if ledger.exists() else []
    require(len(rows)<=len(expected),"Unexpected extra trial")
    with tempfile.TemporaryDirectory(prefix="v18-audit-") as tmp:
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
    report={"version":"1.8","complete_and_verified":complete,"planned_trials":len(expected),"attempted_trials":len(rows),
            "initial_records":len(initial["records"]),"final_continual_records":len(final["records"]),
            "initial_digest":digest(initial),"final_continual_digest":digest(final),
            "promotion_errors":sum(r["promotion_status"]=="error" for r in rows),
            "model_fold_check":plan["model_fold_check"],"phases":{}}
    for phase in ("train","test"):
        report["phases"][phase]={arm:totals([r for r in rows if r["phase"]==phase and r["arm"]==arm]) for arm in ("frozen","continual")}
        report["phases"][phase]["paired_comparison"]=paired(rows,phase)
    write_json(root/"summary_v18.json",report)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("experiment",type=Path);a=p.parse_args()
    result=verify_experiment(a.experiment);print(json.dumps(result,indent=2))
    if not result["complete_and_verified"]:raise SystemExit(2)
if __name__=="__main__":main()
