"""Join actual action, coordinator, consultation and repair evidence for V2.1."""
import argparse,json
from collections import Counter
from pathlib import Path
from carp_v09a_registry import CATALOG, BoundSkill, state_flags, pairs
from carp_v09b_planner import feasible
from carp_v14_generation import parse_reply, path_states
from carp_v20_provider import prompt_json, prompt_digest
from carp_v15_capabilities import parse_expanded, parse_capabilities, expand
from carp_v146_symbolic import order_preserved
from carp_v21_library import load_registry,lookup,route,digest,POLICIES
from carp_v20_diagnostics import diagnose
from carp_v21_policy import rank,local_intents,grounded,library_paths,repair_kind,allowed_path
from summarize_v07a import read,one
from diagnose_recovery_v20 import audit_requests
from summarize_v09c import audit_dynamic
from summarize_v11a import audit_handoff

def require(ok,msg):
    if not ok:raise ValueError(msg)

def verify(root,mem_override=None):
    cfg=json.loads((root/"release_v21.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="2.1","Not a V2.1 dataset")
    context=cfg["candidate_context"]
    mode=cfg["arbitration_mode"]
    require(mode=="intent-only" and cfg["consultation_policy"] in ("local-first","consult-first"),"Invalid recovery policy")
    require(context in ("shown","hidden") and cfg["provider_profile"]=="evidence_v20",
            "Invalid diagnostic profile")
    require(context=="hidden","V15 capability provider is candidate-free")
    policy=cfg["reuse_policy"]
    require(policy in POLICIES and (cfg["provider"] in ("library","auto") or policy=="exact"),"Invalid reuse policy")
    registry=None
    require(cfg["fallback_provider"] in ("ollama","openai") if cfg["provider"]=="auto" else cfg["fallback_provider"] is None,"Invalid fallback provider")
    if cfg["provider"] in ("library","auto"):
        registry=load_registry(root/"library_snapshot_v21.json")
        require(mode=="intent-only" and cfg["library_sha256"]==digest(registry),"Invalid library snapshot")
    else:require(cfg["library_sha256"] is None,"Unexpected library snapshot")
    scope={k:cfg[k] for k in ("family","seed","backend")}
    trial=one(root/"trials.jsonl")["metrics"]
    outcomes=read(root/"episode_outcomes_v07c.jsonl");actual=read(root/"actions.jsonl")
    planner_rows=read(root/"planner_v09b.jsonl")
    stats,_,_=audit_dynamic(planner_rows,actual,outcomes)
    handoff=audit_handoff(read(root/"coordinator_v11b.jsonl"),outcomes)
    events=read(root/"assistance_v21.jsonl")
    terminal=[r for r in events if r["kind"]=="ASSIST_EPISODE_RESULT"]
    require(len(terminal)==len(outcomes) and {r["episode"] for r in terminal}=={r["episode"] for r in outcomes},
            "Assisted episode outcome count mismatch")
    for o in outcomes:
        end=next(r for r in terminal if r["episode"]==o["episode"])
        require(end["result"]==o["result"] and end["total_actions"]==o["steps"],"Assisted episode result mismatch")
    requests={r["request"]["request_id"]:r for r in events if r["kind"]=="NEEDS_ASSISTANCE"}
    selections={r["request_id"]:r for r in events if r["kind"]=="ASSIST_SELECTED"}
    require(len(requests)==sum(r["kind"]=="NEEDS_ASSISTANCE" for r in events),"Duplicate request")
    require(len(selections)==sum(r["kind"]=="ASSIST_SELECTED" for r in events),"Duplicate selection")
    limit=cfg["max_assistance_rounds"]
    require(type(limit) is int and 1<=limit<=2,"Invalid round limit")
    for rec in requests.values():
        q=rec["request"]
        require(q["arbitration_mode"]==mode,"Arbitration mode changed")
        require(q["scenario_profile"]==cfg["family"] and q["diagnostic_evidence"]==diagnose(q),"Diagnostic evidence mismatch")
        source=next((o for o in outcomes if o["episode"]==rec["episode"]),None)
        require(source is not None and q["observation"]["initial_failure"]==source["initial_failure"],"Initial failure evidence mismatch")
        require(q["reuse_policy"]==policy,"Reuse policy changed")
        expected,lookup_audit=lookup(registry,q,scope,policy) if registry is not None else ([],[])
        require(q["library_matches"]==expected and q["library_lookup_audit"]==lookup_audit,"Library lookup mismatch")
        require((q["provider"],q["routing_reason"])==route(cfg,q),"Provider routing mismatch")
        code=None
        if q["assist_round"]==2:
            matches=[a for a in actual if a["episode"]==rec["episode"]
                     and a["step"]==q["executed_steps"]]
            require(len(matches)==1,"Missing diagnostic source action")
            raw=matches[0].get("last_failure")
            if raw in ("collision","grasp","perception","motion","planning","navigation"):
                code=raw
        require(q["adapter_last_failure_kind"]==code,"Adapter failure code mismatch")
    def request_bound(req):
        bound=[]
        for d in req["available_skills"]:
            c=CATALOG[d["name"]]
            b=BoundSkill(c,pairs(d["effective_preconditions"]))
            require(b.preconditions in (c.preconditions,*c.alternative_preconditions)
                    and b.describe()==d,"Changed skill contract")
            bound.append(b)
        require(len({b.name for b in bound})==len(bound),"Duplicate skill contracts")
        return bound
    raw_rows={r["request_id"]:r for r in events if r["kind"]=="ASSIST_RAW_ALTERNATIVES"}
    arbs={r["request_id"]:r for r in events if r["kind"]=="ASSIST_ARBITRATION"}
    require(len(raw_rows)==sum(r["kind"]=="ASSIST_RAW_ALTERNATIVES" for r in events),"Duplicate raw proposal")
    require(len(arbs)==sum(r["kind"]=="ASSIST_ARBITRATION" for r in events),"Duplicate arbitration")
    capability_rows={r["request_id"]:r for r in events if r["kind"]=="ASSIST_CAPABILITIES"}
    require(len(capability_rows)==sum(r["kind"]=="ASSIST_CAPABILITIES" for r in events),"Duplicate capability event")
    for rid,r in capability_rows.items():
        require(rid in requests and r["episode"]==requests[rid]["episode"] and requests[rid]["request"]["provider"]!="library","Unexpected capability event")
        q=requests[rid]["request"]
        ps,ideas=parse_capabilities(json.dumps({"request_id":rid,"proposals":r["proposals"],"new_capability_ideas":r["new_capability_ideas"]}),q)
        require(r["expansions"]==grounded(q,ps),"Capability grounding mismatch")
        require(r["diagnostic_expansions"]==local_intents(q,r["expansions"]),"Diagnostic intent mismatch")
    for rid,r in raw_rows.items():
        require(rid in requests and r["episode"]==requests[rid]["episode"],"Orphan raw proposal")
        q=requests[rid]["request"]
        parse_expanded(json.dumps({"request_id":rid,"alternatives":r["alternatives"]}),q)
        if q["provider"]=="library":
            expected=library_paths(q)
        else:
            require(rid in capability_rows,"Missing grounded capabilities")
            expected=[x["actions"] for x in [*capability_rows[rid]["expansions"],*capability_rows[rid]["diagnostic_expansions"]]]
        require(r["alternatives"]==expected,"Expanded intents differ from source")
    for rid,a in arbs.items():
        require(rid in raw_rows and a["episode"]==raw_rows[rid]["episode"] and
                a["alternatives"]==raw_rows[rid]["alternatives"],"Arbitration raw proposals mismatch")
        q=requests[rid]["request"]
        evidence={tuple(r["actions"]):r["plan"] for r in a["ranked"]}
        require(len(evidence)==len(a["ranked"]),"Duplicate scored path")
        replay=rank(q,a["alternatives"],lambda p:evidence[tuple(p)],len(capability_rows[rid]["expansions"]) if rid in capability_rows else 0)
        require(all(a[k]==v for k,v in replay.items()),"Arbitration replay mismatch")
        require(bool(a["ranked"])==(rid in selections),"Arbitration selection missing or invalid")
        for ref in q["candidates"]:
            if tuple(ref["actions"]) in evidence:
                plan=evidence[tuple(ref["actions"])]
                require(abs(plan["rank_cost"]-ref["rank_cost"])<1e-9,"Reference score changed")
    for rid,sel in selections.items():
        require(rid in arbs and arbs[rid]["ranked"],"Selection lacks arbitration evidence")
        winner=arbs[rid]["ranked"][0]
        require(all(sel[k]==winner[k] for k in ("actions","llm_indices","diagnostic_indices","reference","arbitration_cost","library_ids")),
                "Selection differs from arbitration winner")
        req=requests[rid]["request"]
        require(sel["provider"]==req["provider"],"Selection provider mismatch")
        origin="library" if winner["library_ids"] else "llm_and_diagnostic" if winner["llm_indices"] and winner["diagnostic_indices"] else "llm" if winner["llm_indices"] else "diagnostic"
        require(sel["execution_origin"]==origin,"Execution origin mismatch")
        require(sel["episode"]==requests[rid]["episode"],"Selected proposal episode mismatch")
        actions=parse_reply(json.dumps({"request_id":rid,"actions":sel["actions"]}),req)
        require(allowed_path(req,actions),"Recovery bypassed required robust confirmation")
        path_states(req["state"],request_bound(req),actions)
        outside=not any(x["actions"]==actions for x in req["candidates"])
        require(sel["outside_offered_candidates"] is outside,"Incorrect proposal novelty label")
        # A proposal accepted into the loop must appear as its exact plan.
        planned=[p for p in planner_rows if p["episode"]==sel["episode"] and p["kind"]=="plan"
                 and p["step"]==req["executed_steps"]]
        require(len(planned)==1 and planned[0]["selected"]==actions
                and planned[0]["candidates"][0]==winner["plan"]
                and abs(planned[0]["candidates"][0]["rank_cost"]-sel["rank_cost"])<1e-9,
                "Selected proposal differs from planner trace")
    starts=[r for r in events if r["kind"]=="LLM_CALL_STARTED"]
    replies=[r for r in events if r["kind"]=="LLM_CALL_RESULT"]
    start_ids={r["request_id"] for r in starts}
    reply_ids={r["request_id"] for r in replies}
    require(len(start_ids)==len(starts)==len(replies)==len(reply_ids)
            and start_ids==reply_ids,"Incomplete or repeated automatic call")
    for row in starts:
        rid=row["request_id"]
        require(rid in requests and requests[rid]["request"]["available_skills"],"Call without available skills")
        res=next(r for r in replies if r["request_id"]==rid)
        require(row["episode"]==res["episode"]==requests[rid]["episode"]
                and row["provider"]==res["provider"]==requests[rid]["request"]["provider"] and row["provider"] in ("ollama","openai")
                and row["model"]==res["model"]==cfg["llm_model"],"LLM call provenance mismatch")
        projected=prompt_json(requests[rid]["request"],context)
        for call in (row,res):
            require(call["provider_profile"]==cfg["provider_profile"] and call["candidate_context"]==context
                    and call["prompt_sha256"]==prompt_digest(projected)
                    and call["compact_request_chars"]==len(projected),"Diagnostic prompt provenance mismatch")
        require(type(res["elapsed_ms"]) is int and res["elapsed_ms"]>=0,"Invalid call duration")
        cap=capability_rows.get(rid)
        require(cap is not None,"Missing consultation outcome")
        status=res["status"]
        if status=="parsed":
            require(cap["consultation"]=="parsed" and res["proposals"]==cap["proposals"]
                    and res["new_capability_ideas"]==cap["new_capability_ideas"] and bool(res["proposals"]),
                    "Capability reply differs from model result")
        elif status=="declined":
            require(cap["consultation"]=="declined" and not cap["proposals"] and not cap["expansions"],"Declined response credited")
        else:
            require(status in ("rejected","unavailable") and cap["consultation"]=="failed"
                    and not cap["proposals"] and not cap["expansions"] and not cap["new_capability_ideas"],
                    "Invalid response credited")
        if status!="parsed" and rid in selections:
            require(not selections[rid]["llm_indices"] and selections[rid]["diagnostic_indices"],"Invalid model reply received credit")
    for rid,cap in capability_rows.items():
        q=requests[rid]["request"]
        if q["provider"] in ("ollama","openai"):
            require(rid in reply_ids,"Automatic capability event lacks model result")
        if q["provider"]=="local":
            require(cap["consultation"]=="not_called" and not cap["proposals"] and not cap["new_capability_ideas"] and not cap["expansions"],"Local source fabricated model proposal")
    expected={rid for rid,r in requests.items() if r["request"]["provider"] in ("ollama","openai")
              and any(feasible(b,state_flags(r["request"]["state"])) for b in request_bound(r["request"]))
              and r["request"]["remaining_hard_plans"]>0}
    require(start_ids==expected,"Automatic provider call count mismatch")
    mem_path=Path(mem_override) if mem_override else Path(cfg["memory_file"])
    records=json.loads(mem_path.read_text(encoding="utf-8"))["records"]
    receipts=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT"]
    keys={(r["request_id"],r["step"]) for r in receipts}
    require(len(keys)==len(receipts),"Duplicate assisted action receipt")
    for rid,sel in selections.items():
        done=[r for r in receipts if r["request_id"]==rid]
        require([r["action"] for r in done]==sel["actions"][:len(done)],"Assisted execution differs from proposal")
        for i,r in enumerate(done):
            require(r["step"]==requests[rid]["request"]["executed_steps"]+i+1,"Assisted step chronology mismatch")
    for r in receipts:
        rid=r["request_id"];require(rid in selections and r["episode"]==selections[rid]["episode"],"Orphan assisted execution")
        matches=[a for a in actual if a["episode"]==r["episode"] and a["step"]==r["step"]]
        require(len(matches)==1 and matches[0]["action"]==r["action"],"Assisted action not in executed trace")
        a=matches[0]
        require(bool(a["verified"])==r["verified"] and bool(a["safe_after"])==r["safe_after"],"Assisted outcome mismatch")
        rec=[m for m in records if m.get("assistance_request_id")==rid and m.get("assisted_step")==r["step"]]
        if r["retained_outcome"]:
            require(r["safe_after"] and len(rec)==1,"Missing committed assisted-action outcome")
            require(rec[0]["strategy"]==CATALOG[r["action"]].identity and rec[0]["success"]==int(r["verified"])
                    and rec[0]["assistance_source"]==selections[rid]["provider"],"Stored outcome differs from verification")
        else:require(not rec and not r["safe_after"],"Unsafe or unverified receipt stored unexpectedly")
    replans=[r for r in events if r["kind"]=="ASSIST_REPLAN_REQUIRED"]
    # Check the entire per-episode chain, not only its last request.
    for end in terminal:
        ep=end["episode"]
        reqs=[r["request"] for r in events if r["episode"]==ep and r["kind"]=="NEEDS_ASSISTANCE"]
        ids=[q["request_id"] for q in reqs]
        require(end["request_ids"]==ids and end["assistance_rounds"]==len(ids)<=limit
                and end["request_id"]==(ids[-1] if ids else None),"Assistance round chain mismatch")
        er=[r for r in receipts if r["episode"]==ep]
        require(end["assisted_actions"]==len(er) and end["assisted_verified"]==sum(r["verified"] for r in er),
                "Assistance episode count mismatch")
        for i,q in enumerate(reqs):
            require(q["assist_round"]==i+1 and q["previous_request_id"]==(ids[i-1] if i else None),
                    "Incorrect request linkage")
            if not i:
                require(q["excluded_failed_actions"]==[],"Unexpected first-round exclusion")
                continue
            prev=ids[i-1]
            rps=[r for r in replans if r["episode"]==ep and r["request_id"]==prev]
            require(len(rps)==1,"Replan without one trigger")
            rp=rps[0]
            prev_receipts=[r for r in er if r["request_id"]==prev]
            require(bool(prev_receipts),"Replan without prior execution")
            failed=prev_receipts[-1]
            require(failed["step"]==rp["step"]==q["executed_steps"] and failed["action"]==rp["failed_action"]
                    and failed["safe_after"] and failed["retained_outcome"] and not failed["verified"]
                    and repair_kind(failed["action"],rp["observed_after"])==rp["repair_kind"] and rp["repair_kind"] in ("grasp","perception"),"Replan without eligible safe failure")
            original=next(a for a in actual if a["episode"]==ep and a["step"]==failed["step"])
            require(state_flags(original["after"])==q["state"]==rp["observed_after"]
                    and q["state"]["safe"] and not q["state"]["grasped"],
                    "Replan state differs from observed safe failure")
            require(q["reason"]=="safe_failed_"+rp["repair_kind"]+"_replan"
                    and q["excluded_failed_actions"]==rp["excluded_failed_actions"]==[failed["action"]],
                    "Failed-action exclusion mismatch")
            require(failed["action"] not in {x["name"] for x in q["available_skills"]}
                    and all(failed["action"] not in c["actions"] for c in q["candidates"]),
                    "Failed action reoffered")
            prior=[x for x in q["prior_execution"] if x["step"]==failed["step"]]
            require(len(prior)==1 and prior[0]["action"]==failed["action"] and not prior[0]["verified"]
                    and not prior[0]["unsafe"],"Missing safe failure in replan history")
            if ids[i] in selections:
                require(failed["action"] not in selections[ids[i]]["actions"],"Failed action repeated")
    # A trigger may be followed by a fail-closed exit before the next request
    # (e.g. live safety changed); still require a real eligible safe failure.
    seen_triggers=set()
    for rp in replans:
        key=(rp["episode"],rp["request_id"])
        require(key not in seen_triggers,"Duplicate replan trigger")
        seen_triggers.add(key)
        require(limit==2 and rp["request_id"] in requests and requests[rp["request_id"]]["request"]["assist_round"]==1,
                "Replan exceeds configured budget")
        rr=[r for r in receipts if r["episode"]==key[0] and r["request_id"]==key[1] and r["step"]==rp["step"]]
        require(len(rr)==1 and not rr[0]["verified"] and rr[0]["safe_after"] and rr[0]["retained_outcome"]
                and rr[0]["action"]==rp["failed_action"] and repair_kind(rp["failed_action"],rp["observed_after"])==rp["repair_kind"] and rp["repair_kind"] in ("grasp","perception"),
                "Replan trigger not tied to a safe retained eligible failure")
        original=next(a for a in actual if a["episode"]==rp["episode"] and a["step"]==rp["step"])
        require(state_flags(original["after"])==rp["observed_after"],"Trigger state differs from executed trace")
    retained=[m for m in records if m.get("assistance_request_id") in requests]
    require(len(retained)==sum(r["retained_outcome"] for r in receipts),"Unexpected assisted memory record")
    # Existing 100-record bound may evict old records: this focused single-mission
    # check expects current assisted records to remain present.
    report={"mission_success":bool(trial["success"]),"collisions":trial["collisions_total"],
            "placement_transfers_ok":trial["transfers_ok"],"assistance_requests":len(requests),
            "selected_proposals":len(selections),
            "outside_offered_proposals":sum(s["outside_offered_candidates"] for s in selections.values()),
            "outside_offered_proposals_executed":sum(s["outside_offered_candidates"] and any(r["request_id"]==rid for r in receipts) for rid,s in selections.items()),"assisted_actions":len(receipts),
            "verified_assisted_actions":sum(r["verified"] for r in receipts),
            "assisted_outcomes_committed":len(retained),
            "successful_assisted_outcomes_committed":sum(m["success"] for m in retained),
            "assisted_episode_success":sum(r["result"]=="SUCCESS" and r["assisted_verified"]>0 for r in terminal),
            "outside_offered_episode_success":sum(end["result"]=="SUCCESS" and any(
                s["outside_offered_candidates"] and any(r["request_id"]==rid for r in receipts)
                for rid,s in selections.items() if s["episode"]==end["episode"]) for end in terminal),
            "safe_failed_grasp_replan_triggers":sum(r["repair_kind"]=="grasp" for r in replans),
            "safe_failed_perception_replan_triggers":sum(r["repair_kind"]=="perception" for r in replans),
            "local_requests":sum(r["request"]["provider"]=="local" for r in requests.values()),
            "invalid_llm_local_selections":sum(rid in reply_ids and cap["consultation"]=="failed" and rid in selections for rid,cap in capability_rows.items()),
            "assisted_replan_requests":sum(r["request"]["assist_round"]==2 for r in requests.values()),
            "successful_replanned_episodes":sum(r["result"]=="SUCCESS" and r["assistance_rounds"]==2 for r in terminal),
            "failed_assisted_outcomes_committed":sum(not m["success"] for m in retained),
            "llm_calls":len(replies),"llm_status_counts":dict(Counter(r["status"] for r in replies)),
            "candidate_context":context,"arbitration_mode":mode,
            "raw_llm_capability_proposals":sum(len(r.get("proposals",[])) for r in replies if r["status"]=="parsed"),
            "unimplemented_capability_ideas_logged":sum(len(r["new_capability_ideas"]) for r in capability_rows.values()),
            "diagnostic_intents":sum(len(r["diagnostic_expansions"]) for r in capability_rows.values()),
            "diagnostic_derived_selections":sum(bool(s["diagnostic_indices"]) for s in selections.values()),
            "diagnostic_only_selections":sum(bool(s["diagnostic_indices"]) and not s["llm_indices"] for s in selections.values()),
            "grounded_intents":sum(len(r["expansions"]) for r in capability_rows.values()),
            "library_selections":sum(bool(s["library_ids"]) for s in selections.values()),
            "library_reuse_success":sum(end["result"]=="SUCCESS" and any(
                sel["episode"]==end["episode"] and sel["library_ids"] and
                [r["action"] for r in receipts if r["request_id"]==rid and r["verified"]]==sel["actions"]
                for rid,sel in selections.items()) for end in terminal),
            "completed_alternatives":sum(bool(c["completions"]) for a in arbs.values() for c in a["completion_reports"]),
            "alternatives_requiring_completion":sum(bool(c["completions"]) and len(c["completions"][0])>len(c["raw"]) for a in arbs.values() for c in a["completion_reports"]),
            "intents_with_reordered_completions":sum(bool(c["reordered_completions"]) for a in arbs.values() for c in a["completion_reports"]),
            "reordered_intent_selections":sum(bool(s["llm_indices"]) and any(
                not order_preserved(arbs[rid]["alternatives"][i],s["actions"]) for i in s["llm_indices"])
                for rid,s in selections.items()),
            "llm_derived_selections":sum(bool(s["llm_indices"]) for s in selections.values()),
            "reference_only_selections":sum(s["reference"] and not s["llm_indices"] and not s["diagnostic_indices"] and not s["library_ids"] for s in selections.values()),
            "llm_derived_outside_reference_executed":sum(bool(s["llm_indices"]) and not s["reference"] and any(r["request_id"]==rid for r in receipts) for rid,s in selections.items()),
            "candidate_free_validated_proposals":sum(bool(s["llm_indices"]) and rid in reply_ids for rid,s in selections.items()) if context=="hidden" else 0,
            "candidate_free_proposals_executed":sum(bool(s["llm_indices"]) and any(r["request_id"]==rid for r in receipts) for rid,s in selections.items()) if context=="hidden" else 0,
            "outside_planner_reference_proposals":sum(s["outside_offered_candidates"] for s in selections.values()),
            "outside_planner_reference_proposals_executed":sum(s["outside_offered_candidates"] and any(r["request_id"]==rid for r in receipts) for rid,s in selections.items()),
            "mean_llm_latency_ms":sum(r["elapsed_ms"] for r in replies)/len(replies) if replies else None,
            "persistent_records_total":len(records),"planner":stats,"coordinator":handoff}
    def provenance(rid,sel):
        return [m for m in requests[rid]["request"]["library_matches"]
                if m["skill_id"] in sel["library_ids"] and m["actions"]==sel["actions"]]
    def verified_success(rid,sel):
        done=[r for r in receipts if r["request_id"]==rid]
        return (report["mission_success"] and report["collisions"]==0 and
                [r["action"] for r in done]==sel["actions"] and
                all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done)
                and any(e["episode"]==sel["episode"] and e["result"]=="SUCCESS" for e in terminal))
    selected=[(rid,sel,m) for rid,sel in selections.items() for m in provenance(rid,sel)]
    report.update({"reuse_policy":policy,"family":cfg["family"],"seed":cfg["seed"],"backend":cfg["backend"],
                   "library_sha256":cfg["library_sha256"],
                   "library_no_match_requests":sum(not r["request"]["library_matches"] for r in requests.values()) if registry is not None else 0,
                   "library_reference_overlap":sum(bool(s["library_ids"]) and s["reference"] for s in selections.values()),
                   "cross_seed_library_selections":sum(m["cross_seed"] for _,_,m in selected),
                   "cross_seed_library_success":sum(m["cross_seed"] and verified_success(rid,s) for rid,s,m in selected),
                   "adapted_library_selections":sum(m["adapted"] for _,_,m in selected),
                   "adapted_library_success":sum(m["adapted"] and verified_success(rid,s) for rid,s,m in selected),
                   "functional_library_selections":sum(m["match_type"]=="functional" for _,_,m in selected),
                   "functional_library_success":sum(m["match_type"]=="functional" and verified_success(rid,s) for rid,s,m in selected),
                   "beyond_v16_geometry_success":sum(m.get("v16_geometry_eligible") is False and verified_success(rid,s) for rid,s,m in selected),
                   "fallback_llm_calls":sum(requests[r["request_id"]]["request"]["routing_reason"]!="explicit_provider" for r in replies),
                   "fallback_llm_success":sum(requests[rid]["request"]["routing_reason"]!="explicit_provider" and bool(s["llm_indices"]) and verified_success(rid,s) for rid,s in selections.items()),
                   "diagnostic_derived_success":sum(bool(s["diagnostic_indices"]) and verified_success(rid,s) for rid,s in selections.items()),
                   "diagnostic_only_success":sum(bool(s["diagnostic_indices"]) and not s["llm_indices"] and verified_success(rid,s) for rid,s in selections.items()),
                   "fallback_diagnostic_success":sum(requests[rid]["request"]["routing_reason"]!="explicit_provider" and bool(s["diagnostic_indices"]) and verified_success(rid,s) for rid,s in selections.items()),
                   "failure_reasons":dict(Counter(r.get("reason") for r in events if r["kind"] in ("ASSIST_REJECTED","ASSIST_DECLINED","ASSIST_SUFFIX_REJECTED") and r.get("reason") is not None)),
                   "routing_counts":dict(Counter(r["request"]["routing_reason"] for r in requests.values())),
                   "library_selection_evidence":[{**m,"request_id":rid,"verified_success":verified_success(rid,s)} for rid,s,m in selected]})
    report["request_diagnostics"]=audit_requests(events,cfg["family"])
    report["successful_perception_repairs"]=sum(
        end["result"]=="SUCCESS" and any(rp["episode"]==end["episode"] and rp["repair_kind"]=="perception" for rp in replans)
        for end in terminal)
    report["perception_interventions"]=[r for r in read(root/"interventions.jsonl") if r["action"]=="REACQUIRE_BURST"] if (root/"interventions.jsonl").exists() else []
    report["llm_consultation_policy"]=cfg["consultation_policy"]
    report["diagnostic_stage_counts"]=dict(Counter(r["stage"] for r in report["request_diagnostics"]))
    (root/"summary_v21.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2));return report
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--memory-file",type=Path)
    a=p.parse_args();verify(a.dataset,a.memory_file)
if __name__=="__main__":main()
