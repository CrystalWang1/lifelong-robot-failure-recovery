"""Join actual action, coordinator and persistent-memory evidence for V1.4."""
import argparse,json
from collections import Counter
from pathlib import Path
from carp_v09a_registry import CATALOG, BoundSkill, state_flags, pairs
from carp_v09b_planner import feasible
from carp_v14_generation import parse_reply, path_states
from summarize_v07a import read,one
from summarize_v09c import audit_dynamic
from summarize_v11a import audit_handoff

def require(ok,msg):
    if not ok:raise ValueError(msg)

def verify(root,mem_override=None):
    cfg=json.loads((root/"release_v14.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="1.4","Not a V1.4 dataset")
    trial=one(root/"trials.jsonl")["metrics"]
    outcomes=read(root/"episode_outcomes_v07c.jsonl");actual=read(root/"actions.jsonl")
    planner_rows=read(root/"planner_v09b.jsonl")
    stats,_,_=audit_dynamic(planner_rows,actual,outcomes)
    handoff=audit_handoff(read(root/"coordinator_v11b.jsonl"),outcomes)
    events=read(root/"assistance_v14.jsonl")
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
    for rid,sel in selections.items():
        req=requests[rid]["request"]
        require(sel["episode"]==requests[rid]["episode"],"Selected proposal episode mismatch")
        actions=parse_reply(json.dumps({"request_id":rid,"actions":sel["actions"]}),req)
        path_states(req["state"],request_bound(req),actions)
        outside=not any(x["actions"]==actions for x in req["candidates"])
        require(sel["outside_offered_candidates"] is outside,"Incorrect proposal novelty label")
        # A proposal accepted into the loop must appear as its exact plan.
        planned=[p for p in planner_rows if p["episode"]==sel["episode"] and p["kind"]=="plan"
                 and p["step"]==req["executed_steps"]]
        require(len(planned)==1 and planned[0]["selected"]==actions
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
                and row["provider"]==res["provider"]==cfg["provider"]==requests[rid]["request"]["provider"]
                and row["model"]==res["model"]==cfg["llm_model"],"LLM call provenance mismatch")
        require(type(res["elapsed_ms"]) is int and res["elapsed_ms"]>=0,"Invalid call duration")
        if res["status"]=="parsed":
            require(parse_reply(json.dumps({"request_id":rid,"actions":res["actions"]}),
                                requests[rid]["request"]),"Empty parsed proposal")
            if rid in selections:
                require(res["actions"]==selections[rid]["actions"]
                        and selections[rid]["provider"]==row["provider"],"Parsed proposal not selected")
            else:
                require(any(r["kind"]=="ASSIST_REJECTED" and r.get("request_id")==rid for r in events),
                        "Parsed but invalid proposal not rejected")
        else:
            require(res["status"] in ("declined","rejected","unavailable") and rid not in selections,
                    "Invalid automatic reply generated selection")
            kind="ASSIST_DECLINED" if res["status"]=="declined" else "ASSIST_REJECTED"
            require(any(r["kind"]==kind and r.get("request_id")==rid for r in events),
                    "Missing fail-closed assistance event")
    if cfg.get("provider") in ("ollama","openai"):
        expected={rid for rid,r in requests.items() if any(feasible(b,state_flags(r["request"]["state"])) for b in request_bound(r["request"]))
                  and r["request"]["remaining_hard_plans"]>0}
        require(start_ids==expected,"Automatic provider call count mismatch")
    else:
        require(not starts,"Automatic call in manual/off mode")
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
            "outside_offered_episode_success":sum(end["result"]=="SUCCESS" and end["assisted_verified"]>0 and end["request_id"] in selections and selections[end["request_id"]]["outside_offered_candidates"] for end in terminal),
            "llm_calls":len(replies),"llm_status_counts":dict(Counter(r["status"] for r in replies)),
            "mean_llm_latency_ms":sum(r["elapsed_ms"] for r in replies)/len(replies) if replies else None,
            "persistent_records_total":len(records),"planner":stats,"coordinator":handoff}
    (root/"summary_v14.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2));return report
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--memory-file",type=Path)
    a=p.parse_args();verify(a.dataset,a.memory_file)
if __name__=="__main__":main()
