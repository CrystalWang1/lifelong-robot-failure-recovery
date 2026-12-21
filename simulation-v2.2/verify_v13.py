"""Join actual action, coordinator and persistent-memory evidence for V1.3."""
import argparse,json
from collections import Counter
from pathlib import Path
from carp_v09a_registry import CATALOG
from summarize_v07a import read,one
from summarize_v09c import audit_dynamic
from summarize_v11a import audit_handoff

def require(ok,msg):
    if not ok:raise ValueError(msg)

def verify(root,mem_override=None):
    cfg=json.loads((root/"release_v13.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="1.3","Not a V1.3 dataset")
    trial=one(root/"trials.jsonl")["metrics"]
    outcomes=read(root/"episode_outcomes_v07c.jsonl");actual=read(root/"actions.jsonl")
    stats,_,_=audit_dynamic(read(root/"planner_v09b.jsonl"),actual,outcomes)
    handoff=audit_handoff(read(root/"coordinator_v11b.jsonl"),outcomes)
    events=read(root/"assistance_v13.jsonl")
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
    for rid,sel in selections.items():
        req=requests[rid]["request"]
        require(sel["episode"]==requests[rid]["episode"] and 1<=sel["candidate"]<=len(req["candidates"]),"Unknown selected candidate")
        require(sel["actions"]==req["candidates"][sel["candidate"]-1]["actions"],"Selected plan not in request")
    starts=[r for r in events if r["kind"]=="LLM_CALL_STARTED"]
    replies=[r for r in events if r["kind"]=="LLM_CALL_RESULT"]
    start_ids={r["request_id"] for r in starts}
    reply_ids={r["request_id"] for r in replies}
    require(len(start_ids)==len(starts)==len(replies)==len(reply_ids)
            and start_ids==reply_ids,"Incomplete or repeated automatic call")
    for row in starts:
        rid=row["request_id"]
        require(rid in requests and requests[rid]["request"]["candidates"],"Call without offered candidates")
        res=next(r for r in replies if r["request_id"]==rid)
        require(row["episode"]==res["episode"]==requests[rid]["episode"]
                and row["provider"]==res["provider"]==cfg["provider"]==requests[rid]["request"]["provider"]
                and row["model"]==res["model"]==cfg["llm_model"],"LLM call provenance mismatch")
        require(type(res["elapsed_ms"]) is int and res["elapsed_ms"]>=0,"Invalid call duration")
        if res["status"]=="accepted":
            require(rid in selections and type(res["candidate"]) is int
                    and res["candidate"]==selections[rid]["candidate"]
                    and selections[rid]["provider"]==row["provider"],"Accepted response not selected")
        else:
            require(res["status"] in ("declined","rejected","unavailable") and rid not in selections,
                    "Invalid automatic reply generated selection")
            kind="ASSIST_DECLINED" if res["status"]=="declined" else "ASSIST_REJECTED"
            require(any(r["kind"]==kind and r.get("request_id")==rid for r in events),
                    "Missing fail-closed assistance event")
    if cfg.get("provider") in ("ollama","openai"):
        expected={rid for rid,r in requests.items() if r["request"]["candidates"]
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
            "selected_proposals":len(selections),"assisted_actions":len(receipts),
            "verified_assisted_actions":sum(r["verified"] for r in receipts),
            "assisted_outcomes_committed":len(retained),
            "successful_assisted_outcomes_committed":sum(m["success"] for m in retained),
            "assisted_episode_success":sum(r["result"]=="SUCCESS" and r["assisted_verified"]>0 for r in terminal),
            "llm_calls":len(replies),"llm_status_counts":dict(Counter(r["status"] for r in replies)),
            "mean_llm_latency_ms":sum(r["elapsed_ms"] for r in replies)/len(replies) if replies else None,
            "persistent_records_total":len(records),"planner":stats,"coordinator":handoff}
    (root/"summary_v13.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2));return report
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--memory-file",type=Path)
    a=p.parse_args();verify(a.dataset,a.memory_file)
if __name__=="__main__":main()
