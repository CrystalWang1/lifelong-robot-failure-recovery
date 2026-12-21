"""Read-only diagnosis of existing V17/V20 logs, including V19 perception failures."""
import argparse,json
from pathlib import Path
from summarize_v07a import read
from carp_v20_diagnostics import diagnose

def audit_requests(events,family):
    result=[]
    for e in events:
        if e["kind"]!="NEEDS_ASSISTANCE":continue
        q=e["request"];rid=q["request_id"];ep=e["episode"]
        rr=[r for r in events if r.get("request_id")==rid]
        end=next((r for r in events if r["kind"]=="ASSIST_EPISODE_RESULT" and r["episode"]==ep),{})
        def first(k):return next((r for r in rr if r["kind"]==k),{})
        llm=first("LLM_CALL_RESULT");caps=first("ASSIST_CAPABILITIES");arb=first("ASSIST_ARBITRATION");sel=first("ASSIST_SELECTED")
        receipts=[r for r in rr if r["kind"]=="ASSIST_ACTION_RESULT"]
        rejected=next((r for r in rr if r["kind"] in ("ASSIST_REJECTED","ASSIST_DECLINED","ASSIST_SUFFIX_REJECTED")),{})
        if receipts and any(not r["verified"] or not r["safe_after"] for r in receipts):stage="execution_or_verification_failure"
        elif sel:
            stage="selected_path_verified" if [r["action"] for r in receipts]==sel["actions"] and all(r["verified"] and r["safe_after"] for r in receipts) else "selected_path_incomplete"
        elif llm.get("status")=="unavailable":stage="provider_unavailable"
        elif llm.get("status")=="rejected":stage="provider_response_rejected"
        elif llm.get("status")=="declined" or rejected.get("kind")=="ASSIST_DECLINED":stage="declined"
        elif caps and not caps.get("expansions"):stage="no_grounded_intent"
        elif arb and not arb.get("ranked"):stage="no_completable_candidate"
        else:stage="no_selection_other_or_unclassified"
        # Reconstruct only from recorded request. Scenario is explicitly a profile, not causal evidence.
        annotated={**q,"scenario_profile":family}
        result.append({"request_id":rid,"episode":ep,"provider":q["provider"],"diagnosis":diagnose(annotated),
                       "stage":stage,"llm_status":llm.get("status"),"llm_reason":llm.get("reason"),
                       "llm_proposals":caps.get("proposals",[]),"diagnostic_additions":caps.get("diagnostic_expansions",[]),
                       "available_capabilities":sorted(s["name"] for s in q["available_skills"]),
                       "ranked_count":len(arb.get("ranked",[])),"selected_actions":sel.get("actions",[]),
                       "action_results":[{k:r[k] for k in ("action","verified","safe_after")} for r in receipts],
                       "rejection_reason":rejected.get("reason"),"episode_result":end.get("result"),
                       "episode_terminal_reason":end.get("reason")})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("experiment",type=Path)
    p.add_argument("--family",default="perception",choices=("yaw","dock","perception","all"))
    p.add_argument("--output",type=Path,help="Optional new JSON file; will not overwrite.")
    a=p.parse_args();rows=[]
    for d in sorted(a.experiment.iterdir()):
        if not d.is_dir():continue
        cfgfile=next((d/n for n in ("release_v20.json","release_v17.json") if (d/n).is_file()),None)
        if cfgfile is None:continue
        cfg=json.loads(cfgfile.read_text(encoding="utf-8"))
        if a.family!="all" and cfg["family"]!=a.family:continue
        version="20" if cfg["version"]=="2.0" else "17"
        rows.append({"dataset":d.name,"family":cfg["family"],"seed":cfg["seed"],
                     "requests":audit_requests(read(d/f"assistance_v{version}.jsonl"),cfg["family"])})
    if not rows:p.error("No matching datasets")
    output=json.dumps(rows,indent=2,allow_nan=False)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:f.write(output+"\n")
    print(output)
if __name__=="__main__":main()
