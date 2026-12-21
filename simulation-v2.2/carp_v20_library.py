"""Existing V17 retrieval scope; evidence-gated promotion of separately attributed proposals."""
from carp_v17_library import load_registry,lookup,route,digest,POLICIES
import argparse,json
from pathlib import Path

def promote(dataset,registry_path):
    # New discoveries can become source records; transfer results are intentionally
    # not auto-promoted, keeping the holdout library immutable.
    from carp_v17_library import promote as old_promote
    if not (Path(dataset)/"release_v20.json").exists():return old_promote(dataset,registry_path)
    return promote_v20_discovery(dataset,registry_path)

def promote_v20_discovery(dataset,registry_path):
    from verify_v20 import verify
    from carp_v15_library import MAX_RECORDS
    from carp_v145_symbolic import bound_request
    from carp_v14_generation import path_states
    import hashlib, os, tempfile
    root=Path(dataset); registry_path=Path(registry_path)
    cfg=json.loads((root/"release_v20.json").read_text(encoding="utf-8"))
    report=verify(root)
    if not report["mission_success"] or report["collisions"]!=0 or cfg["provider"] not in ("ollama","openai","auto") or cfg["candidate_context"]!="hidden" or not (report["llm_derived_selections"] or report["diagnostic_derived_selections"]):
        raise ValueError("Only verified automatic discovery can be promoted; holdout replay is read-only")
    events=[json.loads(x) for x in (root/"assistance_v20.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reqs={r["request"]["request_id"]:r["request"] for r in events if r["kind"]=="NEEDS_ASSISTANCE"}
    data=load_registry(registry_path) if registry_path.exists() else {"schema":"v15-composites","records":[]}
    evidence={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in (
        "release_v20.json","assistance_v20.jsonl","planner_v09b.jsonl","actions.jsonl","episode_outcomes_v07c.jsonl","coordinator_v11b.jsonl","trials.jsonl")}
    added=[]
    for sel in events:
        if sel["kind"]!="ASSIST_SELECTED" or not (sel["llm_indices"] or sel["diagnostic_indices"]) or sel["provider"] not in ("ollama","openai"):continue
        rid=sel["request_id"];q=reqs[rid]
        done=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in done]!=sel["actions"] or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if not any(r["kind"]=="ASSIST_EPISODE_RESULT" and r["episode"]==sel["episode"] and r["result"]=="SUCCESS" for r in events):continue
        body={"scope":{k:cfg[k] for k in ("family","seed","backend")},"cell":q["cell"],"state":q["state"],"observation":q["observation"],
              "actions":sel["actions"],"contracts":[d for d in q["available_skills"] if d["name"] in sel["actions"]],
              "source":{"version":"2.0","request_id":rid,"origin":"llm_and_diagnostic" if sel["llm_indices"] and sel["diagnostic_indices"] else "llm" if sel["llm_indices"] else "diagnostic","evidence_sha256":evidence}}
        record={"skill_id":"COMPOSITE_"+digest(body)[:24],**body}
        path_states(record["state"],bound_request({"available_skills":record["contracts"]}),record["actions"])
        from carp_v16_library import matches
        comparable=[r for r in data["records"] if r["actions"]==record["actions"]]
        if matches({"records":comparable},q,record["scope"],"similar"):continue
        if not any(r["skill_id"]==record["skill_id"] for r in data["records"]):
            if len(data["records"])>=MAX_RECORDS:raise ValueError("Composite library full")
            data["records"].append(record);added.append(record["skill_id"])
    if not added and not registry_path.exists():raise ValueError("No fully verified discovery path to promote")
    if added:
        registry_path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=registry_path.parent,prefix=".composite-",suffix=".json")
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False)
            load_registry(tmp);os.replace(tmp,registry_path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return {"promoted":added,"library_records":len(data["records"]),"registry":str(registry_path)}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--library",type=Path,required=True)
    a=p.parse_args();print(json.dumps(promote(a.dataset,a.library),indent=2))
