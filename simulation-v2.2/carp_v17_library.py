"""Functional retrieval: same failure/task/scope and live symbolic contracts.
Geometry is ranking evidence, not a clearance certificate. Simulation only.
"""
import argparse, json, math
from pathlib import Path
from carp_v16_library import (load_registry,digest,matches as legacy_matches,
    POLICIES as LEGACY_POLICIES,LIMITS,RELAXED,MAX_PATHS)
from carp_v145_symbolic import bound_request
from carp_v146_symbolic import complete
from carp_v14_generation import path_states
from carp_v09a_registry import state_flags,CATALOG
from carp_v15_capabilities import MECHANISMS

POLICIES=(*LEGACY_POLICIES,"functional")
DISTANCE_WEIGHT=.05
FAILURES={"grasp","perception","motion","planning","navigation","collision"}

def geometry_evidence(old,new,old_state,live):
    if old.keys()!=new.keys() or not set(LIMITS)<=set(old):return None
    if old.get("initial_failure") not in FAILURES or new.get("initial_failure")!=old["initial_failure"]:return None
    for k in old:
        if k in LIMITS:continue
        flag=k.removeprefix("state_")
        if k.startswith("state_") and flag in old_state:
            if type(old[k]) is not bool or type(new[k]) is not bool or old[k]!=old_state[flag] or new[k]!=live[flag]:return None
            if flag in RELAXED:continue
        if type(old[k])!=type(new[k]) or old[k]!=new[k]:return None
    ds={}
    for k,limit in LIMITS.items():
        a,b=old[k],new[k]
        if type(a) not in (int,float) or type(b) not in (int,float) or not math.isfinite(a) or not math.isfinite(b):return None
        d=abs(a-b)/limit
        if not math.isfinite(d):return None
        ds[k]=d
    rms=math.hypot(*ds.values())/math.sqrt(len(ds))
    if not math.isfinite(rms):return None
    return rms,ds

def lookup(data,req,scope,policy):
    """Return deterministic eligible paths and source-level retrieval report."""
    if policy not in POLICIES:raise ValueError("Unknown reuse policy")
    if policy!="functional":
        rows=legacy_matches(data,req,scope,policy)
        return rows,[{"skill_id":r["skill_id"],"status":"selected_for_ranking" if any(m["skill_id"]==r["skill_id"] for m in rows) else "not_retrieved_by_legacy_policy"} for r in data["records"]]
    live=state_flags(req["state"])
    bound=bound_request(req)
    names={s["name"]:s for s in req["available_skills"]}
    out=[];audit=[]
    for r in data["records"]:
        note={"skill_id":r["skill_id"],"status":"rejected"}
        audit.append(note)
        def reject(reason):note["reason"]=reason
        src=r["scope"];old=state_flags(r["state"])
        if not live["safe"] or live["grasped"] or not old["safe"] or old["grasped"] or req["remaining_hard_plans"]<=0:
            reject("unsafe_or_terminal_or_no_budget");continue
        if any(src[k]!=scope[k] for k in ("family","backend")) or r["cell"]!=req["cell"]:
            reject("task_scope_mismatch");continue
        if old["viewpoint"]!=live["viewpoint"]:
            reject("viewpoint_mismatch");continue
        if r["observation"].get("initial_failure")!=req["observation"].get("initial_failure"):
            reject("failure_mismatch");continue
        d=geometry_evidence(r["observation"],req["observation"],old,live)
        if d is None:reject("missing_or_invalid_or_incompatible_observation");continue
        rms,ds=d
        note.update(distance_rms=rms,normalized_deltas=ds,exceeded_v16_limits=sorted(k for k,v in ds.items() if v>1),v16_geometry_eligible=(max(ds.values())<=1 and rms<=.65))
        path=r["actions"]
        mechanism=next((k for k,v in MECHANISMS.items() if path[-1] in v[0]),None)
        if mechanism is None or sum(CATALOG[n].group=="grasp" for n in path)!=1:
            reject("unsupported_goal_mechanism");continue
        if set(path)&set(req.get("excluded_failed_actions",[])):
            reject("previously_failed_action");continue
        if any(names.get(c["name"])!=c for c in r["contracts"]):
            reject("source_contract_not_live");continue
        try:
            path_states(live,bound,path)
            candidates=[path]
        except ValueError:
            try:candidates=complete(req,path)
            except (ValueError,KeyError,TypeError):candidates=[]
        count=0
        for p in candidates:
            if len(p)>min(req["max_sequence_length"],req["remaining_hard_steps"]):continue
            if not set(path)<=set(p) or p[-1]!=path[-1]:continue
            try:path_states(live,bound,p)
            except ValueError:continue
            out.append({"skill_id":r["skill_id"],"actions":p,"source_actions":path,"source_seed":src["seed"],
                        "cross_seed":src["seed"]!=scope["seed"],"match_type":"functional","mechanism":mechanism,
                        "distance_rms":rms,"normalized_deltas":ds,
                        "exceeded_v16_limits":note["exceeded_v16_limits"],"v16_geometry_eligible":note["v16_geometry_eligible"],
                        "similarity_penalty":DISTANCE_WEIGHT*(rms/(1+rms)),
                        "state_changes":sorted(k for k in old if old[k]!=live[k]),"adapted":p!=path})
            count+=1
        if count:note.update(status="eligible",candidate_count=count,mechanism=mechanism)
        else:reject("no_bounded_live_completion")
    out.sort(key=lambda m:(m["distance_rms"],m["adapted"],len(m["actions"]),m["skill_id"],m["actions"]))
    unique={}
    for m in out:unique.setdefault(tuple(m["actions"]),m)
    chosen=list(unique.values())[:MAX_PATHS]
    for note in audit:
        if note["status"]=="eligible":
            note["status"]="selected_for_ranking" if any(m["skill_id"]==note["skill_id"] for m in chosen) else "deduplicated_or_budget"
    return chosen,audit

def route(config,req):
    """One source per request; bounded round two auto uses fresh LLM reasoning."""
    mode=config["provider"]
    if mode!="auto":return mode,"explicit_provider"
    if req["assist_round"]==2:return config["fallback_provider"],"safe_failed_grasp_replan"
    if req["library_matches"]:return "library","eligible_learned_capability"
    return config["fallback_provider"],"no_eligible_learned_capability"

def promote(dataset,registry_path):
    # New discoveries can become source records; transfer results are intentionally
    # not auto-promoted, keeping the holdout library immutable.
    from carp_v16_library import promote as old_promote
    if not (Path(dataset)/"release_v17.json").exists():return old_promote(dataset,registry_path)
    return promote_v17_discovery(dataset,registry_path)

def promote_v17_discovery(dataset,registry_path):
    from verify_v17 import verify
    from carp_v15_library import MAX_RECORDS
    import hashlib, os, tempfile
    root=Path(dataset); registry_path=Path(registry_path)
    cfg=json.loads((root/"release_v17.json").read_text(encoding="utf-8"))
    report=verify(root)
    if not report["mission_success"] or report["collisions"]!=0 or cfg["provider"] not in ("ollama","openai","auto") or cfg["candidate_context"]!="hidden" or not report["llm_derived_selections"]:
        raise ValueError("Only verified automatic discovery can be promoted; holdout replay is read-only")
    events=[json.loads(x) for x in (root/"assistance_v17.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reqs={r["request"]["request_id"]:r["request"] for r in events if r["kind"]=="NEEDS_ASSISTANCE"}
    data=load_registry(registry_path) if registry_path.exists() else {"schema":"v15-composites","records":[]}
    evidence={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in (
        "release_v17.json","assistance_v17.jsonl","planner_v09b.jsonl","actions.jsonl","episode_outcomes_v07c.jsonl","coordinator_v11b.jsonl","trials.jsonl")}
    added=[]
    for sel in events:
        if sel["kind"]!="ASSIST_SELECTED" or not sel["llm_indices"] or sel["provider"] not in ("ollama","openai"):continue
        rid=sel["request_id"];q=reqs[rid]
        done=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in done]!=sel["actions"] or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if not any(r["kind"]=="ASSIST_EPISODE_RESULT" and r["episode"]==sel["episode"] and r["result"]=="SUCCESS" for r in events):continue
        body={"scope":{k:cfg[k] for k in ("family","seed","backend")},"cell":q["cell"],"state":q["state"],"observation":q["observation"],
              "actions":sel["actions"],"contracts":[d for d in q["available_skills"] if d["name"] in sel["actions"]],
              "source":{"version":"1.7","request_id":rid,"evidence_sha256":evidence}}
        record={"skill_id":"COMPOSITE_"+digest(body)[:24],**body}
        path_states(record["state"],bound_request({"available_skills":record["contracts"]}),record["actions"])
        if not any(r["skill_id"]==record["skill_id"] for r in data["records"]):
            if len(data["records"])>=MAX_RECORDS:raise ValueError("Composite library full")
            data["records"].append(record);added.append(record["skill_id"])
    if not added and not registry_path.exists():raise ValueError("No fully verified LLM-derived path to promote")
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
