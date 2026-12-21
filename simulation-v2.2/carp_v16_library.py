"""Bounded context transfer of verified simulator composites; no motion or writes here."""
import argparse, json, math
from pathlib import Path
from carp_v15_library import load_registry, digest, matches as exact_matches
from carp_v145_symbolic import bound_request
from carp_v146_symbolic import complete
from carp_v14_generation import path_states
from carp_v09a_registry import state_flags

POLICIES=("exact","similar","adaptive")
# Fixed, conservative experimental tolerances; not calibrated safety limits.
LIMITS={"dock_error_m":.025,"dock_yaw_error_rad":.125,"cell_yaw_rad":.15,
        "grasp_yaw_error_rad":.15,"object_displacement_norm":.15,
        "nearest_aabb_gap_norm":.15,"nearest_center_norm":.15,"tcp_grasp_distance_norm":.15}
RELAXED={"visible","reachable","trajectory"}
MAX_PATHS=3

def distance(old,new,old_state,new_state,policy):
    if old.keys()!=new.keys() or not set(LIMITS)<=set(old):
        return None
    if not isinstance(old.get("initial_failure"),str) or not old["initial_failure"]:
        return None
    for k in old:
        if k in LIMITS:continue
        flag=k.removeprefix("state_")
        if k.startswith("state_") and flag in old_state:
            if type(old[k]) is not bool or type(new[k]) is not bool or old[k]!=old_state[flag] or new[k]!=new_state[flag]:
                return None
            if policy=="adaptive" and flag in RELAXED:continue
        if type(old[k])!=type(new[k]) or old[k]!=new[k]:return None
    ds={}
    for k,limit in LIMITS.items():
        a,b=old[k],new[k]
        if type(a) not in (int,float) or type(b) not in (int,float) or not math.isfinite(a) or not math.isfinite(b):
            return None
        d=abs(a-b)/limit
        if d>1:return None
        ds[k]=d
    rms=math.sqrt(sum(x*x for x in ds.values())/len(ds))
    return (rms,ds) if rms<=.65 else None

def matches(data,req,scope,policy="exact"):
    if policy not in POLICIES:raise ValueError("Unknown reuse policy")
    live=state_flags(req["state"])
    if not live["safe"] or live["grasped"] or req.get("remaining_hard_plans",0)<=0:return []
    bound=bound_request(req)
    names={s["name"]:s for s in req["available_skills"]}
    exact_ids={r["skill_id"] for r in data["records"] if exact_matches({"records":[r]},req,scope)}
    out=[]
    for r in data["records"]:
        src=r["scope"]; old=state_flags(r["state"])
        if any(src[k]!=scope[k] for k in ("family","backend")) or r["cell"]!=req["cell"]:continue
        if not old["safe"] or old["grasped"] or old["viewpoint"]!=live["viewpoint"]:continue
        if r["skill_id"] in exact_ids:
            candidates=[r["actions"]]; ds={}; rms=0.; match_type="exact"
        elif policy=="exact":continue
        else:
            if any(old[k]!=live[k] for k in old if policy!="adaptive" or k not in RELAXED):continue
            d=distance(r["observation"],req["observation"],old,live,policy)
            if d is None:continue
            rms,ds=d; match_type="similar"
            # All source contracts must remain exactly installed and offered.
            # Never substitute a different grasp or relax a contract.
            if any(names.get(c["name"])!=c for c in r["contracts"]):continue
            if set(r["actions"]) & set(req.get("excluded_failed_actions",[])):continue
            try:
                path_states(live,bound,r["actions"])
                candidates=[r["actions"]]
            except ValueError:
                if policy!="adaptive":continue
                try:candidates=complete(req,r["actions"])
                except (ValueError,KeyError,TypeError):continue
        for path in candidates:
            if len(path)>min(req["max_sequence_length"],req["remaining_hard_steps"]):continue
            if not set(r["actions"])<=set(path) or path[-1]!=r["actions"][-1]:continue
            try:path_states(live,bound,path)
            except ValueError:continue
            out.append({"skill_id":r["skill_id"],"actions":path,"source_actions":r["actions"],
                        "source_seed":src["seed"],"cross_seed":src["seed"]!=scope["seed"],
                        "match_type":match_type,"distance_rms":rms,"normalized_deltas":ds,
                        "state_changes":sorted(k for k in old if old[k]!=live[k]),"adapted":path!=r["actions"]})
    # Prefer exact evidence, then unchanged path, then nearest eligible source.
    # Select at most three distinct paths; the live planner ranks them afresh.
    out.sort(key=lambda m:(m["match_type"]!="exact",m["adapted"],m["distance_rms"],len(m["actions"]),m["skill_id"],m["actions"]))
    unique={}
    for m in out:unique.setdefault(tuple(m["actions"]),m)
    return list(unique.values())[:MAX_PATHS]

def promote(dataset,registry_path):
    # New discoveries can become source records; transfer results are intentionally
    # not auto-promoted, keeping the holdout library immutable.
    from carp_v15_library import promote as old_promote
    if not (Path(dataset)/"release_v16.json").exists():return old_promote(dataset,registry_path)
    return promote_v16_discovery(dataset,registry_path)

def promote_v16_discovery(dataset,registry_path):
    from verify_v16 import verify
    from carp_v15_library import MAX_RECORDS
    import hashlib, os, tempfile
    root=Path(dataset); registry_path=Path(registry_path)
    cfg=json.loads((root/"release_v16.json").read_text(encoding="utf-8"))
    report=verify(root)
    if not report["mission_success"] or report["collisions"]!=0 or cfg["provider"] not in ("ollama","openai") or cfg["candidate_context"]!="hidden":
        raise ValueError("Only verified automatic discovery can be promoted; holdout replay is read-only")
    events=[json.loads(x) for x in (root/"assistance_v16.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reqs={r["request"]["request_id"]:r["request"] for r in events if r["kind"]=="NEEDS_ASSISTANCE"}
    data=load_registry(registry_path) if registry_path.exists() else {"schema":"v15-composites","records":[]}
    evidence={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in (
        "release_v16.json","assistance_v16.jsonl","planner_v09b.jsonl","actions.jsonl","episode_outcomes_v07c.jsonl","coordinator_v11b.jsonl","trials.jsonl")}
    added=[]
    for sel in events:
        if sel["kind"]!="ASSIST_SELECTED" or not sel["llm_indices"]:continue
        rid=sel["request_id"];q=reqs[rid]
        done=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in done]!=sel["actions"] or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if not any(r["kind"]=="ASSIST_EPISODE_RESULT" and r["episode"]==sel["episode"] and r["result"]=="SUCCESS" for r in events):continue
        body={"scope":{k:cfg[k] for k in ("family","seed","backend")},"cell":q["cell"],"state":q["state"],"observation":q["observation"],
              "actions":sel["actions"],"contracts":[d for d in q["available_skills"] if d["name"] in sel["actions"]],
              "source":{"version":"1.6","request_id":rid,"evidence_sha256":evidence}}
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
