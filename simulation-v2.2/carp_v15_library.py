"""Simulation composite library: explicit offline evidence-gated promotion.
No automatic actuator permissions or writes during replay.
"""
import argparse, hashlib, json, math, os, tempfile
from pathlib import Path
from carp_v145_symbolic import bound_request
from carp_v14_generation import path_states
from carp_v09a_registry import state_flags

MAX_RECORDS=100
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def load_registry(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data,dict) or set(data)!={"schema","records"} or data["schema"]!="v15-composites" or not isinstance(data["records"],list) or len(data["records"])>MAX_RECORDS:
        raise ValueError("Invalid composite library")
    seen=set()
    for r in data["records"]:
        body={k:v for k,v in r.items() if k!="skill_id"}
        if r["skill_id"]!="COMPOSITE_"+digest(body)[:24] or r["skill_id"] in seen or r["scope"]["backend"] not in ("pybullet","stub"):
            raise ValueError("Invalid registry identity")
        seen.add(r["skill_id"])
        path_states(r["state"],bound_request({"available_skills":r["contracts"]}),r["actions"])
    return data

def matches(data,req,scope):
    names={s["name"]:s for s in req["available_skills"]}
    out=[]
    for r in data["records"]:
        if r["scope"]!=scope or r["cell"]!=req["cell"] or r["state"]!=req["state"]:continue
        # Conservative same-scenario/seed replay; finite observed values only.
        old=r["observation"]; new=req["observation"]
        if old.keys()!=new.keys():continue
        def equal(k):
            a,b=old[k],new[k]
            if type(a) in (int,float) and type(b) in (int,float):
                return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=0.,abs_tol=1e-4)
            return type(a)==type(b) and a==b
        if not all(equal(k) for k in old):continue
        if len(r["actions"])>min(req["max_sequence_length"],req["remaining_hard_steps"]):continue
        if any(names.get(d["name"])!=d for d in r["contracts"]):continue
        if set(r["actions"]) & set(req.get("excluded_failed_actions",[])):continue
        try:path_states(req["state"],bound_request(req),r["actions"])
        except ValueError:continue
        out.append({"skill_id":r["skill_id"],"actions":r["actions"]})
    # Dedup paths, retain up to three exact macros sorted by immutable identity.
    return sorted(out,key=lambda r:r["skill_id"])[:3]

def promote(dataset, registry_path):
    root=Path(dataset); registry_path=Path(registry_path)
    if (root/"release_v15.json").exists():
        from verify_v15 import verify
        version="15"
    else:
        from verify_v146 import verify
        version="146"
    cfg=json.loads((root/f"release_v{version}.json").read_text(encoding="utf-8"))
    result=verify(root)
    if not result["mission_success"] or result["collisions"]!=0 or cfg["provider"] not in ("ollama","openai") or cfg["candidate_context"]!="hidden":
        raise ValueError("Promotion requires successful collision-free automatic candidate-free discovery")
    def lines(name):return [json.loads(x) for x in (root/name).read_text(encoding="utf-8").splitlines() if x.strip()]
    events=lines(f"assistance_v{version}.jsonl")
    reqs={r["request"]["request_id"]:r["request"] for r in events if r["kind"]=="NEEDS_ASSISTANCE"}
    data=load_registry(registry_path) if registry_path.exists() else {"schema":"v15-composites","records":[]}
    added=[]
    evidence={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in [
        f"release_v{version}.json",f"assistance_v{version}.jsonl","planner_v09b.jsonl","actions.jsonl","episode_outcomes_v07c.jsonl","coordinator_v11b.jsonl","trials.jsonl"]}
    for sel in events:
        if sel["kind"]!="ASSIST_SELECTED" or not sel["llm_indices"]:continue
        rid=sel["request_id"]; q=reqs[rid]
        done=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in done]!=sel["actions"] or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if not any(r["kind"]=="ASSIST_EPISODE_RESULT" and r["episode"]==sel["episode"] and r["result"]=="SUCCESS" for r in events):continue
        body={"scope":{k:cfg[k] for k in ("family","seed","backend")},"cell":q["cell"],"state":q["state"],"observation":q["observation"],
              "actions":sel["actions"],"contracts":[d for d in q["available_skills"] if d["name"] in sel["actions"]],
              "source":{"version":cfg["version"],"request_id":rid,"evidence_sha256":evidence}}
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
            load_registry(tmp)
            os.replace(tmp,registry_path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return {"promoted":added,"library_records":len(data["records"]),"registry":str(registry_path)}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("--library",type=Path,required=True)
    a=p.parse_args();print(json.dumps(promote(a.dataset,a.library),indent=2))
