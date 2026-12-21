"""Robot-independent capability language and bounded resolution to live skills.
New ideas are logged only; no generated code, parameters or motion.
"""
import json
from itertools import product
from carp_v146_symbolic import parse_alternatives, rank as rank_intents, bound_request
from carp_v14_generation import path_states, MAX_DEPTH
from carp_v145_symbolic import geometry
from summarize_v09c import validate_ranked

MECHANISMS={
 "NOMINAL_GRASP":(("RETRY_GRASP",),"Retry using nominal grasp orientation"),
 "ALIGN_GRASP_ORIENTATION":(("RETRY_GRASP_YAW_ALIGNED",),"Align gripper with measured object yaw"),
 "INCREASE_APPROACH_CLEARANCE":(("RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER"),"Increase approach clearance; nominal orientation unchanged"),
}
SUPPORTS={
 "CORRECT_BASE_ALIGNMENT":(("REDOCK_BASE",),"Correct docking pose"),
 "REFRESH_TARGET_POSITION":(("REACQUIRE_OBJECT","REACQUIRE_BURST"),"Obtain a fresh target position"),
 "ROBUST_TARGET_POSITION":(("REACQUIRE_BURST",),"Use consensus of repeated target measurements"),
}
HYPOTHESES=("orientation_mismatch","base_pose_error","target_localization","approach_clearance","unknown")
MAX_EXPANSIONS=12

def available(req,table):
    names={s["name"] for s in req["available_skills"]}
    return {k:tuple(n for n in v[0] if n in names) for k,v in table.items() if names.intersection(v[0])}

def _unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("Duplicate field")
        out[k]=v
    return out

def parse_capabilities(reply,req):
    if not isinstance(reply,str) or len(reply)>4096:raise ValueError("Expected bounded JSON")
    obj=json.loads(reply,object_pairs_hook=_unique)
    if not isinstance(obj,dict) or set(obj)!={"request_id","proposals","new_capability_ideas"} or obj["request_id"]!=req["request_id"]:
        raise ValueError("Invalid capability reply")
    ps=obj["proposals"]; ideas=obj["new_capability_ideas"]
    if not isinstance(ps,list) or len(ps)>3 or not isinstance(ideas,list) or len(ideas)>2:
        raise ValueError("Proposal budget exceeded")
    if any(type(x) is not str or not x.strip() or len(x)>120 for x in ideas):raise ValueError("Invalid idea")
    m=available(req,MECHANISMS); s=available(req,SUPPORTS); seen=set()
    for p in ps:
        if not isinstance(p,dict) or set(p)!={"hypothesis","mechanism","supports"}:raise ValueError("Invalid proposal fields")
        if type(p["hypothesis"]) is not str or p["hypothesis"] not in HYPOTHESES or type(p["mechanism"]) is not str or p["mechanism"] not in m:
            raise ValueError("Unsupported capability or hypothesis")
        ss=p["supports"]
        if not isinstance(ss,list) or len(ss)>2 or any(type(x) is not str or x not in s for x in ss) or len(set(ss))!=len(ss):
            raise ValueError("Invalid support capabilities")
        key=(p["mechanism"],frozenset(ss))
        if key in seen:raise ValueError("Duplicate capability proposal")
        seen.add(key)
    return ps,ideas

def expand(req,proposals):
    """Resolve capability choices against real live offers, not hypothetical skills."""
    m=available(req,MECHANISMS);s=available(req,SUPPORTS); rows={}
    for i,p in enumerate(proposals):
        for combination in product(*[s[k] for k in p["supports"]],m[p["mechanism"]]):
            # Overlapping support capabilities may resolve to the same installed skill.
            intent=list(dict.fromkeys(combination))
            if len(intent)>min(MAX_DEPTH,req["max_sequence_length"],req["remaining_hard_steps"]):continue
            key=frozenset(intent)
            if key not in rows:rows[key]={"actions":intent,"capability_indices":[]}
            if i not in rows[key]["capability_indices"]:rows[key]["capability_indices"].append(i)
            if len(rows)>MAX_EXPANSIONS:raise ValueError("Expansion budget exceeded")
    return list(rows.values())

def parse_expanded(reply,req):
    obj=json.loads(reply,object_pairs_hook=_unique)
    if set(obj)!={"request_id","alternatives"} or obj["request_id"]!=req["request_id"] or not isinstance(obj["alternatives"],list) or len(obj["alternatives"])>MAX_EXPANSIONS:
        raise ValueError("Invalid expanded intents")
    seen=set()
    for a in obj["alternatives"]:
        parse_alternatives(json.dumps({"request_id":req["request_id"],"alternatives":[a]}),req)
        key=tuple(a) if req["provider"]=="library" else frozenset(a)
        if key in seen:raise ValueError("Duplicate expanded intent")
        seen.add(key)
    return obj["alternatives"]

def rank(req,alternatives,score):
    if req["provider"]!="library":
        result=rank_intents(req,alternatives,score)
        for r in result["ranked"]:r["library_ids"]=[]
        return result
    # Reuse EXACT validated stored path, not an unordered intent/recompilation.
    rows=[]
    for i,path in enumerate(alternatives):
        ids=[r["skill_id"] for r in req["library_matches"] if r["actions"]==path]
        if not ids:raise ValueError("Unknown library path")
        expected=path_states(req["state"],bound_request(req),path)
        plan=score(path)
        validate_ranked({"candidates":[plan],"selected":path})
        if [x[2] for x in expected]!=[x["predicted_after"] for x in plan["steps"]]:raise ValueError("Invalid score projection")
        g=geometry(req,path)
        rows.append({"actions":path,"llm_indices":[],"reference":any(c["actions"]==path for c in req["candidates"]),
                     "library_ids":ids,"plan":plan,"geometry":g,"arbitration_cost":plan["rank_cost"]+g["penalty"]})
    rows.sort(key=lambda r:(r["arbitration_cost"],len(r["actions"]),r["actions"]))
    return {"alternatives":alternatives,"completion_reports":[],"ranked":rows}
