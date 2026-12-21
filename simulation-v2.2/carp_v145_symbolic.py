"""Simulation-only bounded completion and transparent arbitration. No motion."""
import json, math
from carp_v09a_registry import CATALOG, BoundSkill, pairs, state_flags
from carp_v09b_planner import feasible
from carp_v14_generation import MAX_DEPTH, parse_reply, path_states
from summarize_v09c import validate_ranked

MAX_ALTERNATIVES=3
MAX_NODES=4096
MAX_INSERTIONS=3

def bound_request(req):
    out=[]
    for d in req["available_skills"]:
        c=CATALOG[d["name"]]
        b=BoundSkill(c,pairs(d["effective_preconditions"]))
        if b.preconditions not in (c.preconditions,*c.alternative_preconditions) or b.describe()!=d:
            raise ValueError("Invalid registered contract")
        out.append(b)
    if len({x.name for x in out})!=len(out):
        raise ValueError("Duplicate contract")
    if set(req.get("excluded_failed_actions",[])) & {x.name for x in out}:
        raise ValueError("Excluded action offered")
    return out

def parse_alternatives(reply,req):
    if not isinstance(reply,str) or len(reply)>4096:raise ValueError("Expected bounded JSON")
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError("Duplicate key")
            out[k]=v
        return out
    obj=json.loads(reply,object_pairs_hook=unique)
    if not isinstance(obj,dict) or set(obj)!={"request_id","alternatives"} or obj["request_id"]!=req["request_id"]:
        raise ValueError("Invalid request binding or reply fields")
    alts=obj["alternatives"]
    if not isinstance(alts,list) or len(alts)>MAX_ALTERNATIVES:raise ValueError("Alternative budget")
    seen=set()
    for a in alts:
        path=parse_reply(json.dumps({"request_id":req["request_id"],"actions":a}),req)
        if not path or len(path)>req["max_sequence_length"] or tuple(path) in seen:
            raise ValueError("Empty, duplicate or over-budget alternative")
        seen.add(tuple(path))
    return alts

def complete(req,raw):
    """Preserve order and every proposed action; insert only non-grasp prerequisites
    before a currently blocked action. Return all minimum-insertion completions.
    Explicit grasp intent required. No repair of unknown/duplicate/unsafe actions.
    """
    raw=parse_alternatives(json.dumps({"request_id":req["request_id"],"alternatives":[raw]}),req)[0]
    bound=bound_request(req); by={b.name:b for b in bound}; start=state_flags(req["state"])
    if not start["safe"] or start["grasped"] or CATALOG[raw[-1]].group!="grasp" or any(CATALOG[n].group=="grasp" for n in raw[:-1]):
        return []
    cap=min(MAX_DEPTH,req["max_sequence_length"],req["remaining_hard_steps"])
    found=[];nodes=0
    def visit(s,i,path,added):
        nonlocal nodes
        nodes+=1
        if nodes>MAX_NODES:raise ValueError("Completion search bound exceeded")
        if len(path)+len(raw)-i>cap or added>MAX_INSERTIONS:return
        if i==len(raw):
            try:path_states(start,bound,path)
            except ValueError:return
            found.append((added,path));return
        skill=by[raw[i]]
        if feasible(skill,s):
            visit(skill.predict_success(s),i+1,path+[skill.name],added)
            return
        # Never insert a grasp or duplicate/reorder an explicitly proposed skill.
        for b in sorted(bound,key=lambda b:b.name):
            if b.name in raw or b.name in path or b.contract.group=="grasp" or not feasible(b,s):continue
            after=b.predict_success(s)
            if after==s:continue
            visit(after,i,path+[b.name],added+1)
    visit(start,0,[],0)
    if not found:return []
    low=min(n for n,_ in found)
    return [list(p) for p in sorted({tuple(p) for n,p in found if n==low})]

def geometry(req,actions):
    """Advisory root-geometry penalty, not a probability or collision test.
    Nominal grasp orientation is penalized for large measured mismatch; root
    mismatch may change after redock, so use half weight for redock paths.
    """
    y=req["observation"].get("grasp_yaw_error_rad")
    deg=math.degrees(abs(y)) if type(y) in (int,float) and math.isfinite(y) else None
    nominal=actions[-1] in ("RETRY_GRASP","RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER")
    weight=.5 if "REDOCK_BASE" in actions else 1.
    penalty=0. if deg is None or not nominal else weight*min(.6,max(0.,(deg-10.)*.04))
    return {"root_abs_grasp_yaw_deg":deg,"nominal_orientation":nominal,
            "redock_uncertainty_weight":weight,"penalty":penalty,"rule":"yaw_advisory_v145"}

def pool(req,alternatives):
    """All minimal completions plus conventional reference paths, deduplicated.
    No automatic reference-only fallback if every LLM intent is invalid.
    """
    rows={}; reports=[]
    for i,raw in enumerate(alternatives):
        finished=complete(req,raw)
        reports.append({"raw":raw,"completions":finished})
        for path in finished:
            row=rows.setdefault(tuple(path),{"actions":path,"llm_indices":[],"reference":False})
            row["llm_indices"].append(i)
    if rows:
        for c in req["candidates"]:
            path=c["actions"]
            path_states(req["state"],bound_request(req),path)
            parse_reply(json.dumps({"request_id":req["request_id"],"actions":path}),req)
            if len(path)>req["max_sequence_length"]:raise ValueError("Reference exceeds budget")
            rows.setdefault(tuple(path),{"actions":path,"llm_indices":[],"reference":False})["reference"]=True
    return reports,list(rows.values())

def rank(req,alternatives,score):
    reports,rows=pool(req,alternatives)
    for row in rows:
        path=row["actions"]; plan=score(path)
        validate_ranked({"candidates":[plan],"selected":path})
        expected=path_states(req["state"],bound_request(req),path)
        if [r[2] for r in expected]!=[s["predicted_after"] for s in plan["steps"]]:
            raise ValueError("Score projected states differ from contracts")
        row["plan"]=plan; row["geometry"]=geometry(req,path)
        row["arbitration_cost"]=plan["rank_cost"]+row["geometry"]["penalty"]
    rows.sort(key=lambda r:(r["arbitration_cost"],len(r["actions"]),r["actions"]))
    return {"alternatives":alternatives,"completion_reports":reports,"ranked":rows}
