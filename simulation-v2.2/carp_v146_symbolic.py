"""V1.4.6 bounded unordered intent compilation, no robot motion.
Reuse V145 contract validation, ordered completion, geometry and score formula.
"""
import json
from itertools import permutations
from carp_v145_symbolic import (bound_request, parse_alternatives as parse_ordered,
    complete as complete_ordered, geometry, MAX_ALTERNATIVES, MAX_NODES,
    MAX_INSERTIONS)
from carp_v09a_registry import CATALOG
from carp_v14_generation import parse_reply, path_states, MAX_DEPTH
from summarize_v09c import validate_ranked

MAX_SUPPORT_PERMUTATIONS=24

def parse_alternatives(reply,req):
    alts=parse_ordered(reply,req)
    if len({frozenset(a) for a in alts})!=len(alts):
        raise ValueError("Duplicate unordered intent")
    return alts

def order_preserved(raw,path):
    return [n for n in path if n in raw]==raw

def complete(req,raw):
    """All minimum-insertion executable sequences containing each intent skill.
    Exactly one grasp required; supports can be ordered anywhere before it.
    Never insert other grasp variants, drop support skills, or duplicate actions.
    V145 handles each bounded order using the original contract validator.
    """
    raw=parse_alternatives(json.dumps({"request_id":req["request_id"],"alternatives":[raw]}),req)[0]
    grasps=[n for n in raw if CATALOG[n].group=="grasp"]
    if len(grasps)!=1:return []
    support=sorted(n for n in raw if CATALOG[n].group!="grasp")
    found=set()
    for i,order in enumerate(permutations(support)):
        if i>=MAX_SUPPORT_PERMUTATIONS:raise ValueError("Support permutation bound exceeded")
        for path in complete_ordered(req,[*order,grasps[0]]):
            found.add(tuple(path))
    if not found:return []
    low=min(map(len,found))
    return [list(p) for p in sorted(found) if len(p)==low]

def pool(req,alternatives):
    """All minimal completions plus conventional reference paths, deduplicated.
    No automatic reference-only fallback if every LLM intent is invalid.
    """
    mode=req.get("arbitration_mode","hybrid")
    if mode not in ("hybrid","intent-only"):raise ValueError("Invalid arbitration mode")
    rows={}; reports=[]
    for i,raw in enumerate(alternatives):
        finished=complete(req,raw)
        reports.append({"raw":raw,"completions":finished,
                        "reordered_completions":[p for p in finished if not order_preserved(raw,p)]})
        for path in finished:
            row=rows.setdefault(tuple(path),{"actions":path,"llm_indices":[],"reference":False})
            row["llm_indices"].append(i)
    if rows:
        for c in req["candidates"]:
            path=c["actions"]
            path_states(req["state"],bound_request(req),path)
            parse_reply(json.dumps({"request_id":req["request_id"],"actions":path}),req)
            if len(path)>req["max_sequence_length"]:raise ValueError("Reference exceeds budget")
            if mode=="hybrid" or tuple(path) in rows:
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
