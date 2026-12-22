"""V2.3 experimental symbolic skill contracts, grounded by the unchanged V2.1 engine."""
import hashlib, json, re, time, urllib.error
from pathlib import Path
from carp_v15_capabilities import parse_capabilities, available, MECHANISMS, SUPPORTS, HYPOTHESES
from carp_v20_provider import project_request, response_schema as legacy_schema
from carp_v14_provider import post_json
from carp_v141_provider import ollama_timing
from carp_v142_provider import response_message, ResponseError
from carp_v09a_registry import state_flags
from carp_v145_symbolic import bound_request
from carp_v14_generation import path_states
from carp_v15_library import digest, MAX_RECORDS
from summarize_v07a import read, one

SYSTEM = (
    "Define up to two reusable composite recovery skills for this observed failure. "
    "Use only the offered mechanism and support capability names. The local planner determines "
    "order, inserts prerequisites and verifies execution. Use a descriptive skill_name. "
    "Each skill has hypothesis, mechanism, supports, preconditions and expected_effects. "
    "Preconditions must agree with the current state; require safe=true and grasped=false. "
    "Expected effects must be safe=true and grasped=true; this is a hypothesis, not a guarantee. "
    "Consider correcting measured docking error and aligning measured object yaw together when relevant. "
    "Use supports for useful extra capabilities. No code, motion parameters, or novel primitive names. "
    "Return JSON with skills array; empty skills declines."
)

def require(ok,msg):
    if not ok:raise ValueError(msg)

def prompt_json(q,context="hidden"):
    p=project_request(q,context)
    p["live_primitive_contracts"]=[{"name":s["name"],"requires":s["effective_preconditions"],
        "success_effects":s["success_effects"]} for s in q["available_skills"]]
    return json.dumps(p,separators=(",",":"),allow_nan=False)

def prompt_digest(compact):
    return hashlib.sha256((SYSTEM+"\n"+compact).encode()).hexdigest()

def schema(q):
    base=legacy_schema(q)["properties"]["proposals"]["items"]["properties"]
    flags=state_flags(q["state"])
    props={**base,"skill_name":{"type":"string","minLength":3,"maxLength":64},
           "preconditions":{"type":"object","properties":{k:{"type":"boolean","enum":[v]} for k,v in flags.items()},
                            "required":["safe","grasped"],"additionalProperties":False},
           "expected_effects":{"type":"object","properties":{"safe":{"type":"boolean","enum":[True]},
                               "grasped":{"type":"boolean","enum":[True]}},
                               "required":["safe","grasped"],"additionalProperties":False}}
    return {"type":"object","properties":{"skills":{"type":"array","maxItems":2,
            "items":{"type":"object","properties":props,"required":list(props),"additionalProperties":False}}},
            "required":["skills"],"additionalProperties":False}

def unique(pairs):
    d={}
    for k,v in pairs:
        require(k not in d,"Duplicate JSON key")
        d[k]=v
    return d

def parse_definitions(content,q):
    require(type(content) is str and len(content)<=4096,"Invalid response length")
    obj=json.loads(content,object_pairs_hook=unique)
    require(type(obj) is dict and set(obj)=={"skills"} and type(obj["skills"]) is list and len(obj["skills"])<=2,"Invalid definition envelope")
    flags=state_flags(q["state"]);defs=obj["skills"]; proposals=[];names=set()
    for d in defs:
        require(type(d) is dict and set(d)=={"skill_name","hypothesis","mechanism","supports","preconditions","expected_effects"},"Unknown skill fields")
        n=d["skill_name"]
        require(type(n) is str and re.fullmatch(r"[A-Za-z][A-Za-z0-9_ -]{2,63}",n) and n.casefold() not in names,"Invalid or duplicate skill name")
        names.add(n.casefold())
        pre=d["preconditions"]; effects=d["expected_effects"]
        require(type(pre) is dict and pre.get("safe") is True and pre.get("grasped") is False and all(k in flags and type(v) is bool and flags[k] is v for k,v in pre.items()),"Proposed preconditions not satisfied")
        require(type(effects) is dict and set(effects)=={"safe","grasped"} and all(v is True for v in effects.values()),"Unsupported expected effects")
        proposals.append({k:d[k] for k in ("hypothesis","mechanism","supports")})
    canonical=json.dumps({"request_id":q["request_id"],"proposals":proposals,"new_capability_ideas":[]},separators=(",",":"))
    parse_capabilities(canonical,q)
    return defs,proposals,canonical

class ExtendedProvider:
    """Emit native V21 adapter projection plus actual structured skill definitions."""
    def __init__(self,kind,model,timeout,emit,candidate_context="hidden",transport=post_json):
        require(kind=="ollama" and candidate_context=="hidden" and 1<=timeout<=120,"Only local bounded discovery")
        self.model=model;self.timeout=timeout;self.emit=emit;self.transport=transport
    def __call__(self,q):
        compact=prompt_json(q)
        common={"request_id":q["request_id"],"provider":"ollama","model":self.model,
                "provider_profile":"evidence_v20","candidate_context":"hidden",
                "prompt_sha256":prompt_digest(compact),"full_request_chars":len(json.dumps(q,allow_nan=False)),
                "compact_request_chars":len(compact),"system_prompt_chars":len(SYSTEM),"request_binding":"synchronous_adapter"}
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            r={"kind":"LLM_CALL_RESULT",**common,"status":status,"elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(r);print("[EXTENDED LLM]",json.dumps(r),flush=True)
        payload={"model":self.model,"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":compact}],
                 "format":schema(q),"stream":False,"think":False,"options":{"temperature":0,"num_predict":480},"keep_alive":"10m"}
        try:
            response=self.transport("http://127.0.0.1:11434/api/chat",payload,{"Content-Type":"application/json"},self.timeout,True)
        except (OSError,TimeoutError,urllib.error.URLError,ValueError) as exc:
            result("unavailable",reason=type(exc).__name__);raise ValueError("Extended provider unavailable") from None
        try:
            content=response_message(response,True).get("content")
            defs,ps,canonical=parse_definitions(content,q)
        except (ResponseError,ValueError,TypeError,KeyError,AttributeError) as exc:
            result("rejected",reason="invalid_extended_skill_definition");raise ValueError("Invalid extended skill definition") from None
        # Validated JSON data only; no executable code. Native V21 uses the
        # projected capability list, and the extended verifier checks the binding.
        self.emit({"kind":"EXTENDED_SKILL_DEFINITIONS","request_id":q["request_id"],
                   "definitions":defs,"prompt_sha256":common["prompt_sha256"],"schema":"extended-v1","think":False})
        result("parsed" if defs else "declined",proposals=ps,new_capability_ideas=[],ollama_timing=ollama_timing(response))
        return canonical

def definitions_by_request(events):
    qs={e["request"]["request_id"]:e["request"] for e in events if e["kind"]=="NEEDS_ASSISTANCE"}
    replies={e["request_id"]:e for e in events if e["kind"]=="LLM_CALL_RESULT"}
    records={}
    for e in events:
        if e["kind"]!="EXTENDED_SKILL_DEFINITIONS":continue
        rid=e["request_id"];require(rid not in records and rid in qs and rid in replies,"Unexpected or duplicate definitions")
        q=qs[rid];r=replies[rid]
        defs,proposals,_=parse_definitions(json.dumps({"skills":e["definitions"]}),q)
        require(e["schema"]=="extended-v1" and e["think"] is False and e["prompt_sha256"]==r["prompt_sha256"]==prompt_digest(prompt_json(q)),"Extended proposal provenance mismatch")
        require(r["status"]==("parsed" if defs else "declined") and r["proposals"]==proposals and r["new_capability_ideas"]==[],"Definition projection mismatch")
        records[rid]=defs
    require(set(records)=={rid for rid,r in replies.items() if r["status"] in ("parsed","declined")},"Missing structured definitions")
    return records

EVIDENCE_FILES=("release_v21.json","assistance_v21.jsonl","planner_v09b.jsonl","actions.jsonl",
                "episode_outcomes_v07c.jsonl","coordinator_v11b.jsonl","trials.jsonl","scenes.jsonl","memory.json")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def records_from_verified(root,report,events,actual,outcomes):
    """Caller must perform full native audit first. No promotion from fallback-only paths."""
    defs=definitions_by_request(events)
    if not (report["mission_success"] and report["collisions"]==0 and all(a["safe_after"] is True for a in actual)):return []
    cfg=json.loads((root/"release_v21.json").read_text(encoding="utf-8"))
    qs={e["request"]["request_id"]:e["request"] for e in events if e["kind"]=="NEEDS_ASSISTANCE"}
    caps={e["request_id"]:e for e in events if e["kind"]=="ASSIST_CAPABILITIES"}
    artifacts={n:sha(root/n) for n in EVIDENCE_FILES}
    out=[]
    for sel in events:
        if sel["kind"]!="ASSIST_SELECTED" or not sel["llm_indices"] or sel["provider"]!="ollama":continue
        rid=sel["request_id"];q=qs[rid];actions=sel["actions"]
        if rid not in defs or len(actions)<2:continue
        done=[r for r in events if r["kind"]=="ASSIST_ACTION_RESULT" and r["request_id"]==rid]
        if [r["action"] for r in done]!=actions or not all(r["verified"] and r["safe_after"] and r["retained_outcome"] for r in done):continue
        if not any(o["episode"]==sel["episode"] and o["result"]=="SUCCESS" for o in outcomes):continue
        final=next(a for a in actual if a["episode"]==sel["episode"] and a["step"]==done[-1]["step"])
        effects=state_flags(final["after"])
        contracts=[d for d in q["available_skills"] if d["name"] in actions]
        projected=path_states(q["state"],bound_request({"available_skills":contracts}),actions)[-1][2]
        # llm_indices refer to expanded grounded intents, not semantic proposals.
        indices=sorted({j for i in sel["llm_indices"] for j in caps[rid]["expansions"][i]["capability_indices"]})
        for j in indices:
            d=defs[rid][j]
            if any(effects[k] is not v or projected[k] is not v for k,v in d["expected_effects"].items()):continue
            # Conservative applicability: all observed start flags, full source scope,
            # and native geometry/contract checks. No generalization from LLM guesses.
            body={"scope":{k:cfg[k] for k in ("family","seed","backend")},"cell":q["cell"],
                  "state":q["state"],"observation":q["observation"],"actions":actions,"contracts":contracts,
                  "extended_skill":{"name":d["skill_name"],"definition":d,
                    "verified_preconditions":q["state"],"verified_effects":effects,"status":"verified_in_simulation",
                    "component_skills":actions,"verification":"each native action verified and mission completed collision-free"},
                  "source":{"version":"2.3-extended","dataset":root.name,"request_id":rid,"definition_index":j,
                            "evidence_sha256":artifacts}}
            out.append({"skill_id":"COMPOSITE_"+digest(body)[:24],**body})
    return out
