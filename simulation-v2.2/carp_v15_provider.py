"""Diagnostic prompt projection; same strict V142 structured transport.
No new motion, primitive skills, scores, or permissions.
"""
import hashlib
import json
import math
import os
import time
import urllib.error
from carp_v14_provider import post_json
from carp_v141_provider import compact_request, ollama_timing
from carp_v142_provider import (response_schema as single_schema, action_limit, response_message, ResponseError)
from carp_v15_capabilities import parse_capabilities, available, MECHANISMS, SUPPORTS, HYPOTHESES
from carp_v146_provider import project_request as old_projection

SYSTEM = (
    'Reason about recovery at the capability level, not robot motion or action ordering. '
    'Select up to three distinct hypotheses and mechanisms from available capabilities; optional supports identify additional needs. '
    'Measured grasp yaw mismatch differs from dock yaw error; increased approach clearance does not adjust yaw. '
    'The controller determines prerequisites, concrete implementations, ordering and feasibility. '
    'Hypotheses are tentative. Unsupported new capability ideas are short research suggestions only, never executable. '
    'Return exactly {"proposals":[{"hypothesis":"orientation_mismatch","mechanism":"ALIGN_GRASP_ORIENTATION","supports":[]}],"new_capability_ideas":[]}. '
    'Empty proposals declines. No robot-specific skill names, code, coordinates or parameters.'
)

def response_schema(request):
    m=list(available(request,MECHANISMS)); s=list(available(request,SUPPORTS))
    item={"type":"object","properties":{
        "hypothesis":{"type":"string","enum":list(HYPOTHESES)},
        "mechanism":{"type":"string","enum":m},
        "supports":{"type":"array","items":({"type":"string","enum":s} if s else {"type":"string"}),"maxItems":2 if s else 0}},
        "required":["hypothesis","mechanism","supports"],"additionalProperties":False}
    return {"type":"object","properties":{
        "proposals":{"type":"array","items":item,"maxItems":3},
        "new_capability_ideas":{"type":"array","items":{"type":"string","maxLength":120},"maxItems":2}},
        "required":["proposals","new_capability_ideas"],"additionalProperties":False}

def parse_model_actions(content,request):
    if not isinstance(content,str) or len(content)>4096:raise ResponseError("invalid_content")
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ResponseError("duplicate_json_key")
            out[k]=v
        return out
    try:
        obj=json.loads(content,object_pairs_hook=unique)
        if not isinstance(obj,dict) or set(obj)!={"proposals","new_capability_ideas"}:raise ValueError("fields")
        canonical=json.dumps({"request_id":request["request_id"],**obj},separators=(",",":"))
        ps,ideas=parse_capabilities(canonical,request)
        return canonical,ps,ideas
    except (ValueError,TypeError,KeyError):
        raise ResponseError("invalid_capability_proposals") from None

def project_request(request,candidate_context="hidden"):
    if candidate_context!="hidden":raise ValueError("Capability provider is candidate-free")
    p=old_projection(request,"hidden")
    # No adapter names, effective contracts, or reference paths sent to LLM.
    history=[]
    for action,verified,unsafe in p["history"]:
        concepts=[k for k,v in {**MECHANISMS,**SUPPORTS}.items() if action in v[0]]
        history.append({"capabilities":concepts or ["ARM_PATH_CHECK"],"verified":verified,"unsafe":unsafe})
    return {"goal":p["goal"],"observation":p["observation"],"history":history,
            "state":p["state"],"assist_round":p["assist_round"],
            "last_failure_kind":p["adapter_last_failure_kind"],"max_steps":p["max_steps"],
            "mechanisms":[[k,MECHANISMS[k][1]] for k in available(request,MECHANISMS)],
            "supports":[[k,SUPPORTS[k][1]] for k in available(request,SUPPORTS)],
            "hypotheses":list(HYPOTHESES),"candidate_context":"hidden"}

def prompt_json(request,candidate_context="hidden"):
    return json.dumps(project_request(request,candidate_context),allow_nan=False,separators=(",",":"))

def prompt_digest(compact):
    return hashlib.sha256((SYSTEM+"\n"+compact).encode("utf-8")).hexdigest()

class AutomaticProvider:
    def __init__(self,kind,model,timeout,emit,transport=post_json,debug_response=None,candidate_context="hidden"):
        if kind not in ("ollama","openai") or not isinstance(model,str) or not model.strip():
            raise ValueError("Explicit automatic provider and model required")
        if not 1<=timeout<=120:
            raise ValueError("Invalid network timeout")
        if candidate_context!="hidden":
            raise ValueError("Invalid candidate context")
        self.candidate_context=candidate_context
        self.kind=kind;self.model=model;self.timeout=timeout;self.emit=emit
        self.transport=transport;self.debug_response=debug_response

    def __call__(self,request):
        schema=response_schema(request)
        compact=prompt_json(request,self.candidate_context)
        full=json.dumps(request,allow_nan=False)
        common={"request_id":request["request_id"],"provider":self.kind,
                "model":self.model,"provider_profile":"capability_v15","candidate_context":self.candidate_context,
                "prompt_sha256":prompt_digest(compact),
                "full_request_chars":len(full),"compact_request_chars":len(compact),
                "system_prompt_chars":len(SYSTEM),"request_binding":"synchronous_adapter"}
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            row={"kind":"LLM_CALL_RESULT",**common,"status":status,
                 "elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(row)
            print("[V15 LLM]",json.dumps(row),flush=True)
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":compact}]
        payload={"model":self.model,"messages":messages,"stream":False}
        headers={"Content-Type":"application/json"}
        local=self.kind=="ollama"
        if local:
            url="http://127.0.0.1:11434/api/chat"
            payload["format"]=schema
            payload["options"]={"temperature":0,"num_predict":256}
            payload["keep_alive"]="10m"
        else:
            url="https://api.openai.com/v1/chat/completions"
            key=os.environ.get("OPENAI_API_KEY","").strip()
            if not key:
                result("unavailable",reason="missing_key")
                raise ValueError("Missing API key")
            headers["Authorization"]="Bearer "+key
            payload["response_format"]={"type":"json_object"}
        try:
            response=self.transport(url,payload,headers,self.timeout,local)
        except (OSError,TimeoutError,urllib.error.URLError,ValueError) as exc:
            extra={}
            if isinstance(exc,urllib.error.HTTPError) and type(exc.code) is int:
                extra["http_status"]=exc.code
            result("unavailable",reason=type(exc).__name__,**extra)
            raise ValueError("LLM transport unavailable") from None
        timings=ollama_timing(response) if local and isinstance(response,dict) else {}
        # Optional read-only probe can display escaped/truncated model content.
        # Never write raw replies to the experiment audit or invoke them as code.
        if self.debug_response is not None and local and isinstance(response,dict):
            msg=response.get("message")
            content=msg.get("content") if isinstance(msg,dict) else None
            self.debug_response({
                "done":response.get("done") is True,
                "done_reason":response.get("done_reason") if response.get("done_reason") in ("stop","length","load","unload") else None,
                "content":content[:2048] if isinstance(content,str) else None,
                "truncated":isinstance(content,str) and len(content)>2048,
            })
        try:
            msg=response_message(response,local)
            canonical,proposals,ideas=parse_model_actions(msg.get("content"),request)
        except ResponseError as exc:
            result("rejected",reason=str(exc),ollama_timing=timings)
            raise ValueError("Invalid LLM response: "+str(exc)) from None
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):
            result("rejected",reason="canonical_validation_failed",ollama_timing=timings)
            raise ValueError("Invalid LLM response: canonical_validation_failed") from None
        result("parsed" if proposals else "declined",proposals=proposals,new_capability_ideas=ideas,ollama_timing=timings)
        return canonical
