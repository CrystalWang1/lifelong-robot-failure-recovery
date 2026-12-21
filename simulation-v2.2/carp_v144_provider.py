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
from carp_v142_provider import (response_schema, action_limit, response_message,
    parse_model_actions, ResponseError)

SYSTEM = (
    'Compose a recovery sequence that addresses the observed problem. '
    'Diagnose from measured geometry AND failed-action history before choosing. '
    'Dock pose error and gripper/object yaw mismatch are different. '
    'Higher clearance changes approach height, not grasp orientation. '
    'Yaw alignment changes grasp orientation; none of these guarantees a clear path. '
    'If a grasp fails safely, consider a different mechanism, not merely a different height. '
    'Candidates, if present, are advisory: rank cost is a surrogate and root estimate concerns only the first action. '
    'Use registered skill names once each, respect preconditions/effects, and end with grasped=true. '
    'Every action requires safe=true and grasped=false; REDOCK_BASE requires visible=false. '
    'A perception refresh may repeat flags. Do not force novelty. '
    'Output exactly {"actions":["SKILL",...]}; [] declines. No other fields, code or parameters.'
)

PURPOSE = {
    "REACQUIRE_OBJECT": "fresh target position measurement; invalidates trajectory",
    "REACQUIRE_BURST": "consensus target position from repeated measurements; invalidates trajectory",
    "REDOCK_BASE": "correct base docking pose; does not rotate object; invalidates target and trajectory",
    "REPLAN_ARM": "check IK for current target (not a full collision-free path certificate)",
    "RETRY_GRASP": "nominal orientation, 120 mm approach clearance; guarded grasp and lift",
    "RETRY_GRASP_HIGH": "same nominal orientation, 280 mm approach clearance; guarded grasp and lift",
    "RETRY_GRASP_HIGHER": "same nominal orientation, 360 mm approach clearance; guarded grasp and lift",
    "RETRY_GRASP_YAW_ALIGNED": "align gripper with object yaw from simulator pose; guarded grasp and lift",
}

def _convert(value, scale=1.):
    if type(value) not in (int,float) or not math.isfinite(value):
        return None
    return round(value*scale, 3)

def project_request(request,candidate_context="shown"):
    """Units and evidence semantics, not an action recommendation.
    Missing observations stay unknown. Hidden mode never includes candidate paths.
    """
    if candidate_context not in ("shown","hidden"):
        raise ValueError("Invalid candidate context")
    out=compact_request(request)
    out.pop("request_id")
    out["max_steps"]=action_limit(request)
    raw=request["observation"]
    obs=dict(out["observation"])
    for key,converted,scale in (
        ("dock_error_m","dock_position_error_mm",1000.),
        ("dock_yaw_error_rad","dock_yaw_error_deg",180./math.pi),
        ("cell_yaw_rad","cell_yaw_deg",180./math.pi),
        ("grasp_yaw_error_rad","gripper_object_yaw_mismatch_deg",180./math.pi),
    ):
        obs.pop(key,None)
        obs[converted]=_convert(raw.get(key),scale)
    out["observation"]=obs
    out["assist_round"]=request.get("assist_round",1)
    failed=[r["action"] for r in request["prior_execution"]
            if r.get("verified") is False and r.get("unsafe") is False]
    out["safe_failed_actions"]=failed
    out["excluded_failed_actions"]=request.get("excluded_failed_actions",[])
    out["adapter_last_failure_kind"]=request.get("adapter_last_failure_kind")
    out["skills"]=[[*s[:4],PURPOSE.get(s[0],s[4])] for s in out["skills"]]
    out["candidate_context"]=candidate_context
    if candidate_context=="hidden":
        out.pop("candidates",None)
        out.pop("candidate_columns",None)
    return out

def prompt_json(request,candidate_context="shown"):
    return json.dumps(project_request(request,candidate_context),allow_nan=False,separators=(",",":"))

def prompt_digest(compact):
    return hashlib.sha256((SYSTEM+"\n"+compact).encode("utf-8")).hexdigest()

class AutomaticProvider:
    def __init__(self,kind,model,timeout,emit,transport=post_json,debug_response=None,candidate_context="shown"):
        if kind not in ("ollama","openai") or not isinstance(model,str) or not model.strip():
            raise ValueError("Explicit automatic provider and model required")
        if not 1<=timeout<=120:
            raise ValueError("Invalid network timeout")
        if candidate_context not in ("shown","hidden"):
            raise ValueError("Invalid candidate context")
        self.candidate_context=candidate_context
        self.kind=kind;self.model=model;self.timeout=timeout;self.emit=emit
        self.transport=transport;self.debug_response=debug_response

    def __call__(self,request):
        schema=response_schema(request)
        compact=prompt_json(request,self.candidate_context)
        full=json.dumps(request,allow_nan=False)
        common={"request_id":request["request_id"],"provider":self.kind,
                "model":self.model,"provider_profile":"diagnostic_v144","candidate_context":self.candidate_context,
                "prompt_sha256":prompt_digest(compact),
                "full_request_chars":len(full),"compact_request_chars":len(compact),
                "system_prompt_chars":len(SYSTEM),"request_binding":"synchronous_adapter"}
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            row={"kind":"LLM_CALL_RESULT",**common,"status":status,
                 "elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(row)
            print("[V144 LLM]",json.dumps(row),flush=True)
        messages=[{"role":"system","content":SYSTEM},{"role":"user","content":compact}]
        payload={"model":self.model,"messages":messages,"stream":False}
        headers={"Content-Type":"application/json"}
        local=self.kind=="ollama"
        if local:
            url="http://127.0.0.1:11434/api/chat"
            payload["format"]=schema
            payload["options"]={"temperature":0,"num_predict":128}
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
            canonical,actions=parse_model_actions(msg.get("content"),request)
        except ResponseError as exc:
            result("rejected",reason=str(exc),ollama_timing=timings)
            raise ValueError("Invalid LLM response: "+str(exc)) from None
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):
            result("rejected",reason="canonical_validation_failed",ollama_timing=timings)
            raise ValueError("Invalid LLM response: canonical_validation_failed") from None
        result("parsed" if actions else "declined",actions=actions,ollama_timing=timings)
        return canonical
