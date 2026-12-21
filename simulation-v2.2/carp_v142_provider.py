"""V1.4.2: structured, compact recovery suggestions; never executes robot actions."""
import json
import os
import time
import urllib.error

from carp_v14_generation import MAX_DEPTH, parse_reply
from carp_v14_provider import post_json
from carp_v141_provider import compact_request, ollama_timing

SYSTEM = (
    'Generate a recovery action sequence, not a plan number. '
    'Skill entries are [name, required flags, success effects, cost, purpose]. '
    'Use registered skill names once each, within max_steps. Apply effects in order and respect preconditions. '
    'Every action requires safe=true and grasped=false. REDOCK_BASE also requires visible=false. '
    'Last action must make grasped=true. A perception refresh may repeat flag states. '
    'Prefer a useful plan; do not force novelty. '
    'Output exactly {"actions":["SKILL",...]}; an empty list means decline. '
    'No other fields, explanations, code, parameters or unregistered skills.'
)

class ResponseError(ValueError):
    """Only fixed, non-sensitive diagnostic codes (never raw model text)."""

def action_limit(request):
    return min(MAX_DEPTH, request["remaining_hard_steps"], request["max_sequence_length"])

def response_schema(request):
    names = [s["name"] for s in request["available_skills"]]
    cap=action_limit(request)
    if not names or len(set(names)) != len(names) or cap < 0:
        raise ValueError("Invalid request action scope")
    return {
        "type":"object",
        "properties":{"actions":{
            "type":"array","items":{"type":"string","enum":names},
            "minItems":0,"maxItems":cap,
        }},
        "required":["actions"],
        "additionalProperties":False,
    }

def parse_model_actions(content, request):
    """Reject wrong types, names, lengths or extra fields before canonicalization."""
    if not isinstance(content,str):
        raise ResponseError("missing_or_nonstring_content")
    if len(content)>2048:
        raise ResponseError("response_too_long")
    def unique(pairs):
        obj={}
        for k,v in pairs:
            if k in obj:
                raise ResponseError("duplicate_json_key")
            obj[k]=v
        return obj
    try:
        obj=json.loads(content,object_pairs_hook=unique)
    except json.JSONDecodeError:
        raise ResponseError("invalid_json") from None
    if not isinstance(obj,dict) or set(obj)!={"actions"}:
        raise ResponseError("unexpected_response_fields")
    actions=obj["actions"]
    if not isinstance(actions,list):
        raise ResponseError("actions_not_list")
    if len(actions)>action_limit(request):
        raise ResponseError("action_budget_exceeded")
    names={skill["name"] for skill in request["available_skills"]}
    if any(type(a) is not str for a in actions):
        raise ResponseError("action_not_string")
    if any(a not in names for a in actions):
        raise ResponseError("unregistered_action")
    if len(actions)!=len(set(actions)):
        raise ResponseError("duplicate_action")
    # The local adapter binds the response from its synchronous, non-streaming
    # call to the exact request; no model-authored identifier is trusted.
    canonical=json.dumps({"request_id":request["request_id"],"actions":actions},
                         separators=(",",":"),allow_nan=False)
    # Original V1.4 request-ID/action validator remains the final wire gate.
    parse_reply(canonical,request)
    return canonical,actions

def response_message(response, local):
    if not isinstance(response,dict):
        raise ResponseError("invalid_response_envelope")
    if local:
        if response.get("done") is not True or response.get("done_reason") not in (None,"stop"):
            raise ResponseError("incomplete_response")
        msg=response.get("message")
    else:
        choices=response.get("choices")
        if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
            raise ResponseError("invalid_response_envelope")
        choice=choices[0]
        if choice.get("finish_reason")!="stop":
            raise ResponseError("incomplete_response")
        msg=choice.get("message")
    if not isinstance(msg,dict):
        raise ResponseError("missing_message")
    if msg.get("role") not in (None,"assistant") or any(msg.get(k) for k in ("refusal","tool_calls","function_call")):
        raise ResponseError("unsupported_message")
    return msg

class AutomaticProvider:
    def __init__(self,kind,model,timeout,emit,transport=post_json,debug_response=None):
        if kind not in ("ollama","openai") or not isinstance(model,str) or not model.strip():
            raise ValueError("Explicit automatic provider and model required")
        if not 1<=timeout<=120:
            raise ValueError("Invalid network timeout")
        self.kind=kind;self.model=model;self.timeout=timeout;self.emit=emit
        self.transport=transport;self.debug_response=debug_response

    def __call__(self,request):
        schema=response_schema(request)
        projected=compact_request(request)
        # Not needed in the LLM prompt: correlation belongs to the adapter.
        projected.pop("request_id")
        projected["max_steps"]=action_limit(request)
        compact=json.dumps(projected,allow_nan=False,separators=(",",":"))
        full=json.dumps(request,allow_nan=False)
        common={"request_id":request["request_id"],"provider":self.kind,
                "model":self.model,"provider_profile":"structured_v142",
                "full_request_chars":len(full),"compact_request_chars":len(compact),
                "system_prompt_chars":len(SYSTEM),"request_binding":"synchronous_adapter"}
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            row={"kind":"LLM_CALL_RESULT",**common,"status":status,
                 "elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(row)
            print("[V142 LLM]",json.dumps(row),flush=True)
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
