"""Small, explicit LLM transport. No motion, tool calls, or executable replies."""
import json
import os
import time
import urllib.request
import urllib.error
from carp_v14_generation import parse_reply

from carp_v14_provider import post_json

SYSTEM = (
    'Generate a recovery action sequence, not a plan number. '
    'Use registered skill names only, at most once each, within max_steps. '
    'Skill entries are [name, required flags, success effects, cost, purpose]. '
    'Apply effects in order and respect all preconditions. All actions require safe=true and grasped=false. '
    'REDOCK_BASE also requires visible=false. Last action must make grasped=true. '
    'A perception refresh may repeat flag states. Prefer a useful plan; do not force novelty. '
    'Return only JSON {"request_id":"copy exactly","actions":["SKILL",...]}; '
    'actions=[] if no suitable plan. No code, parameters or unregistered skills.'
)

PURPOSE = {
    "REACQUIRE_OBJECT": "one fresh target observation; invalidates trajectory",
    "REACQUIRE_BURST": "consensus from multiple detections; invalidates trajectory",
    "REDOCK_BASE": "correct docking; invalidates target and trajectory",
    "REPLAN_ARM": "IK acceptance for current target",
    "RETRY_GRASP": "guarded grasp and lift",
    "RETRY_GRASP_HIGH": "grasp from higher approach",
    "RETRY_GRASP_HIGHER": "grasp from highest supported approach",
    "RETRY_GRASP_YAW_ALIGNED": "grasp aligned with observed simulator object yaw",
}

def compact_request(request):
    """Read-only projection for the LLM; the full request remains with the controller."""
    observation = {k: round(v, 6) if type(v) is float else v
                   for k,v in request["observation"].items()
                   if not k.startswith("state_")}
    return {
        "request_id": request["request_id"],
        "goal": request["task_goal"],
        "reason": request["reason"],
        "state": request["state"],
        "observation": observation,
        "history": [[x["action"],x["verified"],x["unsafe"]] for x in request["prior_execution"]],
        "history_columns": ["skill","verified","unsafe"],
        "max_steps": request["max_sequence_length"],
        "remaining_plans": request["remaining_hard_plans"],
        "skills": [[x["name"], x["effective_preconditions"], x["success_effects"],
                    x["symbolic_cost"], PURPOSE.get(x["name"],x["verification"])]
                   for x in request["available_skills"]],
        "candidates": [[c["actions"],round(c["rank_cost"],4),
                        round(c["root_adjusted_p"],4)]
                       for c in request["candidates"]],
        "candidate_columns": ["actions","rank_cost","root_success_est"],
    }

def ollama_timing(response):
    """Optional server timing/count data; no raw model output or secrets retained."""
    fields=("total_duration","load_duration","prompt_eval_count","prompt_eval_duration",
            "eval_count","eval_duration","prompt_eval_cached_count")
    return {k:response[k] for k in fields
            if type(response.get(k)) is int and response[k]>=0}


class AutomaticProvider:
    def __init__(self,kind,model,timeout,emit,transport=post_json):
        if kind not in ("ollama","openai") or not isinstance(model,str) or not model.strip():
            raise ValueError("Explicit automatic provider and model required")
        if not 1<=timeout<=120:
            raise ValueError("Invalid network timeout")
        self.kind=kind;self.model=model;self.timeout=timeout;self.emit=emit
        self.transport=transport
    def __call__(self,request):
        if not request.get("available_skills"):
            raise ValueError("No available skills")
        rid=request["request_id"]
        common={"request_id":rid,"provider":self.kind,"model":self.model}
        compact=json.dumps(compact_request(request),allow_nan=False,separators=(",",":"))
        full=json.dumps(request,allow_nan=False)
        common.update({"provider_profile":"compact_v141","full_request_chars":len(full),
                       "compact_request_chars":len(compact),"system_prompt_chars":len(SYSTEM)})
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            row={"kind":"LLM_CALL_RESULT",**common,"status":status,
                 "elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(row)
            print("[V141 LLM]",json.dumps(row),flush=True)
        messages=[{"role":"system","content":SYSTEM},
                  {"role":"user","content":compact}]
        payload={"model":self.model,"messages":messages,"stream":False}
        headers={"Content-Type":"application/json"}
        local=self.kind=="ollama"
        if local:
            url="http://127.0.0.1:11434/api/chat"
            payload["format"]="json"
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
            # Neither API response bodies nor credential-bearing headers are logged.
            result("unavailable",reason=type(exc).__name__)
            raise ValueError("LLM transport unavailable") from None
        timings=ollama_timing(response) if local and isinstance(response,dict) else {}
        try:
            if local:
                if response.get("done") is not True or response.get("done_reason") not in (None,"stop"):
                    raise ValueError("Incomplete response")
                msg=response["message"]
            else:
                choice=response["choices"][0]
                if choice["finish_reason"]!="stop":
                    raise ValueError("Incomplete response")
                msg=choice["message"]
            if msg.get("refusal") or msg.get("tool_calls") or msg.get("function_call"):
                raise ValueError("Unsupported message")
            content=msg["content"]
            actions=parse_reply(content,request)
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):
            result("rejected",reason="invalid_response",ollama_timing=timings)
            raise ValueError("Invalid LLM response") from None
        result("parsed" if actions else "declined",actions=actions,ollama_timing=timings)
        return content
