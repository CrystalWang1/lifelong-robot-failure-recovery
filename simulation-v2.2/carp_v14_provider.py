"""Small, explicit LLM transport. No motion, tool calls, or executable replies."""
import json
import os
import time
import urllib.request
import urllib.error
from carp_v14_generation import parse_reply

SYSTEM = ("You are a robot task recovery adviser, not a motion controller. "
          "Propose one explicit sequence of registered skills from available_skills, "
          "possibly outside the ranked candidates. Respect effective preconditions "
          "and predicted successful effects; the last skill must reach grasped=true. "
          "Use each skill at most once, within max_sequence_length. "
          "Return ONLY JSON with exact request_id and actions (a list of skill names). "
          "Return an empty actions list if no appropriate sequence exists. "
          "No code, new primitive names, parameters, coordinates or safety overrides.")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def post_json(url, payload, headers, timeout, local):
    handlers=[NoRedirect()]
    if local:
        handlers.append(urllib.request.ProxyHandler({}))
    opener=urllib.request.build_opener(*handlers)
    req=urllib.request.Request(url,data=json.dumps(payload,allow_nan=False).encode("utf-8"),
                               headers=headers,method="POST")
    with opener.open(req,timeout=timeout) as response:
        data=response.read(262145)
    if len(data)>262144:
        raise ValueError("Oversized API response")
    return json.loads(data)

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
        self.emit({"kind":"LLM_CALL_STARTED",**common})
        start=time.monotonic()
        def result(status,**extra):
            row={"kind":"LLM_CALL_RESULT",**common,"status":status,
                 "elapsed_ms":round((time.monotonic()-start)*1000),**extra}
            self.emit(row)
            print("[V14 LLM]",json.dumps(row),flush=True)
        messages=[{"role":"system","content":SYSTEM},
                  {"role":"user","content":json.dumps(request,allow_nan=False)}]
        payload={"model":self.model,"messages":messages,"stream":False}
        headers={"Content-Type":"application/json"}
        local=self.kind=="ollama"
        if local:
            url="http://127.0.0.1:11434/api/chat"
            payload["format"]="json"
            payload["options"]={"temperature":0,"num_predict":256}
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
            result("rejected",reason="invalid_response")
            raise ValueError("Invalid LLM response") from None
        result("parsed" if actions else "declined",actions=actions)
        return content
