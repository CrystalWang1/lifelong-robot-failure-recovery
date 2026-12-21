"""Read-only inference/contract probe for an earlier V1.4 request; no robot calls."""
import argparse, json
from pathlib import Path
from carp_v142_provider import AutomaticProvider
from carp_v14_generation import parse_reply, path_states
from carp_v09a_registry import CATALOG, BoundSkill, pairs

def run_probe(request, provider):
    # Audit original registered contract definitions before sending a prompt.
    bound=[]
    for d in request["available_skills"]:
        c=CATALOG[d["name"]]
        b=BoundSkill(c,pairs(d["effective_preconditions"]))
        if b.preconditions not in (c.preconditions,*c.alternative_preconditions) or b.describe()!=d:
            raise ValueError("Changed or unregistered contract")
        bound.append(b)
    if len({b.name for b in bound})!=len(bound):
        raise ValueError("Duplicate contracts")
    actions=parse_reply(provider(request),request)
    if not actions:
        return {"status":"declined","actions":[],"motion_executed":False}
    path_states(request["state"],bound,actions)
    return {"status":"valid_symbolic_proposal","actions":actions,
            "outside_offered_candidates":not any(c["actions"]==actions for c in request["candidates"]),
            "motion_executed":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("request",type=Path)
    p.add_argument("--llm-model",default="qwen2.5:7b")
    p.add_argument("--llm-timeout",type=float,default=120)
    p.add_argument("--show-response",action="store_true",help="Show escaped raw local model response (probe only)")
    a=p.parse_args()
    try:
        request=json.loads(a.request.read_text(encoding="utf-8"))
        debug=(lambda d:print("[V142 RAW]",json.dumps(d),flush=True)) if a.show_response else None
        provider=AutomaticProvider("ollama",a.llm_model,a.llm_timeout,lambda _:None,debug_response=debug)
        result=run_probe(request,provider)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(json.dumps({"status":"failed","reason":str(exc),"motion_executed":False},indent=2))
        return 2
    print(json.dumps(result,indent=2))
    return 0 if result["status"]=="valid_symbolic_proposal" else 1

if __name__=="__main__":raise SystemExit(main())
