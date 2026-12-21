"""Read-only inference/contract probe for an earlier V1.4 request; no robot calls."""
import argparse, json
from pathlib import Path
from carp_v144_provider import AutomaticProvider
from probe_v142 import run_probe

def main():
    p=argparse.ArgumentParser()
    p.add_argument("request",type=Path)
    p.add_argument("--llm-model",default="qwen2.5:7b")
    p.add_argument("--llm-timeout",type=float,default=120)
    p.add_argument("--candidate-context",choices=("shown","hidden"),default="shown")
    p.add_argument("--show-response",action="store_true",help="Show escaped raw local model response (probe only)")
    a=p.parse_args()
    try:
        request=json.loads(a.request.read_text(encoding="utf-8"))
        debug=(lambda d:print("[V144 RAW]",json.dumps(d),flush=True)) if a.show_response else None
        provider=AutomaticProvider("ollama",a.llm_model,a.llm_timeout,lambda _:None,debug_response=debug,candidate_context=a.candidate_context)
        result=run_probe(request,provider)
        result["candidate_context"]=a.candidate_context
        if "outside_offered_candidates" in result:
            result["outside_planner_reference_candidates"]=result.pop("outside_offered_candidates")
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(json.dumps({"status":"failed","reason":str(exc),"motion_executed":False},indent=2))
        return 2
    print(json.dumps(result,indent=2))
    return 0 if result["status"]=="valid_symbolic_proposal" else 1

if __name__=="__main__":raise SystemExit(main())
