"""Read-only completion probe; no robot, frozen model or motion claims."""
import argparse,json
from pathlib import Path
from carp_v146_symbolic import parse_alternatives, pool, geometry
from carp_v146_provider import AutomaticProvider

def main():
    p=argparse.ArgumentParser()
    p.add_argument("request",type=Path)
    p.add_argument("--arbitration-mode",choices=("hybrid","intent-only"),default="hybrid")
    p.add_argument("--actions",nargs="+",help="Replay a previously observed raw proposal without contacting the LLM")
    p.add_argument("--llm-model",default="qwen2.5:7b")
    p.add_argument("--llm-timeout",type=float,default=120)
    p.add_argument("--candidate-context",choices=("shown","hidden"),default="hidden")
    a=p.parse_args()
    try:
        req=json.loads(a.request.read_text(encoding="utf-8"))
        req["arbitration_mode"]=a.arbitration_mode
        if a.actions:
            reply=json.dumps({"request_id":req["request_id"],"alternatives":[a.actions]})
        else:
            reply=AutomaticProvider("ollama",a.llm_model,a.llm_timeout,lambda _:None,
                                    candidate_context=a.candidate_context)(req)
        alternatives=parse_alternatives(reply,req)
        reports,rows=pool(req,alternatives)
        for r in rows:r["geometry"]=geometry(req,r["actions"])
        print(json.dumps({"status":"symbolic_preview" if rows else "no_completable_proposal",
                         "completion_reports":reports,"eligible_pool":rows,
                         "frozen_model_ranking_performed":False,"motion_executed":False},indent=2))
        return 0 if rows else 1
    except (ValueError,KeyError,TypeError,OSError) as e:
        print(json.dumps({"status":"failed","reason":str(e),"motion_executed":False}))
        return 2
if __name__=="__main__":raise SystemExit(main())
