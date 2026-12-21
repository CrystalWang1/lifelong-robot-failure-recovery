"""V2.1 simulation-only local-first recovery and optional semantic consultation."""
import argparse,json,sys,os
from carp_v20_provider import AutomaticProvider
from carp_v21_library import load_registry,lookup,route,digest,POLICIES
from pathlib import Path
from carp_v20_diagnostics import diagnose
from carp_v11b_interface import CoordinationInterface
from iam_carp_v11b import coordinated_recovery
from carp_v21_generation import generative_recovery, score_path
from carp_v09c_release import FAMILIES,child_args

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scenario",choices=FAMILIES,default="yaw")
    p.add_argument("--seed",type=int,default=2300000)
    p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--memory-file",type=Path)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--provider",choices=("ollama","openai","llm_via_operator","human","none","off","library","auto","local"),default="local")
    p.add_argument("--assist-after",type=int,default=0)
    p.add_argument("--assist-rounds",type=int,choices=(1,2),default=2)
    p.add_argument("--arbitration-mode",choices=("intent-only",),default="intent-only")
    p.add_argument("--candidate-context",choices=("hidden",),default="hidden")
    p.add_argument("--skill-library",type=Path)
    p.add_argument("--reuse-policy",choices=POLICIES,default="exact")
    p.add_argument("--fallback-provider",choices=("ollama","openai"),default="ollama")
    p.add_argument("--llm-model",help="Installed Ollama model or accessible OpenAI model")
    p.add_argument("--llm-timeout",type=float,default=45)
    p.add_argument("--consultation-policy",choices=("local-first","consult-first"),default="local-first")
    a=p.parse_args()
    if not 1<=a.llm_timeout<=120:p.error("LLM timeout must be 1–120 seconds")
    if a.provider in ("ollama","openai","auto") and not (a.llm_model or "").strip():
        p.error("Specify --llm-model for automatic assistance")
    if (a.provider=="openai" or a.provider=="auto" and a.fallback_provider=="openai") and not os.environ.get("OPENAI_API_KEY","").strip():
        p.error("Set OPENAI_API_KEY before choosing the cloud provider")
    if a.provider in ("library","auto") and (a.skill_library is None or a.arbitration_mode!="intent-only"):
        p.error("Library replay requires --skill-library and --arbitration-mode intent-only")
    if a.provider not in ("library","auto") and a.skill_library is not None:p.error("Skill library is only used in library mode")
    if a.provider not in ("library","auto") and a.reuse_policy!="exact":p.error("Reuse policy is only used in library mode")
    registry=load_registry(a.skill_library) if a.provider in ("library","auto") else None
    if a.seed<0 or not 0<=a.assist_after<10:p.error("Invalid seed or assistance threshold")
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a new, empty simulation directory")
    mem=a.memory_file.resolve() if a.memory_file else root/"memory.json"
    import iam_carp_v09b as engine
    original=engine.run_recovery
    original_rank=engine.rank_plans
    interface=CoordinationInterface(("iam_sim",))
    config={"version":"2.1","consultation_policy":a.consultation_policy,"fallback_provider":a.fallback_provider if a.provider=="auto" else None,"reuse_policy":a.reuse_policy,"max_assistance_rounds":a.assist_rounds,"provider_profile":"evidence_v20","candidate_context":a.candidate_context,"arbitration_mode":a.arbitration_mode,"backend":a.backend,"family":a.scenario,"seed":a.seed,
            "provider":a.provider,"llm_model":a.llm_model,"llm_timeout":a.llm_timeout,"assist_after":a.assist_after,"memory_file":str(mem),
            "mode":"simulation_only","memory_initially_exists":mem.exists()}
    scope={k:config[k] for k in ("family","seed","backend")}
    config["library_sha256"]=digest(registry) if registry is not None else None
    if registry is not None:
        (root/"library_snapshot_v21.json").write_text(json.dumps(registry,indent=2),encoding="utf-8")
    _,args=child_args("dynamic_aem",a.scenario,a.seed,a.iam_root.resolve(),root,mem,a.backend)
    (root/"release_v21.json").write_text(json.dumps({**config,"engine_argv":args},indent=2),encoding="utf-8")
    def wrapped(robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
        def emit(row):
            if row["kind"]=="NEEDS_ASSISTANCE":
                # Read only the adapter's existing diagnostic code at replan time.
                # Never infer a collision from a safe failure or fabricate a code.
                req=row["request"]
                req["arbitration_mode"]=a.arbitration_mode
                req["reuse_policy"]=a.reuse_policy
                req["library_matches"],req["library_lookup_audit"]=lookup(registry,req,scope,a.reuse_policy) if registry is not None else ([],[])
                code=getattr(robot,"last_failure",None)
                req["adapter_last_failure_kind"]=(
                    code if req["assist_round"]==2 and code in
                    ("collision","grasp","perception","motion","planning","navigation") else None)
                req["scenario_profile"]=a.scenario
                req["diagnostic_evidence"]=diagnose(req)
                req["provider"],req["routing_reason"]=route(config,req)
            payload={"episode":robot.episode,"cell":robot.cid,**row}
            with (root/"assistance_v21.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(payload,allow_nan=False)+"\n")
            if row["kind"]=="NEEDS_ASSISTANCE":
                req=row["request"];path=root/("request_"+req["request_id"]+".json")
                path.write_text(json.dumps(req,indent=2,allow_nan=False),encoding="utf-8")
                print("[V21] Request file:",path,flush=True)
        def read_reply(req):
            print("\nCopy the request JSON to ChatGPT (or review it yourself).",flush=True)
            print("Paste the single-line JSON response; an empty alternatives list declines.",flush=True)
            return input("Assistance response: ")
        provider=read_reply if a.provider in ("human","llm_via_operator") else None
        if a.provider in ("library","auto"):
            def library_reply(req):
                paths=[]
                for r in req["library_matches"]:
                    if r["actions"] not in paths:paths.append(r["actions"])
                return json.dumps({"request_id":req["request_id"],"alternatives":paths})
            provider=library_reply
            if a.provider=="auto":
                def hybrid_reply(req):
                    if req["provider"]=="library":return library_reply(req)
                    return AutomaticProvider(a.fallback_provider,a.llm_model,a.llm_timeout,emit,candidate_context=a.candidate_context)(req)
                provider=hybrid_reply
        if a.provider in ("ollama","openai"):
            provider=AutomaticProvider(a.provider,a.llm_model,a.llm_timeout,emit,candidate_context=a.candidate_context)
        # Capture the exact original scorer on each planning call, without
        # modifying the frozen models, their hashes, or any existing file.
        latest = {}
        def capture(state, bound, scorer, *args, **kwargs):
            latest.update(state=state, bound=bound, scorer=scorer)
            return original_rank(state,bound,scorer,*args,**kwargs)
        def score_proposal(state,bound,actions):
            if latest.get("state") is not state or latest.get("bound") is not bound:
                raise ValueError("Stale scoring context")
            return score_path(state,bound,actions,latest["scorer"])
        def run(leased,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
            return generative_recovery(leased,planning,score_proposal,memory,legacy_memory,
                audit,emit,provider,a.provider,a.assist_after,log,max_steps,max_plans,a.assist_rounds)
        engine.rank_plans=capture
        try:
            return coordinated_recovery(run,interface,root,robot,planning,memory,legacy_memory,audit,log,max_steps,max_plans)
        finally:
            engine.rank_plans=original_rank
    engine.run_recovery=wrapped
    old=sys.argv;sys.argv=["iam_carp_v09b.py",*args]
    try:engine.main()
    finally:
        engine.run_recovery=original
        sys.argv=old
if __name__=="__main__":main()
