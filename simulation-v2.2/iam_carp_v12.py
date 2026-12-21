"""V1.2 single simulation demonstration. No physical robot or LLM API client."""
import argparse,json,sys
from pathlib import Path
from carp_v11b_interface import CoordinationInterface
from iam_carp_v11b import coordinated_recovery
from carp_v12_assistance import assisted_recovery
from carp_v09c_release import FAMILIES,child_args

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scenario",choices=FAMILIES,default="yaw")
    p.add_argument("--seed",type=int,default=2300000)
    p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--memory-file",type=Path)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--provider",choices=("llm_via_operator","human","none","off"),default="llm_via_operator")
    p.add_argument("--assist-after",type=int,default=5)
    a=p.parse_args()
    if a.seed<0 or not 0<=a.assist_after<10:p.error("Invalid seed or assistance threshold")
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a new, empty simulation directory")
    mem=a.memory_file.resolve() if a.memory_file else root/"memory.json"
    import iam_carp_v09b as engine
    original=engine.run_recovery
    interface=CoordinationInterface(("iam_sim",))
    config={"version":"1.2","backend":a.backend,"family":a.scenario,"seed":a.seed,
            "provider":a.provider,"assist_after":a.assist_after,"memory_file":str(mem),
            "mode":"simulation_only","memory_initially_exists":mem.exists()}
    _,args=child_args("dynamic_aem",a.scenario,a.seed,a.iam_root.resolve(),root,mem,a.backend)
    (root/"release_v12.json").write_text(json.dumps({**config,"engine_argv":args},indent=2),encoding="utf-8")
    def wrapped(robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
        def emit(row):
            payload={"episode":robot.episode,"cell":robot.cid,**row}
            with (root/"assistance_v12.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(payload,allow_nan=False)+"\n")
            if row["kind"]=="NEEDS_ASSISTANCE":
                req=row["request"];path=root/("request_"+req["request_id"]+".json")
                path.write_text(json.dumps(req,indent=2,allow_nan=False),encoding="utf-8")
                print("[V12] Request file:",path,flush=True)
        def read_reply(req):
            print("\nCopy the request JSON to ChatGPT (or review it yourself).",flush=True)
            print("Paste the single-line JSON response; candidate 0 declines.",flush=True)
            return input("Assistance response: ")
        provider=read_reply if a.provider in ("human","llm_via_operator") else None
        def run(leased,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
            return assisted_recovery(leased,planning,memory,legacy_memory,audit,emit,provider,
                a.provider,a.assist_after,log,max_steps,max_plans)
        return coordinated_recovery(run,interface,root,robot,planning,memory,legacy_memory,audit,log,max_steps,max_plans)
    engine.run_recovery=wrapped
    old=sys.argv;sys.argv=["iam_carp_v09b.py",*args]
    try:engine.main()
    finally:
        engine.run_recovery=original
        sys.argv=old
if __name__=="__main__":main()
