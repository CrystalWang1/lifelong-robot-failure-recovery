"""Join coordinator ownership transitions to actual V09B recovery and mission outcomes."""
import argparse,json
from pathlib import Path
from collections import Counter,defaultdict
from summarize_v07a import load,describe,read,one
from summarize_v09c import audit_dynamic,parse_memory,require
from carp_v09c_release import scenes

def audit_handoff(events,outcomes):
    by=defaultdict(list)
    for r in events:by[r["episode"]].append(r)
    ids={r["episode"] for r in outcomes}
    require(len(ids)==len(outcomes) and set(by)==ids,"Coordinator/episode identity mismatch")
    counts=Counter()
    for o in outcomes:
        rr=by[o["episode"]];states=[r["state"] for r in rr]
        require(all(r["cell"]==o["cell"] for r in rr),"Coordinator cell mismatch")
        require(states[0]=="NATIVE_REPORT","Missing terminal native report")
        require(rr[0]["status"]=="FAILED" and rr[0]["owner"]=="native","IAM hook did not receive terminal failure")
        expected="path_refused" if o["initial_failure"]=="collision" else o["initial_failure"]
        require(rr[0]["failure"]==expected,"Native failure mismatch")
        require("ERROR" not in states and "BUSY" not in states and "WAIT_NATIVE" not in states,"Unexpected simulation handoff state")
        if o["result"]=="SUCCESS":
            require(states==["NATIVE_REPORT","CARP_ACQUIRED","CARP_RETURNED","RESUME_MISSION"],"Invalid successful handoff")
            require(rr[2]["result"]=="SUCCESS" and rr[3]["source"]=="carp" and rr[3]["owner"]=="mission","Mission resumed without verified CARP success")
        else:
            require(o["result"]=="SAFE_STOP","Unexpected recovery result")
            require(states in (["NATIVE_REPORT","SAFE_STOP"],["NATIVE_REPORT","CARP_ACQUIRED","CARP_RETURNED","SAFE_STOP"]),"Invalid stopped handoff")
            require(rr[-1]["owner"]=="none","Stopped episode retained motion ownership")
        if "CARP_ACQUIRED" in states:
            x=rr[1]
            require(x["owner"]=="carp" and x["safe"] is True and x["native_released"] is True,"Invalid ownership grant")
            require(rr[2]["owner"]=="none","CARP ownership not released")
        else:require(o["steps"]==0,"Actions executed without handoff")
        counts.update(states)
    return dict(counts)

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();root=a.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="1.1A","Not a V11A dataset")
    ss=scenes(cfg["families"],cfg["seed"],cfg["per_family"])
    require([list(x) for x in ss]==cfg["schedule"],"Schedule mismatch")
    policy=cfg["policy"];arm="dynamic_aem" if policy=="aem" else "dynamic_spc"
    rows=[];counts=Counter();pl=Counter();chron=defaultdict(int)
    for f,seed in ss:
        folder=root/f/f"seed_{seed}"/policy
        try:
            r=load(folder,f,seed,"expanded");require(r["valid"],r["reason"])
            receipt=json.loads((folder/"release_v11a.json").read_text(encoding="utf-8"))
            require(all(receipt[k]==v for k,v in {"version":"1.1A","backend":cfg["backend"],"family":f,"seed":seed,"policy":policy,"mode":"cooperative_synchronous_escalation"}.items()),"Release receipt mismatch")
            scene=one(folder/"scenes.jsonl")
            require(scene["policy"]=="valid" and not scene["outside"] and not scene["clearance_conflicts"],"Invalid scene")
            outcomes=read(folder/"episode_outcomes_v07c.jsonl")
            require(len(outcomes)==r["episodes"] and sum(o["result"]=="SUCCESS" for o in outcomes)==r["recovered"],"Recovery count mismatch")
            counts.update(audit_handoff(read(folder/"coordinator_v11a.jsonl"),outcomes))
            st,_,_=audit_dynamic(read(folder/"planner_v09b.jsonl"),r["action_rows"],outcomes);pl.update(st)
            m=parse_memory((folder/"console.txt").read_text(encoding="utf-8",errors="replace"),arm,
                chron[f],sum(bool(o["safe_after"]) for o in r["action_rows"]))
            chron[f]=m["after"];rows.append(r)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:raise RuntimeError(f"{folder}: {exc}") from exc
    if policy=="aem":
        for f in cfg["families"]:
            m=json.loads((root/f/policy/"memory.json").read_text(encoding="utf-8"))
            require(len(m["records"])==chron[f] and m["scope"]["family"]==f,"Memory artifact mismatch")
    summary={"missions":describe(rows),"coordinator":dict(counts),"planner":dict(pl),
             "families":{f:describe([r for r in rows if r["family"]==f]) for f in cfg["families"]}}
    (root/"summary_v11a.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Missions",json.dumps(summary["missions"]))
    print("Coordinator",json.dumps(summary["coordinator"]))
    print("Planner",json.dumps(summary["planner"]))
    for f,m in summary["families"].items():print(f,json.dumps(m))
    print("Audited",len(rows),"missions; eligible initial pick failures only")
if __name__=="__main__":main()
