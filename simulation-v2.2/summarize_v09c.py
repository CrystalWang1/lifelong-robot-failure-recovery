"""Strict matched evaluation audit and reproducible CSV/JSON result exports."""
import argparse,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
from summarize_v07a import load,describe,read,one,write_csv
from carp_v09c_release import ARMS,FAMILIES,DISPATCH,scenes
from carp_v09a_registry import CATALOG,state_flags

def require(ok,msg):
    if not ok:raise ValueError(msg)

def validate_ranked(rec):
    cs=rec["candidates"]
    require(1<=len(cs)<=5,"Candidate count outside limit")
    require(cs[0]["actions"]==rec["selected"],"Selected candidate not ranked first")
    order=[]
    for c in cs:
        aa=c["actions"];st=c["steps"]
        require(1<=len(aa)<=5 and len(aa)==len(st),"Invalid candidate length")
        require(aa==[x["action"] for x in st],"Candidate step identity mismatch")
        total=0.
        for i,e in enumerate(st):
            skill=CATALOG[e["action"]]
            require(e["identity"]==skill.identity,"Wrong skill identity")
            p=float(e["p"]);prior=float(e["prior_p"]);w=float(e["memory_weight"])
            require(math.isfinite(p) and 0<=p<=1 and math.isfinite(prior) and 0<=prior<=1 and math.isfinite(w) and w>=0.,"Invalid score evidence")
            require(e["measured_root"]==(i==0),"Invalid measured/projected distinction")
            require(e["source"] in ("empirical_local","synthetic_prior"),"Unknown score source")
            if i:require(e["source"]=="synthetic_prior" and w==0. and p==prior,"Future state used empirical/memory data")
            total+=-math.log(max(.001,p))+.08*skill.cost
        require(math.isclose(float(c["rank_cost"]),total,abs_tol=1e-9),"Rank cost mismatch")
        require(state_flags(st[-1]["predicted_after"])["grasped"],"Nonterminal candidate")
        order.append((c["rank_cost"],len(aa),aa))
    require(order==sorted(order),"Candidates not in rank order")

def audit_dynamic(log,actual,outcomes):
    """Verify chosen first action and real outcome, then verify KEEP semantics.
    Does not certify physical safety, only consistency of recorded evidence.
    """
    groups=defaultdict(list);real=defaultdict(list);stats=Counter();lengths=Counter();demos=[]
    for e in log:groups[e["episode"]].append(e)
    for a in actual:real[a["episode"]].append(a)
    ids={x["episode"] for x in outcomes}
    require(set(groups)<=ids and set(real)<=ids,"Orphan audit episode")
    for outcome in outcomes:
        ep=outcome["episode"];rows=real[ep];events=groups[ep]
        require(outcome["steps"]==len(rows),"Episode step count mismatch")
        n=0;plans=0;suffix=[];pending=None;terminal=False;verified_last=False
        for e in events:
            k=e["kind"];stats[k]+=1
            require(not terminal,"Event after terminal audit")
            if k=="error":raise ValueError("Planner error: "+e.get("reason",""))
            if k=="plan":
                require(pending is None and e["step"]==n,"Plan step mismatch")
                validate_ranked(e)
                mode=e["mode"];sel=e["selected"]
                if mode=="KEEP":require(bool(suffix) and suffix==sel,"Invalid KEEP")
                else:
                    require(mode==("PLAN" if plans==0 else "REPLAN"),"Invalid plan mode")
                    plans+=1
                require(plans<=6 and e["plan_count"]==plans and n<10,"Plan budget exceeded")
                stats[mode]+=1;stats["candidates"]+=len(e["candidates"]);lengths[len(sel)]+=1
                lead=e["candidates"][0]["steps"][0]
                stats["selected_root_"+lead["source"]]+=1
                stats["selected_memory_supported"]+=lead["memory_weight"]>0
                stats["selected_probability_adjusted"]+=abs(lead["p"]-lead["prior_p"])>1e-9
                pending=e
            elif k in ("executed","unsafe_after"):
                require(pending is not None and n<len(rows),"Action without preceding plan")
                a=rows[n];n+=1
                require(e["step"]==n==a["step"] and e["action"]==a["action"]==pending["selected"][0],"Selected/executed action mismatch")
                before=state_flags(a["before"]);after=state_flags(a["after"])
                require(before["safe"],"Action began unsafe")
                require(bool(a["safe_after"])==after["safe"],"Safety flag mismatch")
                expected=state_flags(pending["candidates"][0]["steps"][0]["predicted_after"])
                if k=="unsafe_after":
                    require(not after["safe"] and not a["verified"],"Unsafe outcome mismatch")
                    terminal=True;verified_last=False;suffix=[]
                else:
                    require(after["safe"] and bool(e["verified"])==bool(a["verified"]),"Verification mismatch")
                    require(state_flags(e["predicted_after"])==expected and state_flags(e["observed_after"])==after,"Observed/predicted state mismatch")
                    verified_last=bool(a["verified"]) and after["grasped"]
                    terminal=after["grasped"]
                    suffix=pending["selected"][1:] if a["verified"] and after==expected else []
                pending=None
            elif k in ("no_plan","plan_limit","stale_offer"):
                require(e["step"]==n,"Stop step mismatch")
                require((pending is not None)==(k=="stale_offer"),"Unexpected outstanding plan")
                pending=None;terminal=True
            else:raise ValueError("Unknown planner event "+k)
        require(n==len(rows) and n<=10 and pending is None,"Incomplete action audit")
        if outcome["result"]=="SUCCESS":require(verified_last,"Successful episode without verified final grasp")
        else:require(outcome["result"]=="SAFE_STOP" and not verified_last,"Unexpected terminal result")
        if outcome["result"]=="SUCCESS" and events:demos.append({"episode":ep,"cell":outcome["cell"],
              "result":outcome["result"],"events":[{k:v for k,v in e.items() if k not in ("candidates",)} for e in events]})
    return dict(stats),dict(lengths),demos

def parse_memory(console,arm,before,safe_actions):
    if arm=="legacy":return {"before":0,"after":0}
    tag="[V08B MEMORY]" if arm=="checkpoint_aem" else "[V09B MEMORY]"
    data=[json.loads(l.split(tag,1)[1]) for l in console.splitlines() if tag in l]
    require(len(data)==1,"Missing/duplicate memory receipt")
    m=data[0];persist=arm!="dynamic_spc"
    require(type(m["before"]) is int and type(m["after"]) is int and m["before"]==(before if persist else 0),"Memory chronology mismatch")
    if arm=="checkpoint_aem":new=m["verified_outcomes"]
    else:
        require(m["persistent"]==persist,"Wrong persistent mode")
        new=safe_actions
    require(type(new) is int and new>=0 and m["after"]==min(100,m["before"]+new),"Unexpected memory count")
    return {"before":m["before"],"after":m["after"]}

def compare(base,candidate):
    require(len(base)==len(candidate),"Unmatched sizes")
    pairs=list(zip(base,candidate))
    both=[(x,y) for x,y in pairs if x["success"] and y["success"]]
    wins=sum(y["success"] and not x["success"] for x,y in pairs);losses=sum(x["success"] and not y["success"] for x,y in pairs)
    return {"matched_scenes":len(pairs),"candidate_only_success":wins,"baseline_only_success":losses,
            "both_success":len(both),"both_fail":len(pairs)-len(both)-wins-losses,
            "success_delta_percentage_points":100*(wins-losses)/len(pairs) if pairs else None,
            "mean_paired_cycle_delta_both_success_s":statistics.mean(y["seconds"]-x["seconds"] for x,y in both) if both else None,
            "mean_paired_action_delta_all_missions":statistics.mean(y["actions"]-x["actions"] for x,y in pairs) if pairs else None}

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();root=a.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="0.9C","Wrong dataset version")
    schedule=scenes(cfg["families"],cfg["seed"],cfg["per_family"])
    require([list(x) for x in schedule]==cfg["schedule"],"Changed schedule")
    arms=cfg["arms"];rows={k:[] for k in arms};stats={k:Counter() for k in arms};lengths={k:Counter() for k in arms};moves={k:Counter() for k in arms}
    chron=defaultdict(int);mission_csv=[];plan_csv=[];demo=None
    for f,seed in schedule:
        offsets=None
        for arm in arms:
            folder=root/f/f"seed_{seed}"/arm
            try:
                r=load(folder,f,seed,DISPATCH[arm][1]);require(r["valid"],r["reason"])
                receipt=json.loads((folder/"release.json").read_text(encoding="utf-8"))
                require(all(receipt[k]==v for k,v in {"version":"0.9C","arm":arm,"family":f,"seed":seed,"backend":cfg["backend"],"engine":DISPATCH[arm][0]}.items()),"Engine/mission identity mismatch")
                status=json.loads((folder/"status.json").read_text(encoding="utf-8"))
                require(status["experiment_arm"]==arm and status["has_trial"],"Status identity mismatch")
                scene=one(folder/"scenes.jsonl")
                require(scene["policy"]=="valid" and not scene["outside"] and not scene["clearance_conflicts"],"Invalid starting scene")
                if offsets is None:offsets=r["offsets"]
                require(offsets==r["offsets"],"Matched scene offsets differ")
                outcomes=read(folder/"episode_outcomes_v07c.jsonl")
                require(len(outcomes)==r["episodes"] and len({x["episode"] for x in outcomes})==len(outcomes),"Episode identity/count mismatch")
                require(sum(x["result"]=="SUCCESS" for x in outcomes)==r["recovered"],"Recovery count mismatch")
                if arm.startswith("dynamic"):
                    log=read(folder/"planner_v09b.jsonl")
                    st,le,examples=audit_dynamic(log,r["action_rows"],outcomes)
                    stats[arm].update(st);lengths[arm].update(le)
                    for rec in log:
                        if rec["kind"]=="plan":
                            lead=rec["candidates"][0]["steps"][0]
                            plan_csv.append({"family":f,"seed":seed,"arm":arm,"episode":rec["episode"],"step":rec["step"],
                                "decision":rec["mode"],"candidate_count":len(rec["candidates"]),"plan":" -> ".join(rec["selected"]),
                                "score_source":lead["source"],"prior_p":lead["prior_p"],"adjusted_p":lead["p"],"memory_weight":lead["memory_weight"]})
                    if arm=="dynamic_aem" and demo is None:
                        example=next((e for e in examples if any(x.get("mode")=="REPLAN" for x in e["events"])),None)
                        if example:demo={"family":f,"seed":seed,**example}
                elif arm=="checkpoint_aem":
                    for d in read(folder/"decisions_v07c.jsonl"):
                        stats[arm]["checkpoint_decisions"]+=1;stats[arm]["memory_changed_choice"]+=bool(d["aem"]["changed"])
                safe_actions=sum(bool(x["safe_after"]) for x in r["action_rows"])
                m=parse_memory((folder/"console.txt").read_text(encoding="utf-8",errors="replace"),arm,chron[f,arm],safe_actions)
                chron[f,arm]=m["after"]
                rows[arm].append(r);moves[arm].update(x["action"] for x in r["action_rows"])
                mission_csv.append({**{k:r[k] for k in ("family","seed","success","seconds","collisions","episodes","recovered","actions","unsafe_after","safe_stops")},
                                    "arm":arm,"memory_before":m["before"],"memory_after":m["after"]})
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:raise RuntimeError(f"{folder}: {exc}") from exc
    for f in cfg["families"]:
        for arm in ("checkpoint_aem","dynamic_aem"):
            if arm not in arms:continue
            m=json.loads((root/f/arm/"memory.json").read_text(encoding="utf-8"))
            require(len(m["records"])==chron[f,arm] and m["scope"]["family"]==f,"Final memory artifact mismatch")
    summary={"version":"0.9C","phase":cfg["phase"],"backend":cfg["backend"],"matched_scenes":len(schedule),"valid_missions":sum(map(len,rows.values())),
             "arms":{},"comparisons":{}}
    for arm in arms:
        d=describe(rows[arm])
        d["mission_success_rate"]=d["successes"]/d["missions"] if d["missions"] else None
        d["episode_recovery_rate"]=d["recovered"]/d["episodes"] if d["episodes"] else None
        summary["arms"][arm]={**d,"families":{f:describe([r for r in rows[arm] if r["family"]==f]) for f in cfg["families"]},
                             "planner":dict(stats[arm]),"selected_plan_lengths":dict(lengths[arm]),"actual_actions":dict(moves[arm])}
        print(arm,json.dumps(summary["arms"][arm]))
    for base,cand in (("legacy","checkpoint_aem"),("legacy","dynamic_aem"),("checkpoint_aem","dynamic_aem"),("dynamic_spc","dynamic_aem")):
        if base in rows and cand in rows:
            k=cand+"_vs_"+base;summary["comparisons"][k]=compare(rows[base],rows[cand])
            print(k,json.dumps(summary["comparisons"][k]))
    write_csv(root/"missions_v09c.csv",mission_csv);write_csv(root/"plans_v09c.csv",plan_csv)
    (root/"summary_v09c.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    if demo:(root/"demo_trace_v09c.json").write_text(json.dumps(demo,indent=2),encoding="utf-8")
    print("Audited",summary["valid_missions"],"missions,",summary["matched_scenes"],"matched scenes")
if __name__=="__main__":main()
