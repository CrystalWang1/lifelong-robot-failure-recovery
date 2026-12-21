"""Executable bounded search and receding-horizon recovery, no hardware calls here."""
import math
from carp_v09a_registry import bind,state_flags,FIELDS

def feasible(skill,state):
    # The IAM redock skill is offered only before a target is acquired.
    return skill.feasible(state) and (skill.name!="REDOCK_BASE" or not state["visible"])

def rank_plans(state,offers,scorer,max_depth=5,limit=5):
    """Search only bound, live-offered skills; preserve alternative paths.
    scorer(flags, bound_skill, measured_root) returns probability/source metadata.
    Cost is a ranking surrogate, not a calibrated plan success probability.
    """
    if not 1<=max_depth<=8 or not 1<=limit<=100:raise ValueError("Invalid search bound")
    start=state_flags(state)
    if not start["safe"] or start["grasped"]:return []
    def key(s):return tuple(s[k] for k in FIELDS)
    paths=[(start,[],0.,{key(start)})];done=[];cache={}
    for _ in range(max_depth):
        nxt=[]
        for s,steps,cost,visited in paths:
            for skill in offers:
                if not feasible(skill,s):continue
                after=skill.predict_success(s);k=key(after)
                if k in visited:continue
                measured=not steps
                ck=(key(s),skill.contract.identity,skill.preconditions,measured)
                if ck not in cache:cache[ck]=scorer(s,skill,measured)
                score=cache[ck];p=float(score["p"])
                if not math.isfinite(p) or not 0<=p<=1:raise ValueError("Invalid score")
                edge={**score,"action":skill.name,"identity":skill.contract.identity,
                      "predicted_after":after}
                path=steps+[edge];total=cost-math.log(max(.001,p))+.08*skill.contract.cost
                if after["grasped"]:
                    done.append({"actions":[e["action"] for e in path],"rank_cost":total,"steps":path})
                else:nxt.append((after,path,total,visited|{k}))
        paths=nxt
        if not paths:break
    return sorted(done,key=lambda r:(r["rank_cost"],len(r["actions"]),r["actions"]))[:limit]

def run_recovery(robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
    """Reobserve/re-rank after each execution, KEEP only if the suffix still wins.
    planning(state, bound_offers) -> ranked paths; memory(...) learns actual safe outcomes.
    No speculative motion or fabricated observations are executed.
    """
    suffix=[];steps=plans=0
    try:
        while steps<max_steps:
            s=robot.observe();flags=state_flags(s)
            if not flags["safe"]:break
            if robot.goal(s):
                if steps==0:log("SUCCESS");return "SUCCESS"
                break # Never declare an unverified terminal state successful.
            offers=list(robot.available_skills());bound=bind(offers)
            candidates=planning(s,bound)
            if not candidates:
                audit({"kind":"no_plan","step":steps});break
            chosen=candidates[0];names=chosen["actions"]
            keep=bool(suffix and suffix==names)
            if not keep:
                if plans>=max_plans:
                    audit({"kind":"plan_limit","step":steps});break
                plans+=1
                log(("PLAN" if plans==1 else "REPLAN")+": "+" -> ".join(names))
            else:log("KEEP: "+" -> ".join(names))
            audit({"kind":"plan","step":steps,"mode":"KEEP" if keep else "PLAN" if plans==1 else "REPLAN",
                   "candidates":candidates,"selected":names,"plan_count":plans})
            a=next(x for x in offers if x.name==names[0])
            now=robot.observe()
            live=list(robot.available_skills());bound_live=bind(live)
            current=next((b for b in bound_live if b.name==a.name),None)
            if state_flags(now)!=flags or a not in live or current is None or not feasible(current,state_flags(now)) or not a.feasible(now):
                audit({"kind":"stale_offer","step":steps});break
            # Prepare measured context BEFORE the action; never label counterfactuals.
            context=memory.prepare(now,a)
            robot.execute(a);steps+=1;after=robot.observe()
            if not after.safe:
                audit({"kind":"unsafe_after","step":steps,"action":a.name});break
            ok=bool(robot.verify(now,a,after))
            # Preserve the existing V04 episode-log tuple API.
            legacy_memory.retain(now,a,after,ok)
            memory.retain(context,ok)
            audit({"kind":"executed","step":steps,"action":a.name,"verified":ok,
                   "predicted_after":chosen["steps"][0]["predicted_after"],"observed_after":state_flags(after)})
            log(f"EXECUTE {a.name}: verified={ok}")
            if robot.goal(after):
                if ok:log("SUCCESS");return "SUCCESS"
                break
            suffix=names[1:] if ok and chosen["steps"][0]["predicted_after"]==state_flags(after) else []
    except Exception as exc:
        audit({"kind":"error","reason":f"{type(exc).__name__}: {exc}","step":steps})
        log(f"ERROR: {exc}")
    robot.safe_stop(); log("SAFE_STOP");return "SAFE_STOP"
