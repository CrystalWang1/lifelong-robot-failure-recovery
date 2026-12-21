"""Held-out matched execution results, not counterfactual replay."""
import argparse,json,math,statistics
from pathlib import Path
from summarize_v07a import load,read,one,describe,write_csv
from carp_v07c_policy import FAMILIES,CHECKPOINT_ACTIONS,PENALTY
from carp_v07b_model import FIELDS

def load_v07c(folder,f,seed,policy):
    r=load(folder,f,seed,policy)
    if not r["valid"]:return r
    try:
        if one(folder/"policy.jsonl")["version"]!="0.7C":raise ValueError("Wrong version")
        decisions=read(folder/"decisions_v07c.jsonl");scores=read(folder/"local_scores_v07c.jsonl")
        episodes=read(folder/"episode_outcomes_v07c.jsonl")
        outcomes={e["episode"]:e for e in episodes}
        if len(outcomes)!=len(episodes) or len(episodes)!=r["episodes"]:raise ValueError("Episode audit mismatch")
        if sum(e["result"]=="SUCCESS" for e in episodes)!=r["recovered"]:raise ValueError("Episode result mismatch")
        keys=[(x["episode"],x["step"]) for x in r["action_rows"]]
        if len(keys)!=len(set(keys)):raise ValueError("Duplicate actions")
        skeys=[(x["episode"],x["step"]) for x in scores]
        if len(skeys)!=len(set(skeys)) or set(skeys)!=set(keys):raise ValueError("Missing or duplicate action scores")
        action_index=dict(zip(keys,r["action_rows"]))
        if any(k[0] not in outcomes for k in keys):raise ValueError("Unmatched action episode")
        for e in episodes:
            if sum(k[0]==e["episode"] for k in keys)!=e["steps"]:raise ValueError("Episode action count mismatch")
        for s in scores:
            a=action_index[s["episode"],s["step"]]
            if a["action"]!=s["action"] or s["status"] not in ("scored","abstain","error"):raise ValueError("Invalid local score join")
            if s["status"]=="scored" and not 0<=s["predicted_verified"]<=1:raise ValueError("Invalid probability")
        if len({x["episode"] for x in decisions})!=len(decisions):raise ValueError("Multiple strategy decisions per episode")
        for d in decisions:
            if d["policy"]!=policy or d["family"]!=f or d["cell"]!=3:raise ValueError("Decision identity mismatch")
            if CHECKPOINT_ACTIONS[f][int(d["selected_alternative"])]!=d["expected_first_action"]:raise ValueError("Decision candidate mismatch")
            a=action_index.get((d["episode"],d["step_before"]+1))
            d["next_action"]=a["action"] if a else None
            d["executed_as_selected"]=bool(a and a["action"]==d["expected_first_action"])
            d["next_action_verified"]=bool(a["verified"]) if a else None
            outcome=outcomes[d["episode"]]
            if outcome["initial_failure"]!=d["observation"]["initial_failure"]:raise ValueError("Initial failure mismatch")
            d["recovered"]=outcome["result"]=="SUCCESS"
            d["remaining_action_seconds"]=sum(float(x["sim_seconds"]) for x in r["action_rows"] if x["episode"]==d["episode"] and x["step"]>d["step_before"])
            d["observed_loss"]=d["remaining_action_seconds"]+PENALTY*(not d["recovered"])
            if a:
                obs=d["observation"]
                for k in FIELDS:
                    value=a["before"][k[6:]] if k.startswith("state_") else a["geometry_before"].get(k)
                    if not same(obs[k],value):raise ValueError(f"Decision snapshot mismatch: {k}")
        r.update(decision_rows=decisions,score_rows=scores,decisions=len(decisions),
                 paired_scored=sum(d["paired_scores"]["status"]=="scored" for d in decisions),
                 sequence_scored=sum(d["sequence_scores"]["status"]=="scored" for d in decisions),
                 alternate_selected=sum(d["selected_alternative"] for d in decisions),
                 legacy_selected=sum(not d["selected_alternative"] for d in decisions),
                 fallback=sum(d["fallback_expanded"] for d in decisions),
                 executed_as_selected=sum(d["executed_as_selected"] for d in decisions),
                 executed_other=sum(d["next_action"] is not None and not d["executed_as_selected"] for d in decisions),
                 no_next_action=sum(d["next_action"] is None for d in decisions),
                 local_scored=sum(s["status"]=="scored" for s in scores),
                 inference_errors=sum(s["status"]=="error" for s in scores)+sum(d["paired_scores"]["status"]=="error" or d["sequence_scores"]["status"]=="error" for d in decisions),
                 paired_recommends_legacy=sum(d["paired_recommends_alternative"] is False for d in decisions),
                 sequence_recommends_legacy=sum(d["sequence_recommends_alternative"] is False for d in decisions))
    except (OSError,ValueError,KeyError,TypeError) as exc:r.update(valid=False,reason=str(exc))
    return r

def same(a,b):
    if a is None or b is None:return a is None and b is None
    return math.isclose(float(a),float(b),rel_tol=1e-5,abs_tol=1e-5)

def same_decision(a,b):
    x,y=a["observation"],b["observation"]
    q,p=a.get("arm_q") or [],b.get("arm_q") or []
    return x["initial_failure"]==y["initial_failure"] and all(same(x[k],y[k]) for k in FIELDS) and len(q)==len(p)==6 and all(same(v,w) for v,w in zip(q,p))

COUNTS=("decisions","paired_scored","sequence_scored","alternate_selected","legacy_selected","fallback","executed_as_selected","executed_other","no_next_action","local_scored","inference_errors","paired_recommends_legacy","sequence_recommends_legacy")

def stats(rows):
    return {**describe(rows),**{k:sum(r[k] for r in rows) for k in COUNTS},
            "mean_all_mission_seconds":statistics.mean(r["seconds"] for r in rows) if rows else None}

def compare(pairs,policy):
    base=[(p["expanded"],p[policy]) for p in pairs]
    both=[y["seconds"]-x["seconds"] for x,y in base if x["success"] and y["success"]]
    return {"candidate_only_success":sum(y["success"] and not x["success"] for x,y in base),
            "expanded_only_success":sum(x["success"] and not y["success"] for x,y in base),
            "both_success":len(both),"both_fail":sum(not x["success"] and not y["success"] for x,y in base),
            "mean_cycle_delta_both_success":statistics.mean(both) if both else None}

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);args=p.parse_args();root=args.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    if cfg["version"]!="0.7D":p.error("Wrong benchmark version")
    policies=cfg["policies"];rows=[];matched=[];issues=[];ck=[];decision_rows=[];local_rows=[]
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["seed"]+10000*FAMILIES.index(f)+i
            runs={k:load_v07c(root/f/f"seed_{seed}"/k,f,seed,"expanded" if k=="sequential" else k) for k in policies}
            for k,r in runs.items():
                r["policy"]=k
                if k=="sequential" and r["valid"] and any(x.get("variant")!="sequential9" for x in r["intervention_rows"]):r.update(valid=False,reason="Wrong burst variant")
            rows.extend(runs.values())
            if not all(r["valid"] for r in runs.values()) or any(r["offsets"]!=runs["expanded"]["offsets"] for r in runs.values()):
                issues.append({"family":f,"seed":seed,"reason":"Invalid process or scene mismatch","invalid":{k:r["reason"] for k,r in runs.items() if not r["valid"]}})
                continue
            matched.append(runs)
            # If all arms reach one identical checkpoint, compare the actual selected trajectories.
            ds={k:r["decision_rows"] for k,r in runs.items()}
            exact=all(len(v)==1 for v in ds.values()) and all(same_decision(v[0],ds["expanded"][0]) for v in ds.values())
            for k,v in ds.items():
                ck.append({"family":f,"seed":seed,"policy":k,"decisions":len(v),"all_arms_match":exact,
                           "selected_alternative":v[0]["selected_alternative"] if len(v)==1 else None,
                           "executed_as_selected":v[0]["executed_as_selected"] if len(v)==1 else None})
    for r in rows:
        if not r["valid"]:continue
        ident={k:r[k] for k in ("family","seed","policy")}
        for d in r["decision_rows"]:
            decision_rows.append({**ident,**{k:v for k,v in d.items() if k not in ("observation","sequence_scores","paired_scores","arm_q")},
                **d["observation"],"paired_status":d["paired_scores"]["status"],"paired_reason":d["paired_scores"].get("reason"),
                "paired_delta_loss":d["paired_scores"].get("alternative_minus_legacy_illustrative_loss"),
                "sequence_status":d["sequence_scores"]["status"],"sequence_reason":d["sequence_scores"].get("reason")})
        index={(a["episode"],a["step"]):a for a in r["action_rows"]}
        for s in r["score_rows"]:
            a=index[s["episode"],s["step"]];local_rows.append({**ident,**s,"verified":a["verified"],"safe_after":a["safe_after"],"sim_seconds":a["sim_seconds"]})
    report={"backend":cfg["backend"],"processes_expected":len(rows),"valid_processes":sum(r["valid"] for r in rows),"matched_scenes":len(matched),
            "excluded":issues,"families":{},"overall":{},"all_arm_matched_checkpoints":sum(x["all_arms_match"] for x in ck if x["policy"]=="expanded"),
            "collisions_all_valid_processes":sum(r["collisions"] for r in rows if r["valid"])}
    for name,pairs in [("overall",matched),*((f,[p for p in matched if p["expanded"]["family"]==f]) for f in cfg["families"])]:
        t={"matched_scenes":len(pairs),"policies":{k:stats([p[k] for p in pairs]) for k in policies},
           "paired_vs_expanded":{k:compare(pairs,k) for k in policies if k!="expanded"}}
        exact_pairs=[p for p in pairs if all(len(r["decision_rows"])==1 for r in p.values())
                     and all(same_decision(r["decision_rows"][0],p["expanded"]["decision_rows"][0]) for r in p.values())]
        t["matched_checkpoint_outcomes"]={}
        for k in policies:
            ds=[p[k]["decision_rows"][0] for p in exact_pairs]
            t["matched_checkpoint_outcomes"][k]={"checkpoints":len(ds),"recovered":sum(d["recovered"] for d in ds),
                "mean_remaining_action_seconds":statistics.mean(d["remaining_action_seconds"] for d in ds) if ds else None,
                "mean_observed_loss":statistics.mean(d["observed_loss"] for d in ds) if ds else None}
        if name=="overall":report["overall"]=t
        else:report["families"][name]=t
    (root/"summary_v07d.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_csv(root/"missions_v07d.csv",[{k:v for k,v in r.items() if k not in ("offsets","action_rows","intervention_rows","episode_rows","decision_rows","score_rows")} for r in rows])
    write_csv(root/"decisions_v07d.csv",decision_rows);write_csv(root/"local_scores_v07d.csv",local_rows);write_csv(root/"checkpoint_matches_v07d.csv",ck)
    print("Backend",cfg["backend"],"valid processes",report["valid_processes"],"/",len(rows),"matched scenes",len(matched),"matched checkpoints (all arms)",report["all_arm_matched_checkpoints"])
    for name,t in [("overall",report["overall"]),*report["families"].items()]:
        print(name)
        for k,r in t["policies"].items():
            print(" ",k,"missions",r["successes"],"/",r["missions"],"collisions",r["collisions"],"recovered",r["recovered"],"/",r["episodes"],
                  "decisions",r["decisions"],"paired scored",r["paired_scored"],"legacy selected",r["legacy_selected"],
                  "fallback",r["fallback"],"inference errors",r["inference_errors"],"selected executed",r["executed_as_selected"],"other executed",r["executed_other"],"cycle",r["mean_success_seconds"],"interventions",r["intervention_verified"],"/",r["intervention_attempts"])
        print(" paired vs expanded",json.dumps(t["paired_vs_expanded"]))
        print(" matched checkpoint recovery/loss",json.dumps(t["matched_checkpoint_outcomes"]))
    if issues: print("Excluded",len(issues),"scene sets; inspect summary_v07d.json")
if __name__=="__main__":main()
