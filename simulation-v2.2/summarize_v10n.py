"""Strict paired analysis of novel failure adaptation (no data exclusion from primary outcome)."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict,Counter
from summarize_v07a import load,describe,read,one,write_csv
from summarize_v09c import require,audit_dynamic,parse_memory,compare
from carp_v09c_release import sha
from carp_v10n_experiment import (ARMS,FAMILIES,PROFILES,YAW_BAND,FIELDS,global_bounds,verify_band_novel,
                                 within_band,schedule,block,engine_args,outside_fields)
HERE=Path(__file__).resolve().parent

def first_checkpoint(r,log,outcomes,bounds):
    # Restrict to FIRST recovery decision of the mission: no within-mission
    # learning before it. A preceding non-Cell-3 episode is not silently skipped.
    if not log or log[0]["kind"]!="plan" or log[0]["step"]!=0 or log[0]["cell"]!=3:return None
    if not r["action_rows"]:return None
    e=log[0];a=r["action_rows"][0]
    if a["episode"]!=e["episode"] or a["step"]!=1 or a["cell"]!=3:return None
    outcome=next(o for o in outcomes if o["episode"]==a["episode"])
    g=a["geometry_before"];out,missing=outside_fields(g,bounds)
    lead=e["candidates"][0]["steps"][0]
    # The checked pre-action observation is a diagnostic, not a filter on mission success.
    return {"before":a["before"],"geometry":g,"initial_failure":outcome["initial_failure"],
        "episode_recovered":outcome["result"]=="SUCCESS","episode_steps":outcome["steps"],
        "plan":e["selected"],"action":lead["action"],"source":lead["source"],"reason":lead.get("reason"),
        "prior_p":lead["prior_p"],"p":lead["p"],"weight":lead["memory_weight"],
        "ood_fields":out,"missing_fields":missing}

def matched_checkpoint(x,y):
    if x is None or y is None:return False
    if x["before"]!=y["before"] or x["initial_failure"]!=y["initial_failure"]:return False
    def eq(a,b):
        try:return math.isclose(float(a),float(b),rel_tol=1e-5,abs_tol=1e-5)
        except (TypeError,ValueError):return False
    gx,gy=x["geometry"],y["geometry"]
    if not all(eq(gx.get(k),gy.get(k)) for k in FIELDS):return False
    qx,qy=gx.get("arm_q",[]),gy.get("arm_q",[])
    return len(qx)==len(qy)==6 and all(eq(a,b) for a,b in zip(qx,qy))

def paired_row(pair):
    x,y=pair;cx,cy=x["first"],y["first"]
    matched=matched_checkpoint(cx,cy)
    ood=bool(matched and cx["ood_fields"] and cy["ood_fields"])
    d={"family":x["family"],"seed":x["seed"],"block":x["block"],"index":x["index"],
       "spc_success":x["success"],"aem_success":y["success"],"success_delta":int(y["success"])-int(x["success"]),
       "spc_actions":x["actions"],"aem_actions":y["actions"],"spc_recovered":x["recovered"],"aem_recovered":y["recovered"],
       "spc_seconds":x["seconds"],"aem_seconds":y["seconds"],"aem_memory_before":y["memory_before"],
       "aem_memory_after":y["memory_after"],"matched_first_checkpoint":matched,"ood_matched_first":ood,
       "first_plan_changed":(cx["plan"]!=cy["plan"]) if matched else None,
       "first_action_changed":(cx["action"]!=cy["action"]) if matched else None}
    for name,c in (("spc",cx),("aem",cy)):
        if c is None:continue
        d.update({name+"_first_"+k:(" -> ".join(v) if k=="plan" else ";".join(v) if k in ("ood_fields","missing_fields") else v)
             for k,v in c.items() if k not in ("before","geometry")})
        d[name+"_measured_yaw_deg"]=math.degrees(c["geometry"]["cell_yaw_rad"]) if c["geometry"].get("cell_yaw_rad") is not None else None
    return d

def group_summary(pairs):
    x=[p[0] for p in pairs];y=[p[1] for p in pairs]
    diags=[paired_row(p) for p in pairs];matched=[d for d in diags if d["matched_first_checkpoint"]]
    novelty=[d for d in diags if d["ood_matched_first"]]
    def first_stats(rows):
        return {"observed":len(rows),"plan_changed":sum(bool(r["first_plan_changed"]) for r in rows),
                "action_changed":sum(bool(r["first_action_changed"]) for r in rows),
                "persistent_memory_supported":sum(r.get("aem_first_weight",0)>0 for r in rows),
                "persistent_memory_adjusted_selected_p":sum(abs(r.get("aem_first_p",0)-r.get("aem_first_prior_p",0))>1e-9 for r in rows)}
    def arm_stats(rows):
        d=describe(rows)
        d["memory_supported_selected_roots"]=sum(r["stats"].get("selected_memory_supported",0) for r in rows)
        d["memory_adjusted_selected_roots"]=sum(r["stats"].get("selected_probability_adjusted",0) for r in rows)
        d["empirical_selected_roots"]=sum(r["stats"].get("selected_root_empirical_local",0) for r in rows)
        d["synthetic_selected_roots"]=sum(r["stats"].get("selected_root_synthetic_prior",0) for r in rows)
        d["first_measured_cell3"]=sum(r["first"] is not None for r in rows)
        d["first_globally_ood"]=sum(bool(r["first"] and r["first"]["ood_fields"]) for r in rows)
        d["first_ood_fields"]=dict(Counter(k for r in rows if r["first"] for k in r["first"]["ood_fields"]))
        return d
    novelpairs=[p for p,d in zip(pairs,diags) if d["ood_matched_first"]]
    return {"spc":arm_stats(x),"aem":arm_stats(y),"paired":compare(x,y),
            "matched_first_checkpoint":first_stats(matched),"ood_matched_first_checkpoint":first_stats(novelty),
            "ood_first_subset_paired":compare([p[0] for p in novelpairs],[p[1] for p in novelpairs])}

def summarize(root):
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    require(cfg["version"]=="1.0N" and cfg["arms"]==list(ARMS) and cfg["families"]==list(FAMILIES),"Wrong experiment configuration")
    require(cfg["phase"] in ("pilot","evaluation") and cfg["backend"] in ("pybullet","stub"),"Wrong phase/backend")
    require(cfg["phase"]!="evaluation" or (cfg["backend"]=="pybullet" and cfg["seed"]>=2700000 and cfg["per_family"]>=20),"Evaluation protocol mismatch")
    require(cfg["settings"]=={k:list(v) for k,v in PROFILES.items()} and cfg["yaw_band_deg"]==list(YAW_BAND),"Changed held-out profile")
    seq=schedule(cfg["seed"],cfg["per_family"]);require(cfg["schedule"]==[list(x) for x in seq],"Changed schedule")
    manifest_path=HERE/"models_v07b/manifest.json"
    require(sha(manifest_path)==cfg["hashes"]["models_v07b/manifest.json"],"Manifest hash mismatch")
    bounds=global_bounds(json.loads(manifest_path.read_text(encoding="utf-8")))
    require(bounds==cfg["padded_empirical_envelope"],"Measured novelty envelope changed");verify_band_novel(bounds)
    per=cfg["per_family"];chron=defaultdict(int);pairs=[];missions=[];plans=[]
    for j,(family,s) in enumerate(seq):
        i=j%per;pair=[]
        for arm in ARMS:
            folder=root/family/f"seed_{s}"/arm
            try:
                r=load(folder,family,s,"expanded");require(r["valid"],r["reason"])
                status=json.loads((folder/"status.json").read_text(encoding="utf-8"))
                require(status["experiment_arm"]==arm and status["has_trial"] and status["index"]==i and status["block"]==block(i,per),"Status misidentified")
                rec=json.loads((folder/"novel_release.json").read_text(encoding="utf-8"))
                require(all(rec[k]==v for k,v in {"version":"1.0N","arm":arm,"family":family,"seed":s,
                    "backend":cfg["backend"],"engine":"iam_carp_v09b","yaw_band_deg":list(YAW_BAND),"profile":list(PROFILES[family])}.items()),"Novel release identity mismatch")
                argv=rec["engine_argv"]
                def val(k):return argv[argv.index(k)+1]
                _,expected=engine_args(arm,family,s,val("--iam-root"),val("--dataset"),val("--memory-file"),cfg["backend"])
                require(argv==expected,"Engine argument mismatch")
                scene=one(folder/"scenes.jsonl")
                require(scene["policy"]=="valid" and not scene["outside"] and not scene["clearance_conflicts"],"Invalid scene")
                require(within_band({int(k):v for k,v in scene["offsets"].items()}),"Cell 3 outside held-out yaw band")
                if pair:require(pair[0]["offsets"]==r["offsets"],"Scene mismatch")
                outcomes=read(folder/"episode_outcomes_v07c.jsonl")
                require(len(outcomes)==r["episodes"] and len({x["episode"] for x in outcomes})==len(outcomes),"Episode count mismatch")
                require(sum(o["result"]=="SUCCESS" for o in outcomes)==r["recovered"],"Recovery count mismatch")
                log=read(folder/"planner_v09b.jsonl")
                st,_,_=audit_dynamic(log,r["action_rows"],outcomes)
                m=parse_memory((folder/"console.txt").read_text(encoding="utf-8",errors="replace"),arm,chron[family,arm],
                               sum(bool(a["safe_after"]) for a in r["action_rows"]))
                chron[family,arm]=m["after"]
                first=first_checkpoint(r,log,outcomes,bounds)
                if first and (arm=="dynamic_spc" or m["before"]==0):
                    require(first["weight"]==0,"Memory on first decision of cold mission")
                if first and first["ood_fields"]:
                    require(first["source"]=="synthetic_prior","Empirical prediction outside global envelope")
                r.update(block=block(i,per),index=i,first=first,stats=st,memory_before=m["before"],memory_after=m["after"])
                pair.append(r)
                missions.append({**{k:r[k] for k in ("family","seed","block","index","success","seconds","collisions","episodes","recovered","actions","unsafe_after","safe_stops","memory_before","memory_after")},
                    "arm":arm,"initial_cell3_yaw_deg":math.degrees(scene["offsets"]["3"][2]),"first_checkpoint_ood":bool(first and first["ood_fields"]),
                    "first_checkpoint_observed":first is not None})
                for e in log:
                    if e["kind"]!="plan":continue
                    a=e["candidates"][0]["steps"][0]
                    plans.append({"family":family,"seed":s,"block":block(i,per),"arm":arm,"episode":e["episode"],"step":e["step"],"cell":e["cell"],
                        "plan":" -> ".join(e["selected"]),"mode":e["mode"],"source":a["source"],"reason":a.get("reason"),"prior_p":a["prior_p"],"p":a["p"],"memory_weight":a["memory_weight"]})
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:raise RuntimeError(f"{folder}: {exc}") from exc
        pairs.append(pair)
    for family in FAMILIES:
        require(not (root/family/"dynamic_spc"/"memory.json").exists(),"SPC leaked persistent history")
        memory=json.loads((root/family/"dynamic_aem"/"memory.json").read_text(encoding="utf-8"))
        scope=memory["scope"]
        require(scope["family"]==family and scope["backend"]==cfg["backend"] and scope["version"]=="0.9B-action","Memory scope mismatch")
        require(all(cfg["hashes"].get(k.replace("\\","/"))==v for k,v in scope["hashes"].items()),"Memory model scope hash mismatch")
        require(len(memory["records"])==chron[family,"dynamic_aem"] and all(r["family"]==family for r in memory["records"]),"Memory final count/scope mismatch")
    diag=[paired_row(p) for p in pairs]
    summary={"version":"1.0N","phase":cfg["phase"],"backend":cfg["backend"],"matched_scenes":len(pairs),
             "valid_missions":2*len(pairs),"overall":group_summary(pairs),"streams":{}}
    for f in (*FAMILIES,"overall"):
        subset=[p for p in pairs if f=="overall" or p[0]["family"]==f]
        early=group_summary([p for p in subset if p[0]["block"]=="early"])
        late=group_summary([p for p in subset if p[0]["block"]=="late"])
        summary["streams"][f]={"early":early,"late":late,
           "change_in_aem_minus_spc_success_gap_pp":late["paired"]["success_delta_percentage_points"]-early["paired"]["success_delta_percentage_points"]}
        print(f,flush=True)
        for name,v in (("early",early),("late",late)):
            x,y=v["spc"],v["aem"];p=v["paired"];cp=v["ood_matched_first_checkpoint"]
            print(f"  {name}: SPC {x['successes']}/{x['missions']} AEM {y['successes']}/{y['missions']}; recovered {x['recovered']}/{x['episodes']} vs {y['recovered']}/{y['episodes']}; collisions {x['collisions']}/{y['collisions']}; paired wins AEM/SPC {p['candidate_only_success']}/{p['baseline_only_success']}; OOD first pairs {cp['observed']}; AEM memory supported {cp['persistent_memory_supported']}; first plans changed {cp['plan_changed']}")
        print("  change in paired success gap (percentage points):",summary["streams"][f]["change_in_aem_minus_spc_success_gap_pp"])
    print("Overall paired comparison:",json.dumps(summary["overall"]["paired"]))
    print("Overall OOD first-checkpoint evidence:",json.dumps(summary["overall"]["ood_matched_first_checkpoint"]))
    print("Final retained AEM records:",{f:chron[f,"dynamic_aem"] for f in FAMILIES})
    write_csv(root/"missions_v10n.csv",missions);write_csv(root/"paired_v10n.csv",diag);write_csv(root/"plans_v10n.csv",plans)
    (root/"summary_v10n.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print("Audited",summary["valid_missions"],"missions,",summary["matched_scenes"],"matched scenes")
    return summary
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();summarize(a.dataset)
if __name__=="__main__":main()
