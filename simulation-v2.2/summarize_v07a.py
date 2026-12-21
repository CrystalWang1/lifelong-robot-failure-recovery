"""Summarize paired missions and actual intervention outcomes; export measured action rows."""
import argparse,csv,json,statistics,math
from pathlib import Path
from collections import Counter
from run_v07a_paired import FAMILIES,ALT

def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []
def one(p):
    rows=read(p)
    if len(rows)!=1:raise ValueError(f"Expected one row in {p.name}, got {len(rows)}")
    return rows[0]
def load(folder,f,seed,policy):
    r={"family":f,"seed":seed,"policy":policy,"valid":False,"reason":""}
    identity={k:r[k] for k in ("family","seed","policy")}
    try:
        st=json.loads((folder/"status.json").read_text(encoding="utf-8"))
        if any(st[k]!=r[k] for k in identity):raise ValueError("Status identity mismatch")
        if st["exit_code"]!=0:raise ValueError(f"exit={st['exit_code']} timeout={st.get('timeout')}")
        t=one(folder/"trials.jsonl"); scene=one(folder/"scenes.jsonl")
        if t["metrics"]["seed"]!=seed or scene["seed"]!=seed or scene["scenario"]!=f:raise ValueError("Scene identity mismatch")
        if one(folder/"policy.jsonl")["policy"]!=policy:raise ValueError("Policy mismatch")
        m=t["metrics"]; actions=read(folder/"actions.jsonl"); interventions=read(folder/"interventions.jsonl")
        if any(x.get("injected_action") for x in actions):raise ValueError("Unexpected injected action")
        episodes=[x for file in folder.glob("episodes_*.jsonl") for x in read(file)]
        # Legacy episode log lacks episode UUID; action order and cell can be used for descriptive estimates only.
        r.update(valid=True,success=bool(m["success"] and m["collisions_total"]==0 and m["transfers_ok"]==m["transfers_planned"]),
                 seconds=float(m["cycle_time_s"]),collisions=int(m["collisions_total"]),episodes=len(episodes),
                 recovered=sum(e["result"]=="SUCCESS" for e in episodes),safe_stops=sum(e["result"]=="SAFE_STOP" for e in episodes),
                 actions=len(actions),unsafe_after=sum(not a["safe_after"] for a in actions),offsets=scene["offsets"],
                 intervention_attempts=len(interventions),intervention_verified=sum(x["verified"] for x in interventions),
                 action_rows=actions,intervention_rows=interventions,episode_rows=episodes)
    except (OSError,ValueError,KeyError,TypeError) as exc:r.update(valid=False,reason=str(exc))
    return r
def describe(rows):
    ok=[r for r in rows if r["success"]]
    return {"missions":len(rows),"successes":len(ok),"mean_success_seconds":statistics.mean(r["seconds"] for r in ok) if ok else None,
            **{k:sum(r[k] for r in rows) for k in ("collisions","episodes","recovered","safe_stops","actions","unsafe_after","intervention_attempts","intervention_verified")}}
def write_csv(p,rows):
    if not rows:p.write_text("",encoding="utf-8");return
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));w.writeheader();w.writerows(rows)
def paired_checkpoints(pairs):
    """Match first observed candidate checkpoint per cell, not imagined outcomes."""
    result=[]
    comparison={"yaw":("RETRY_GRASP","RETRY_GRASP_YAW_ALIGNED"),"perception":("REACQUIRE_OBJECT","REACQUIRE_BURST"),"dock":("REACQUIRE_OBJECT","REDOCK_BASE")}
    for base,alt in pairs:
        family=base["family"]; names=comparison[family]
        for cell in (1,3):
            first=[]
            for run,name in zip((base,alt),names):
                aa=[a for a in run["action_rows"] if a["cell"]==cell]
                if aa: aa=[a for a in aa if a["episode"]==aa[0]["episode"]]
                first.append(next((a for a in aa if a["action"]==name),None))
            x,y=first
            if x is None and y is None:continue
            r={"family":family,"seed":base["seed"],"cell":cell,"baseline_action":names[0],"alternative_action":names[1],
               "baseline_executed":x is not None,"alternative_executed":y is not None,"same_checkpoint":False}
            if x is not None:r.update(baseline_verified=int(x["verified"]),baseline_seconds=x["sim_seconds"])
            if y is not None:r.update(alternative_verified=int(y["verified"]),alternative_seconds=y["sim_seconds"])
            if x is not None and y is not None:
                gx=x["geometry_before"];gy=y["geometry_before"]
                fields=("dock_error_m","dock_yaw_error_rad","cell_yaw_rad","grasp_yaw_error_rad","object_displacement_norm","nearest_center_norm","nearest_aabb_gap_norm","tcp_grasp_distance_norm")
                def same(k):
                    a,b=gx.get(k),gy.get(k)
                    return a is not None and b is not None and math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-5)
                qx,qy=gx.get("arm_q",[]),gy.get("arm_q",[])
                same_q=len(qx)==len(qy)==6 and all(math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-5) for a,b in zip(qx,qy))
                r["same_checkpoint"]=x["before"]==y["before"] and all(same(k) for k in fields) and same_q
            r["comparison_type"]="distinct action effects; use sequence outcomes" if family=="dock" else "same symbolic action effects"
            result.append(r)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();root=a.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"));allrows=[];pairs=[];issues=[]
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["seed"]+10000*FAMILIES.index(f)+i
            pair=[load(root/f/f"seed_{seed}"/policy,f,seed,policy) for policy in ("legacy",ALT[f])]
            allrows.extend(pair)
            if not all(r["valid"] for r in pair) or pair[0]["offsets"]!=pair[1]["offsets"]:
                issues.append({"family":f,"seed":seed,"reason":"Invalid process or scene mismatch"});continue
            pairs.append(pair)
    report={"backend":cfg["backend"],"processes_expected":len(allrows),"valid_processes":sum(r["valid"] for r in allrows),"matched_scenes":len(pairs),"excluded":issues,"families":{}}
    for f in cfg["families"]:
        p=[pair for pair in pairs if pair[0]["family"]==f];base=[x[0] for x in p];alt=[x[1] for x in p]
        both=[y["seconds"]-x["seconds"] for x,y in p if x["success"] and y["success"]]
        report["families"][f]={"legacy":describe(base),"alternative":describe(alt),"alternative_name":ALT[f],
             "alternative_only_success":sum(y["success"] and not x["success"] for x,y in p),
             "legacy_only_success":sum(x["success"] and not y["success"] for x,y in p),
             "both_success":len(both),"both_fail":sum(not x["success"] and not y["success"] for x,y in p),
             "mean_delta_both_success":statistics.mean(both) if both else None}
    actiondata=[];interventiondata=[];missiondata=[]
    for r in allrows:
        missiondata.append({k:v for k,v in r.items() if k not in ("offsets","action_rows","intervention_rows","episode_rows")})
        if not r["valid"]:continue
        ident={k:r[k] for k in ("family","seed","policy")};ident["scene_group"]=f"{r['family']}:{r['seed']}"
        for x in r["action_rows"]:
            g=x["geometry_before"]
            row={**ident,"episode":x["episode"],"step":x["step"],"cell":x["cell"],"action":x["action"],
                 "verified":int(x["verified"]),"safe_after":int(x["safe_after"]),"sim_seconds":x["sim_seconds"],
                 "failure_kind":x.get("last_failure") if not x["verified"] else None,**{"state_"+k:v for k,v in x["before"].items()}}
            row.update({k:g.get(k) for k in ("dock_error_m","dock_yaw_error_rad","cell_yaw_rad","grasp_yaw_error_rad","object_displacement_norm",
                         "nearest_aabb_gap_norm","nearest_center_norm","tcp_grasp_distance_norm","target_error_norm","held")})
            actiondata.append(row)
        for x in r["intervention_rows"]:
            interventiondata.append({**ident,**x})
    checkpoints=paired_checkpoints(pairs)
    report["checkpoint_pairs"]={f:{"observed_pairs":sum(x["family"]==f and x["same_checkpoint"] for x in checkpoints),"rows":sum(x["family"]==f for x in checkpoints)} for f in cfg["families"]}
    write_csv(root/"paired_checkpoints_v07a.csv",checkpoints)
    report["action_counts"]={n:{"attempts":len(g),"verified":sum(x["verified"] for x in g),"unsafe_after":sum(not x["safe_after"] for x in g)}
        for n in sorted({x["action"] for x in actiondata}) for g in [[x for x in actiondata if x["action"]==n]]}
    (root/"summary_v07a.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    write_csv(root/"mission_comparison_v07a.csv",missiondata);write_csv(root/"local_actions_v07a.csv",actiondata);write_csv(root/"interventions_v07a.csv",interventiondata)
    print("Valid processes",report["valid_processes"],"/",report["processes_expected"],"matched scenes",len(pairs))
    for f,d in report["families"].items():
        print(f)
        for name,key in (("legacy","legacy"),(d["alternative_name"],"alternative")):
            x=d[key];print(" ",name,"missions",x["successes"],"/",x["missions"],"collisions",x["collisions"],"episodes",x["recovered"],"/",x["episodes"],
                          "interventions",x["intervention_verified"],"/",x["intervention_attempts"],"cycle",x["mean_success_seconds"])
        print("  paired wins alt/legacy",d["alternative_only_success"],"/",d["legacy_only_success"])
    print("Matched checkpoints",json.dumps(report["checkpoint_pairs"]))
    print("Action outcomes",json.dumps(report["action_counts"]))
    if issues: print("Excluded",len(issues),"scene pairs; inspect summary_v07a.json and console logs")
if __name__=="__main__":main()
