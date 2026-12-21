"""Auditable matched-scene comparison; keep process failures separate."""
import argparse,csv,json,statistics
from collections import Counter
from pathlib import Path
from run_v06c_compare import POLICIES,FAMILIES

def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []

def one(rows,name):
    if len(rows)!=1: raise ValueError(f"Expected exactly one {name}, got {len(rows)}")
    return rows[0]

def load_run(folder,f,seed,policy):
    row={"family":f,"seed":seed,"policy":policy,"valid":False,"reason":""}
    try:
        st=json.loads((folder/"status.json").read_text(encoding="utf-8"))
        if (st["family"],st["seed"],st["policy"])!=(f,seed,policy): raise ValueError("Status identity mismatch")
        if st["exit_code"]!=0: raise ValueError(f"exit={st['exit_code']} timeout={st.get('timeout')}")
        p=one(read(folder/"policy.jsonl"),"policy")
        if p["policy"]!=policy: raise ValueError("Policy mismatch")
        trial=one(read(folder/"trials.jsonl"),"trial")
        scene=one(read(folder/"scenes.jsonl"),"scene")
        if trial["metrics"]["seed"]!=seed or scene["seed"]!=seed or scene["scenario"]!=f: raise ValueError("Trial identity mismatch")
        m=trial["metrics"]; coll=int(m["collisions_total"]); actions=read(folder/"actions.jsonl")
        if any(x.get("injected_action") for x in actions): raise ValueError("Injected actions not eligible")
        decisions=read(folder/"ml_decisions.jsonl")
        if policy!="ml" and decisions: raise ValueError("Unexpected ML decisions in baseline")
        episodes=[x for path in folder.glob("episodes_*.jsonl") for x in read(path)]
        plans=[x for x in read(folder/"task_search.jsonl") if x["event"]=="decision"]
        if len(plans)>1: raise ValueError("Multiple initial task decisions")
        task=plans[0] if plans else None
        row.update(valid=True,success=bool(m["success"] and coll==0 and m["transfers_ok"]==m["transfers_planned"]),
                   raw_success=bool(m["success"]),collisions=coll,seconds=float(m["cycle_time_s"]),
                   actions=len(actions),verified=sum(bool(x["verified"]) for x in actions),
                   unsafe_after=sum(not x["safe_after"] for x in actions),
                   episodes=len(episodes),recovered=sum(e["result"]=="SUCCESS" for e in episodes),
                   safe_stops=sum(e["result"]=="SAFE_STOP" for e in episodes),
                   replans=sum(sum(v.startswith("REPLAN:") for v in e["events"]) for e in episodes),
                   ml_decisions=len(decisions),ml_scored=sum(d["status"]=="scored" for d in decisions),
                   ml_changes=sum(d["selected"]!=d["before"] for d in decisions),
                   failure_kind=m.get("failure_kind"),offsets=scene["offsets"],
                   grasp_counts=dict(Counter(x["action"] for x in actions if x["action"].startswith("RETRY_GRASP"))),
                   task_strategy=task["selected"]["strategy"] if task is not None and task["selected"] is not None else None)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        row.update(valid=False,reason=str(exc))
    return row

def stat(rows):
    ok=[r for r in rows if r["success"]]
    return {"missions":len(rows),"successes":len(ok),"success_rate":len(ok)/len(rows) if rows else None,
            "mean_success_cycle_seconds":statistics.mean(r["seconds"] for r in ok) if ok else None,
            **{k:sum(r[k] for r in rows) for k in ("collisions","episodes","recovered","safe_stops","actions","verified","unsafe_after","replans","ml_decisions","ml_scored","ml_changes")},
            "grasp_variants":dict(sum((Counter(r["grasp_counts"]) for r in rows),Counter()))}

def main():
    p=argparse.ArgumentParser(); p.add_argument("dataset",type=Path); a=p.parse_args()
    root=a.dataset; cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8")); rows=[]; matched=[]; issues=[]
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["base_seed"]+10000*FAMILIES.index(f)+i
            group=[load_run(root/f/f"seed_{seed}"/k,f,seed,k) for k in POLICIES]
            rows.extend(group)
            if not all(r["valid"] for r in group):
                issues.append({"family":f,"seed":seed,"reason":"missing/invalid run"}); continue
            if any(r["offsets"]!=group[0]["offsets"] for r in group[1:]):
                issues.append({"family":f,"seed":seed,"reason":"initial scene offsets differ"}); continue
            strategies={r["task_strategy"] for r in group if r["task_strategy"] is not None}
            if len(strategies)>1:
                issues.append({"family":f,"seed":seed,"reason":"initial task strategy differs"}); continue
            matched.append(group)
    all_valid=[r for r in rows if r["valid"]]
    matched_rows=[r for g in matched for r in g]
    result={"backend":cfg["backend"],"attempts_expected":len(rows),"valid_processes":len(all_valid),
            "complete_matched_scenes":len(matched),"excluded_scenes":issues,
            "all_valid_by_policy":{k:stat([r for r in all_valid if r["policy"]==k]) for k in POLICIES},
            "matched_by_policy":{k:stat([r for r in matched_rows if r["policy"]==k]) for k in POLICIES},
            "matched_by_family":{f:{k:stat([r for r in matched_rows if r["family"]==f and r["policy"]==k]) for k in POLICIES} for f in cfg["families"]},
            "paired_comparison":{}}
    for baseline in ("rule","heuristic"):
        pairs=[(next(r for r in g if r["policy"]=="ml"),next(r for r in g if r["policy"]==baseline)) for g in matched]
        both=[m["seconds"]-b["seconds"] for m,b in pairs if m["success"] and b["success"]]
        result["paired_comparison"][baseline]={"ml_only_success":sum(m["success"] and not b["success"] for m,b in pairs),
            "baseline_only_success":sum(b["success"] and not m["success"] for m,b in pairs),
            "both_success":len(both),"both_fail":sum(not m["success"] and not b["success"] for m,b in pairs),
            "mean_cycle_delta_seconds_ml_minus_baseline_both_success":statistics.mean(both) if both else None}
    (root/"summary_v06c.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    flat=[{k:v for k,v in r.items() if k not in ("offsets","grasp_counts")} for r in rows]
    with (root/"comparison_v06c.csv").open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=sorted({k for r in flat for k in r})); writer.writeheader(); writer.writerows(flat)
    print("Backend:",cfg["backend"],"| Valid processes:",len(all_valid),"/",len(rows),"| Matched scenes:",len(matched))
    for k,d in result["matched_by_policy"].items():
        print(k,":",d["successes"],"/",d["missions"],"collisions",d["collisions"],"successful cycle mean",d["mean_success_cycle_seconds"],"recovered",d["recovered"],"/",d["episodes"],"ML scored/changed",d["ml_scored"],"/",d["ml_changes"])
    print("Paired:",json.dumps(result["paired_comparison"]))
    if issues: print("Excluded scenes",len(issues),"; inspect comparison_v06c.csv and summary_v06c.json")
if __name__=="__main__": main()
