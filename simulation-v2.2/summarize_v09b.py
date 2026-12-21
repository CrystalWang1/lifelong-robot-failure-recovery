import argparse,json
from collections import Counter
from pathlib import Path
from summarize_v07a import load,describe,read
from carp_v07c_policy import FAMILIES

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);a=p.parse_args();root=a.dataset
    cfg=json.loads((root/"benchmark_config.json").read_text(encoding="utf-8"))
    if cfg["version"]!="0.9B":p.error("Expected V09B dataset")
    rows={arm:[] for arm in cfg["policies"]};stats={arm:Counter() for arm in rows}
    lengths={arm:Counter() for arm in rows};actions={arm:Counter() for arm in rows};pairs=[]
    for f in cfg["families"]:
        for i in range(cfg["per_family"]):
            seed=cfg["seed"]+10000*FAMILIES.index(f)+i;scene=[]
            for arm in cfg["policies"]:
                folder=root/f/f"seed_{seed}"/arm;r=load(folder,f,seed,"expanded")
                if not r["valid"]:raise RuntimeError(f"{folder}: {r['reason']}")
                rows[arm].append(r);scene.append(r);s=stats[arm]
                log=read(folder/"planner_v09b.jsonl")
                if r["episodes"] and not log:raise RuntimeError(f"Recovery without planner audit: {folder}")
                seen=[]
                for rec in log:
                    k=rec["kind"]
                    s[k]+=1
                    if k=="error":raise RuntimeError(f"{folder}: {rec}")
                    if k=="plan":
                        s[rec["mode"]]+=1;s["candidates"]+=len(rec["candidates"])
                        selected=rec["candidates"][0]
                        if selected["actions"]!=rec["selected"]:raise RuntimeError("Candidate/selection mismatch")
                        lengths[arm][len(rec["selected"])]+=1
                        lead=selected["steps"][0]
                        s["selected_root_"+lead["source"]]+=1
                        s["selected_memory_supported"]+=lead["memory_weight"]>0.
                        s["selected_probability_adjusted"]+=abs(lead["p"]-lead["prior_p"])>1e-9
                    if k=="executed":seen.append((rec["episode"],rec["step"],rec["action"],bool(rec["verified"])))
                actual=[(v["episode"],v["step"],v["action"],bool(v["verified"])) for v in r["action_rows"] if v["safe_after"]]
                if seen!=actual:raise RuntimeError(f"{folder}: planner execution/outcome audit mismatch")
                actions[arm].update(v["action"] for v in r["action_rows"])
            if len(scene)==2:
                if scene[0]["offsets"]!=scene[1]["offsets"]:raise RuntimeError("Scene mismatch")
                pairs.append(scene)
    for arm in rows:
        print(arm,json.dumps(describe(rows[arm])))
        for f in cfg["families"]:
            print(" ",f,json.dumps(describe([r for r in rows[arm] if r["family"]==f])))
        print(" Planner",json.dumps(dict(stats[arm])))
        print(" Selected plan lengths",dict(sorted(lengths[arm].items())))
        print(" Actual executed recovery actions",dict(actions[arm]))
    if pairs:
        print("Exclusive wins (policy order)",[sum(x[j]["success"] and not x[1-j]["success"] for x in pairs) for j in (0,1)])
    for f in cfg["families"]:
        p=root/f/"aem"/"memory.json"
        if p.exists():print(f,"persistent action records",len(json.loads(p.read_text(encoding="utf-8"))["records"]))
if __name__=="__main__":main()
