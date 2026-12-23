"""Offline consistency replay and evidence byte hashes; not hardware authentication."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from .mode_aware_policy import DEFAULT, FLAGS, Observer, load_profile, finite

def require(condition, message):
    if not condition:
        raise ValueError(message)

def audit(root, config=DEFAULT):
    root=Path(root)
    files=["observations.jsonl","tail_receipts.json","summary.json"]
    summary=json.loads((root/files[2]).read_text())
    name,p=load_profile(config,summary["profile"])
    require(summary["config_sha256"]==hashlib.sha256(Path(config).read_bytes()).hexdigest(),"config hash")
    state=Observer(p)
    counts,receipts=Counter(),Counter()
    end=None
    start=None
    stable_samples=0
    previous_receipt=None
    samples=0
    def handle(entries,upper):
        nonlocal previous_receipt
        for e in entries:
            t=e["received_sec"]
            require(finite(t) and end is not None and end<=t<=upper,"receipt time")
            require(previous_receipt is None or previous_receipt<=t,"receipt order")
            require(e["topic"] in p["topics"] and e["activity"] in ("ZERO","NONZERO","INVALID"),"receipt schema")
            accepted=state.receive(e["topic"],e["activity"],t,e["epoch"])
            require(accepted is e["accepted"],"receipt acceptance")
            receipts[e["topic"]+":"+e["activity"]]+=1
            previous_receipt=t
    with (root/files[0]).open() as f:
        for line in f:
            r=json.loads(line)
            now=r["monotonic_sec"]
            require(finite(now) and (end is None or now>end),"sample order")
            require(r["profile"]==name,"profile")
            elapsed=r["elapsed_sec"]
            require(finite(elapsed) and elapsed>=0,"sample elapsed")
            if start is None:
                start=now-elapsed
            require(abs(now-start-elapsed)<1e-6,"sample clock origin")
            handle(r["prior_receipts"],now)
            state.graph_update(r["graph"],now)
            expected=state.assess(now,r["native_graph"])
            require(all(r.get(k)==v for k,v in expected.items()),"policy replay")
            require(all(r.get(k) is v for k,v in FLAGS.items()),"disabled flags")
            stable_samples+=int(r["graph_stable"] is True)
            counts[r["mode"]]+=1
            end=now
            samples+=1
    tail=json.loads((root/files[1]).read_text())
    require(samples>0,"empty run")
    require(finite(summary["elapsed_sec"]) and start+summary["elapsed_sec"]>=end,"summary clock")
    handle(tail,start+summary["elapsed_sec"])
    require(summary["completed"] is True and summary["termination_error"] is None,"incomplete run")
    require(summary["elapsed_sec"]>=summary["requested_duration_sec"]>0,"duration")
    require(summary["samples"]==samples and dict(counts)==summary["mode_counts"],"sample counts")
    require(dict(receipts)==summary["receipt_counts"],"receipt counts")
    require(all(summary.get(k) is v for k,v in FLAGS.items()),"summary flags")
    require(all(summary[k]==0 for k in ("callback_errors","native_graph_errors")),"callback/native graph errors")
    return dict(verified=True,samples=samples,stable_samples=stable_samples,stable_graph_observed=stable_samples>0,mode_counts=dict(counts),receipt_counts=dict(receipts),
                startup_or_graph_errors=summary["graph_errors"],scope="local consistency replay; not authenticated hardware evidence",
                sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files},**FLAGS)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    result=audit(a.run,a.config)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
