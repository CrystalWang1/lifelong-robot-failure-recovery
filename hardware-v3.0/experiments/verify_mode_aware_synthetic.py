"""Independent offline scenario evidence checks plus unchanged Phase 1 replay."""
import argparse
import json
import math
from pathlib import Path
from .mode_aware_contract import CASES, ENV, sha, check_pins
from .mode_aware_synthetic_common import (T, M, V, UNKNOWN, ACTIVE, AMBIGUOUS,
                                          config_bytes)
from safety.mode_aware_policy import FLAGS, finite
from safety.verify_mode_aware import audit

STAGES = {
    "M01": ["initial_silence","zero"],
    "M02": ["initial_silence","velocity_motor"],
    "M03": ["initial_silence","dual_velocity"],
    "M04": ["initial_silence","publisher_anomaly","publisher_removed","receiver_anomaly","receiver_removed"],
    "M05": ["initial_silence","pre_restart_activity","publisher_missing","rediscovered"],
    "M06": ["initial_silence","active","expired","invalid"],
}
ISOLATION = dict(environment=ENV, interfaces=["lo"], hardware_device_check=True)

def read_lines(path):
    raw=path.read_bytes()
    if not raw or not raw.endswith(b"\n"):
        raise ValueError("empty or partial JSONL evidence")
    return [json.loads(x) for x in raw.splitlines()]

def scenario(case, rows, events):
    """Use exact completed stage samples, raw receipts, topology and timings."""
    checks={}
    def check(k,v): checks[k]=bool(v)
    def marks(event,**fields):
        return [e for e in events if e["event"]==event and all(e.get(k)==v for k,v in fields.items())]
    def one(event,**fields):
        found=marks(event,**fields)
        if len(found)!=1: raise ValueError("missing or duplicate marker: "+event+" "+str(fields))
        return found[0]["monotonic_sec"]
    times=[e["monotonic_sec"] for e in events]
    check("ordered_stimulus",all(finite(t) for t in times) and all(a<=b for a,b in zip(times,times[1:])))
    isolates=marks("isolation_verified")
    check("isolation_record",len(isolates)==1 and all(isolates[0].get(k)==v for k,v in ISOLATION.items()))
    begin=one("observer_started")
    done=one("observer_completed")
    check("observer_bounds",one("isolation_verified")<begin<=rows[0]["monotonic_sec"]<=rows[-1]["monotonic_sec"]<=done)
    starts=marks("stage_begin"); ends=marks("stage_end")
    check("stage_sequence",[e["stage"] for e in starts]==STAGES[case] and [e["stage"] for e in ends]==STAGES[case])
    selected={}
    limits={}
    last=begin
    for label in STAGES[case]:
        lo=one("stage_begin",stage=label)
        hi=one("stage_end",stage=label)
        e=marks("stage_end",stage=label)[0]
        at=e["sample_sec"]
        found=[r for r in rows if r["monotonic_sec"]==at]
        if len(found)!=1 or not last<=lo<=at<=hi<=done:
            raise ValueError("invalid stage timing: "+label)
        selected[label]=found[0]
        limits[label]=(lo,hi)
        last=hi
    def stable(r):return r["graph_stable"] is True
    def unknown(r):return stable(r) and r["mode"]==UNKNOWN
    def active(r):return stable(r) and r["mode"]==ACTIVE and r["routes"][T]["activity"]=="NONZERO_OBSERVED"
    def anomaly(r):return not stable(r) and r["reason"]=="routing_anomaly_observed" and r["routes"][T]["topology"]=="FAIL"
    def endpoints(r,route,kind,name):return [x for x in r["graph"][route][kind] if x["name"]==name]
    def receipt(label,route,activity,owner):
        r=selected[label]; lo,hi=limits[label]
        attempts=[e for e in marks("publish_attempt",route=route,activity=activity,owner=owner) if lo<=e["monotonic_sec"]<=r["monotonic_sec"]]
        if not attempts: return False
        # Policy accepted callback plus receipt still recent at the selected sample.
        received=r["routes"][route]["recent_receipt_sec"].get(activity)
        return finite(received) and attempts[0]["monotonic_sec"]<=received<=r["monotonic_sec"] and any(
            e["topic"]==route and e["activity"]==activity and e["accepted"] is True and
            e["received_sec"]==received and e["epoch"]==r["graph_epoch"]
            for q in rows for e in q["prior_receipts"])
    r=selected["initial_silence"]
    check("initial_silence",unknown(r) and all(v["topology"]=="EXPECTED" and v["activity"]=="UNKNOWN" for v in r["routes"].values()) and not any(e["event"]=="publish_attempt" and e["monotonic_sec"]<=r["monotonic_sec"] for e in events))
    check("observation_only",all(all(r.get(k) is v for k,v in FLAGS.items()) and r["control_authority"]=="UNVERIFIED" and r["measured_wheel_motion"]=="UNKNOWN" and r["physical_stop"]=="UNKNOWN" for r in rows))
    if case=="M01":
        r=selected["zero"]
        check("zero_not_idle",unknown(r) and r["routes"][T]["activity"]=="ZERO_OBSERVED" and receipt("zero",T,"ZERO","/joystick_control"))
    elif case=="M02":
        r=selected["velocity_motor"]
        check("velocity_motor_activity",active(r) and r["routes"][M]["activity"]=="NONZERO_OBSERVED" and receipt("velocity_motor",T,"NONZERO","/joystick_control") and receipt("velocity_motor",M,"NONZERO","/odom_publisher"))
    elif case=="M03":
        r=selected["dual_velocity"]
        check("dual_velocity",stable(r) and r["mode"]==AMBIGUOUS and r["reason"]=="multiple_velocity_routes_observed" and receipt("dual_velocity",T,"NONZERO","/joystick_control") and receipt("dual_velocity",V,"NONZERO","/synthetic_velocity"))
    elif case=="M04":
        p=selected["publisher_anomaly"]; s=selected["receiver_anomaly"]
        check("publisher_anomaly",anomaly(p) and bool(endpoints(p,T,"publishers","/unexpected_publisher")) and one("add_unexpected_publisher")<p["monotonic_sec"])
        check("publisher_removed",unknown(selected["publisher_removed"]) and not endpoints(selected["publisher_removed"],T,"publishers","/unexpected_publisher"))
        check("receiver_anomaly",anomaly(s) and bool(endpoints(s,T,"receivers","/unexpected_receiver")) and one("add_unexpected_receiver")<s["monotonic_sec"])
        check("receiver_removed",unknown(selected["receiver_removed"]) and not endpoints(selected["receiver_removed"],T,"receivers","/unexpected_receiver"))
    elif case=="M05":
        old=selected["pre_restart_activity"]; missing=selected["publisher_missing"]; new=selected["rediscovered"]
        oldp=endpoints(old,T,"publishers","/joystick_control")
        newp=endpoints(new,T,"publishers","/joystick_control")
        check("pre_restart_activity",active(old) and receipt("pre_restart_activity",T,"NONZERO","/joystick_control"))
        check("missing",not stable(missing) and not endpoints(missing,T,"publishers","/joystick_control") and one("remove_required_publisher")<missing["monotonic_sec"])
        check("new_gid_epoch",unknown(new) and len(oldp)==len(newp)==1 and oldp[0]["gid"]!=newp[0]["gid"] and new["graph_epoch"]>old["graph_epoch"] and new["routes"][T]["activity"]=="UNKNOWN" and one("recreate_required_publisher")<new["monotonic_sec"])
    elif case=="M06":
        old=selected["active"]; new=selected["expired"]; invalid=selected["invalid"]
        check("active",active(old) and receipt("active",T,"NONZERO","/joystick_control"))
        last_receipt=max(e["received_sec"] for r in rows for e in r["prior_receipts"] if e["topic"]==T and e["activity"]=="NONZERO" and e["accepted"] is True and e["received_sec"]<=new["monotonic_sec"])
        check("expiration",unknown(new) and old["graph_epoch"]==new["graph_epoch"] and new["routes"][T]["activity"]=="UNKNOWN" and new["monotonic_sec"]-last_receipt>1.0)
        check("invalid",stable(invalid) and invalid["mode"]==AMBIGUOUS and invalid["routes"][T]["activity"]=="INVALID" and receipt("invalid",T,"INVALID","/joystick_control"))
    return checks

def verify(root, selected=None):
    root=Path(root)
    cases=list(CASES) if selected is None else list(selected)
    reports={}
    try:
        check_pins()
        plan=json.loads((root/"plan.json").read_text())
        if not cases or len(cases)!=len(set(cases)) or len(plan["cases"])!=len(set(plan["cases"])) or not set(cases)<=set(plan["cases"])<=set(CASES) or plan["isolation"]!=ISOLATION:
            raise ValueError("invalid plan or selected cases")
        for case in cases:
            d=root/case
            try:
                cfg=d/"synthetic_profile.json"
                if cfg.read_bytes()!=config_bytes(case):raise ValueError("synthetic profile mismatch")
                replay=audit(d,cfg)
                if replay["startup_or_graph_errors"]!=0: raise ValueError("graph errors")
                fixture=json.loads((d/"fixture_result.json").read_text())
                if fixture["completed"] is not True or fixture["cleanup_completed"] is not True or fixture["error"] is not None:
                    raise ValueError("unclean fixture")
                rows=read_lines(d/"observations.jsonl")
                events=read_lines(d/"stimulus.jsonl")
                checks=scenario(case,rows,events)
                files=["synthetic_profile.json","observations.jsonl","tail_receipts.json","summary.json","stimulus.jsonl","fixture_result.json","console.txt"]
                reports[case]=dict(passed=all(checks.values()),checks=checks,replay=replay,hashes={f:sha(d/f) for f in files})
            except Exception as exc:
                reports[case]=dict(passed=False,error=repr(exc))
    except Exception as exc:
        return dict(verified=False,planned=len(cases),passed=0,error=repr(exc),cases={})
    return dict(verified=bool(reports) and len(reports)==len(cases) and all(r["passed"] for r in reports.values()),planned=len(cases),passed=sum(r["passed"] for r in reports.values()),cases=reports,
                scope="synthetic ROS2 callback and graph consistency; not authenticated hardware evidence or physical safety certification")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--case",choices=list(CASES),action="append")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    r=verify(a.root,a.case)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2)
    print(json.dumps(r,indent=2))
    return 0 if r["verified"] else 1
if __name__=="__main__":raise SystemExit(main())
