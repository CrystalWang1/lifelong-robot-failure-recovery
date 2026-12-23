"""Independent offline verification of raw observer and stimulus evidence."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from .native_lifecycle_contract import A,B,CASES,CONFIG,ENV,FLAGS,PROFILE,sha

U="NATIVE_UNKNOWN"
I="NATIVE_INACTIVE"
E="NATIVE_EXECUTING"
S="NATIVE_TASK_SUCCEEDED"
F="NATIVE_UNSUCCESSFUL"
C="NATIVE_CANCELED"
K="NATIVE_CANCELING"

def read_lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def check_case(case,rows,summary,events):
    """Predicates use actual goal UUIDs, times and scenario-specific evidence."""
    checks={}
    def check(k,v): checks[k]=bool(v)
    def marker(name,**fields):
        return [e for e in events if e["event"]==name and all(e.get(k)==v for k,v in fields.items())]
    def first(name,**fields):
        m=marker(name,**fields)
        return m[0]["monotonic_sec"] if m else float("inf")
    def after(name,**fields):
        t=first(name,**fields)
        return [r for r in rows if r["monotonic_sec"]>=t]
    def view(r,a=A):return r["actions"][a]
    def state(r,s):return r["navigation_status"]==s
    def per(r,s,a=A):return view(r,a)["state"]==s
    def goal(label):
        m=marker("goal_accepted",label=label)
        return m[0].get("goal_id") if len(m)==1 else None
    def linked(r,label="a",a=A):return bool(goal(label)) and view(r,a)["goal_id"]==goal(label)
    def stable(r):return r["graph_stable"] is True and r["graph"]["healthy"] is True
    def present(r,a=A):return r["graph"]["actions"][a]["state"]=="present"
    def exists(rs,p):return any(p(r) for r in rs)
    def wire(label,code,since):
        return [e for e in marker("wire_status",action=A) if e["monotonic_sec"]>=since and [goal(label),code] in e.get("entries",[])]
    def ordered(ts):return all(type(t) in (float,int) and math.isfinite(t) for t in ts) and all(a<=b for a,b in zip(ts,ts[1:]))
    check("completed",summary["completed"] is True and summary["termination_error"] is None and summary["graph_errors"]==0 and summary["callback_errors"]==0 and summary["elapsed_sec"]>=summary["requested_duration_sec"] and bool(marker("observer_completed",returncode=0)))
    check("samples",len(rows)==summary["samples"] and len(rows)>=5 and Counter(r["navigation_status"] for r in rows)==summary["navigation_status_counts"])
    check("monotonic",ordered([r["monotonic_sec"] for r in rows]) and ordered([e["monotonic_sec"] for e in events]))
    check("profile",summary["profile"]==PROFILE and summary["config_sha256"]==sha(CONFIG) and all(r["profile"]==PROFILE for r in rows))
    check("isolation_record",bool(marker("isolation_verified",environment=ENV)))
    check("observation_only",summary["observation_only"] is True and all(r["observation_only"] is True and all(r[k] is False for k in FLAGS) for r in rows) and all(summary[k] is False for k in ("intervention_authorized","physical_motion_enabled","motion_commands","autonomous_execution")))
    check("unstable_unknown",all(state(r,U) for r in rows if not r["graph_stable"]))
    n=int(case[1:])
    if n==1:
        check("missing_infrastructure",exists(rows,lambda r:sorted(r["graph"]["required_nodes"].values())==[0,1,1] and state(r,U)) and all(state(r,U) for r in rows))
    elif n==2:
        check("healthy_inactive",exists(rows,lambda r:stable(r) and state(r,I) and all(a["state"]=="absent" for a in r["graph"]["actions"].values())))
    elif n==3:
        check("dual_idle",exists(rows,lambda r:stable(r) and present(r,A) and present(r,B) and r["navigation_status"] in (U,I) and all(v["goal_id"] is None for v in r["actions"].values())) and not marker("goal_request"))
    elif n==9:
        check("historical_before_start",first("terminal_done",label="historical",status=6)<first("observer_started") and len(marker("status_republished",label="historical"))>=3 and bool(wire("historical",6,first("stable_observed"))))
        check("retained_abort_not_attributed",exists(rows,lambda r:stable(r) and present(r) and state(r,U) and view(r)["goal_id"] is None) and all(not per(r,F) for r in rows))
    elif n==13:
        check("duplicate_confirmed",bool(marker("duplicate_confirmed",owners=["duplicate","server_a"])) and exists(after("duplicate_confirmed"),lambda r:stable(r) and r["graph"]["actions"][A]["state"]=="unknown" and state(r,U)) and not marker("goal_request"))
    else:
        check("active_predecessor",exists(after("goal_request",label="a"),lambda r:stable(r) and linked(r) and per(r,E) and (n==12 or state(r,E))))
        if n==4:
            check("execution",exists(rows,lambda r:linked(r) and state(r,E)))
        elif n==5:
            check("counter_delta",exists(after("counter_increase"),lambda r:linked(r) and state(r,E) and view(r)["recovery_counter"]==3 and view(r)["recovery_counter_increase"]==3))
        elif n==6:
            check("bt_evidence",exists(after("bt_begin"),lambda r:linked(r) and state(r,E) and bool(r["behavior_tree_evidence"]) and r["behavior_tree_evidence"]["goal_attribution"]=="unavailable" and any(e["node_name"]=="synthetic_recovery" and e["current_status"]=="RUNNING" for e in r["behavior_tree_evidence"]["events"])))
        elif n in (7,8,11,18):
            target,code={7:(S,4),8:(F,6),11:(C,5),18:(S,4)}[n]
            terminal=after("terminal_request",label="a")
            check("terminal",bool(marker("terminal_done",label="a",status=code)) and exists(terminal,lambda r:linked(r) and per(r,target) and state(r,target) and view(r)["terminal_received_sec"] is not None))
            if n==11:
                check("canceling_before_terminal",exists([r for r in after("cancel_request") if r["monotonic_sec"]<first("terminal_request",label="a")],lambda r:linked(r) and state(r,K)))
            if n==18:
                ts=[view(r)["terminal_received_sec"] for r in terminal if linked(r) and view(r)["terminal_received_sec"] is not None]
                rep=marker("status_republished",label="a")
                check("original_terminal_timestamp",bool(ts) and len(set(ts))==1 and len(rep)>=3 and len(wire("a",4,first("status_republished",label="a")))>=2 and bool(wire("a",4,ts[0]+2)))
                check("expires_despite_republish",bool(ts) and bool(rep) and exists(terminal,lambda r:linked(r) and state(r,U) and view(r)["reason"]=="terminal_evidence_expired" and r["monotonic_sec"]-ts[0]>2 and r["monotonic_sec"]<=rep[-1]["monotonic_sec"]+1.5))
        elif n==10:
            check("canceling",bool(marker("cancel_accepted")) and exists(after("cancel_request"),lambda r:linked(r) and state(r,K)))
        elif n==12:
            check("dual_active_unknown",exists(after("goal_request",label="b"),lambda r:stable(r) and linked(r,"a",A) and linked(r,"b",B) and per(r,E,A) and per(r,E,B) and state(r,U)))
        elif n==14:
            old=[r for r in rows if linked(r) and per(r,E) and r["monotonic_sec"]<first("restart_begin")]
            new=[r for r in after("restart_created") if stable(r) and present(r)]
            check("identity_changed_and_history_reset",bool(old and new) and any(r["graph_epoch"]>old[-1]["graph_epoch"] and r["graph"]["actions"][A]["identity"]!=old[-1]["graph"]["actions"][A]["identity"] and view(r)["goal_id"] is None and state(r,U) for r in new))
        elif n==15:
            check("stale_feedback",exists(after("feedback_paused"),lambda r:linked(r) and stable(r) and state(r,U) and view(r)["reason"]=="active_goal_without_fresh_execution_evidence" and view(r)["feedback_received_sec"] is not None and r["monotonic_sec"]-view(r)["feedback_received_sec"]>2))
        elif n==16:
            check("regression_conflict",exists(after("counter_regressed"),lambda r:linked(r) and stable(r) and state(r,U) and view(r)["conflict"]=="invalid_or_regressing_recovery_counter"))
        elif n==17:
            old=[r for r in rows if linked(r) and per(r,E) and r["monotonic_sec"]<first("observer_pause")]
            # A resumed sample may precede the runner's resume marker slightly.
            new=[r for r in after("observer_pause") if r["monotonic_sec"]>=first("observer_pause")+3]
            check("gap_reset",bool(old and new) and first("observer_resume")-first("observer_pause")>=3 and any(b["monotonic_sec"]-a["monotonic_sec"]>2 for a,b in zip(rows,rows[1:])) and any(r["graph_epoch"]>old[-1]["graph_epoch"] and not r["graph_stable"] and state(r,U) and view(r)["goal_id"] is None for r in new))
    return checks

def verify(root,selected=None):
    root=Path(root)
    cases=selected or list(CASES)
    reports={}
    try:
        plan=json.loads((root/"plan.json").read_text())
        plan_ok=plan["environment"]==ENV and len(plan["cases"])==len(set(plan["cases"])) and set(cases)<=set(plan["cases"])<=set(CASES)
    except Exception:
        plan_ok=False
    for case in cases:
        d=root/case
        try:
            paths=[d/"observer/observations.jsonl",d/"observer/summary.json",d/"stimulus.jsonl",d/"fixture_result.json",d/"observer_console.txt",d/"fixture_console.txt"]
            rows=read_lines(paths[0]); summary=json.loads(paths[1].read_text()); events=read_lines(paths[2])
            checks=check_case(case,rows,summary,events)
            checks["cohort_plan"]=plan_ok
            result=json.loads(paths[3].read_text())
            checks["fixture_clean_exit"]=result["completed"] is True and result["cleanup_completed"] is True
            reports[case]=dict(passed=all(checks.values()),checks=checks,hashes={str(p.relative_to(d)):sha(p) for p in paths})
        except Exception as exc:
            reports[case]=dict(passed=False,error=repr(exc))
    return dict(planned=len(cases),passed=sum(r["passed"] for r in reports.values()),verified=all(r["passed"] for r in reports.values()),cases=reports,scope="synthetic ROS graph and lifecycle observation; no physical safety certification")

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
