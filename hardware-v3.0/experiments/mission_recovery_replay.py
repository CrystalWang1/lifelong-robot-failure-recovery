"""Offline, synthetic demonstration. No robot connection or hardware commands."""
import argparse
import json
from pathlib import Path
from recovery.mission_recovery_v1 import MissionRecovery, Waypoint
from experience_memory.mission_recovery_memory_v1 import admit, retrieve

CONTEXT = {"platform": "MentorPi_Mecanum", "map": "mlcarp_demo_01",
           "policy": "mission_recovery_v1", "source": "synthetic"}
WAYPOINTS = [dict(name="A", x=2.3, y=0., yaw_deg=0.),
             dict(name="B", x=.861, y=.005, yaw_deg=180.),
             dict(name="C", x=.6, y=0., yaw_deg=180.),
             dict(name="D", x=1.8, y=0., yaw_deg=0.)]


def fixture(run_id):
    """Fabricated events patterned on N06; not the original hardware trace."""
    g, epoch = run_id + "-original", run_id + "-epoch"
    def event(method, **kwargs):
        return {"method": method, "args": kwargs}
    def sample(t, clear):
        return event("observe_route", now=t, epoch=epoch, sample_id=f"{run_id}-{t}",
            target_index=2, observed_at=t, planner_status="SUCCEEDED",
            endpoint_error=0. if clear else .141, goal_clearance=.35 if clear else .145,
            path_clearance=.3 if clear else .145, localization_consistent=True,
            maps_fresh=True, scan_fresh=True, native_idle=True)
    events = [event("begin", goal=g, epoch=epoch, now=0., stop_on_failure=True)]
    events += [event("feedback", goal=g, epoch=epoch, index=i, now=t) for i,t in enumerate((1.,9.,26.))]
    events += [event("native_result", goal=g, epoch=epoch, status=6, missed=[2], now=57.06),
               sample(58., False), sample(59., False), sample(60., True),
               sample(61., True), sample(62., True),
               event("simulated_resume", goal=run_id+"-resume", epoch=epoch, now=62.1),
               event("simulated_result", goal=run_id+"-resume", epoch=epoch, status=4, missed=[],
                     now=77., independently_verified_indices=[2,3])]
    return {"kind": "synthetic_mission_trace_v1", "run_id":run_id, "context":CONTEXT.copy(),
            "waypoints":[w.copy() for w in WAYPOINTS], "events":events}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    from experience_memory.mission_recovery_memory_v1 import replay
    run1,run2=fixture("synthetic-01"),fixture("synthetic-02")
    first=replay(run1)
    prefix1={**run1,"events":run1["events"][:6]}
    prefix2={**run2,"events":run2["events"][:6]}
    before=retrieve(a.output/"memory", prefix1)
    record=admit(a.output/"memory", run1)
    reuse=retrieve(a.output/"memory", prefix2)
    second=replay(run2)
    report={"kind":"synthetic_comparison_not_hardware_evidence",
            "native_reported_N06":{"elapsed_sec":57.06,"status":"ABORTED",
              "missed_waypoints":[2],"source":"user terminal transcript; goal UUID and full action journal unavailable",
              "physical_recovery_verified":False},
            "first_synthetic":first, "empty_memory_match":before, "admission":record,
            "second_synthetic":second,"advisory_memory_match":reuse,
            "physical_motion_enabled":False, "hardware_claim":False}
    # Keep raw synthetic events for independent replay.
    for r in (run1,run2):
        (a.output/(r["run_id"]+".json")).write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Native N06 (reported): ABORTED, missed C, 57.06s")
    print("Synthetic first trial:",first["final"]["state"])
    print("Native-reported prefix:",first["final"]["native_completed_prefix"])
    print("Resumed suffix:",[w["name"] for w in first["final"]["recovery_suffix"]])
    print("Synthetic memory match before admission:",before)
    print("Synthetic memory retrieval before resume:", bool(reuse))
    print("Synthetic second trial:",second["final"]["state"])
    print("Physical motion / physical memory: DISABLED")
    print("Evidence:",a.output)


if __name__ == "__main__":
    main()
