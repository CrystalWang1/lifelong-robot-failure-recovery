"""Single optional IAM simulation check using the V1.1B adapter.
The aggregate simulation observation is NOT a physical MiR or UR safety signal.
This module intentionally cannot connect to physical hardware.
"""
import argparse,json,sys
from pathlib import Path
from carp_v11a_coordinator import Result
from iam_carp_v11a import LeasedRobot,iam_probe,iam_report
from carp_v11b_interface import ComponentStatus,ControlSnapshot,CoordinationInterface
from carp_v09c_release import FAMILIES,child_args

def sim_snapshot(robot, task_id):
    s=iam_probe(robot)
    # The existing synchronous simulator provides one aggregate logical status.
    # Never fabricate separate physical subsystem signals.
    return ControlSnapshot(task_id,iam_report(robot),
        (ComponentStatus("iam_sim",True,s.safe,s.native_released),),
        True,s.safe,s.native_released,s.goal_verified)

def coordinated_recovery(original, interface, root, robot, planning, memory,
                         legacy_memory, audit, log=print, max_steps=10, max_plans=6):
    task_id=str(robot.episode)
    def record(row):
        row={"episode":robot.episode,"cell":robot.cid,**row}
        with (root/"coordinator_v11b.jsonl").open("a",encoding="utf-8") as fp:
            fp.write(json.dumps(row,allow_nan=False)+"\n")
        print("[V11B INTERFACE]",json.dumps(row),flush=True)
    result=interface.coordinate(task_id,lambda:sim_snapshot(robot,task_id),
        lambda lease:original(LeasedRobot(robot,lease),planning,memory,legacy_memory,
                              audit,log,max_steps,max_plans),record)
    return "SUCCESS" if result is Result.CARP_SUCCESS else "SAFE_STOP"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scenario",choices=FAMILIES,default="yaw")
    p.add_argument("--seed",type=int,default=2300000)
    p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--policy",choices=("spc","aem"),default="aem")
    a=p.parse_args()
    if a.seed<0:p.error("Nonnegative seed required")
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):p.error("Use a new, empty simulation directory")
    import iam_carp_v09b as engine
    original=engine.run_recovery
    interface=CoordinationInterface(("iam_sim",))
    def wrapped(robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
        return coordinated_recovery(original,interface,root,robot,planning,memory,
                                    legacy_memory,audit,log,max_steps,max_plans)
    _,args=child_args("dynamic_aem" if a.policy=="aem" else "dynamic_spc",a.scenario,a.seed,
                       a.iam_root.resolve(),root,root/"memory.json",a.backend)
    (root/"release_v11b.json").write_text(json.dumps({"version":"1.1B","backend":a.backend,
        "family":a.scenario,"seed":a.seed,"policy":a.policy,"mode":"simulation_only",
        "engine_argv":args},indent=2),encoding="utf-8")
    engine.run_recovery=wrapped
    old=sys.argv;sys.argv=["iam_carp_v09b.py",*args]
    try:engine.main()
    finally:
        engine.run_recovery=original
        sys.argv=old
if __name__=="__main__":main()
