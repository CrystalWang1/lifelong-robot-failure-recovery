"""Simulation-only V11A adapter: intercepts V09B recovery at its existing boundary.
Native pick is synchronous and has already returned a TransferError at this point.
No changes to native IK, motions, models, or skill contracts.
"""
import argparse,json,sys
from pathlib import Path
from carp_v11a_coordinator import (RecoveryCoordinator,NativeReport,NativeStatus,
                                    ControllerState,Result)
from carp_v09c_release import FAMILIES,child_args

class LeasedRobot:
    """Least-change adapter proxy; guard every planner-initiated skill."""
    def __init__(self,robot,lease):self._robot=robot;self._lease=lease
    def __getattr__(self,k):return getattr(self._robot,k)
    def execute(self,skill):
        self._lease.require()
        return self._robot.execute(skill)
    def safe_stop(self):
        # Existing simulation hold path is not a hardware safety function.
        # Don't issue even that hold if the servo callback is still active.
        if self._lease.owns and self._robot.backend.servo is None:self._robot.safe_stop()

def iam_probe(robot):
    s=robot.observe()
    return ControllerState(safe=s.safe is True,
        native_released=robot.backend.servo is None,
        goal_verified=bool(robot.goal(s)))

def iam_report(robot):
    # v04 eligibility has already excluded actual contact, active collision
    # monitors, disabled filters, held payload, or stopped backend. The generic
    # string "collision" here means a refused simulated path, not a UR stop.
    failure=getattr(robot,"initial_failure",None)
    return NativeReport(NativeStatus.FAILED,
        "path_refused" if failure=="collision" else failure,
        "IAM synchronous pick raised an eligible TransferError; native call has exited")

def coordinated_recovery(original,coordinator,root,robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
    def record(row):
        full={"episode":robot.episode,"cell":robot.cid,**row}
        with (root/"coordinator_v11a.jsonl").open("a",encoding="utf-8") as fp:
            fp.write(json.dumps(full,allow_nan=False)+"\n")
        print("[V11A COORDINATOR]",json.dumps(full),flush=True)
    result=coordinator.handle(iam_report(robot),lambda:iam_probe(robot),
        lambda lease:original(LeasedRobot(robot,lease),planning,memory,legacy_memory,audit,log,max_steps,max_plans),
        record)
    return "SUCCESS" if result is Result.CARP_SUCCESS else "SAFE_STOP"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--scenario",choices=FAMILIES,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--iam-root",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--memory-file",type=Path,required=True)
    p.add_argument("--backend",choices=("pybullet","stub"),default="pybullet")
    p.add_argument("--policy",choices=("spc","aem"),default="aem")
    a=p.parse_args()
    if a.seed<0:p.error("Nonnegative seed required")
    root=a.dataset.resolve();root.mkdir(parents=True,exist_ok=True)
    receipt=root/"release_v11a.json"
    if receipt.exists():p.error("Mission folder already started")
    # Only the earlier synchronous simulator is supported, not ROS/hardware.
    import iam_carp_v09b as engine
    original=engine.run_recovery
    coord=RecoveryCoordinator()
    def wrapped(robot,planning,memory,legacy_memory,audit,log=print,max_steps=10,max_plans=6):
        return coordinated_recovery(original,coord,root,robot,planning,memory,legacy_memory,audit,log,max_steps,max_plans)
    _,args=child_args("dynamic_aem" if a.policy=="aem" else "dynamic_spc",a.scenario,a.seed,
                       a.iam_root.resolve(),root,a.memory_file.resolve(),a.backend)
    receipt.write_text(json.dumps({"version":"1.1A","backend":a.backend,"family":a.scenario,
        "seed":a.seed,"policy":a.policy,"mode":"cooperative_synchronous_escalation","engine_argv":args},indent=2),encoding="utf-8")
    engine.run_recovery=wrapped;sys.argv=["iam_carp_v09b.py",*args]
    try:engine.main()
    finally:engine.run_recovery=original
if __name__=="__main__":main()
