"""One integration boundary for the existing native owner and route observer.

Physical dispatch is deliberately outside this package. A continuation
recommendation is not a permission/token, and cannot actuate anything.
"""
import json
from dataclasses import asdict
from pathlib import Path
import time
from recovery.native_mission_client_v1 import OwnedMission
from recovery.live_route_evidence_v1 import RouteEvaluator
from recovery.mission_recovery_v1 import require

CONDITIONS=("E1","E2","E3","E4")


class LiveRecoverySession:
    def __init__(self,mission_id,waypoints,output,*,condition="E3",clock=time.monotonic,source="live_adapter"):
        require(condition in CONDITIONS and source in ("live_adapter","synthetic_fixture"),"unknown comparison condition/source")
        self.waypoints=tuple(waypoints)
        self.clock=clock
        self.original=OwnedMission(mission_id,self.waypoints,clock=clock)
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=False)
        self.condition=condition
        self.source=source
        self.last_review=None
        self.evaluator=RouteEvaluator()
        self.result=None
        self.epoch=None
        self.log("session",mission_id=mission_id,condition=condition,source=source,
                 waypoints=[vars(w) for w in self.waypoints],motion_dispatch=False,
                 physical_memory_admission=False)

    def log(self,event,**fields):
        with (self.output/"journal.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event,monotonic_sec=self.clock(),**fields),allow_nan=False)+"\n")

    def accepted(self,handle,epoch,*,stop_on_failure,timeout):
        self.epoch=epoch
        view=self.original.accepted(handle,epoch,stop_on_failure=stop_on_failure,timeout=timeout)
        self.log("native_accepted",goal_id=self.original.observer.machine.goal,epoch=epoch,view=view)
        return view

    def feedback(self,msg,epoch):
        view=self.original.feedback(msg,epoch)
        self.log("native_feedback",goal_id=bytes(msg.goal_id.uuid).hex(),
                 index=msg.feedback.current_waypoint,epoch=epoch,view=view)
        return view

    def poll_native(self,epoch):
        if self.result is not None:return self.result
        if epoch!=self.epoch:
            self.result={"state":"GRAPH_CONTINUITY_LOST","terminal_confirmed":False,
                         "physical_stop_confirmed":False,"action_owner_must_resolve":True}
        else:
            self.result=self.original.poll(epoch)
        if self.result is not None:self.log("native_terminal_or_hold",result=self.result)
        return self.result

    def route_sample(self,*,ros_now,epoch,plan,global_grid,local_grid,scan,pose,native_idle):
        require(self.condition=="E3","native baseline must not use ML-CARP recovery")
        require(self.result is not None and self.result.get("state")=="ASSESS_DESTINATION"
                and self.result.get("terminal_confirmed") is True,"no corroborated failed waypoint")
        machine=self.original.observer.machine
        index=machine.failed
        target=self.waypoints[index]
        evidence,reasons=self.evaluator.assess(now=self.clock(),ros_now=ros_now,epoch=epoch,
                       target_index=index,target=(target.x,target.y),plan=plan,global_grid=global_grid,
                       local_grid=local_grid,scan=scan,pose=pose,native_idle=native_idle)
        view=self.original.observer.route_observation(**evidence)
        self.log("route_assessment",evidence=evidence,reasons=reasons,view=view,ros_now=ros_now,
                 normalized_inputs={k:asdict(v) if v is not None else None for k,v in
                    (("plan",plan),("global_grid",global_grid),("local_grid",local_grid),("scan",scan),("pose",pose))})
        return view

    def review(self):
        """Read-only proposed handoff. No physical execution grant."""
        if self.result is None:
            decision="WAIT_FOR_NATIVE"
            suffix=[]
        elif self.result.get("state")=="NATIVE_SUCCEEDED":
            decision="NATIVE_COMPLETED"
            suffix=[]
        elif self.result.get("state")!="ASSESS_DESTINATION":
            decision="HOLD_UNVERIFIED"
            suffix=[]
        elif self.condition=="E1":
            decision="NATIVE_ONLY_END"
            suffix=[]
        elif self.condition=="E4":
            decision="HOLD_PHYSICAL_MEMORY_NOT_AVAILABLE"
            suffix=[]
        elif self.condition=="E2":
            decision="SIMPLE_RETRY_FOR_REVIEW"
            suffix=[vars(w).copy() for w in self.waypoints]
        else:
            view=self.original.observer.review()
            decision=view["state"]
            suffix=view["remaining_waypoints"] if view["ready_for_operator_review"] else []
        result=dict(condition=self.condition,decision=decision,proposed_waypoints=suffix,
                    physical_motion_enabled=False,intervention_authorized=False,
                    physical_memory_eligible=False,independent_stop_verified=False)
        if result!=self.last_review:
            self.log("review",decision=result)
            self.last_review=result
        return result
