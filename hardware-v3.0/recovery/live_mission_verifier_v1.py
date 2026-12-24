"""Correlate externally owned continuation results with external visit evidence.

This collects a *candidate* record. A native success or a human-entered pose is
not itself independent authenticated hardware verification. No motion grant or
physical memory admission can be derived from this module.
"""
import math
from recovery.mission_recovery_adapter_v1 import goal_uuid
from recovery.mission_recovery_v1 import require,numeric


class ContinuationEvidence:
    def __init__(self, proposal, original_goal, epoch):
        require(proposal.get("condition")=="E3" and proposal.get("decision")=="RESUME_FOR_REVIEW"
                and proposal.get("physical_motion_enabled") is False
                and proposal.get("intervention_authorized") is False
                and proposal.get("proposed_waypoints"),"current advisory required")
        self.expected=tuple(dict(w) for w in proposal["proposed_waypoints"])
        self.original_goal=original_goal;self.epoch=epoch
        self.handle=None;self.goal=None;self.start=None;self.visits=[];self.finished=False

    def accepted(self,handle,actual_waypoints,epoch,now):
        """Observe a separately submitted actual goal; never send one."""
        require(self.handle is None and handle.accepted is True and epoch==self.epoch
                and list(actual_waypoints)==list(self.expected) and numeric(now),"continuation mismatch")
        goal=goal_uuid(handle.goal_id)
        require(goal!=self.original_goal,"new native goal required")
        self.handle,self.goal,self.start=handle,goal,now

    def external_visit(self,*,source_id,observation_id,goal,index,x,y,yaw_deg,observed_at,received_at):
        require(self.handle is not None and not self.finished and goal==self.goal
                and type(index) is int and index==len(self.visits) and index<len(self.expected)
                and isinstance(source_id,str) and bool(source_id.strip())
                and isinstance(observation_id,str) and bool(observation_id.strip())
                and observation_id not in {v["observation_id"] for v in self.visits}
                and all(numeric(v) for v in (x,y,yaw_deg,observed_at,received_at))
                and self.start<=observed_at<=received_at and received_at-observed_at<=2.
                and (not self.visits or observed_at>self.visits[-1]["observed_at"]),
                "uncorrelated/stale external visit")
        w=self.expected[index]
        delta=abs((yaw_deg-w["yaw_deg"]+180)%360-180)
        require(math.hypot(x-w["x"],y-w["y"])<=.10 and delta<=15.,"external visit misses original target")
        self.visits.append(dict(source_id=source_id,observation_id=observation_id,index=index,
                                x=x,y=y,yaw_deg=yaw_deg,observed_at=observed_at,received_at=received_at))

    def result(self,handle,response,epoch,now):
        require(not self.finished and handle is self.handle and handle is not None
                and epoch==self.epoch and goal_uuid(handle.goal_id)==self.goal
                and numeric(now) and now>=self.start,"continuation result mismatch")
        self.finished=True
        native=response.status==4 and list(response.result.missed_waypoints)==[]
        evidence_complete=(native and len(self.visits)==len(self.expected)
                           and all(v["received_at"]<=now for v in self.visits))
        return dict(kind="external_continuation_evidence_candidate_v1",original_goal=self.original_goal,
                    continuation_goal=self.goal,epoch=epoch,native_success=native,expected=list(self.expected),
                    external_visits=self.visits.copy(),candidate_complete=evidence_complete,
                    external_source_authenticated=False,physical_stop_verified=False,
                    physical_recovery_verified=False,physical_memory_eligible=False)
