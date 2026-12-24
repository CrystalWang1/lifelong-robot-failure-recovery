"""Consolidated supervised integration API and offline contract test.

Import MissionRecoveryExperiment into the existing native client. The caller
owns native goal transmission, its executor, cancellation and safety authority.
CLI only runs synthetic geometry and owned-result examples. No CLI switch
enables physical dispatch.
"""
import argparse
from pathlib import Path
from recovery.live_recovery_coordinator_v1 import LiveRecoverySession
from recovery.mission_recovery_v1 import Waypoint,require
from recovery.ros_route_observer_v1 import RosRouteObserver


class MissionRecoveryExperiment:
    def __init__(self,node,mission_id,waypoints,output,*,condition="E3"):
        self.session=LiveRecoverySession(mission_id,waypoints,output,condition=condition)
        self.ros=RosRouteObserver(node)
        self.next_observation=0.
        self.accepted_once=False
        self.continuation=None
        self.continuation_future=None
        self.continuation_deadline=None
        self.continuation_result=None

    def preflight(self):
        """Poll graph before native owner's *separate* authorized submission."""
        epoch=self.ros.poll_graph()
        return epoch if self.ros.guard.stable() else None

    def accepted(self,handle,*,stop_on_failure,timeout):
        epoch=self.preflight()
        require(epoch is not None and not self.accepted_once,"stable graph and fresh owned goal required")
        result=self.session.accepted(handle,epoch,stop_on_failure=stop_on_failure,timeout=timeout)
        self.accepted_once=True
        return result

    def feedback(self,msg):
        return self.session.feedback(msg,self.ros.guard.epoch)

    def poll(self):
        epoch=self.ros.poll_graph()
        if not self.accepted_once:return {"decision":"WAIT_FOR_OWNED_NATIVE_GOAL","physical_motion_enabled":False}
        if self.continuation is not None:
            return self._poll_continuation(epoch)
        result=self.session.poll_native(epoch)
        if result is not None and result.get("state")=="ASSESS_DESTINATION" and self.session.condition=="E3":
            # Throttle independently of executor callback frequency; asynchronous
            # planner completion is processed in the existing executor loop.
            now=self.session.clock()
            idx=self.session.original.observer.machine.failed
            inputs=self.ros.poll(idx,self.session.waypoints[idx])
            if now>=self.next_observation:
                self.next_observation=now+.5
                self.session.route_sample(**inputs)
        return self.session.review()

    def observation_of_continuation(self,handle,actual_waypoints,*,timeout):
        """Attach ONLY to an independently authorized, externally submitted native goal.

        Does not grant authority. Refuses if a planner request is unresolved
        or the review is no longer current. Call before feeding further route samples.
        """
        from recovery.live_mission_verifier_v1 import ContinuationEvidence
        from recovery.mission_recovery_v1 import numeric
        require(self.continuation is None and self.ros.pending is None
                and self.ros.guard.stable() and self.ros.guard.epoch==self.session.epoch
                and numeric(timeout) and 0<timeout<=600,"continuation observation preconditions unmet")
        proposal=self.session.review()
        c=ContinuationEvidence(proposal,self.session.original.observer.machine.goal,self.session.epoch)
        c.accepted(handle,actual_waypoints,self.session.epoch,self.session.clock())
        self.continuation=c
        self.continuation_deadline=self.session.clock()+timeout
        self.continuation_future=handle.get_result_async()
        self.session.log("external_continuation_accepted",goal_id=c.goal,expected=list(c.expected),
                         authority="outside_mlcarp_unverified")
        return c.goal

    def external_visit(self,**observation):
        require(self.continuation is not None and self.continuation_result is None,
                "no outstanding observed continuation")
        self.continuation.external_visit(**observation)
        self.session.log("external_visit_candidate",observation=self.continuation.visits[-1])

    def _poll_continuation(self,epoch):
        from experience_memory.live_mission_memory_v1 import archive_candidate
        if self.continuation_result is not None:return self.continuation_result
        now=self.session.clock()
        if epoch!=self.session.epoch or now>=self.continuation_deadline:
            self.continuation_result=dict(decision="EXTERNAL_CONTINUATION_UNRESOLVED",
                physical_motion_enabled=False,physical_stop_confirmed=False,action_owner_must_resolve=True)
        elif self.continuation_future.done():
            try:
                candidate=self.continuation.result(self.continuation.handle,
                          self.continuation_future.result(),epoch,now)
                archive=archive_candidate(self.session.output/"continuation_candidate.json",candidate)
                self.continuation_result=dict(decision="EXTERNAL_CONTINUATION_RECORDED",
                        physical_motion_enabled=False,candidate=candidate,archive=archive)
            except Exception as exc:
                self.continuation_result=dict(decision="EXTERNAL_CONTINUATION_UNRESOLVED",
                    reason=str(exc),physical_motion_enabled=False,physical_stop_confirmed=False,
                    action_owner_must_resolve=True)
        if self.continuation_result is not None:
            self.session.log("external_continuation_result",result=self.continuation_result)
        return self.continuation_result or dict(decision="OBSERVING_EXTERNAL_CONTINUATION",
                                                 physical_motion_enabled=False)

    def close(self):
        self.ros.close()


def main():
    from types import SimpleNamespace as NS
    from recovery.live_route_evidence_v1 import Grid, Scan,Pose,Plan
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--condition",choices=("E1","E2","E3","E4"),default="E3")
    args=p.parse_args()
    # Fabricated geometry, action result, and timestamps; not ROS or hardware.
    t=[0.]
    w=[Waypoint("A",.2,.5,0.),Waypoint("B",.5,.5,0.),
       Waypoint("C",1.0,.5,0.),Waypoint("D",1.5,.5,0.)]
    session=LiveRecoverySession("synthetic-shadow",w,args.output,condition=args.condition,clock=lambda:t[0],source="synthetic_fixture")
    response=NS(status=6,result=NS(missed_waypoints=[2]))
    future=NS(done=lambda:t[0]>=7.,result=lambda:response)
    gid=NS(uuid=list(range(16)))
    handle=NS(accepted=True,goal_id=gid,get_result_async=lambda:future)
    session.log("fixture_provenance",source="fabricated_offline_only",hardware_evidence=False)
    session.accepted(handle,"sim-epoch",stop_on_failure=True,timeout=60)
    for i in range(3):
        t[0]=i+1.
        session.feedback(NS(goal_id=gid,feedback=NS(current_waypoint=i)),"sim-epoch")
    t[0]=7.;session.poll_native("sim-epoch")
    if args.condition=="E3":
        for i in range(7):
            t[0]=8.+i*.5
            data=[0]*1600
            if i<2:data[20*40+20]=254
            grid=Grid(40,40,.05,(0.,-.5),0.,tuple(data),t[0],t[0])
            scan=Scan(tuple((.05+j*.04,1.4) for j in range(40)),t[0],t[0])
            pose=Pose((.5,.5),t[0],t[0],True)
            plan=Plan("sim-epoch",2,(1.,.5),((.5,.5),(1.,.5)),8.,8.,"sim-plan")
            v=session.route_sample(ros_now=t[0],epoch="sim-epoch",plan=plan,
                                   global_grid=grid,local_grid=grid,scan=scan,pose=pose,native_idle=True)
            print("Synthetic sample:",i,v["state"],v["reason"])
    result=session.review()
    print("SYNTHETIC ONLY:",result)
    print("No movement, no physical memory admission. Evidence:",args.output)

if __name__=="__main__":main()
