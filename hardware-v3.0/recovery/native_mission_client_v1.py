"""Bounded observation of an already-owned FollowWaypoints client.

No motion submission or cancel API is provided here. The external supervised
owner is responsible for original action dispatch, cancellation and braking.
A pending result timeout is NOT evidence of a stop.
"""
import time
from recovery.mission_recovery_adapter_v1 import FollowWaypointsObserver, goal_uuid
from recovery.mission_recovery_v1 import require,numeric


class OwnedMission:
    def __init__(self, mission_id, waypoints, *, clock=time.monotonic):
        self.clock=clock
        self.observer=FollowWaypointsObserver(mission_id,waypoints,clock=clock)
        self.deadline=None
        self.result_future=None
        self.result=None
        self.expired=False
        self.terminal=False

    def accepted(self,handle,epoch,*,stop_on_failure,timeout):
        require(self.result_future is None and numeric(timeout) and 0<timeout<=600,"invalid owned action deadline")
        view=self.observer.accepted(handle,epoch,stop_on_failure=stop_on_failure)
        self.deadline=self.clock()+timeout
        self.result_future=handle.get_result_async()
        return view

    def feedback(self,msg,epoch):
        require(not self.terminal and not self.expired,"owned result no longer awaiting feedback")
        return self.observer.feedback(msg,epoch)

    def poll(self,epoch):
        require(self.result_future is not None,"owned goal not accepted")
        if self.terminal or self.expired:return self.result
        if self.clock()>=self.deadline:
            self.expired=True
            self.result=dict(state="OWNED_RESULT_TIMEOUT",goal_id=goal_uuid(self.observer.handle.goal_id),
                             terminal_confirmed=False,physical_stop_confirmed=False,
                             action_owner_must_resolve=True)
        elif self.result_future.done():
            try:
                response=self.result_future.result()
                self.result=self.observer.completed(self.observer.handle,response,epoch)
                self.terminal=True
                self.result={**self.result,"goal_id":goal_uuid(self.observer.handle.goal_id),
                             "terminal_confirmed":getattr(response,"status",None) in (4,5,6),
                             "native_status":response.status,"missed_indices":list(response.result.missed_waypoints),
                             "physical_stop_confirmed":False}
            except Exception as exc:
                self.expired=True
                self.result=dict(state="OWNED_RESULT_UNKNOWN",reason=str(exc),
                                 terminal_confirmed=False,physical_stop_confirmed=False,
                                 action_owner_must_resolve=True)
        return self.result
