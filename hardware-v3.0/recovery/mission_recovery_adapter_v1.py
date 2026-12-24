"""Read-only normalization boundary for an existing FollowWaypoints client.

No ROS imports or action dispatch. Call from the existing supervised client
using its accepted goal handle, matching feedback, and get_result response.
Graph epoch, policy and route evidence must be supplied by the integrating
client; they are not inferred from an action callback.
"""
import time
from recovery.mission_recovery_v1 import MissionRecovery, require


def goal_uuid(message):
    raw = bytes(message.uuid)
    require(len(raw)==16 and any(raw), "invalid native goal UUID")
    return raw.hex()


class FollowWaypointsObserver:
    def __init__(self, mission_id, waypoints, *, clock=time.monotonic):
        self.machine = MissionRecovery(mission_id, waypoints, source="live_adapter")
        self.clock = clock
        self.handle = None

    def accepted(self, handle, epoch, *, stop_on_failure):
        """Use the server-confirmed goal handle, never the submission request."""
        require(self.handle is None and handle.accepted is True, "accepted owned handle required")
        goal=goal_uuid(handle.goal_id)
        result=self.machine.begin(goal,epoch,self.clock(),stop_on_failure=stop_on_failure)
        self.handle=handle
        return result

    def feedback(self, message, epoch):
        require(self.handle is not None,"missing native handle")
        return self.machine.feedback(goal_uuid(message.goal_id),epoch,
                                     message.feedback.current_waypoint,self.clock())

    def completed(self, handle, result_response, epoch):
        require(self.handle is not None and handle is self.handle,
                "result must originate from the owned goal handle")
        # Humble FollowWaypoints returns a sequence of missed waypoint indices.
        # The adapter must fail, not guess, if another interface version is used.
        missed=list(result_response.result.missed_waypoints)
        return self.machine.native_result(goal_uuid(handle.goal_id),epoch,
                                          result_response.status,missed,self.clock())

    def route_observation(self, **evidence):
        """Evidence is computed by separate planner/map/scan observation code."""
        require("now" not in evidence,"receipt time belongs to adapter")
        return self.machine.observe_route(now=self.clock(),**evidence)

    def review(self):
        return self.machine.tick(self.clock())
