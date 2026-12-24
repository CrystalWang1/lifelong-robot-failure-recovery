"""Mission-level recovery advisory. Pure Python; no ROS or motion dispatch.

The native action client owns execution. Its adapter must normalize a correlated
FollowWaypoints result, not infer completion from a feedback index. All times
are monotonic receipt times in the same session. This is not a safety gate.
"""
from dataclasses import dataclass
import math
from recovery.native_task_tracker_v3 import Tracker
from safety.mode_aware_policy import FLAGS

SKILL = "WAIT_VERIFY_RESUME"
VERSION = "0.1.0"
SIGNATURE = "NAV_F02:blocked_waypoint"
MAX_AGE = 2.0
MIN_CLEARANCE = .21
MAX_ENDPOINT_ERROR = .10
VERIFY_WINDOW = 2.0
MAX_SAMPLE_GAP = 1.0


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def ident(x):
    return isinstance(x, str) and bool(x.strip()) and len(x) <= 128


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Waypoint:
    name: str
    x: float
    y: float
    yaw_deg: float

    def __post_init__(self):
        require(ident(self.name) and all(numeric(v) for v in (self.x, self.y, self.yaw_deg)),
                "invalid waypoint")


class MissionRecovery:
    """Correlate an owned native action result, assess route evidence, and advise.

    A result from an actual action client is essential. This module does not
    observe arbitrary third-party goals or authorize a physical resume.
    """
    def __init__(self, mission_id, waypoints, *, source="synthetic"):
        require(ident(mission_id) and source in ("synthetic", "live_adapter"), "invalid mission identity")
        self.mission_id = mission_id
        self.waypoints = tuple(waypoints)
        require(len(self.waypoints) >= 2 and all(isinstance(w, Waypoint) for w in self.waypoints)
                and len({w.name for w in self.waypoints}) == len(self.waypoints), "invalid waypoints")
        self.source = source
        self.tracker = Tracker()
        self.state = "AWAIT_NATIVE"
        self.reason = "native execution has priority"
        self.clock = None
        self.goal = self.epoch = self.failed = self.started = None
        self.last_index = None
        self.completed = ()
        self.resume_goal = None
        self.resume_tracker = None
        self.samples = []
        self.last_sample = None
        self.seen_samples = set()
        self.verified = False
        self.skill_selected = False
        self.selected_at = None
        self.result_at = None

    def _hold(self, reason, *, terminal=False):
        self.samples.clear()
        self.verified = False
        self.state = "HOLD_UNVERIFIED" if terminal else "WAITING_FOR_CLEARANCE"
        self.reason = reason
        return self.view()

    def _time(self, now):
        require(numeric(now) and now >= 0 and (self.clock is None or now >= self.clock),
                "invalid monotonic time")
        self.clock = now

    def begin(self, goal, epoch, now, *, stop_on_failure):
        self._time(now)
        require(self.state == "AWAIT_NATIVE" and ident(goal) and ident(epoch)
                and stop_on_failure is True, "owned sequential action with stop_on_failure required")
        self.goal, self.epoch, self.started = goal, epoch, now
        self.tracker.reset(epoch)
        self.tracker.status_update([(goal, 1)], now)
        self.state = "NATIVE_EXECUTING"
        return self.view()

    def feedback(self, goal, epoch, index, now):
        self._time(now)
        if self.state != "NATIVE_EXECUTING":
            return self.view()
        if (goal != self.goal or epoch != self.epoch or type(index) is not int
            or not 0 <= index < len(self.waypoints)
            or (self.last_index is not None and index < self.last_index)):
            return self._hold("inconsistent native feedback", terminal=True)
        self.last_index = index
        self.tracker.status_update([(goal, 2)], now)
        # FollowWaypoints feedback has no recovery counter. Do not invent one.
        return self.view()

    def native_result(self, goal, epoch, status, missed, now):
        self._time(now)
        if self.state != "NATIVE_EXECUTING":
            return self._hold("unexpected native result", terminal=True)
        if (goal != self.goal or epoch != self.epoch or type(status) is not int or status not in (4, 5, 6)
            or not isinstance(missed, list) or any(type(i) is not int or not 0 <= i < len(self.waypoints) for i in missed)
            or len(set(missed)) != len(missed)):
            return self._hold("uncorrelated or malformed native result", terminal=True)
        self.tracker.status_update([(goal, status)], now)
        terminal = self.tracker.view(now)["state"]
        self.result_at = now
        if status == 4 and not missed and terminal == "NATIVE_TASK_SUCCEEDED":
            self.completed = tuple(range(len(self.waypoints)))
            self.state, self.reason = "NATIVE_SUCCEEDED", "no intervention needed"
            return self.view()
        if status != 6 or terminal != "NATIVE_UNSUCCESSFUL":
            return self._hold("native cancellation or uncertain terminal state", terminal=True)
        if len(missed) != 1 or self.last_index != missed[0]:
            return self._hold("failed index not corroborated by native result and feedback", terminal=True)
        self.failed = missed[0]
        self.completed = tuple(range(self.failed))
        # The prefix is native-reported logical completion, not measured physical visitation.
        self.state, self.reason = "ASSESS_DESTINATION", "native mission aborted; assess exact failed target"
        return self.view()

    def observe_route(self, *, now, epoch, sample_id, target_index, observed_at,
                      planner_status, endpoint_error, goal_clearance, path_clearance,
                      localization_consistent, maps_fresh, scan_fresh, native_idle):
        """Consume independent route observations. No actual planner is called.

        Native success plus endpoint accuracy and clearance are required; an
        inflated cell alone is not a collision proof. Repeated IDs don't count.
        """
        self._time(now)
        if self.state not in ("ASSESS_DESTINATION", "WAITING_FOR_CLEARANCE", "RESUME_FOR_REVIEW"):
            return self.view()
        if epoch != self.epoch:
            return self._hold("native graph epoch changed; new assessment required", terminal=True)
        if (not ident(sample_id) or sample_id in self.seen_samples or type(target_index) is not int or target_index != self.failed
            or not numeric(observed_at) or not self.result_at <= observed_at <= now
            or now - observed_at > MAX_AGE or (self.last_sample is not None and observed_at <= self.last_sample)):
            return self._hold("stale, duplicate or mismatched route evidence")
        self.seen_samples.add(sample_id)
        self.last_sample = observed_at
        if not all(v is True for v in (localization_consistent, maps_fresh, scan_fresh, native_idle)):
            return self._hold("environment or native task state unverified")
        if (planner_status not in ("SUCCEEDED", "NO_PATH")
            or not all(numeric(v) and v >= 0 for v in (endpoint_error, goal_clearance, path_clearance))):
            return self._hold("planner result or clearance evidence unverified")
        good = (planner_status == "SUCCEEDED" and endpoint_error <= MAX_ENDPOINT_ERROR
                and min(goal_clearance, path_clearance) >= MIN_CLEARANCE)
        if not good:
            if not self.skill_selected:
                self.selected_at = now
            self.skill_selected = True
            return self._hold("exact target or path fails conservative accessibility criteria")
        if self.samples and observed_at - self.samples[-1] > MAX_SAMPLE_GAP:
            self.samples.clear()
        self.samples.append(observed_at)
        if len(self.samples) >= 3 and self.samples[-1] - self.samples[0] >= VERIFY_WINDOW:
            self.state = "RESUME_FOR_REVIEW"
            self.reason = "sustained accessibility; submit remaining suffix only after separate authorization"
        else:
            self.state = "WAITING_FOR_CLEARANCE"
            self.reason = "waiting for sustained accessible observations"
        return self.view()

    def tick(self, now):
        self._time(now)
        if self.state == "RESUME_FOR_REVIEW" and now - self.last_sample > MAX_AGE:
            return self._hold("route evidence expired")
        return self.view()

    def simulated_resume(self, goal, epoch, now):
        """Synthetic harness only; never a live dispatch or authorization token."""
        self.tick(now)
        require(self.source == "synthetic" and self.state == "RESUME_FOR_REVIEW"
                and ident(goal) and goal != self.goal and epoch == self.epoch,
                "simulation without current advisory prohibited")
        self.resume_goal = goal
        self.resume_tracker = Tracker()
        self.resume_tracker.reset(epoch)
        self.resume_tracker.status_update([(goal, 1)], now)
        self.state, self.reason = "SIMULATED_RESUME_EXECUTING", "synthetic native suffix submitted"
        return self.view()

    def simulated_result(self, goal, epoch, status, missed, now, *, independently_verified_indices):
        self._time(now)
        require(self.source == "synthetic" and self.state == "SIMULATED_RESUME_EXECUTING",
                "only the synthetic harness may report simulated completion")
        if goal != self.resume_goal or epoch != self.epoch or type(status) is not int or status not in (4, 5, 6):
            return self._hold("uncorrelated simulated response", terminal=True)
        self.resume_tracker.status_update([(goal, status)], now)
        expected = list(range(self.failed, len(self.waypoints)))
        if (self.resume_tracker.view(now)["state"] != "NATIVE_TASK_SUCCEEDED" or missed != []
            or not isinstance(independently_verified_indices, list)
            or any(type(i) is not int for i in independently_verified_indices)
            or independently_verified_indices != expected):
            return self._hold("simulated terminal response or suffix verification failed", terminal=True)
        self.verified = self.skill_selected
        self.state, self.reason = "SIMULATED_MISSION_COMPLETE", "synthetic suffix result and independent verification matched"
        return self.view()

    def view(self):
        suffix = [vars(w).copy() for w in self.waypoints[self.failed:]] if self.failed is not None else []
        done = self.state in ("NATIVE_SUCCEEDED", "SIMULATED_MISSION_COMPLETE")
        return dict(mission_id=self.mission_id, source=self.source, state=self.state, reason=self.reason,
                    native_completed_prefix=[self.waypoints[i].name for i in self.completed],
                    failed_index=self.failed,
                    recovery_suffix=suffix,
                    remaining_waypoints=[] if done else suffix,
                    simulated_completed_suffix=[w["name"] for w in suffix]
                    if self.state == "SIMULATED_MISSION_COMPLETE" else [],
                    skill=SKILL if self.skill_selected else None,
                    skill_version=VERSION, failure_signature=SIGNATURE if self.skill_selected else None,
                    ready_for_operator_review=self.state == "RESUME_FOR_REVIEW",
                    synthetic_verified=self.verified, physical_recovery_verified=False,
                    physical_memory_eligible=False, **FLAGS)
