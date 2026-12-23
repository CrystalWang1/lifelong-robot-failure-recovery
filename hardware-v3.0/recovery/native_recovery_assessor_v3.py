"""Pure profile validation, graph continuity and advisory aggregation."""
import json
from pathlib import Path
from .native_task_tracker_v3 import Tracker, finite, UNKNOWN, INACTIVE, EXECUTING, CANCELING, TERMINAL

TYPES = {"nav2_msgs/action/NavigateToPose", "nav2_msgs/action/NavigateThroughPoses"}
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/native_recovery_capabilities_v3.json"


def load_profile(path=DEFAULT_CONFIG, name=None):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if raw["schema_version"] != 3:
        raise ValueError("invalid schema")
    name = raw["default_profile"] if name is None else name
    p = raw["profiles"][name]
    def valid_name(s):
        return isinstance(s, str) and s.startswith("/") and len(s) > 1 and not any(c.isspace() for c in s)
    for key in ("required_nodes", "application_nodes", "navigation_nodes"):
        values = p[key]
        if not isinstance(values, list) or not all(valid_name(s) for s in values) or len(set(values)) != len(values):
            raise ValueError("invalid " + key)
    if not p["required_nodes"] or not p["navigation_nodes"]:
        raise ValueError("required and navigation nodes must not be empty")
    if not isinstance(p["actions"], dict) or not p["actions"] or not all(
        valid_name(n) and t in TYPES for n, t in p["actions"].items()
    ):
        raise ValueError("invalid actions")
    if not valid_name(p["behavior_tree_topic"]):
        raise ValueError("invalid behavior tree topic")
    for key in ("stable_seconds", "max_graph_gap_sec", "feedback_freshness_sec",
                "terminal_freshness_sec", "bt_freshness_sec"):
        if not finite(p[key]) or p[key] <= 0:
            raise ValueError("invalid " + key)
    if type(p["stable_samples"]) is not int or p["stable_samples"] < 2:
        raise ValueError("invalid stable_samples")
    return name, p


def aggregate(views):
    if not views or any(v["state"] == UNKNOWN for v in views.values()):
        return UNKNOWN
    relevant = [v["state"] for v in views.values() if v["state"] != INACTIVE]
    if len(relevant) > 1:
        return UNKNOWN
    return relevant[0] if relevant else INACTIVE


class ObserverState:
    """A graph epoch extends only across consecutive healthy identical snapshots."""
    def __init__(self, profile):
        self.p = profile
        self.trackers = {n: Tracker() for n in profile["actions"]}
        self.key = None
        self.last = self.since = None
        self.streak = self.epoch = 0
        self.graph = {}
        self.bt = None
        self.stable = False

    def update_graph(self, graph, now):
        healthy = graph.get("healthy") is True
        key = json.dumps(graph, sort_keys=True, allow_nan=False)
        gap = self.last is None or not finite(now) or not 0 <= now - self.last <= self.p["max_graph_gap_sec"]
        changed = gap or key != self.key or not healthy
        if changed:
            self.epoch += 1
            self.since = now
            self.streak = 0
            self.bt = None
            for n, tracker in self.trackers.items():
                tracker.reset(graph.get("actions", {}).get(n, {}).get("identity") if healthy else None)
        self.graph, self.key, self.last = graph, key, now
        self.streak += int(healthy)
        self.stable = healthy and self.streak >= self.p["stable_samples"] and now - self.since >= self.p["stable_seconds"]
        return changed

    def current(self, now):
        return self.stable and finite(now) and self.last is not None and 0 <= now - self.last <= self.p["max_graph_gap_sec"]

    def status_update(self, action, entries, now, epoch):
        if epoch == self.epoch and self.current(now):
            self.trackers[action].status_update(entries, now)

    def feedback_update(self, action, goal, count, now, epoch):
        if epoch == self.epoch and self.current(now):
            self.trackers[action].feedback_update(goal, count, now)

    def bt_update(self, events, now, epoch):
        if epoch == self.epoch and self.current(now) and self.graph.get("bt_identity"):
            self.bt = dict(received_sec=now, events=list(events)[-50:], goal_attribution="unavailable")

    def assess(self, now):
        stable = self.current(now)
        views = {}
        for n, t in self.trackers.items():
            info = self.graph.get("actions", {}).get(n, {})
            v = t.view(now, self.p["feedback_freshness_sec"], self.p["terminal_freshness_sec"])
            if not stable or info.get("state") not in ("present", "absent"):
                v.update(state=UNKNOWN, reason="graph_not_verified")
            elif info["state"] == "absent":
                v.update(state=INACTIVE, reason="configured_action_not_discovered")
            views[n] = v
        state = aggregate(views)
        if self.graph.get("unconfigured_navigation") or not stable:
            state = UNKNOWN
        bt = self.bt if stable and self.bt and 0 <= now - self.bt["received_sec"] <= self.p["bt_freshness_sec"] else None
        return dict(navigation_status=state, actions=views, graph_stable=stable,
                    graph_epoch=self.epoch, behavior_tree_evidence=bt,
                    native_application_task_status=UNKNOWN, native_failure_confirmed=False,
                    native_recovery_confirmed=False, recovery_eligibility_review=False,
                    intervention_authorized=False, physical_motion_enabled=False,
                    motion_commands=False, autonomous_execution=False, observation_only=True)
