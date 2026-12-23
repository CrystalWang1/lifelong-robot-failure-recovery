"""Observation-only native control assessment. Never returns execution authority."""
import json
import math
from collections import Counter
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "config/native_control_profiles_v1.json"
TWIST = "geometry_msgs/msg/Twist"
MOTOR = "ros_robot_controller_msgs/msg/MotorsState"
TYPES = {TWIST, MOTOR}
ROUTES = {"/cmd_vel": TWIST, "/app/cmd_vel": TWIST, "/controller/cmd_vel": TWIST,
          "/ros_robot_controller/set_motor": MOTOR}
FLAGS = dict(observation_only=True, intervention_authorized=False,
             recovery_eligibility_review=False, physical_motion_enabled=False,
             motion_commands=False, autonomous_execution=False, motion_ready=False)

def finite(x):
    return type(x) in (int, float) and math.isfinite(x)

def name_ok(x):
    return isinstance(x, str) and x.startswith("/") and len(x)>1 and not any(c.isspace() for c in x) and "UNKNOWN" not in x.upper()

def load_profile(path=DEFAULT, name=None):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ValueError("schema")
    name = raw["default_profile"] if name is None else name
    p = raw["profiles"][name]
    if p["execution_enabled"] is not False or set(p["topics"]) != set(ROUTES):
        raise ValueError("observation only; complete fixed command coverage required")
    for k in ("stable_seconds", "max_graph_gap_sec", "activity_window_sec"):
        if not finite(p[k]) or not 0 < p[k] <= 60:
            raise ValueError(k)
    if type(p["stable_samples"]) is not int or not 2 <= p["stable_samples"] <= 100:
        raise ValueError("stable_samples")
    for topic, spec in p["topics"].items():
        if spec["type"] != ROUTES[topic] or not name_ok(spec["receiver"]):
            raise ValueError("route")
        names = []
        for key in ("required", "optional"):
            v = spec[key]
            if not isinstance(v, list) or not all(name_ok(n) for n in v):
                raise ValueError(key)
            names.extend(v)
        if len(names) != len(set(names)):
            raise ValueError("duplicate names")
    return name, p

def endpoint_ok(e, kind):
    if not isinstance(e, dict) or not name_ok(e.get("name")) or e.get("type") != kind:
        return False
    try:
        gid = bytes.fromhex(e["gid"])
        return bool(gid) and any(gid)
    except (ValueError, TypeError, KeyError):
        return False

def check_graph(graph, profile):
    results = {}
    for topic, spec in profile["topics"].items():
        route = graph.get(topic) if isinstance(graph, dict) else None
        if not isinstance(route, dict):
            results[topic] = "UNKNOWN"
            continue
        pub, sub = route.get("publishers"), route.get("receivers")
        if not isinstance(pub, list) or not isinstance(sub, list):
            results[topic] = "UNKNOWN"
            continue
        allowed = set(spec["required"] + spec["optional"])
        valid = [e for e in pub if endpoint_ok(e, spec["type"])]
        names = [e["name"] for e in valid]
        # Known unexpected or duplicate publishers are a routing anomaly even at startup.
        if any(n not in allowed for n in names) or any(n>1 for n in Counter(names).values()):
            results[topic] = "FAIL"
        elif len(valid)!=len(pub) or not all(endpoint_ok(e,spec["type"]) for e in sub):
            results[topic] = "UNKNOWN"
        elif len({e["gid"] for e in valid}) != len(valid):
            results[topic] = "FAIL"
        elif [e["name"] for e in sub] != [spec["receiver"]]:
            results[topic] = "FAIL"
        elif not set(spec["required"]).issubset(names):
            results[topic] = "UNKNOWN"
        else:
            results[topic] = "EXPECTED"
    return results

def decode_values(kind, msg):
    if kind == TWIST:
        values = [getattr(getattr(msg, group), axis) for group in ("linear","angular") for axis in ("x","y","z")]
    elif kind == MOTOR:
        values = [m.rps for m in msg.data]
    else:
        return "INVALID"
    if not values or not all(finite(v) for v in values):
        return "INVALID"
    return "NONZERO" if any(v != 0 for v in values) else "ZERO"

class Observer:
    def __init__(self, profile):
        self.p = profile
        self.epoch = 0
        self.key = self.last = self.since = None
        self.streak = 0
        self.routing = {t:"UNKNOWN" for t in profile["topics"]}
        self.events = {}
        self.stable = False

    def graph_update(self, graph, now):
        key = json.dumps(graph, sort_keys=True, allow_nan=False)
        routing = check_graph(graph, self.p)
        good = all(v=="EXPECTED" for v in routing.values())
        gap = self.last is None or not finite(now) or not 0 <= now-self.last <= self.p["max_graph_gap_sec"]
        changed = gap or key != self.key or not good
        if changed:
            self.epoch += 1
            self.since = now
            self.events.clear()
            self.streak = 0
        self.key, self.last, self.routing = key, now, routing
        self.streak += int(good)
        self.stable = bool(good and finite(now) and finite(self.since) and self.streak >= self.p["stable_samples"]
                           and now-self.since >= self.p["stable_seconds"])
        return changed

    def current(self, now):
        return self.stable and finite(now) and finite(self.last) and 0 <= now-self.last <= self.p["max_graph_gap_sec"]

    def receive(self, topic, activity, now, epoch):
        if topic not in self.routing or epoch != self.epoch or not self.current(now):
            return False
        if activity not in ("NONZERO","ZERO","INVALID"):
            activity = "INVALID"
        entry = self.events.setdefault(topic, {})
        entry[activity] = now
        return True

    def assess(self, now, native_graph=None):
        stable = self.current(now)
        routes = {}
        window = self.p["activity_window_sec"]
        active = []
        invalid = False
        for topic in self.routing:
            recent = {k:v for k,v in self.events.get(topic,{}).items() if stable and 0<=now-v<=window}
            activity = ("INVALID" if "INVALID" in recent else "NONZERO_OBSERVED" if "NONZERO" in recent
                        else "ZERO_OBSERVED" if "ZERO" in recent else "UNKNOWN")
            if "NONZERO" in recent:
                active.append(topic)
            invalid |= "INVALID" in recent
            routes[topic] = dict(topology=self.routing[topic] if stable or self.routing[topic]=="FAIL" else "UNKNOWN",
                                 activity=activity, recent_receipt_sec=recent, source_attribution="UNAVAILABLE")
        velocity_active = [t for t in active if ROUTES[t]==TWIST]
        if any(v=="FAIL" for v in self.routing.values()):
            mode, reason = "UNKNOWN_OR_CONFLICTING_CONTROL", "routing_anomaly_observed"
        elif not stable or invalid:
            mode, reason = "UNKNOWN_OR_CONFLICTING_CONTROL", "graph_unverified_or_invalid_message"
        elif len(velocity_active)>1:
            mode, reason = "UNKNOWN_OR_CONFLICTING_CONTROL", "multiple_velocity_routes_observed"
        elif active:
            mode, reason = "NATIVE_COMMAND_ACTIVITY_UNATTRIBUTED", "command_receipts_do_not_establish_authority"
        else:
            mode, reason = "NATIVE_MODE_UNKNOWN", "silence_or_zero_does_not_establish_idle"
        # Native graph is capability evidence only, not action status or recovery proof.
        nav = "UNKNOWN"
        if isinstance(native_graph,dict) and native_graph.get("healthy") is True and not native_graph.get("unconfigured_navigation"):
            actions = native_graph.get("actions",{})
            states = [a.get("state") for a in actions.values()]
            if states and all(s=="absent" for s in states) and not native_graph.get("navigation_nodes"):
                nav = "CONFIGURED_ACTIONS_NOT_DISCOVERED"
            elif states and all(s in ("present","absent") for s in states) and "present" in states:
                nav = "NAVIGATION_CAPABILITY_DISCOVERED"
        return dict(mode=mode, reason=reason, graph_stable=stable, graph_epoch=self.epoch,
                    routes=routes, native_navigation_capability=nav, native_recovery_status="UNKNOWN",
                    native_application_task_status="UNKNOWN", joystick_authority="UNKNOWN",
                    measured_wheel_motion="UNKNOWN", obstacle_clearance="UNKNOWN", hardware_watchdog="UNKNOWN",
                    physical_stop="UNKNOWN", control_authority="UNVERIFIED", **FLAGS)
