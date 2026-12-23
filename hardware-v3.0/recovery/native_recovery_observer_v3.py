"""Passive graph discovery and subscriptions; no user publishers, clients or tasks."""
import argparse
from collections import Counter
import hashlib
import json
import time
from pathlib import Path
from .native_recovery_assessor_v3 import DEFAULT_CONFIG, TYPES, ObserverState, load_profile


def qualified(name, namespace):
    return namespace.rstrip("/") + "/" + name


def endpoint_identity(endpoint, expected_type):
    name = qualified(endpoint.node_name, endpoint.node_namespace)
    gid = bytes(endpoint.endpoint_gid).hex()
    if "UNKNOWN" in name.upper() or not gid or not any(bytes.fromhex(gid)) or endpoint.topic_type != expected_type:
        return None
    return (name, gid)


def scan_graph(node, action_names, server_names, profile):
    """Inspect discovered names/types and publisher GIDs. No service calls."""
    nodes = list(node.get_node_names_and_namespaces())
    counts = Counter(qualified(n, ns) for n, ns in nodes)
    all_actions = dict(action_names(node))
    topics = dict(node.get_topic_names_and_types())
    configured = profile["actions"]
    nav_nodes = sorted(set(counts) & set(profile["navigation_nodes"]))
    unexpected = sorted(n for n, types in all_actions.items()
                        if n not in configured and (set(types) & TYPES or n.endswith(("/navigate_to_pose", "/navigate_through_poses"))))
    unexpected += sorted(t for t in topics if "/_action/" in t
                         and t.split("/_action/")[0] not in configured
                         and t.split("/_action/")[0].endswith(("/navigate_to_pose", "/navigate_through_poses")))
    healthy = all(counts[n] == 1 for n in profile["required_nodes"])
    actions = {}
    # Query each node once, only if navigation action discovery warrants it.
    servers = {}
    if any(n in all_actions for n in configured):
        for n, ns in nodes:
            for action, ts in server_names(node, n, ns):
                if action in configured:
                    servers.setdefault(action, []).append((qualified(n, ns), list(ts)))
    for action, kind in configured.items():
        data = dict(state="unknown", identity=None)
        remnant = any(t.startswith(action + "/_action/") for t in topics)
        if action not in all_actions:
            if not remnant and not servers.get(action):
                data["state"] = "absent"
        elif all_actions[action] == [kind]:
            owners = servers.get(action, [])
            endpoints = []
            for suffix, expected in (("status", "action_msgs/msg/GoalStatusArray"),
                                     ("feedback", kind + "_FeedbackMessage")):
                found = node.get_publishers_info_by_topic(action + "/_action/" + suffix)
                endpoints.append(endpoint_identity(found[0], expected) if len(found) == 1 else None)
            if (len(owners) == 1 and owners[0][1] == [kind] and counts[owners[0][0]] == 1
                    and all(e and e[0] == owners[0][0] for e in endpoints)):
                data = dict(state="present", identity=[action, kind, owners[0][0], endpoints[0][1], endpoints[1][1]])
        actions[action] = data
    # Navigation infrastructure alone is not proof of inactivity.
    if nav_nodes and all(d["state"] == "absent" for d in actions.values()):
        for d in actions.values():
            d["state"] = "unknown"
    bt_topic = profile["behavior_tree_topic"]
    found = node.get_publishers_info_by_topic(bt_topic)
    bt = endpoint_identity(found[0], "nav2_msgs/msg/BehaviorTreeLog") if len(found) == 1 else None
    if bt and counts[bt[0]] != 1:
        bt = None
    # Only relevant graph entities enter the continuity key; no unrelated ROS churn.
    return dict(healthy=healthy, required_nodes={n: counts[n] for n in profile["required_nodes"]},
                applications=sorted(set(counts) & set(profile["application_nodes"])),
                navigation_nodes=nav_nodes, actions=actions,
                unconfigured_navigation=sorted(set(unexpected)), bt_identity=bt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile")
    a = parser.parse_args()
    if not 0 < a.duration <= 3600:
        parser.error("duration must be 0–3600 seconds")
    name, profile = load_profile(a.config, a.profile)
    import rclpy
    from rclpy.node import Node
    from rclpy.action.graph import get_action_names_and_types, get_action_server_names_and_types_by_node
    from rclpy.qos import qos_profile_action_status_default, QoSProfile, ReliabilityPolicy
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.action import NavigateToPose, NavigateThroughPoses
    from nav2_msgs.msg import BehaviorTreeLog

    classes = {"nav2_msgs/action/NavigateToPose": NavigateToPose,
               "nav2_msgs/action/NavigateThroughPoses": NavigateThroughPoses}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    state = ObserverState(profile)
    rclpy.init()
    node = Node("mlcarp_native_observer_v3", enable_rosout=False, start_parameter_services=False)
    subs = []
    start = time.monotonic()
    samples = errors = callback_errors = 0
    counts = Counter()
    completed = False
    termination_error = None
    feedback_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    # A single-thread executor serializes graph snapshots and callbacks.
    def status_callback(action, epoch):
        def receive(msg):
            nonlocal callback_errors
            try:
                entries = [(bytes(x.goal_info.goal_id.uuid).hex(), int(x.status)) for x in msg.status_list]
                state.status_update(action, entries, time.monotonic(), epoch)
            except Exception:
                callback_errors += 1
                if epoch == state.epoch:
                    state.trackers[action].conflict = "status_decode_error"
        return receive

    def feedback_callback(action, epoch):
        def receive(msg):
            nonlocal callback_errors
            try:
                state.feedback_update(action, bytes(msg.goal_id.uuid).hex(),
                                      int(msg.feedback.number_of_recoveries), time.monotonic(), epoch)
            except Exception:
                callback_errors += 1
                if epoch == state.epoch:
                    state.trackers[action].conflict = "feedback_decode_error"
        return receive

    def bt_callback(epoch):
        def receive(msg):
            nonlocal callback_errors
            try:
                events = [dict(node_name=str(x.node_name), previous_status=str(x.previous_status),
                               current_status=str(x.current_status),
                               source_stamp={"sec": int(x.timestamp.sec), "nanosec": int(x.timestamp.nanosec)})
                          for x in msg.event_log[-50:]]
                state.bt_update(events, time.monotonic(), epoch)
            except Exception:
                callback_errors += 1
                if epoch == state.epoch:
                    state.bt = None
        return receive

    try:
        with (out / "observations.jsonl").open("x", encoding="utf-8") as f:
            while time.monotonic() - start < a.duration:
                try:
                    graph = scan_graph(node, get_action_names_and_types, get_action_server_names_and_types_by_node, profile)
                except Exception as exc:
                    errors += 1
                    graph = dict(healthy=False, actions={}, graph_error=str(exc))
                now = time.monotonic()
                changed = state.update_graph(graph, now)
                if changed:
                    for sub in subs:
                        node.destroy_subscription(sub)
                    subs.clear()
                if state.stable and not subs:
                    for action, info in graph["actions"].items():
                        if info["state"] != "present":
                            continue
                        cls = classes[profile["actions"][action]]
                        subs.append(node.create_subscription(GoalStatusArray, action + "/_action/status",
                                    status_callback(action, state.epoch), qos_profile_action_status_default))
                        subs.append(node.create_subscription(cls.Impl.FeedbackMessage, action + "/_action/feedback",
                                    feedback_callback(action, state.epoch), feedback_qos))
                    if graph.get("bt_identity"):
                        subs.append(node.create_subscription(BehaviorTreeLog, profile["behavior_tree_topic"],
                                    bt_callback(state.epoch), feedback_qos))
                result = state.assess(now)
                row = dict(elapsed_sec=now-start, monotonic_sec=now, profile=name, graph=graph, **result)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                samples += 1
                counts[result["navigation_status"]] += 1
                print(json.dumps(row, allow_nan=False), flush=True)
                until = min(now + 1, start + a.duration)
                while time.monotonic() < until:
                    rclpy.spin_once(node, timeout_sec=min(0.05, max(0, until-time.monotonic())))
        completed = True
    except BaseException as exc:
        termination_error = repr(exc)
        raise
    finally:
        try:
            node.destroy_node()
            rclpy.shutdown()
        finally:
            summary = dict(completed=completed, requested_duration_sec=a.duration,
                           elapsed_sec=time.monotonic()-start, samples=samples, graph_errors=errors,
                           callback_errors=callback_errors, termination_error=termination_error,
                           navigation_status_counts=dict(counts), profile=name,
                           config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),
                           observation_only=True, intervention_authorized=False,
                           physical_motion_enabled=False, motion_commands=False,
                           autonomous_execution=False)
            (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
