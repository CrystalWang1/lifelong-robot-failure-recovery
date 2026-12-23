"""Six observation-only synthetic ROS2 command scenarios. No native device APIs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from .mode_aware_contract import CASES, NAMESPACE, allowed_topic, wire_topic
from .mode_aware_synthetic_common import (T, M, V, UNKNOWN, ACTIVE, AMBIGUOUS,
                                          PROFILE, config_bytes, check_runtime, wire_name)
from safety.mode_aware_policy import FLAGS, TWIST, MOTOR, Observer, decode_values, load_profile

OBSERVER = "/observer"
BAD_PUB = "/unexpected_publisher"
BAD_SUB = "/unexpected_receiver"

class Trial:
    def __init__(self, case, root):
        self.case, self.root = case, Path(root)
        self.isolation = check_runtime()
        self.config = self.root / "synthetic_profile.json"
        self.config.write_bytes(config_bytes(case))
        self.name, self.p = load_profile(self.config, PROFILE)
        self.state = Observer(self.p)
        self.nodes, self.publishers, self.receivers = {}, {}, {}
        self.observer_subs, self.pending = [], []
        self.counts, self.receipts = Counter(), Counter()
        self.samples = self.errors = self.callback_errors = 0
        self.start = self.next_scan = None
        self.latest = None
        self.initialized = False
        self.lines = self.events = None
        self.executor = None
        self.retiring = set()
        self.rclpy = None

    def mark(self, event, **kw):
        self.events.write(json.dumps(dict(event=event, monotonic_sec=time.monotonic(), **kw),
                                     allow_nan=False)+"\n")
        self.events.flush()

    def setup(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from geometry_msgs.msg import Twist
        from ros_robot_controller_msgs.msg import MotorsState, MotorState
        self.rclpy, self.Node, self.MotorState = rclpy, Node, MotorState
        self.types = {TWIST: Twist, MOTOR: MotorsState}
        self.qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                              durability=DurabilityPolicy.VOLATILE)
        rclpy.init(args=[])
        self.initialized = True
        self.executor = SingleThreadedExecutor()
        self.obs = self.node(OBSERVER)
        self.events = (self.root/"stimulus.jsonl").open("x", encoding="utf-8")
        self.lines = (self.root/"observations.jsonl").open("x", encoding="utf-8")
        # Check a quiet domain before creating any publisher.
        end = time.monotonic()+3
        while time.monotonic()<end:
            self.guard()
            self.executor.spin_once(timeout_sec=.05)
        self.mark("isolation_verified", **self.isolation)
        for t, spec in self.p["topics"].items():
            self.receiver(t, spec["receiver"])
            for n in spec["required"]+spec["optional"]:
                self.publisher(t, n)
        self.start = self.next_scan = time.monotonic()
        self.mark("observer_started")

    def node(self, logical):
        if logical not in self.nodes:
            n = self.Node(logical[1:], namespace=NAMESPACE, enable_rosout=False,
                          start_parameter_services=False)
            self.executor.add_node(n)
            self.nodes[logical] = n
        return self.nodes[logical]

    def guard(self):
        check_runtime()
        known = {wire_name(n) for n in self.nodes}
        actual = [ns.rstrip("/")+"/"+n for n, ns in self.obs.get_node_names_and_namespaces()]
        if set(actual)-known or len(actual)!=len(set(actual)):
            raise RuntimeError("unexpected/duplicate node: "+repr(actual))
        topics = [n for n,_ in self.obs.get_topic_names_and_types()]
        if any(not allowed_topic(n) for n in topics):
            raise RuntimeError("unexpected topic: "+repr(topics))
        if self.obs.get_service_names_and_types():
            raise RuntimeError("unexpected service in synthetic domain")
        return Counter(actual)

    def publisher(self, route, owner):
        self.guard()
        key = route, owner
        if key in self.publishers:
            raise RuntimeError("duplicate publisher request")
        self.publishers[key] = self.node(owner).create_publisher(
            self.types[self.p["topics"][route]["type"]], wire_topic(route), self.qos)

    def receiver(self, route, owner):
        self.guard()
        key = route, owner
        if key in self.receivers:
            raise RuntimeError("duplicate receiver request")
        self.receivers[key] = self.node(owner).create_subscription(
            self.types[self.p["topics"][route]["type"]], wire_topic(route), lambda _: None, self.qos)

    def remove_pub(self, route, owner):
        if not self.nodes[owner].destroy_publisher(self.publishers.pop((route,owner))):
            raise RuntimeError("publisher destruction failed")

    def remove_sub(self, route, owner):
        if not self.nodes[owner].destroy_subscription(self.receivers.pop((route,owner))):
            raise RuntimeError("subscriber destruction failed")

    def scan(self):
        counts = self.guard()
        def pack(e):
            fq = e.node_namespace.rstrip("/")+"/"+e.node_name
            logical = fq[len(NAMESPACE):] if fq.startswith(NAMESPACE+"/") and counts[fq]==1 else "UNKNOWN"
            return dict(name=logical, gid=bytes(e.endpoint_gid).hex(), type=e.topic_type)
        g = {}
        for t in self.p["topics"]:
            pub = [pack(e) for e in self.obs.get_publishers_info_by_topic(wire_topic(t))]
            sub = [pack(e) for e in self.obs.get_subscriptions_info_by_topic(wire_topic(t))
                   if e.node_namespace.rstrip("/")+"/"+e.node_name != wire_name(OBSERVER)]
            g[t] = dict(publishers=sorted(pub,key=lambda e:(e["name"],e["gid"])),
                        receivers=sorted(sub,key=lambda e:(e["name"],e["gid"])))
        return g

    def callback(self, route, kind, epoch):
        def receive(msg):
            now = time.monotonic()
            try:
                activity = decode_values(kind,msg)
            except Exception:
                self.callback_errors += 1
                activity = "INVALID"
            accepted = self.state.receive(route,activity,now,epoch)
            self.receipts[route+":"+activity] += 1
            self.pending.append(dict(topic=route,activity=activity,received_sec=now,
                                     epoch=epoch,accepted=accepted))
            if len(self.pending)>10000:
                raise RuntimeError("receipt evidence capacity exceeded")
        return receive

    def sample(self):
        g = self.scan()
        now = time.monotonic()
        prior,self.pending = self.pending,[]
        changed = self.state.graph_update(g,now)
        if changed:
            for x in self.observer_subs:
                self.obs.destroy_subscription(x)
            self.observer_subs.clear()
        if not self.observer_subs:
            for t,s in self.p["topics"].items():
                self.observer_subs.append(self.obs.create_subscription(
                    self.types[s["type"]], wire_topic(t),
                    self.callback(t,s["type"],self.state.epoch), self.qos))
        r = dict(profile=PROFILE, monotonic_sec=now, elapsed_sec=now-self.start, graph=g,
                 native_graph={}, prior_receipts=prior, **self.state.assess(now,{}))
        self.lines.write(json.dumps(r,allow_nan=False)+"\n")
        self.lines.flush()
        self.samples += 1
        self.counts[r["mode"]] += 1
        self.latest = r
        self.next_scan = now+.25
        return r

    def publish(self, route, owner, activity):
        self.guard()
        pub = self.publishers[route,owner]
        kind = self.p["topics"][route]["type"]
        msg = self.types[kind]()
        if kind==TWIST:
            msg.linear.x = {"ZERO":0.0,"NONZERO":0.1,"INVALID":float("nan")}[activity]
        elif kind==MOTOR:
            m = self.MotorState()
            m.rps = 0.0 if activity=="ZERO" else 0.1
            msg.data = [m]
        if decode_values(kind,msg)!=activity:
            raise RuntimeError("fixture constructed wrong message category")
        self.mark("publish_attempt", route=route, owner=owner, activity=activity)
        pub.publish(msg)

    def wait(self, label, predicate, stimuli=(), timeout=14):
        self.mark("stage_begin",stage=label)
        end = time.monotonic()+timeout
        next_publish = 0
        while time.monotonic()<end:
            now = time.monotonic()
            if now>=next_publish and stimuli:
                for route,owner,activity in stimuli:
                    self.publish(route,owner,activity)
                next_publish = now+.15
            self.executor.spin_once(timeout_sec=.025)
            if time.monotonic()>=self.next_scan:
                row = self.sample()
                if predicate(row):
                    self.mark("stage_end",stage=label,sample_sec=row["monotonic_sec"])
                    print(self.case,label,"PASS",flush=True)
                    return row
        raise TimeoutError("stage not observed: "+label)

    def run(self):
        stable = lambda r: r["graph_stable"] and r["mode"]==UNKNOWN
        active = lambda r: r["graph_stable"] and r["mode"]==ACTIVE and r["routes"][T]["activity"]=="NONZERO_OBSERVED"
        anomaly = lambda r: not r["graph_stable"] and r["reason"]=="routing_anomaly_observed" and r["routes"][T]["topology"]=="FAIL"
        cmd = [(T,"/joystick_control","NONZERO")]
        initial = self.wait("initial_silence",lambda r: stable(r) and all(v["activity"]=="UNKNOWN" for v in r["routes"].values()))
        if self.case=="M01":
            self.wait("zero",lambda r: stable(r) and r["routes"][T]["activity"]=="ZERO_OBSERVED",[(T,"/joystick_control","ZERO")])
        elif self.case=="M02":
            self.wait("velocity_motor",lambda r: active(r) and r["routes"][M]["activity"]=="NONZERO_OBSERVED",cmd+[(M,"/odom_publisher","NONZERO")])
        elif self.case=="M03":
            self.wait("dual_velocity",lambda r:r["graph_stable"] and r["reason"]=="multiple_velocity_routes_observed", cmd+[(V,"/synthetic_velocity","NONZERO")])
        elif self.case=="M04":
            self.mark("add_unexpected_publisher")
            self.publisher(T,BAD_PUB)
            self.wait("publisher_anomaly",anomaly)
            self.remove_pub(T,BAD_PUB)
            self.wait("publisher_removed",stable)
            self.mark("add_unexpected_receiver")
            self.receiver(T,BAD_SUB)
            self.wait("receiver_anomaly",anomaly)
            self.remove_sub(T,BAD_SUB)
            self.wait("receiver_removed",stable)
        elif self.case=="M05":
            self.wait("pre_restart_activity",active,cmd)
            self.mark("remove_required_publisher")
            self.remove_pub(T,"/joystick_control")
            self.wait("publisher_missing",lambda r:not r["graph_stable"] and not any(e["name"]=="/joystick_control" for e in r["graph"][T]["publishers"]))
            self.mark("recreate_required_publisher")
            self.publisher(T,"/joystick_control")
            self.wait("rediscovered",stable)
        elif self.case=="M06":
            self.wait("active",active,cmd)
            self.wait("expired",lambda r:stable(r) and r["routes"][T]["activity"]=="UNKNOWN")
            self.wait("invalid",lambda r:r["graph_stable"] and r["mode"]==AMBIGUOUS and r["routes"][T]["activity"]=="INVALID",[(T,"/joystick_control","INVALID")])
        else:
            raise ValueError("unknown case")
        self.mark("observer_completed")

    def close(self):
        if self.executor is not None:
            for n in self.nodes.values():
                self.executor.remove_node(n)
                n.destroy_node()
            self.executor.shutdown()
        if self.initialized and self.rclpy.ok():
            self.rclpy.shutdown()
        if self.lines: self.lines.close()
        if self.events: self.events.close()

def worker(case, root):
    check_runtime()
    trial = Trial(case,root)
    completed = clean = False
    error = None
    try:
        trial.setup()
        trial.run()
        completed = True
    except BaseException as exc:
        error = repr(exc)
        print(error,flush=True)
    finally:
        try:
            trial.close()
            clean = True
        except BaseException as exc:
            error = repr(exc)
        if trial.start is not None:
            elapsed = time.monotonic()-trial.start
            (root/"tail_receipts.json").write_text(json.dumps(trial.pending),encoding="utf-8")
            summary = dict(completed=completed and clean, termination_error=error,
                           elapsed_sec=elapsed, requested_duration_sec=trial.p["stable_seconds"],
                           samples=trial.samples, mode_counts=dict(trial.counts),
                           receipt_counts=dict(trial.receipts), graph_errors=trial.errors,
                           callback_errors=trial.callback_errors, native_graph_errors=0,
                           profile=PROFILE, config_sha256=hashlib.sha256(trial.config.read_bytes()).hexdigest(),
                           **FLAGS)
            (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        (root/"fixture_result.json").write_text(json.dumps(dict(completed=completed,cleanup_completed=clean,error=error)),encoding="utf-8")
    return 0 if completed and clean else 1

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--case",choices=list(CASES),action="append")
    ap.add_argument("--worker",choices=list(CASES))
    a=ap.parse_args()
    check_runtime()
    if a.worker:
        return worker(a.worker,a.output)
    from .verify_mode_aware_synthetic import verify
    cases=a.case or list(CASES)
    if len(set(cases))!=len(cases): ap.error("duplicate case")
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"plan.json").write_text(json.dumps(dict(cases=cases,isolation=check_runtime()),indent=2),encoding="utf-8")
    for case in cases:
        d=a.output/case
        d.mkdir()
        with (d/"console.txt").open("x",encoding="utf-8") as f:
            code=subprocess.run([sys.executable,"-m","experiments.run_mode_aware","--worker",case,"--output",str(d)],
                                stdout=f,stderr=subprocess.STDOUT,timeout=95,check=False).returncode
        report=verify(a.output,[case])
        print(json.dumps(report,indent=2),flush=True)
        if code or not report["verified"]:
            return 1
    report=verify(a.output,cases)
    (a.output/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return 0 if report["verified"] else 1

if __name__=="__main__":
    raise SystemExit(main())
