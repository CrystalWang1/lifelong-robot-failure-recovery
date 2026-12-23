"""Passive topic and graph observation. No actuator publishers or service/action clients."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time
from .mode_aware_policy import DEFAULT, FLAGS, TWIST, MOTOR, Observer, decode_values, load_profile
from recovery.native_recovery_assessor_v3 import load_profile as load_native
from recovery.native_recovery_observer_v3 import scan_graph as scan_native

NODE = "mlcarp_mode_aware_observer"
def fq(e):
    return e.node_namespace.rstrip("/") + "/" + e.node_name

def pack(e):
    return dict(name=fq(e), gid=bytes(e.endpoint_gid).hex(), type=e.topic_type)

def scan(node, profile):
    counts = Counter(ns.rstrip("/") + "/" + n for n,ns in node.get_node_names_and_namespaces())
    if counts["/"+NODE] != 1:
        raise RuntimeError("observer node identity not unique or not discovered")
    graph = {}
    for topic in profile["topics"]:
        pubs = [pack(e) for e in node.get_publishers_info_by_topic(topic)]
        subs = [pack(e) for e in node.get_subscriptions_info_by_topic(topic) if fq(e)!="/"+NODE]
        # A duplicate node with a route endpoint is not a verified owner.
        for e in pubs+subs:
            if counts[e["name"]]!=1:
                e["name"]="UNKNOWN"
        graph[topic] = dict(publishers=sorted(pubs,key=lambda e:(e["name"],e["gid"])),
                            receivers=sorted(subs,key=lambda e:(e["name"],e["gid"])))
    return graph

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--duration",type=float,default=60)
    p.add_argument("--output",required=True)
    p.add_argument("--config",type=Path,default=DEFAULT)
    p.add_argument("--profile")
    a=p.parse_args()
    if not math.isfinite(a.duration) or not 0<a.duration<=3600:
        p.error("duration must be in (0,3600]")
    if os.environ.get("ROS_DOMAIN_ID")!="0" or os.environ.get("ROS_LOCALHOST_ONLY")!="0":
        p.error("live observation requires explicit existing factory domain 0 / localhost 0; do not change environment")
    name,profile=load_profile(a.config,a.profile)
    _,native_profile=load_native(name=name)
    import rclpy
    from rclpy.node import Node
    from rclpy.action.graph import get_action_names_and_types,get_action_server_names_and_types_by_node
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from geometry_msgs.msg import Twist
    from ros_robot_controller_msgs.msg import MotorsState
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    state=Observer(profile)
    start=time.monotonic()
    node=None
    initialized=False
    counts=Counter()
    seen=Counter()
    errors=callback_errors=native_errors=samples=0
    completed=False
    termination_error=None
    pending=[]
    subs=[]
    try:
        rclpy.init()
        initialized=True
        node=Node(NODE,enable_rosout=False,start_parameter_services=False)
        qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT,durability=DurabilityPolicy.VOLATILE)
        def callback(topic,kind,epoch):
            def receive(msg):
                nonlocal callback_errors
                now=time.monotonic()
                try:
                    status=decode_values(kind,msg)
                except Exception:
                    callback_errors+=1
                    status="INVALID"
                seen[topic+":"+status]+=1
                accepted=state.receive(topic,status,now,epoch)
                pending.append(dict(topic=topic,activity=status,received_sec=now,epoch=epoch,accepted=accepted))
            return receive
        with (out/"observations.jsonl").open("x",encoding="utf-8") as f:
            while time.monotonic()-start<a.duration:
                try:
                    graph=scan(node,profile)
                except Exception:
                    graph={}
                    errors+=1
                try:
                    native=scan_native(node,get_action_names_and_types,get_action_server_names_and_types_by_node,native_profile)
                except Exception:
                    native={}
                    native_errors+=1
                now=time.monotonic()
                # Callbacks recorded since previous scan refer to previous epoch.
                prior=pending[:]
                pending.clear()
                changed=state.graph_update(graph,now)
                if changed:
                    for sub in subs:
                        node.destroy_subscription(sub)
                    subs.clear()
                if not subs:
                    for topic,spec in profile["topics"].items():
                        cls=Twist if spec["type"]==TWIST else MotorsState
                        subs.append(node.create_subscription(cls,topic,callback(topic,spec["type"],state.epoch),qos))
                result=state.assess(now,native)
                row=dict(elapsed_sec=now-start,monotonic_sec=now,profile=name,graph=graph,
                         native_graph=native,prior_receipts=prior,**result)
                f.write(json.dumps(row,allow_nan=False)+"\n")
                f.flush()
                samples+=1
                counts[result["mode"]]+=1
                print(json.dumps(dict(elapsed_sec=round(now-start,2),mode=result["mode"],graph_stable=result["graph_stable"],
                                      routes={t:(v["topology"],v["activity"]) for t,v in result["routes"].items()},
                                      physical_motion_enabled=False)),flush=True)
                until=min(now+1,start+a.duration)
                # Bound pending records so a command flood terminates rather than silently dropping evidence.
                while time.monotonic()<until:
                    rclpy.spin_once(node,timeout_sec=min(0.05,max(0,until-time.monotonic())))
                    if len(pending)>10000:
                        raise RuntimeError("receipt evidence capacity exceeded")
            # Preserve tail receipts independently of graph samples.
            (out/"tail_receipts.json").write_text(json.dumps(pending,allow_nan=False),encoding="utf-8")
        completed=True
    except BaseException as exc:
        termination_error=repr(exc)
        raise
    finally:
        try:
            if node is not None:
                node.destroy_node()
        finally:
            try:
                if initialized and rclpy.ok():
                    rclpy.shutdown()
            finally:
                summary=dict(completed=completed,termination_error=termination_error,requested_duration_sec=a.duration,
                             elapsed_sec=time.monotonic()-start,samples=samples,graph_errors=errors,
                             native_graph_errors=native_errors,callback_errors=callback_errors,
                             mode_counts=dict(counts),receipt_counts=dict(seen),profile=name,
                             config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(),**FLAGS)
                (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
                print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
