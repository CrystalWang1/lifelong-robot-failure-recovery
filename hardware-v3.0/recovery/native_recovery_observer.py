"""Phase 1: graph-only passive discovery; no task claims from graph alone."""
import argparse
import json
import time
from pathlib import Path
from .native_recovery_assessor import assess

NAV_NODES = {'bt_navigator','controller_server','planner_server','behavior_server','waypoint_follower','velocity_smoother','amcl','map_server','smoother_server'}


def graph_snapshot(nodes, actions, topics):
    nav_nodes = sorted(n for n in nodes if n.rsplit('/',1)[-1] in NAV_NODES)
    nav_actions = sorted(a for a in actions if a.rsplit('/',1)[-1] in ('navigate_to_pose','navigate_through_poses'))
    nav_topics = sorted(t for t in topics if any(x in t for x in ('navigate_to_pose/','navigate_through_poses/','behavior_tree_log')))
    return dict(nav_nodes=nav_nodes, nav_actions=nav_actions, nav_topics=nav_topics,
                navigation_absent=not (nav_nodes or nav_actions or nav_topics),
                unique_server=False, goals=[])


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.action.graph import get_action_names_and_types
    p=argparse.ArgumentParser()
    p.add_argument('--duration',type=int,default=60)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if not 1<=a.duration<=3600: p.error('duration must be 1..3600')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    rclpy.init()
    node=Node('mlcarp_native_recovery_observer',enable_rosout=False,start_parameter_services=False)
    start=time.monotonic(); previous=None; streak=0; count=0; totals={}; errors=0; completed=False
    try:
        with (out/'observations.jsonl').open('x') as f:
            while time.monotonic()-start<a.duration:
                try:
                    nodes=[ns.rstrip('/')+'/'+n for n,ns in node.get_node_names_and_namespaces()]
                    actions=[n for n,_ in get_action_names_and_types(node)]
                    topics=[n for n,_ in node.get_topic_names_and_types()]
                    g=graph_snapshot(nodes,actions,topics)
                    streak=streak+1 if g==previous else 1; previous=g
                    s={**g,'valid':True,'stable':streak>=5 and time.monotonic()-start>=5}
                except Exception as exc:
                    errors+=1; streak=0; previous=None
                    s={'valid':False,'stable':False,'error':str(exc)}
                r=assess(s); state=r['navigation_status']; totals[state]=totals.get(state,0)+1
                record={'elapsed_sec':time.monotonic()-start,'graph':s,**r}
                f.write(json.dumps(record,allow_nan=False)+'\n'); f.flush(); count+=1
                print(json.dumps(record),flush=True)
                rclpy.spin_once(node,timeout_sec=0.05); time.sleep(0.95)
        completed=True
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
        summary=dict(completed=completed,samples=count,graph_errors=errors,state_counts=totals,intervention_authorized=False,physical_motion_enabled=False)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
