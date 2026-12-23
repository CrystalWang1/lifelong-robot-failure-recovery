"""Read-only ROS graph and action subscriptions. No action clients or publishers."""
import argparse,json,time
from pathlib import Path
from .native_task_tracker import Tracker
from .native_recovery_assessor_v2 import assess

def main():
    import rclpy
    from rclpy.action.graph import get_action_names_and_types,get_action_server_names_and_types_by_node
    from rclpy.qos import qos_profile_action_status_default,QoSProfile,ReliabilityPolicy
    from action_msgs.msg import GoalStatusArray
    from nav2_msgs.action import NavigateToPose,NavigateThroughPoses
    p=argparse.ArgumentParser(); p.add_argument('--duration',type=float,default=60); p.add_argument('--output',required=True); a=p.parse_args()
    if not 0<a.duration<=3600: p.error('invalid duration')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    rclpy.init(); node=rclpy.create_node('mlcarp_native_observer_v2'); tracker=Tracker(); subs=[]; last=None; stable_since=time.monotonic(); start=stable_since; samples=0; errors=0
    types={'nav2_msgs/action/NavigateToPose':NavigateToPose,'nav2_msgs/action/NavigateThroughPoses':NavigateThroughPoses}
    def status(msg): tracker.status_update([(bytes(x.goal_info.goal_id.uuid).hex(),int(x.status)) for x in msg.status_list],time.monotonic())
    def feedback(msg): tracker.feedback_update(bytes(msg.goal_id.uuid).hex(),int(msg.feedback.number_of_recoveries),time.monotonic())
    try:
        with (out/'observations.jsonl').open('x') as f:
            while time.monotonic()-start<a.duration:
                now=time.monotonic(); identity=None; healthy=False; absent=False; apps=[]; action=None; cls=None
                try:
                    nodes=node.get_node_names_and_namespaces(); names={ns.rstrip('/')+'/'+n for n,ns in nodes}; apps=sorted(names & {'/lidar_app','/line_following','/object_tracking','/hand_gesture','/hand_trajectory'})
                    healthy={'/ros_robot_controller','/odom_publisher','/sclidar_node'}.issubset(names)
                    actions=[(n,t) for n,t in get_action_names_and_types(node) if any(x in types for x in t) or n.endswith(('/navigate_to_pose','/navigate_through_poses'))]
                    nav_nodes=any(n in {'bt_navigator','controller_server','planner_server','behavior_server'} for n,ns in nodes)
                    nav_topics=any('/_action/' in n and ('navigate_to_pose' in n or 'navigate_through_poses' in n) for n,t in node.get_topic_names_and_types())
                    absent=not actions and not nav_nodes and not nav_topics
                    if len(actions)==1:
                        action,ts=actions[0]
                        if len(ts)==1 and ts[0] in types:
                            cls=types[ts[0]]; servers=[(n,ns) for n,ns in nodes if (action,ts) in get_action_server_names_and_types_by_node(node,n,ns)]
                            ep=[node.get_publishers_info_by_topic(action+'/_action/'+suffix) for suffix in ('status','feedback')]
                            if len(servers)==1 and all(len(x)==1 for x in ep) and all((x[0].node_name,x[0].node_namespace)==servers[0] for x in ep) and ep[0][0].topic_type=='action_msgs/msg/GoalStatusArray' and ep[1][0].topic_type==ts[0].replace('/action/','/action/')+'_FeedbackMessage':
                                identity=(action,ts[0],tuple(bytes(x[0].endpoint_gid).hex() for x in ep))
                except Exception:
                    errors+=1; healthy=False; identity=None; absent=False
                key=(healthy,absent,identity)
                if key!=last or not healthy:
                    for s in subs: node.destroy_subscription(s)
                    subs=[]; tracker.reset(identity); stable_since=now; last=key
                stable=healthy and now-stable_since>=5
                if stable and identity and not subs:
                    subs=[node.create_subscription(GoalStatusArray,action+'/_action/status',status,qos_profile_action_status_default),node.create_subscription(cls.Impl.FeedbackMessage,action+'/_action/feedback',feedback,QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT))]
                graph=dict(healthy=healthy,stable=stable,absent=absent,identity=identity,applications=apps)
                row=dict(elapsed_sec=now-start,graph=graph,**assess(graph,tracker,now)); f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row),flush=True); samples+=1
                until=time.monotonic()+1
                while time.monotonic()<until: rclpy.spin_once(node,timeout_sec=0.05)
        (out/'summary.json').write_text(json.dumps(dict(completed=True,samples=samples,graph_errors=errors,intervention_authorized=False,physical_motion_enabled=False),indent=2))
    finally:
        node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
