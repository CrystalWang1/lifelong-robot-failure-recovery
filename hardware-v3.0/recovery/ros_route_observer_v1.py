"""ROS Humble planning-only adapter. Importing this module does not initialize ROS.

Attach to the existing supervised native action owner's Node/executor. The only
action this module sends is ComputePathToPose. It never sends a navigation,
behavior, motor or velocity command. No physical authority is implemented.
"""
import math
import time
import uuid
from recovery.live_route_evidence_v1 import Grid,Scan,Pose,Plan,MAX_PLAN_AGE, recent
from recovery.mission_recovery_v1 import require
from recovery.native_recovery_observer_v3 import scan_graph, endpoint_identity
from recovery.native_recovery_assessor_v3 import load_profile

ACTIONS={
    "/follow_waypoints":"FollowWaypoints",
    "/navigate_to_pose":"NavigateToPose",
    "/navigate_through_poses":"NavigateThroughPoses",
    "/follow_path":"FollowPath",
    "/spin":"Spin","/backup":"BackUp","/drive_on_heading":"DriveOnHeading",
    "/assisted_teleop":"AssistedTeleop","/wait":"Wait",
    "/compute_path_to_pose":"ComputePathToPose",
    "/compute_path_through_poses":"ComputePathThroughPoses",
    "/smooth_path":"SmoothPath",
}
PLANNING={"/compute_path_to_pose","/compute_path_through_poses","/smooth_path"}
DATA={
    "/global_costmap/costmap_raw":("nav2_msgs/msg/Costmap","/global_costmap/global_costmap"),
    "/local_costmap/costmap_raw":("nav2_msgs/msg/Costmap","/local_costmap/local_costmap"),
    "/scan_raw":("sensor_msgs/msg/LaserScan","/sclidar_node"),
    "/amcl_pose":("geometry_msgs/msg/PoseWithCovarianceStamped","/amcl"),
}


def stamp_sec(stamp):
    return stamp.sec+stamp.nanosec*1e-9


def yaw(q):
    require(abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1)<.02,"invalid quaternion")
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))


def rotate_xyz(q,p):
    n=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w
    require(math.isfinite(n) and abs(n-1)<.02,"invalid transform rotation")
    x,y,z=p
    ux,uy,uz=q.x,q.y,q.z
    tx,ty,tz=2*(uy*z-uz*y),2*(uz*x-ux*z),2*(ux*y-uy*x)
    return (x+q.w*tx+uy*tz-uz*ty,
            y+q.w*ty+uz*tx-ux*tz,
            z+q.w*tz+ux*ty-uy*tx)


def transformed(t,p):
    q=t.rotation
    a=rotate_xyz(q,p)
    return a[0]+t.translation.x,a[1]+t.translation.y,a[2]+t.translation.z


class GraphGuard:
    """Continuity and logical action status, not physical idle or safety authority.

    Unknown/missing status for a discovered server blocks logical-idle checks;
    terminal snapshots remain applicable only within an unchanged graph epoch.
    """
    def __init__(self,node,*,clock=time.monotonic):
        from rclpy.action.graph import get_action_names_and_types,get_action_server_names_and_types_by_node
        from rclpy.qos import qos_profile_action_status_default
        from action_msgs.msg import GoalStatusArray
        self.node,self.clock=node,clock
        self.action_names,self.server_names=get_action_names_and_types,get_action_server_names_and_types_by_node
        self.qos,self.cls=qos_profile_action_status_default,GoalStatusArray
        _,self.profile=load_profile()
        self.profile["actions"]={k:"nav2_msgs/action/"+v for k,v in ACTIONS.items()}
        self.key=None
        self.epoch=None
        self.last=None
        self.since=None
        self.status={}
        self.subs=[]
        self.graph=None

    def _receive(self,name,epoch,msg):
        if epoch==self.epoch:
            values=[int(x.status) for x in msg.status_list]
            self.status[name]=values if all(v in (1,2,3,4,5,6) for v in values) else None

    def poll(self):
        now=self.clock()
        if self.last is not None and now-self.last<.5:return self.epoch
        try:
            graph=scan_graph(self.node,self.action_names,self.server_names,self.profile)
            # Require core action interface and unique relevant nodes. Unknown
            # action graph states or unconfigured navigation keep the guard closed.
            present=[name for name,v in graph["actions"].items() if v["state"]=="present"]
            healthy=(graph["healthy"] is True and not graph["unconfigured_navigation"]
                     and all(v["state"] in ("present","absent") for v in graph["actions"].values())
                     and all(n in present for n in ("/follow_waypoints","/navigate_to_pose","/follow_path",
                                                    "/compute_path_to_pose")))
            # Unknown action interfaces could potentially command motion. Treat
            # other recognized Nav2 actions as a block until explicitly profiled.
            unknown=[n for n,ts in self.action_names(self.node) if n not in ACTIONS and
                     any(t.startswith("nav2_msgs/action/") for t in ts)]
            healthy=healthy and not unknown
            data={}
            for topic,(kind,owner) in DATA.items():
                endpoints=self.node.get_publishers_info_by_topic(topic)
                ident=endpoint_identity(endpoints[0],kind) if len(endpoints)==1 else None
                data[topic]=ident if ident and ident[0]==owner else None
            graph["data_endpoints"]=data
            healthy=healthy and all(v is not None for v in data.values())
        except Exception:
            graph=None;healthy=False;present=[]
        changed=(not healthy or graph!=self.key or self.last is None or now-self.last>2)
        self.last=now
        if changed:
            for s in self.subs:self.node.destroy_subscription(s)
            self.subs.clear();self.status.clear()
            self.epoch=uuid.uuid4().hex if healthy else None
            self.key=graph;self.since=now if healthy else None
            if healthy:
                epoch=self.epoch
                for name in present:
                    self.subs.append(self.node.create_subscription(self.cls,name+"/_action/status",
                        lambda msg,n=name,e=epoch:self._receive(n,e,msg),self.qos))
        self.graph=graph
        return self.epoch

    def stable(self):
        now=self.clock()
        return (self.epoch is not None and self.since is not None and
                now-self.since>=5 and self.last is not None and now-self.last<=2)

    def logical_idle(self,*,include_planning=False):
        if not self.stable():return False
        present=[name for name,v in self.graph["actions"].items() if v["state"]=="present"]
        relevant=[n for n in present if include_planning or n not in PLANNING]
        return bool(relevant) and all(self.status.get(n) is not None and
                    not any(v in (1,2,3) for v in self.status[n]) for n in relevant)

    def close(self):
        self.epoch=None
        for s in self.subs:self.node.destroy_subscription(s)
        self.subs.clear()


class RosRouteObserver:
    def __init__(self,node,*,clock=time.monotonic):
        from rclpy.action import ActionClient
        from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy,qos_profile_sensor_data
        from tf2_ros import Buffer,TransformListener
        from nav2_msgs.msg import Costmap
        from nav2_msgs.action import ComputePathToPose
        from sensor_msgs.msg import LaserScan
        from geometry_msgs.msg import PoseWithCovarianceStamped
        self.node,self.clock=node,clock
        self.guard=GraphGuard(node,clock=clock)
        self.buffer=Buffer()
        self.listener=TransformListener(self.buffer,node,spin_thread=False)
        self.action=ComputePathToPose
        self.client=ActionClient(node,ComputePathToPose,"/compute_path_to_pose")
        self.raw={}
        self.last_epoch=None
        self.plan=None
        self.pending=None
        self.disabled_reason=None
        qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subs=[]
        for key,cls,topic,q in (
            ("global_grid",Costmap,"/global_costmap/costmap_raw",qos),
            ("local_grid",Costmap,"/local_costmap/costmap_raw",qos),
            ("scan",LaserScan,"/scan_raw",qos_profile_sensor_data),
            ("pose",PoseWithCovarianceStamped,"/amcl_pose",qos)):
            self.subs.append(node.create_subscription(cls,topic,
                lambda msg,k=key:self.raw.__setitem__(k,(msg,self.clock())),q))

    def _tf(self,frame,stamp):
        from rclpy.time import Time
        return self.buffer.lookup_transform("map",frame,Time.from_msg(stamp)).transform

    def _grid(self,msg,received):
        m=msg.metadata
        origin=(m.origin.position.x,m.origin.position.y)
        angle=yaw(m.origin.orientation)
        if msg.header.frame_id!="map":
            t=self._tf(msg.header.frame_id,msg.header.stamp)
            origin=transformed(t,(origin[0],origin[1],m.origin.position.z))[:2]
            angle+=yaw(t.rotation)
        return Grid(int(m.size_x),int(m.size_y),float(m.resolution),origin,angle,
                    tuple(msg.data),stamp_sec(msg.header.stamp),received)

    def _scan(self,msg,received):
        t=self._tf(msg.header.frame_id,msg.header.stamp)
        pts=[]
        for i,r in enumerate(msg.ranges):
            if math.isfinite(r) and msg.range_min<=r<=msg.range_max:
                a=msg.angle_min+i*msg.angle_increment
                pts.append(transformed(t,(r*math.cos(a),r*math.sin(a),0.))[:2])
        return Scan(tuple(pts),stamp_sec(msg.header.stamp),received)

    def _pose(self,msg,received):
        require(msg.header.frame_id=="map","AMCL frame mismatch")
        p=msg.pose.pose
        t=self._tf("base_footprint",msg.header.stamp)
        c=msg.pose.covariance
        # Provisional internal consistency thresholds, not absolute localization accuracy.
        delta=math.atan2(math.sin(yaw(p.orientation)-yaw(t.rotation)),math.cos(yaw(p.orientation)-yaw(t.rotation)))
        ok=(all(math.isfinite(v) for v in c) and 0<=c[0]<=.0625 and 0<=c[7]<=.0625
            and 0<=c[35]<=.04 and math.hypot(p.position.x-t.translation.x,p.position.y-t.translation.y)<=.10
            and abs(delta)<=.15)
        return Pose((p.position.x,p.position.y),stamp_sec(msg.header.stamp),received,ok)

    def _inputs(self):
        out={}
        for key,fn in (("global_grid",self._grid),("local_grid",self._grid),("scan",self._scan),("pose",self._pose)):
            try:out[key]=fn(*self.raw[key])
            except Exception:out[key]=None
        return out

    def _request(self,epoch,index,target):
        # Only a planning goal, never a FollowWaypoints or behavior goal.
        g=self.action.Goal()
        g.goal.header.frame_id="map"
        g.goal.header.stamp=self.node.get_clock().now().to_msg()
        g.goal.pose.position.x=float(target.x);g.goal.pose.position.y=float(target.y)
        a=math.radians(target.yaw_deg)/2
        g.goal.pose.orientation.z=math.sin(a);g.goal.pose.orientation.w=math.cos(a)
        g.use_start=False
        g.planner_id="GridBased"
        send=self.client.send_goal_async(g)
        self.pending=dict(epoch=epoch,index=index,target=(target.x,target.y),
                          requested=self.clock(),send=send,handle=None,result=None,cancel=None)

    def _poll_plan(self):
        p=self.pending
        if p is None:return
        now=self.clock()
        try:
            if p["handle"] is None:
                if not p["send"].done():
                    if now-p["requested"]>3:self.disabled_reason="planner submission unresolved"
                    return
                p["handle"]=p["send"].result()
                if not p["handle"].accepted:
                    self.pending=None;self.plan=None
                    return
                p["result"]=p["handle"].get_result_async()
            if p["result"].done():
                result=p["result"].result()
                path=result.result.path
                if (result.status==4 and path.header.frame_id=="map" and p["cancel"] is None
                    and self.disabled_reason is None and p["epoch"]==self.guard.epoch
                    and now-p["requested"]<=MAX_PLAN_AGE):
                    require(all(x.header.frame_id in ("","map") for x in path.poses),"planner pose frame mismatch")
                    xy=tuple((x.pose.position.x,x.pose.position.y) for x in path.poses)
                    self.plan=Plan(p["epoch"],p["index"],p["target"],xy,p["requested"],now,
                                   bytes(p["handle"].goal_id.uuid).hex())
                else:self.plan=None
                self.pending=None
            elif (now-p["requested"]>MAX_PLAN_AGE or p["epoch"]!=self.guard.epoch
                  or not self.guard.logical_idle() or self.disabled_reason is not None):
                self.plan=None
                if p["cancel"] is None:
                    p["cancel"]=p["handle"].cancel_goal_async()
                    self.disabled_reason="planner timeout/continuity loss; terminal resolution required"
        except Exception as exc:
            self.plan=None
            self.disabled_reason="planner response uncertain: "+str(exc)

    def poll_graph(self):
        epoch=self.guard.poll()
        if epoch!=self.last_epoch:
            self.raw.clear();self.plan=None;self.last_epoch=epoch
        return epoch

    def poll(self,index,target):
        """Call frequently while the external executor processes callbacks.

        A timed-out or uncertain planning action latches this observer against
        new requests. A generic planner ABORTED result is NOT called NO_PATH.
        """
        epoch=self.poll_graph()
        self._poll_plan()
        inputs=self._inputs()
        now=self.clock();ros_now=self.node.get_clock().now().nanoseconds*1e-9
        idle=self.guard.logical_idle()
        if self.plan is not None and (self.plan.epoch!=epoch or self.plan.target_index!=index
                or self.plan.target!=(target.x,target.y) or not recent(self.plan.requested,now,MAX_PLAN_AGE)
                or not idle):self.plan=None
        if (self.disabled_reason is None and self.pending is None and idle
            and self.guard.logical_idle(include_planning=True)
            and self.client.server_is_ready()
            and inputs["pose"] is not None and inputs["pose"].consistent
            and recent(inputs["pose"].stamp,ros_now,1.5)
            and (self.plan is None or now-self.plan.requested>3.5)):
            self._request(epoch,index,target)
        return dict(ros_now=ros_now,epoch=epoch,plan=self.plan,native_idle=idle,**inputs)

    def close(self):
        # Do not imply a terminal state from cancellation request or destructor.
        if self.pending is not None:
            self.disabled_reason="planner unresolved at close"
            if self.pending["handle"] is not None and self.pending["cancel"] is None:
                self.pending["handle"].cancel_goal_async()
        self.guard.close()
        for s in self.subs:self.node.destroy_subscription(s)
        self.client.destroy()
        self.listener.unregister()
