"""Conservative planning evidence. No ROS, motion or authorization.

Raw Nav2 costmap cells >=253 (including unknown 255) are excluded.
This is an intentionally conservative geometric research filter, NOT a
collision guarantee or certified physical clearance.
"""
from dataclasses import dataclass
import math
import uuid
from recovery.mission_recovery_v1 import numeric, require, MIN_CLEARANCE

MAX_PLAN_AGE = 5.0
MAX_GLOBAL_AGE = 1.5
MAX_LOCAL_AGE = .75
MAX_SCAN_AGE = .5
MAX_POSE_AGE = 1.5
MAX_START_ERROR = .10
CAPPED_CLEARANCE = .50


def point(p):
    require(isinstance(p, (list, tuple)) and len(p)==2 and all(numeric(v) for v in p), "invalid XY")
    return tuple(p)


def distance(a,b):
    return math.hypot(a[0]-b[0],a[1]-b[1])


def recent(t, now, limit):
    return numeric(t) and numeric(now) and 0 <= now-t <= limit


@dataclass(frozen=True)
class Grid:
    """Origin and orientation in map; cells are raw Nav2 costs in row-major order."""
    width:int
    height:int
    resolution:float
    origin:tuple
    yaw:float
    data:tuple
    stamp:float
    received:float

    def __post_init__(self):
        require(type(self.width) is int and type(self.height) is int and
                0<self.width<=2048 and 0<self.height<=2048 and
                numeric(self.resolution) and .005<=self.resolution<=.5 and
                len(self.data)==self.width*self.height and
                all(type(v) is int and 0<=v<=255 for v in self.data) and
                numeric(self.yaw) and numeric(self.stamp) and numeric(self.received),
                "invalid raw costmap")
        point(self.origin)

    def clearance(self,p):
        """Lower-bounded/capped distance to a blocked square or map boundary."""
        dx,dy=p[0]-self.origin[0],p[1]-self.origin[1]
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        x,y=c*dx+s*dy,-s*dx+c*dy
        r=self.resolution
        d=min(CAPPED_CLEARANCE,x,y,self.width*r-x,self.height*r-y)
        if d<=0:return 0.
        for j in range(max(0,math.floor((y-d)/r)),min(self.height,math.floor((y+d)/r)+1)):
            for i in range(max(0,math.floor((x-d)/r)),min(self.width,math.floor((x+d)/r)+1)):
                if self.data[j*self.width+i]>=253:
                    bx=max(i*r-x,0.,x-(i+1)*r)
                    by=max(j*r-y,0.,y-(j+1)*r)
                    d=min(d,math.hypot(bx,by))
        return max(0.,d-1e-9)


@dataclass(frozen=True)
class Scan:
    points:tuple
    stamp:float
    received:float

    def __post_init__(self):
        require(40<=len(self.points)<=10000 and numeric(self.stamp) and numeric(self.received),
                "insufficient/invalid LiDAR returns")
        for p in self.points:point(p)


@dataclass(frozen=True)
class Pose:
    xy:tuple
    stamp:float
    received:float
    consistent:bool

    def __post_init__(self):
        point(self.xy)
        require(numeric(self.stamp) and numeric(self.received) and type(self.consistent) is bool,"invalid pose")


@dataclass(frozen=True)
class Plan:
    epoch:str
    target_index:int
    target:tuple
    points:tuple
    requested:float
    received:float
    goal_id:str

    def __post_init__(self):
        require(isinstance(self.epoch,str) and bool(self.epoch) and type(self.target_index) is int
                and self.target_index>=0 and isinstance(self.goal_id,str) and bool(self.goal_id)
                and 1<=len(self.points)<=10000 and numeric(self.requested)
                and numeric(self.received) and self.requested<=self.received,"invalid correlated plan")
        point(self.target)
        for p in self.points:point(p)


def dense_path(points, step=.025):
    """Check continuous segments, not merely sparse Nav2 path vertices."""
    require(numeric(step) and 0<step<=.025,"invalid sampling step")
    out=[point(points[0])]
    for a,b in zip(points,points[1:]):
        n=max(1,math.ceil(distance(a,b)/step))
        require(len(out)+n<=10000,"path too long for bounded assessment")
        out.extend((a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n) for i in range(1,n+1))
    return out


class RouteEvaluator:
    """A cached plan is rechecked against each distinct fresh map/scan/pose set.

    ROS source timestamps and monotonically measured receipt times are different
    clocks. Caller supplies both. A new scan alone cannot refresh stale maps.
    """
    def __init__(self):
        self.last=None

    def assess(self, *, now, ros_now, epoch, target_index, target,
               plan, global_grid, local_grid, scan, pose, native_idle):
        require(type(target_index) is int and target_index>=0,"invalid target index")
        target=point(target)
        evidence=dict(epoch=epoch, target_index=target_index, sample_id=uuid.uuid4().hex,
                      observed_at=now, planner_status="UNKNOWN", endpoint_error=0.,
                      goal_clearance=0.,path_clearance=0., localization_consistent=False,
                      maps_fresh=False,scan_fresh=False,native_idle=native_idle is True)
        reasons=[]
        def fresh(obj,age):
            return obj is not None and recent(obj.received,now,age) and recent(obj.stamp,ros_now,age)
        evidence["maps_fresh"]=fresh(global_grid,MAX_GLOBAL_AGE) and fresh(local_grid,MAX_LOCAL_AGE)
        evidence["scan_fresh"]=fresh(scan,MAX_SCAN_AGE)
        evidence["localization_consistent"]=fresh(pose,MAX_POSE_AGE) and pose.consistent is True
        if not evidence["maps_fresh"]:reasons.append("costmaps stale or unavailable")
        if not evidence["scan_fresh"]:reasons.append("scan stale or unavailable")
        if not evidence["localization_consistent"]:reasons.append("localization consistency unverified")
        if not evidence["native_idle"]:reasons.append("native logical idle unverified")
        if (plan is None or plan.epoch!=epoch or plan.target_index!=target_index or plan.target!=target
            or not recent(plan.requested,now,MAX_PLAN_AGE) or not recent(plan.received,now,MAX_PLAN_AGE)):
            reasons.append("no recent correlated native plan")
        if reasons:
            return evidence,reasons
        source_id=(global_grid.stamp,local_grid.stamp,scan.stamp,pose.stamp)
        # At least a distinct fresh LiDAR observation is needed. Other maps and
        # pose may remain unchanged if still fresh; their original stamps persist.
        if self.last is not None and any(a<b for a,b in zip(source_id,self.last)):
            reasons.append("source stamp regression")
            evidence["maps_fresh"]=False
            return evidence,reasons
        if self.last is not None and source_id[2]<=self.last[2]:
            evidence["scan_fresh"]=False
            return evidence,["duplicate LiDAR source stamp"]
        self.last=source_id
        if distance(plan.points[0],pose.xy)>MAX_START_ERROR:
            return evidence,["native plan no longer starts near current robot pose"]
        pts=dense_path((pose.xy,)+plan.points)
        # Check the exact destination independently of the planner's endpoint.
        # The final orientation and swept chassis are NOT certified by this filter.
        def clearance(p):
            return min(global_grid.clearance(p),local_grid.clearance(p),
                       min((distance(p,q) for q in scan.points),default=0.),CAPPED_CLEARANCE)
        # Half a sample interval accounts for between-sample distance variation.
        path=min(clearance(p) for p in pts)
        evidence.update(planner_status="SUCCEEDED",
                        endpoint_error=distance(plan.points[-1],target),
                        goal_clearance=clearance(target),
                        path_clearance=max(0.,path-.0125))
        if min(evidence["goal_clearance"],evidence["path_clearance"])<MIN_CLEARANCE:
            reasons.append("conservative clearance criterion not met")
        return evidence,reasons
