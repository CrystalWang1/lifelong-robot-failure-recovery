"""Expanded simulation-only skill adapter; existing IAM motion and guards are used."""
import math
from dataclasses import replace
import numpy as np
from carp import Skill,BY_NAME,features
import iam_carp_v04 as v4

BURST="REACQUIRE_BURST"
YAW="RETRY_GRASP_YAW_ALIGNED"
REDOCK="REDOCK_BASE"
LEGACY=v4.IAMAdapter

def median_consensus(points, min_inliers=3, radius=.015):
    """Robust 3-D position from multiple detector reads; reject inconsistent sets."""
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<min_inliers or not np.isfinite(p).all():
        return None,0
    # Select largest local cluster, then robust median. Reject ambiguous disjoint clusters.
    counts=np.sum(np.linalg.norm(p[:,None]-p[None,:],axis=2)<=radius,axis=1)
    center=p[int(np.argmax(counts))]
    near=p[np.linalg.norm(p-center,axis=1)<=radius]
    if len(near)<min_inliers: return None,int(len(near))
    result=np.median(near,axis=0)
    count=int(np.sum(np.linalg.norm(p-result,axis=1)<=radius))
    return (result if count>=min_inliers else None),count

def yaw_delta(tool_world, cell_world):
    """Shortest rotation about world Z aligning TCP closing axis with cell short axis."""
    before=np.asarray(tool_world,dtype=float)[:2,0]
    wanted=np.asarray(cell_world,dtype=float)[:2,1]
    if not np.isfinite(before).all() or not np.isfinite(wanted).all() or min(np.linalg.norm(before),np.linalg.norm(wanted))<.95:
        raise ValueError("Non-horizontal/invalid grasp axes")
    angle=math.atan2(wanted[1],wanted[0])-math.atan2(before[1],before[0])
    # Fingers are symmetric under 180 degree rotation.
    return (angle+math.pi/2)%math.pi-math.pi/2

def make_adapter(policy,audit):
    """One assigned alternative per episode; all failures return to original skill library."""
    class Expanded(LEGACY):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.v07_attempted=False
        def available_skills(self):
            skills=super().available_skills()
            if self.v07_attempted: return skills
            if policy=="burst":
                # Identical symbolic effects, genuinely different sensing operation.
                return [Skill(BURST,a.pre,a.effects,2.) if a.name=="REACQUIRE_OBJECT" else a for a in skills]
            if policy=="redock" and not self.redocked and self.target is None:
                # Gate reacquisition until the first guarded nominal redock. Plan still includes subsequent steps.
                skills=[a for a in skills if a.name!=REDOCK]
                skills=[Skill(a.name,{**a.pre,"viewpoint":True},a.effects,a.cost) if a.name=="REACQUIRE_OBJECT" else a for a in skills]
                return [Skill(REDOCK,{"viewpoint":False},{"viewpoint":True,"visible":False,"reachable":False,"trajectory":False},3.),*skills]
            if policy=="yaw":
                base=BY_NAME["RETRY_GRASP"]
                return [a for a in skills if a.name not in v4.VARIANTS]+[Skill(YAW,base.pre,base.effects,2.)]
            return skills
        def execute(self,a):
            intervention=(a.name==BURST or a.name==YAW or (a.name==REDOCK and policy=="redock" and not self.v07_attempted))
            if not intervention:
                return super().execute(a)
            self.v07_attempted=True
            self.last_ok=False
            record={"policy":policy,"action":a.name,"cell":self.cid,"episode":getattr(self,"episode",None),
                    "status":"attempted","verified":False}
            t=float(self.backend.t)
            # Validate again at execution boundary. Existing controller checks stay enabled.
            s=self.observe()
            from mission.transfer import TransferError
            if not s.safe or not a.feasible(s) or self.ctrl.held is not None or not self.ctrl.filter.enabled:
                self.stopped=True; record["reason"]="unsafe or infeasible"; audit(record); return
            prior_guard=getattr(self.ctrl,"_carp_guard_pick",False)
            try:
                if a.name==BURST:
                    self.target=None; self.ik_ok=False
                    samples=[]; misses=0
                    estimate,inliers=None,0
                    attempts=0
                    for i in range(9):
                        if not self.observe().safe: self.stopped=True; break
                        if i: self.ctrl.step(12)  # different sensor frames, actual sim time
                        if not self.observe().safe: self.stopped=True; break
                        try:
                            attempts+=1
                            p=np.asarray(self.session.ensure_perception().locate(self.cid),dtype=float)
                            if p.shape!=(3,) or not np.isfinite(p).all(): misses+=1; continue
                            samples.append(p)
                            estimate,inliers=median_consensus(samples)
                            if estimate is not None: break
                        except LookupError: misses+=1
                    estimate,inliers=median_consensus(samples)
                    record.update(samples=len(samples),misses=misses,inliers=inliers,attempts=attempts,variant="sequential9",sample_budget=9)
                    if estimate is not None and not self.stopped:
                        self.target=estimate; self.last_ok=True
                    else:
                        self.last_failure="perception"
                        record["reason"]="insufficient consistent detections"
                elif a.name==REDOCK:
                    self.ctrl._carp_guard_pick=True
                    pose0=np.asarray(self.backend.base_pose(),dtype=float).copy()
                    super().execute(a)
                    pose1=np.asarray(self.backend.base_pose(),dtype=float)
                    record.update(base_before=pose0.tolist(),base_after=pose1.tolist())
                elif a.name==YAW:
                    self._yaw_pick(record)
            except (LookupError,TransferError,ValueError) as exc:
                record["reason"]=str(exc); self.last_ok=False
                self.last_failure=exc.kind if isinstance(exc,TransferError) else "perception"
                self.target=None; self.ik_ok=False
                # Failed motion or payload attachment is never converted into success.
                if isinstance(exc,TransferError) and not v4.eligible(self.ctrl,self.session,self.floor,exc): self.stopped=True
            finally:
                self.ctrl._carp_guard_pick=prior_guard
                if not self.last_ok and a.name!=REDOCK:
                    self.failures[a.name]=self.failures.get(a.name,0)+1
                record.update(verified=bool(self.last_ok and self.observe().safe),safe_after=bool(self.observe().safe),
                              sim_seconds=float(self.backend.t)-t)
                audit(record)
        def _yaw_pick(self,record):
            from mission.frames import inv_T,make_T,quat_to_R,rotz
            from mission.transfer import TransferError
            ctrl=self.ctrl
            original=np.asarray(ctrl.tool_R_base).copy()
            # Simulator pose yaw is explicit privileged information; physical camera pose estimation is future work.
            _,quat=self.backend.cell_pose(self.cid)
            delta=yaw_delta(ctrl.R_tool_world(),quat_to_R(quat))
            record["yaw_delta_deg"]=math.degrees(delta)
            if abs(delta)>math.radians(45):
                raise TransferError("grasp","Requested yaw alignment exceeds experimental 45 degree bound")
            W=ctrl.base.T_world_ur5()[:3,:3]
            rotated=W.T@rotz(delta)@W@original
            grasp=np.asarray(self.target,dtype=float)+[0,0,ctrl.GRASP_DZ]
            # Precheck corrected endpoint IK + collision before any movement.
            q=np.asarray(self.backend.arm_q(),dtype=float).copy()
            res=ctrl.kin.ik_ex(inv_T(ctrl.base.T_world_ur5())@make_T(W@rotated,grasp),q)
            if not ctrl._acceptable(res) or ctrl._hits(res.q):
                raise TransferError("grasp","Yaw-aligned endpoint rejected by IK/collision guard")
            # Lift vertically before introducing yaw rotation. Use the existing waypoint and runtime swept guard.
            ctrl._carp_guard_pick=True
            current=ctrl.tcp()
            height=max(float(current[2]),float(grasp[2]+.18),float(ctrl.align_point()[2]))
            if height-current[2]>.006:
                ctrl.move([*current[:2],height],"V07A guarded retreat before yaw")
            loc,mapping,clearance=ctrl.locator,ctrl.target_map,ctrl.CLEAR_DZ
            ctrl._v07_saved_orientation=original
            try:
                ctrl.tool_R_base=rotated
                ctrl.locator=lambda cid:self.target.copy()
                ctrl.target_map=lambda p:np.asarray(p,dtype=float)
                ctrl.CLEAR_DZ=.18
                self.original_pick(ctrl,self.cid)
                self.done=bool(ctrl.held==self.cid and self.backend.cell_pose(self.cid)[0][2]-self.initial_z>=.04)
                self.last_ok=self.done
                if not self.done:
                    self.stopped=True
                    raise TransferError("grasp","Yaw lift did not verify")
            finally:
                ctrl.locator,ctrl.target_map,ctrl.CLEAR_DZ=loc,mapping,clearance
                # Keep corrected tool orientation while carrying. Restore only after verified release/retreat.
                if ctrl.held is None:
                    ctrl.tool_R_base=original
                    del ctrl._v07_saved_orientation
    return Expanded

def install_orientation_scope():
    """Hook after existing V05C4C guard installation, before V05D captures place/stow."""
    from mission.transfer import MobileTransfer
    original_place=MobileTransfer.place
    original_stow=MobileTransfer.stow
    def place(ctrl,cid,destination):
        result=original_place(ctrl,cid,destination)
        if ctrl.held is None and hasattr(ctrl,"_v07_saved_orientation"):
            ctrl.tool_R_base=ctrl._v07_saved_orientation
            del ctrl._v07_saved_orientation
        return result
    def stow(ctrl):
        if not hasattr(ctrl,"_v07_saved_orientation"): return original_stow(ctrl)
        prior=getattr(ctrl,"_carp_guard_pick",False)
        ctrl._carp_guard_pick=True
        try: return original_stow(ctrl)
        finally: ctrl._carp_guard_pick=prior
    MobileTransfer.place=place; MobileTransfer.stow=stow

def legacy_score(self,s,a):
    # Existing frozen synthetic prior, never claim empirical training for unobserved skills.
    if a.name==BURST: canonical=BY_NAME["REACQUIRE_OBJECT"]
    elif a.name==YAW or a.name in v4.VARIANTS: canonical=BY_NAME["RETRY_GRASP"]
    elif a.name==REDOCK: canonical=BY_NAME["REPOSITION_BASE"]
    else: canonical=BY_NAME[a.name]
    p=float(self.model.predict_proba(np.array([features(s,canonical)]))[0,1])
    return self.memory.score(s,a,p)
