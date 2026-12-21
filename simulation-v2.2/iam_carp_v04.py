"""Simulation-only CARP bridge. Run with the interpreter used by IAM."""
import argparse, runpy, sys, json, math
from pathlib import Path
from dataclasses import asdict
import numpy as np
from xgboost import XGBClassifier
from carp import State, BY_NAME, RobotAdapter, Memory, Planner, recover, Skill, features

VARIANTS = {"RETRY_GRASP": 0.12, "RETRY_GRASP_HIGH": 0.28, "RETRY_GRASP_HIGHER": 0.36}

RECOVERABLE = frozenset(("grasp", "perception", "motion", "collision"))

def eligible(ctrl, session, floor, exc):
    monitor = session.monitor
    return (exc.kind in RECOVERABLE and ctrl.held is None
            and ctrl.filter is not None and ctrl.filter.enabled
            and monitor.enabled and monitor.total == floor
            and not monitor._active and not monitor._arm_active
            and session.backend.is_running())

class IAMAdapter(RobotAdapter):
    def __init__(self, session, cid, original_pick, event_floor, inject=False):
        self.session=session; self.ctrl=session.ctrl; self.backend=session.backend
        self.cid=cid; self.original_pick=original_pick; self.floor=event_floor
        self.target=None; self.ik_ok=False; self.done=False; self.stopped=False
        self.last_failure=None; self.inject=inject; self.injected=False; self.redocked=False; self.events=[]
        self.initial_z=float(self.backend.cell_pose(cid)[0][2]); self.failures={}
    def observe(self):
        safe=(not self.stopped and self.backend.is_running() and self.session.monitor.total==self.floor and self.session.monitor.enabled and not self.session.monitor._active and not self.session.monitor._arm_active and self.ctrl.filter.enabled and (self.ctrl.held is None or self.done))
        return State(visible=self.target is not None, reachable=self.target is not None, trajectory=self.ik_ok, viewpoint=self.redocked, grasped=self.done and self.ctrl.held==self.cid, safe=bool(safe))
    def available_skills(self):
        skills=[Skill('REACQUIRE_OBJECT',{}, {'visible':True,'reachable':True},1), BY_NAME['REPLAN_ARM']]
        if self.failures.get('REPLAN_ARM',0) and not self.redocked: skills.append(Skill('REDOCK_BASE', {'viewpoint':False}, {'viewpoint':True,'visible':False,'reachable':False,'trajectory':False}, 3))
        base=BY_NAME['RETRY_GRASP']
        skills += [Skill(name,base.pre,base.effects,1+i*.6) for i,name in enumerate(VARIANTS)]
        if self.failures.get('REPLAN_ARM',0) and not self.redocked:
            skills=[Skill(a.name,{'viewpoint':True},a.effects,a.cost) if a.name=='REACQUIRE_OBJECT' else a for a in skills]
        return [a for a in skills if self.failures.get(a.name,0)<(1 if a.name in VARIANTS else 2)]
    def execute(self,a):
        from mission.transfer import TransferError
        from mission.frames import inv_T, make_T
        self.last_ok=False
        try:
            if a.name=='REDOCK_BASE':
                station=self.session.cell_table(self.cid)
                nominal=self.session.model.stations[station]
                self.ctrl.stow()
                self.ctrl.base.dock(station,nominal,self.session.model.lane_y,(0.,0.,0.))
                pose=np.asarray(self.backend.base_pose()); expected=np.asarray(nominal)
                yaw_error=math.atan2(math.sin(pose[2]-expected[2]),math.cos(pose[2]-expected[2]))
                self.redocked=bool(np.linalg.norm(pose[:2]-expected[:2])<.02 and abs(yaw_error)<.05)
                self.target=None; self.ik_ok=False; self.last_ok=self.redocked
                if self.redocked: self.failures.pop('REPLAN_ARM',None)
            elif a.name=='REACQUIRE_OBJECT':
                self.target=None; self.ik_ok=False
                target=np.asarray(self.session.ensure_perception().locate(self.cid),dtype=float)
                if target.shape!=(3,) or not np.isfinite(target).all(): raise ValueError('Invalid target')
                self.target=target; self.last_ok=True
            elif a.name=='REPLAN_ARM':
                if self.inject=='ik' and not self.injected:
                    self.injected=True; self.target=None; self.ik_ok=False; self.failures[a.name]=1
                    print('[CARP] TEST INJECTION: first IK check rejected',flush=True); return
                point=self.target+np.array([0,0,self.ctrl.GRASP_DZ]); T=inv_T(self.ctrl.base.T_world_ur5())@make_T(self.ctrl.R_tool_world(),point)
                res=self.ctrl.kin.ik_ex(T,self.backend.arm_q()); self.ik_ok=bool(self.ctrl._acceptable(res)); self.last_ok=self.ik_ok
                if not self.ik_ok: self.target=None
            elif a.name in VARIANTS:
                if self.inject=='grasp' and not self.injected:
                    self.injected=True; self.target=None; self.ik_ok=False
                    self.failures[a.name]=1
                    print('[CARP] TEST INJECTION: first grasp attempt rejected before motion',flush=True)
                    return
                loc, mapping=self.ctrl.locator,self.ctrl.target_map
                clearance=self.ctrl.CLEAR_DZ
                print(f'[CARP] approach clearance={VARIANTS[a.name]:.2f} m',flush=True)
                try:
                    self.ctrl.locator=lambda cid:self.target.copy(); self.ctrl.target_map=lambda p:np.asarray(p,dtype=float)
                    self.ctrl.CLEAR_DZ=VARIANTS[a.name]
                    self.original_pick(self.ctrl,self.cid)
                    self.done=bool(self.ctrl.held==self.cid and self.backend.cell_pose(self.cid)[0][2]-self.initial_z>=.04); self.last_ok=self.done
                finally:
                    self.ctrl.locator,self.ctrl.target_map=loc,mapping
                    self.ctrl.CLEAR_DZ=clearance
        except (LookupError,TransferError) as exc:
            print('[CARP] skill failure:',exc,flush=True)
            if isinstance(exc,TransferError):
                self.last_failure=exc.kind
                if not eligible(self.ctrl,self.session,self.floor,exc): self.stopped=True
            if a.name in VARIANTS: self.target=None; self.ik_ok=False
        if not self.last_ok: self.failures[a.name]=self.failures.get(a.name,0)+1
    def verify(self,before,a,after): return self.last_ok and after.safe
    def goal(self,s): return s.safe and s.grasped
    def safe_stop(self):
        self.stopped=True; self.backend.servo=None
        self.backend.set_arm_target(self.backend.arm_q()); self.backend.set_base_target(*self.backend.base_pose())

# Preserve the original feature schema. New clearance variants share the frozen
# grasp prior; variant-specific observations are retained separately.
class IAMPlanner(Planner):
    def score(self,s,a):
        canonical=BY_NAME['RETRY_GRASP'] if a.name in VARIANTS else BY_NAME['REPOSITION_BASE'] if a.name=='REDOCK_BASE' else BY_NAME[a.name]
        p=float(self.model.predict_proba(np.array([features(s,canonical)]))[0,1])
        return self.memory.score(s,a,p)
    def generate(self,s,goal,skills):
        beam=[(0.,s,[],{s})]; completed=[]
        for _ in range(self.depth):
            nxt=[]
            for cost,state,plan,visited in beam:
                for a in skills:
                    if not a.feasible(state): continue
                    after=a.predict(state)
                    if after in visited: continue
                    c=cost-math.log(max(.001,self.score(state,a)))+.08*a.cost
                    item=(c,after,plan+[a],visited|{after})
                    if goal(after): completed.append(item)
                    else: nxt.append(item)
            beam=sorted(nxt,key=lambda x:x[0])[:self.width]
            if not beam: break
        ranked=sorted(completed,key=lambda x:x[0])
        for i,(cost,_,plan,_) in enumerate(ranked[:5],1):
            print(f'[CARP] CANDIDATE {i}: '+ ' -> '.join(a.name for a in plan)+f' | cost={cost:.4f}',flush=True)
        return ranked[0][2] if ranked else []

def install(model_path,log_path,inject=False):
    from mission.session import Session
    from mission.transfer import MobileTransfer,TransferError
    init,pick=Session.__init__,MobileTransfer.pick
    model=XGBClassifier(); model.load_model(str(model_path)); memory=Memory(); planner=IAMPlanner(model,memory)
    def wrapped_init(self,*a,**kw):
        init(self,*a,**kw); self.ctrl._carp_session=self
    def wrapped_pick(ctrl,cid):
        session=ctrl._carp_session; floor=session.monitor.total
        if not ctrl.filter.enabled: raise RuntimeError('CARP requires collision filter on')
        try: return pick(ctrl,cid)
        except TransferError as exc:
            if not eligible(ctrl,session,floor,exc): raise
            print('[CARP] initial eligible failure:',exc.kind,exc,flush=True)
            robot=IAMAdapter(session,cid,pick,floor,inject)
            events=[]
            def report(msg):
                events.append(msg); print('[CARP]',msg,flush=True)
            result=recover(robot,planner,log=report)
            print(f'[CARP] EPISODE result={result} replans={sum(x.startswith("REPLAN:") for x in events)} verified_actions={sum(x.endswith("verified=True") for x in events)} injected={robot.injected}',flush=True)
            with open(log_path,'a',encoding='utf-8') as f:
                f.write(json.dumps({'cell':cid,'initial_failure':exc.kind,'last_failure':robot.last_failure,'result':result,'test_injected':robot.injected,'events':events,'memory':[{'before':asdict(s),'action':a.name,'after':asdict(t),'verified':ok} for s,a,t,ok in memory.records]})+'\n')
            if result!='SUCCESS': raise TransferError(exc.kind,'CARP recovery exhausted') from exc
            return robot.target
    Session.__init__=wrapped_init; MobileTransfer.pick=wrapped_pick

def main():
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument('--iam-root',required=True); p.add_argument('--backend',choices=['stub','pybullet','isaac'],default='stub'); p.add_argument('--model',default=str(Path(__file__).with_name('model.json'))); p.add_argument('--log',default=str(Path(__file__).with_name('iam_recovery_v04.jsonl'))); p.add_argument('--carp-test',choices=['none','grasp','ik'],default='none'); args,rest=p.parse_known_args()
    root=Path(args.iam_root).resolve(); runner=root/ {'stub':'tools/dry_run.py','pybullet':'tools/pybullet_run.py','isaac':'isaac/05_mission.py'}[args.backend]
    if not runner.is_file(): p.error(f'Missing {runner}')
    sys.path[:0]=[str(root),str(runner.parent)]; sys.argv=[str(runner),*rest]; install(args.model,args.log,args.carp_test); runpy.run_path(str(runner),run_name='__main__')
if __name__=='__main__': main()
