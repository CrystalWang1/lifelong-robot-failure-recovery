from dataclasses import dataclass, asdict, replace
from collections import deque
import random, math, json, argparse
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier

@dataclass(frozen=True)
class State:
    visible: bool=False
    reachable: bool=False
    trajectory: bool=False
    grasped: bool=False
    viewpoint: bool=False
    clutter: float=.4
    mobility: float=.8
    safe: bool=True

@dataclass(frozen=True)
class Skill:
    name: str
    pre: dict
    effects: dict
    cost: float
    def feasible(self,s): return s.safe and all(getattr(s,k)==v for k,v in self.pre.items())
    def predict(self,s): return replace(s,**self.effects)

SKILLS=[Skill('CHANGE_VIEWPOINT',{}, {'viewpoint':True},1),Skill('REACQUIRE_OBJECT',{}, {'visible':True},1),Skill('REPOSITION_BASE',{}, {'reachable':True,'visible':False,'trajectory':False},2),Skill('REPLAN_ARM',{'visible':True,'reachable':True},{'trajectory':True},1),Skill('RETRY_GRASP',{'visible':True,'reachable':True,'trajectory':True},{'grasped':True},1)]
BY_NAME={a.name:a for a in SKILLS}

def features(s,a): return [float(v) for v in asdict(s).values()]+[float(a==b) for b in SKILLS]
def probability(s,a):
    # Synthetic dynamics only; not calibrated to physical hardware.
    return {'CHANGE_VIEWPOINT':.95,'REACQUIRE_OBJECT':.9-.65*s.clutter+.35*s.viewpoint,'REPOSITION_BASE':.4+.55*s.mobility,'REPLAN_ARM':.95-.3*s.clutter,'RETRY_GRASP':.92-.5*s.clutter}[a.name]

class RobotAdapter:
    def observe(self): raise NotImplementedError
    def available_skills(self): raise NotImplementedError
    def execute(self,skill): raise NotImplementedError
    def verify(self,before,skill,after): raise NotImplementedError
    def goal(self,state): raise NotImplementedError
    def safe_stop(self): raise NotImplementedError

class MockRobot(RobotAdapter):
    def __init__(self,state,seed=1,allowed=None,script=None):
        self.state=state; self.rng=random.Random(seed); self.allowed=SKILLS if allowed is None else [BY_NAME[n] for n in allowed]; self.script=deque(script or []); self.stopped=False
    def observe(self): return self.state
    def available_skills(self): return self.allowed
    def execute(self,a):
        if self.stopped or a not in self.allowed or not a.feasible(self.state): raise RuntimeError('Action rejected')
        ok=self.script.popleft() if self.script else self.rng.random()<probability(self.state,a)
        if ok: self.state=a.predict(self.state)
    def verify(self,before,a,after): return all(getattr(after,k)==v for k,v in a.effects.items())
    def goal(self,s): return s.grasped
    def safe_stop(self): self.stopped=True

class Memory:
    def __init__(self,capacity=100): self.records=deque(maxlen=capacity)
    def retain(self,s,a,after,ok): self.records.append((s,a,after,bool(ok)))
    def score(self,s,a,p):
        x=np.array(features(s,a)); neighbors=[]
        for old,act,_,ok in self.records:
            if act!=a: continue
            d=np.mean(np.abs(x[:8]-np.array(features(old,act))[:8])); w=max(0,1-d*5)
            if w: neighbors.append((w,ok))
        n=sum(w for w,_ in neighbors); return (8*p+sum(w*ok for w,ok in neighbors))/(8+n)

class Planner:
    def __init__(self,model,memory,depth=5,width=8): self.model=model; self.memory=memory; self.depth=depth; self.width=width
    def score(self,s,a):
        p=float(self.model.predict_proba(np.array([features(s,a)]))[0,1]); return self.memory.score(s,a,p)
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
        return min(completed,key=lambda x:x[0])[2] if completed else []
    def valid(self,s,plan,goal,skills):
        for a in plan:
            if a not in skills or not a.feasible(s): return False
            s=a.predict(s)
            if goal(s): return True
        return False

def recover(robot,planner,max_steps=10,max_plans=6,log=print):
    plan=[]; plans=0; steps=0
    try:
        while True:
            s=robot.observe()
            if not s.safe: break
            if robot.goal(s): log('SUCCESS'); return 'SUCCESS'
            if steps>=max_steps: break
            if not plan or not planner.valid(s,plan,robot.goal,robot.available_skills()):
                if plans>=max_plans: break
                plan=planner.generate(s,robot.goal,robot.available_skills()); plans+=1
                log(('PLAN' if plans==1 else 'REPLAN')+': '+' -> '.join(a.name for a in plan))
                if not plan: break
            a=plan.pop(0); robot.execute(a); steps+=1; after=robot.observe()
            if not after.safe: break
            ok=robot.verify(s,a,after); planner.memory.retain(s,a,after,ok)
            log(f'EXECUTE {a.name}: verified={ok}')
            if robot.goal(after): log('SUCCESS'); return 'SUCCESS'
            if ok and planner.valid(after,plan,robot.goal,robot.available_skills()): log('KEEP')
            else: plan=[]
    except Exception as e: log(f'ERROR: {e}')
    robot.safe_stop(); log('SAFE_STOP'); return 'SAFE_STOP'

def train(path,seed=42,n=12000):
    rng=random.Random(seed); X=[]; y=[]
    for _ in range(n):
        s=State(*(rng.choice([True,False]) for _ in range(3)),False,rng.choice([True,False]),rng.random(),rng.random(),True)
        a=rng.choice([a for a in SKILLS if a.feasible(s)]); X.append(features(s,a)); y.append(int(rng.random()<probability(s,a)))
    model=XGBClassifier(n_estimators=80,max_depth=4,learning_rate=.1,n_jobs=2,random_state=seed)
    model.fit(np.array(X),np.array(y)); model.save_model(path); return model

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','demo']); p.add_argument('--model',default=str(Path(__file__).with_name('model.json'))); p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    if args.mode=='train': train(args.model,args.seed); print('Saved frozen model:',args.model); return
    model=XGBClassifier(); model.load_model(args.model); memory=Memory(); planner=Planner(model,memory)
    for i in range(3):
        print(f'\nEpisode {i+1}'); robot=MockRobot(State(clutter=.6),args.seed+i); recover(robot,planner); print('Memory records:',len(memory.records))
if __name__=='__main__': main()
