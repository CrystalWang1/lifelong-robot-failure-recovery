"""V0.9A portable recovery contracts and non-actuating symbolic plan preview.

A capability is not permission to execute: only the robot adapter can offer a
skill, and its motion guards and verification still have final authority.
"""
from dataclasses import dataclass, asdict
from collections.abc import Mapping
import math

FIELDS=("visible","reachable","trajectory","grasped","viewpoint","safe")
GRASP_PRE={"visible":True,"reachable":True,"trajectory":True}
class RegistryError(ValueError): pass

@dataclass(frozen=True)
class Contract:
    name: str
    identity: str
    group: str
    preconditions: tuple
    legacy_effects: tuple
    success_effects: tuple
    cost: float
    verification: str
    alternative_preconditions: tuple=()

    def describe(self):
        return {
            "name":self.name,"identity":self.identity,"group":self.group,
            "preconditions":dict(self.preconditions),
            "permitted_alternative_preconditions":[dict(p) for p in self.alternative_preconditions],
            "legacy_effects":dict(self.legacy_effects),
            "success_effects":dict(self.success_effects),
            "symbolic_cost":self.cost,"verification":self.verification,
        }

def pairs(d): return tuple(sorted(d.items()))
def contract(name,group,pre,legacy,success,cost,verify,identity=None,alt=()):
    return Contract(name,identity or name+"@iam1",group,pairs(pre),pairs(legacy),
                    pairs(success),cost,verify,tuple(pairs(x) for x in alt))

CATALOG={
    "REACQUIRE_OBJECT":contract("REACQUIRE_OBJECT","perception",{},
        {"visible":True,"reachable":True},{"visible":True,"reachable":True,"trajectory":False},1.,
        "Adapter accepts a finite measured target; IK must still be checked.",alt=({"viewpoint":True},)),
    "REACQUIRE_BURST":contract("REACQUIRE_BURST","perception",{},
        {"visible":True,"reachable":True},{"visible":True,"reachable":True,"trajectory":False},2.,
        "Sequential consensus of at least three consistent detections.",identity="REACQUIRE_BURST@sequential9",alt=({"viewpoint":True},)),
    "REDOCK_BASE":contract("REDOCK_BASE","navigation",{"viewpoint":False},
        {"viewpoint":True,"visible":False,"reachable":False,"trajectory":False},
        {"viewpoint":True,"visible":False,"reachable":False,"trajectory":False},3.,
        "Existing guarded stow/dock and measured position/yaw tolerances."),
    "REPLAN_ARM":contract("REPLAN_ARM","arm",{"visible":True,"reachable":True},
        {"trajectory":True},{"trajectory":True},1.,"Existing IK acceptance check; does not certify full motion path."),
}
for name,cost in (("RETRY_GRASP",1.),("RETRY_GRASP_HIGH",1.6),("RETRY_GRASP_HIGHER",2.2),
                  ("RETRY_GRASP_YAW_ALIGNED",2.)):
    CATALOG[name]=contract(name,"grasp",GRASP_PRE,{"grasped":True},{"grasped":True},cost,
        "Existing guarded pick and verified attachment/lift; yaw skill uses simulator pose.")

def state_flags(state):
    if not isinstance(state,Mapping):
        state={k:getattr(state,k) for k in FIELDS}
    try: out={k:state[k] for k in FIELDS}
    except KeyError as exc: raise RegistryError("Missing state flag: "+str(exc)) from exc
    if any(type(x) is not bool for x in out.values()):
        raise RegistryError("State flags must be booleans")
    return out

@dataclass(frozen=True)
class BoundSkill:
    contract: Contract
    preconditions: tuple
    @property
    def name(self): return self.contract.name
    def feasible(self,state):
        s=state_flags(state)
        return s["safe"] and not s["grasped"] and all(s[k] is v for k,v in self.preconditions)
    def predict_success(self,state):
        s=state_flags(state)
        if not self.feasible(s): raise RegistryError("Infeasible skill: "+self.name)
        return {**s,**dict(self.contract.success_effects)}
    def describe(self):
        return {**self.contract.describe(),"effective_preconditions":dict(self.preconditions)}

def bind(offers,family=None):
    """Validate actual adapter offers; preserve order and original objects elsewhere.

    Do not fabricate absent skills. Dynamic redock prerequisite is accepted only
    where the old adapter really supplies it. Legacy symbolic effects are checked
    separately from the preview's conservative successful effects.
    """
    result=[];seen=set()
    for offer in offers:
        name=offer.name
        if name not in CATALOG: raise RegistryError("Unregistered offer: "+str(name))
        if name in seen: raise RegistryError("Duplicate offer: "+name)
        if name=="REACQUIRE_BURST" and family not in (None,"perception"):
            raise RegistryError("Sequential burst is not enabled for this family")
        c=CATALOG[name]
        if not isinstance(offer.pre,Mapping) or not isinstance(offer.effects,Mapping):
            raise RegistryError("Invalid skill mapping: "+name)
        if any(type(v) is not bool for v in [*offer.pre.values(),*offer.effects.values()]):
            raise RegistryError("Invalid skill flags: "+name)
        pre=pairs(offer.pre)
        if pre not in (c.preconditions,*c.alternative_preconditions):
            raise RegistryError("Unexpected prerequisites for "+name)
        if pairs(offer.effects)!=c.legacy_effects:
            raise RegistryError("Unexpected legacy effects for "+name)
        if not math.isfinite(float(offer.cost)) or not math.isclose(float(offer.cost),c.cost,abs_tol=1e-9):
            raise RegistryError("Unexpected symbolic cost for "+name)
        seen.add(name);result.append(BoundSkill(c,pre))
    return result

def previews(state,skills,max_depth=5,limit=5):
    """Bounded path enumeration. Independent of ML and hardware; shadow only.

    Each path keeps its own visited states, so different grasp alternatives
    sharing a goal state are not collapsed into one. Excludes no-op/cyclic paths.
    """
    if not 1<=max_depth<=8 or not 1<=limit<=100: raise RegistryError("Invalid preview limits")
    start=state_flags(state)
    if not start["safe"] or start["grasped"]: return []
    def key(s): return tuple(s[k] for k in FIELDS)
    paths=[(start,[],0.,{key(start)})];done=[]
    for _ in range(max_depth):
        next_paths=[]
        for state,steps,cost,visited in paths:
            for skill in skills:
                if not skill.feasible(state):continue
                after=skill.predict_success(state); k=key(after)
                if k in visited:continue
                path=steps+[skill];total=cost+skill.contract.cost
                if after["grasped"]:
                    done.append({"actions":[x.name for x in path],
                        "identities":[x.contract.identity for x in path],"symbolic_cost":total,
                        "predicted_terminal_state":after})
                else:next_paths.append((after,path,total,visited|{k}))
        paths=next_paths
        if not paths:break
    return sorted(done,key=lambda r:(r["symbolic_cost"],len(r["actions"]),r["actions"]))[:limit]

if __name__=="__main__":
    import json
    print(json.dumps([x.describe() for x in CATALOG.values()],indent=2))
