"""V07C: frozen, checkpoint-specific policy comparison; no motion commands."""
import math
from carp_v07b_model import CONTINUOUS, STATES, STRATEGY_PAIRS

FAMILIES=("yaw","perception","dock")
ALT={"yaw":"yaw","perception":"burst","dock":"redock"}
DECISION={"yaw":"grasp_choice","perception":"perception_choice","dock":"dock_choice"}
CHECKPOINT_ACTIONS={"yaw":("RETRY_GRASP","RETRY_GRASP_YAW_ALIGNED"),
                    "perception":("REACQUIRE_OBJECT","REACQUIRE_BURST"),
                    "dock":("REACQUIRE_OBJECT","REDOCK_BASE")}
POLICIES=("legacy","expanded","geometry","paired_ml","sequence_ml")
PENALTY=30.0

def observation(state,geo,initial_failure):
    return {"initial_failure":initial_failure,
            **{k:geo.get(k) for k in CONTINUOUS},
            **{k:bool(getattr(state,k.removeprefix("state_"))) for k in STATES}}

def clean_number(value):
    try:
        v=float(value)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None

def geometry_choice(family,obs):
    if family=="perception":return True
    if family=="yaw":
        y=clean_number(obs.get("grasp_yaw_error_rad"))
        return True if y is None else abs(y)>=math.radians(15)
    d=clean_number(obs.get("dock_error_m"));y=clean_number(obs.get("dock_yaw_error_rad"))
    return True if d is None or y is None else d>=.045 or abs(y)>=math.radians(10)

def decide(models,family,policy,obs,alternative_available=True):
    """Scores both frozen model variants in shadow in every arm.
    Fixed choice set, never generates actuator commands or bypasses guard checks.
    """
    if family not in FAMILIES or policy not in POLICIES:raise ValueError("Unsupported experiment scope")
    kind=DECISION[family]
    def score(fn):
        try:return fn(kind,obs,PENALTY)
        except Exception as exc:
            # Inference failure is logged, never grants motion authority.
            return {"status":"error","reason":f"{type(exc).__name__}: {exc}"}
    seq=score(models.sequence_estimate)
    pair=score(models.paired_advantage)
    seq_pick=None
    if seq["status"]=="scored":
        cs=seq["candidates"]
        if [c["strategy"] for c in cs]!=list(STRATEGY_PAIRS[kind]):raise ValueError("Candidate schema mismatch")
        scores=[clean_number(c["illustrative_expected_loss"]) for c in cs]
        if all(s is not None for s in scores):seq_pick=scores[1]<=scores[0]
    pair_loss=clean_number(pair.get("alternative_minus_legacy_illustrative_loss"))
    pair_pick=(pair_loss<=0) if pair["status"]=="scored" and pair_loss is not None else None
    geom=geometry_choice(family,obs)
    preferred={"legacy":False,"expanded":True,"geometry":geom,"paired_ml":pair_pick,"sequence_ml":seq_pick}[policy]
    fallback=preferred is None
    selected=bool(alternative_available and (True if fallback else preferred))
    return {"decision_type":kind,"policy":policy,"observation":obs,
            "failure_penalty_seconds":PENALTY,"sequence_scores":seq,"paired_scores":pair,
            "sequence_recommends_alternative":seq_pick,"paired_recommends_alternative":pair_pick,
            "geometry_recommends_alternative":geom,"alternative_available":bool(alternative_available),
            "fallback_expanded":fallback and alternative_available,"selected_alternative":selected,
            "selected_strategy":STRATEGY_PAIRS[kind][int(selected)],
            "expected_first_action":CHECKPOINT_ACTIONS[family][int(selected)]}

def recover_checkpoint(robot,planner,max_steps=10,max_plans=6,log=print):
    """Original CARP bounded loop with a single explicit policy checkpoint.
    All arms revalidate/replan at a new checkpoint, even if the prior suffix remains valid.
    """
    plan=[];plans=steps=0;revision=-1
    try:
        while True:
            s=robot.observe()
            if not s.safe:break
            if robot.goal(s):log("SUCCESS");return "SUCCESS"
            if steps>=max_steps:break
            skills=robot.available_skills()
            current=getattr(robot,"choice_revision",0)
            if current!=revision:plan=[]
            if not plan or not planner.valid(s,plan,robot.goal,skills):
                if plans>=max_plans:break
                plan=planner.generate(s,robot.goal,skills);plans+=1;revision=current
                log(("PLAN" if plans==1 else "REPLAN")+": "+" -> ".join(a.name for a in plan))
                if not plan:break
            a=plan.pop(0)
            # Verify before every execution, including after fresh plan generation.
            now=robot.observe()
            if not now.safe or a not in robot.available_skills() or not a.feasible(now):break
            robot.execute(a);steps+=1;after=robot.observe()
            if not after.safe:break
            ok=robot.verify(now,a,after)
            planner.memory.retain(now,a,after,ok)
            log(f"EXECUTE {a.name}: verified={ok}")
            if robot.goal(after):log("SUCCESS");return "SUCCESS"
            if steps>=max_steps:break
            skills=robot.available_skills()
            if ok and revision==getattr(robot,"choice_revision",0) and planner.valid(after,plan,robot.goal,skills):
                log("KEEP")
            else:plan=[]
    except Exception as e:log(f"ERROR: {e}")
    robot.safe_stop();log("SAFE_STOP");return "SAFE_STOP"
