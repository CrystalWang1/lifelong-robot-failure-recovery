"""Evidence cards and advisory alternatives. No new actuator permissions."""
import math
from carp_v15_capabilities import available,MECHANISMS,SUPPORTS,expand,MAX_EXPANSIONS
from carp_v17_ranking import rank as old_rank

MAX_DIAGNOSTIC_ADDITIONS=4
RULE="evidence_v20"

def number(value):
    return float(value) if type(value) in (int,float) and math.isfinite(value) else None

def diagnose(req):
    o=req["observation"];state=req["state"]
    current=req.get("adapter_last_failure_kind") or o.get("initial_failure")
    yaw=number(o.get("grasp_yaw_error_rad"));dock=number(o.get("dock_error_m"));dyaw=number(o.get("dock_yaw_error_rad"))
    ydeg=None if yaw is None else round(math.degrees(abs(yaw)),3)
    dmm=None if dock is None else round(abs(dock)*1000,3)
    ddeg=None if dyaw is None else round(math.degrees(abs(dyaw)),3)
    names={s["name"] for s in req["available_skills"]}
    # Thresholds derive from existing geometry policy; only advisory.
    cards=[
        {"hypothesis":"target_localization","evidence":"reported_perception_failure" if current=="perception" else "target_not_visible" if not state["visible"] else "not_established",
         "supported":current=="perception","capability":"ROBUST_TARGET_POSITION","available":"REACQUIRE_BURST" in names},
        {"hypothesis":"base_pose_error","evidence":"measured_dock_deviation" if (dmm is not None and dmm>=45) or (ddeg is not None and ddeg>=10) else "below_threshold_or_unknown",
         "supported":(dmm is not None and dmm>=45) or (ddeg is not None and ddeg>=10),"capability":"CORRECT_BASE_ALIGNMENT","available":"REDOCK_BASE" in names},
        {"hypothesis":"orientation_mismatch","evidence":"measured_grasp_yaw_mismatch" if ydeg is not None and ydeg>=15 else "below_threshold_or_unknown",
         "supported":ydeg is not None and ydeg>=15,"capability":"ALIGN_GRASP_ORIENTATION","available":"RETRY_GRASP_YAW_ALIGNED" in names},
        {"hypothesis":"approach_clearance","evidence":"path_refusal_does_not_establish_obstruction" if current=="collision" else "not_established",
         "supported":False,"capability":"INCREASE_APPROACH_CLEARANCE","available":bool(names&{"RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER"})}]
    return {"rule":RULE,"initial_failure":o.get("initial_failure"),"latest_failure":req.get("adapter_last_failure_kind"),
            "effective_failure":current,"scenario_profile":req.get("scenario_profile"),"grasp_yaw_abs_deg":ydeg,
            "dock_position_error_mm":dmm,"dock_yaw_abs_deg":ddeg,"visible":state["visible"],"reachable":state["reachable"],
            "trajectory":state["trajectory"],"hypotheses":cards,
            "interpretation":"tentative evidence, not causal diagnosis or motion clearance"}

def diagnostic_intents(req,llm_expansions):
    """After nonempty valid LLM response only: bounded local alternatives.
    No supplied coordinates, code, unregistered actions, or fabricated observations.
    """
    if not llm_expansions:return []
    diag=diagnose(req);cards={c["hypothesis"]:c for c in diag["hypotheses"]}
    m=available(req,MECHANISMS);s=available(req,SUPPORTS)
    def supported(h):return cards[h]["supported"] and cards[h]["available"]
    order=["ALIGN_GRASP_ORIENTATION","NOMINAL_GRASP","INCREASE_APPROACH_CLEARANCE"] if supported("orientation_mismatch") else ["NOMINAL_GRASP","ALIGN_GRASP_ORIENTATION","INCREASE_APPROACH_CLEARANCE"]
    order=[k for k in order if k in m]
    props=[]
    def add(h,mech,supports):
        if mech in m and all(x in s for x in supports):
            p={"hypothesis":h,"mechanism":mech,"supports":supports}
            if not any(p["mechanism"]==q["mechanism"] and p["supports"]==q["supports"] for q in props):props.append(p)
    # Prefer alternatives that address direct evidence rather than arbitrary diversity.
    targets=[]
    if supported("target_localization"):targets.append(("target_localization","ROBUST_TARGET_POSITION"))
    if supported("base_pose_error"):targets.append(("base_pose_error","CORRECT_BASE_ALIGNMENT"))
    if len(targets)>1:
        for k in order[:2]:add(targets[0][0],k,[x[1] for x in targets])
    for h,support in targets:
        for k in order[:2]:add(h,k,[support])
    if diag["effective_failure"]=="collision":
        add("approach_clearance","INCREASE_APPROACH_CLEARANCE",[])
    if supported("orientation_mismatch"):add("orientation_mismatch","ALIGN_GRASP_ORIENTATION",[])
    # Compare a different installed grasp even when root evidence is inconclusive.
    for k in order:add("unknown",k,[])
    seen={frozenset(r["actions"]) for r in llm_expansions}
    out=[]
    for prop in props:
        for e in expand(req,[prop]):
            key=frozenset(e["actions"])
            if key in seen:continue
            if len(out)>=min(MAX_DIAGNOSTIC_ADDITIONS,MAX_EXPANSIONS-len(llm_expansions)):return out
            seen.add(key);out.append({"actions":e["actions"],"proposal":prop})
    return out

def penalty(req,path):
    cards={c["hypothesis"]:c for c in diagnose(req)["hypotheses"]}
    # Only omission of an available evidence-linked support is penalized. The
    # V145 orientation advisory already exists; do not double-count it.
    terms={}
    for h,action,weight in (("target_localization","REACQUIRE_BURST",.20),("base_pose_error","REDOCK_BASE",.10)):
        if cards[h]["supported"] and cards[h]["available"] and action not in path:terms[h]=weight
    return {"rule":RULE,"omission_terms":terms,"penalty":sum(terms.values())}

def rank(req,alternatives,score,llm_count=None):
    out=old_rank(req,alternatives,score)
    if req["provider"]=="library":
        if llm_count!=0:raise ValueError("Unexpected library LLM intent count")
    elif type(llm_count) is not int or not 0<=llm_count<=len(alternatives):
        raise ValueError("Invalid LLM intent count")
    for row in out["ranked"]:
        indices=row["llm_indices"]
        row["diagnostic_indices"]=[i for i in indices if i>=llm_count]
        row["llm_indices"]=[i for i in indices if i<llm_count]
        row["diagnostic_advisory"]=penalty(req,row["actions"])
        row["arbitration_cost"]+=row["diagnostic_advisory"]["penalty"]
    out["ranked"].sort(key=lambda r:(r["arbitration_cost"],len(r["actions"]),r["actions"]))
    return out
