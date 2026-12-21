"""Simulation-only routing and a conservative perception-repair policy.
No new native actuator or detector behavior. No weaker fallback after burst failure.
"""
from carp_v20_diagnostics import diagnose,rank
from carp_v15_capabilities import MECHANISMS,SUPPORTS,available,expand,MAX_EXPANSIONS
from carp_v146_symbolic import complete
from carp_v09a_registry import CATALOG

POLICIES_CONSULT=("local-first","consult-first")
REFRESH="REACQUIRE_OBJECT"
BURST="REACQUIRE_BURST"

def robust_required(q):
    # A reported perception failure or actual failed single measurement
    # requires consensus before a grasp; a scenario label by itself does not.
    return (not q["state"]["visible"] and
            (q["observation"].get("initial_failure")=="perception" or
             REFRESH in q.get("excluded_failed_actions",[])))

def allowed_path(q,path):
    return not robust_required(q) or BURST in path

def grounded(q,proposals):
    return [r for r in expand(q,proposals) if allowed_path(q,r["actions"])]

def local_intents(q,llm_expansions=()):
    cards={c["hypothesis"]:c for c in diagnose(q)["hypotheses"]}
    mechanisms=available(q,MECHANISMS);supports=available(q,SUPPORTS)
    def has(h):return cards[h]["supported"] and cards[h]["available"]
    order=["ALIGN_GRASP_ORIENTATION","NOMINAL_GRASP","INCREASE_APPROACH_CLEARANCE"] if has("orientation_mismatch") else ["NOMINAL_GRASP","INCREASE_APPROACH_CLEARANCE","ALIGN_GRASP_ORIENTATION"]
    order=[k for k in order if k in mechanisms]
    mandatory=robust_required(q)
    core=["ROBUST_TARGET_POSITION"] if mandatory or has("target_localization") else []
    if any(x not in supports for x in core):return []
    redock=has("base_pose_error") and "CORRECT_BASE_ALIGNMENT" in supports
    props=[]
    def add(h,k,ss):
        p={"hypothesis":h,"mechanism":k,"supports":ss}
        if p not in props:props.append(p)
    if redock:
        for k in order[:2]:add("base_pose_error",k,[*core,"CORRECT_BASE_ALIGNMENT"])
    for k in order:
        add("target_localization" if core else "unknown",k,core)
    seen={frozenset(r["actions"]) for r in llm_expansions}
    out=[]
    limit=min(4,MAX_EXPANSIONS-len(llm_expansions))
    for prop in props:
        for row in grounded(q,[prop]):
            key=frozenset(row["actions"])
            if key in seen:continue
            if len(out)>=limit:return out
            seen.add(key);out.append({"actions":row["actions"],"proposal":prop})
    return out

def library_paths(q):
    out=[]
    for m in q["library_matches"]:
        p=m["actions"]
        if allowed_path(q,p) and p not in out:out.append(p)
    return out

def local_completable(q):
    return any(complete(q,r["actions"]) for r in local_intents(q))

def route(cfg,q):
    mode=cfg["provider"]
    if mode=="library":return "library","explicit_provider"
    if mode in ("off","human","llm_via_operator","none"):return mode,"explicit_provider"
    if mode=="auto" and q["assist_round"]==1 and library_paths(q):
        return "library","eligible_learned_capability"
    if mode=="local":return "local","explicit_local"
    if cfg["consultation_policy"]=="local-first" and local_completable(q):
        return "local","local_completable"
    return (cfg["fallback_provider"] if mode=="auto" else mode,
            "no_local_completion" if cfg["consultation_policy"]=="local-first" else "consult_first")

def repair_kind(action,observed):
    if observed.get("safe") is not True or observed.get("grasped") is not False:return None
    if CATALOG[action].group=="grasp":return "grasp"
    if action==REFRESH and all(observed.get(k) is False for k in ("visible","reachable","trajectory")):
        return "perception"
    # Failed robust consensus is terminal. Do not retry it or downgrade to a
    # single measurement; the existing one-attempt budget remains authoritative.
    return None
