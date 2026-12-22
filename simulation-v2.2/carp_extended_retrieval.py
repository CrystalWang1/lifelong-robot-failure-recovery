"""Read-only, conservative functional retrieval of verified extended composites."""
from carp_v17_library import lookup as native_lookup
from carp_v09a_registry import state_flags
from carp_v145_symbolic import bound_request
from carp_v14_generation import path_states

def eligible(record, req):
    ext=record.get("extended_skill",{})
    if (record.get("source",{}).get("version")!="2.3-extended"
            or ext.get("status")!="verified_in_simulation"
            or ext.get("component_skills")!=record["actions"]
            or ext.get("verified_preconditions")!=record["state"]):
        return "not_verified_extended_skill"
    old=state_flags(record["state"]); live=state_flags(req["state"])
    if old!=live or not live["safe"] or live["grasped"]:
        return "extended_precondition_mismatch"
    effects=ext.get("verified_effects",{}); expected=ext.get("definition",{}).get("expected_effects",{})
    if (expected.get("safe") is not True or expected.get("grasped") is not True
            or any(effects.get(k) is not v for k,v in expected.items())):
        return "unverified_extended_effect"
    try:
        predicted=path_states(live,bound_request(req),record["actions"])[-1][2]
        if any(predicted.get(k) is not v for k,v in expected.items()):
            return "live_effect_contract_mismatch"
    except (ValueError,KeyError,TypeError,IndexError):
        return "unchanged_path_not_feasible"
    return None

def lookup(data,req,scope,policy):
    if policy!="functional":
        raise ValueError("Extended transfer requires functional policy")
    approved=[]; notes={}
    for r in data["records"]:
        reason=eligible(r,req)
        if reason:
            notes[r["skill_id"]]={"skill_id":r["skill_id"],"status":"rejected","reason":reason}
        else:approved.append(r)
    candidates,audit=native_lookup({**data,"records":approved},req,scope,policy)
    notes.update({a["skill_id"]:a for a in audit})
    paths={r["skill_id"]:r["actions"] for r in approved}
    for m in candidates:
        if m["adapted"] or m["state_changes"] or m["actions"]!=paths[m["skill_id"]]:
            raise ValueError("Extended transfer attempted to change a verified path")
    return candidates,[notes[r["skill_id"]] for r in data["records"]]
