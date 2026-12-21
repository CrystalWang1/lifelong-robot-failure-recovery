"""V1.4: a bounded, non-actuating exact-sequence validator and assistance loop.

Only installed, currently adapter-offered skills can be proposed. No code
generation, arbitrary parameters, new primitive skills, or hardware control.
"""
import json, math
from uuid import uuid4
from carp_v09a_registry import state_flags, bind
from carp_v09b_planner import feasible, run_recovery
from carp_v13_assistance import TaggedExperience

MAX_DEPTH = 5
REFRESH = {"REACQUIRE_OBJECT", "REACQUIRE_BURST"}

def parse_reply(reply, request):
    """Strict wire format: exact request ID and explicit action list (empty declines)."""
    if not isinstance(reply, str) or len(reply) > 2048:
        raise ValueError("Expected short JSON")
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("Duplicate response key")
            obj[k] = v
        return obj
    obj = json.loads(reply, object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != {"request_id", "actions"}:
        raise ValueError("Expected exactly request_id and actions")
    if obj["request_id"] != request["request_id"]:
        raise ValueError("Stale request ID")
    actions = obj["actions"]
    names = {skill["name"] for skill in request["available_skills"]}
    if (not isinstance(actions, list) or
        len(actions) > min(MAX_DEPTH, request["remaining_hard_steps"]) or
        any(type(a) is not str or a not in names for a in actions) or
        len(set(actions)) != len(actions)):
        raise ValueError("Unregistered, repeated, or over-budget skill sequence")
    return actions

def path_states(state, bound, actions):
    """Check a proposed sequence against actual bound contracts and goal.

    One of each skill, at most five actions. A purposeful perception refresh
    can revisit the *abstract* flag state (geometry may have changed); other
    state cycles/no-ops are rejected. No action after the grasp goal.
    """
    if not actions or len(actions) > MAX_DEPTH or len(set(actions)) != len(actions):
        raise ValueError("Invalid sequence length or repetition")
    by_name = {b.name: b for b in bound}
    s = state_flags(state)
    if not s["safe"] or s["grasped"]:
        raise ValueError("Unsafe or terminal starting state")
    seen = {tuple(s.values())}
    refresh = False
    rows = []
    for name in actions:
        skill = by_name.get(name)
        if skill is None or not feasible(skill, s):
            raise ValueError("Skill absent or precondition failed: " + name)
        after = skill.predict_success(s)
        key = tuple(after.values())
        # Only perception refresh and its following replan may revisit flags.
        # Repeated actions are already prohibited and all real guards still run.
        if name in REFRESH:
            refresh = True
        if key in seen and not (name in REFRESH or (refresh and name == "REPLAN_ARM")):
            raise ValueError("Redundant or cyclic skill")
        rows.append((s, skill, after))
        seen.add(key)
        s = after
    if not s["grasped"]:
        raise ValueError("Sequence does not reach the symbolic recovery goal")
    return rows

def score_path(state, bound, actions, scorer):
    """Same measured-root, projected-future scoring formula as V09B."""
    rows = path_states(state, bound, actions)
    steps = []
    total = 0.
    for i, (s, skill, after) in enumerate(rows):
        score = scorer(s, skill, i == 0)
        p = float(score["p"])
        if (not math.isfinite(p) or not 0 <= p <= 1 or
            score["measured_root"] != (i == 0)):
            raise ValueError("Invalid model score")
        if i and (score["source"] != "synthetic_prior" or
                  score["memory_weight"] != 0 or score["p"] != score["prior_p"]):
            raise ValueError("Future state cannot use measured experience")
        steps.append({**score, "action": skill.name, "identity": skill.contract.identity,
                      "predicted_after": after})
        total += -math.log(max(.001, p)) + .08 * skill.contract.cost
    return {"actions": list(actions), "rank_cost": total, "steps": steps}

def generative_recovery(robot, planning, score_proposal, memory, legacy_memory,
                        audit, emit, provider, provider_name, assist_after=5,
                        log=print, max_steps=10, max_plans=6):
    """Use original V09B action loop and V11B leased robot; one LLM call/episode."""
    if provider_name not in ("off","none","human","llm_via_operator","ollama","openai"):
        raise ValueError("Unsupported provider")
    if not 1 <= max_steps <= 10 or not 0 <= assist_after < max_steps or not 1 <= max_plans <= 6:
        raise ValueError("Invalid bounded recovery budget")
    count = plans = attempts = verified = 0
    request = current = None
    remaining = []
    history = []
    terminal = False
    reason = None
    def event(row):
        emit(row)
        log("[V14 ASSIST] " + json.dumps(row, allow_nan=False))
    def reject(why, kind="ASSIST_REJECTED"):
        nonlocal terminal, reason
        terminal, reason = True, why
        event({"kind":kind,"request_id":request["request_id"],"reason":why})
        return []
    def tag():
        if current is None:
            return {}
        return {"assistance_request_id":request["request_id"],
                "assistance_source":provider_name,
                "assisted_action":current["actions"][0],"assisted_step":count+1}
    def choose(s, offers):
        nonlocal request, current, terminal, remaining, reason
        current = None
        if terminal:
            return []
        # Run the existing planner (also primes the unchanged scoring callback).
        ranked = planning(s, offers)
        if provider_name == "off":
            return ranked
        if request is not None:
            if not remaining:
                terminal, reason = True, "assisted suffix exhausted"
                return []
            try:
                current = score_proposal(s, offers, remaining)
            except (ValueError, KeyError, TypeError):
                return reject("assisted suffix no longer feasible", "ASSIST_SUFFIX_REJECTED")
            return [current]
        if ranked and count < assist_after and plans < max_plans - 1:
            return ranked
        eligible = [p for p in ranked if 1 <= len(p["actions"]) <= max_steps-count]
        flags = state_flags(s)
        observation = memory.observe(s) if hasattr(memory, "observe") else {}
        request = {"request_id":uuid4().hex,
            "reason":"no_ranked_candidate" if not ranked else
                     "assistance_reserve" if count >= assist_after else "plan_budget_reserve",
            "task_goal":"verified target grasp and lift; continue only after verification",
            "cell":getattr(robot,"cid",None),"state":flags,"observation":observation,
            "prior_execution":list(history),"executed_steps":count,
            "remaining_hard_steps":max_steps-count,"remaining_hard_plans":max_plans-plans,
            "provider":provider_name,"available_skills":[b.describe() for b in offers],
            "candidates":[{"candidate":i,"actions":p["actions"],"rank_cost":p["rank_cost"],
                            "root_prior_p":p["steps"][0]["prior_p"],
                            "root_adjusted_p":p["steps"][0]["p"]} for i,p in enumerate(eligible,1)],
            "max_sequence_length":min(MAX_DEPTH,max_steps-count),
            "reply_format":{"request_id":"copy exactly","actions":"explicit list of registered names; [] declines"},
            "instruction":"You may propose a new sequence outside the candidates, using only available_skills. "
                          "Use each at most once; honor preconditions and predicted effects; end with a grasp. "
                          "REDOCK_BASE requires visible=false. A fresh perception measurement may refresh geometry even if flags repeat; "
                          "do not invent new skills, parameters, code, coordinates or overrides."}
        event({"kind":"NEEDS_ASSISTANCE","request":request})
        if (not offers or not any(feasible(b,flags) for b in offers) or
            provider is None or plans >= max_plans):
            terminal, reason = True, "no feasible start, budget or live provider"
            return []
        try:
            actions = parse_reply(provider(request), request)
        except (ValueError, TypeError, EOFError, TimeoutError, OSError):
            return reject("invalid or unavailable reply")
        if not actions:
            terminal, reason = True, "provider declined"
            event({"kind":"ASSIST_DECLINED","request_id":request["request_id"]})
            return []
        # Reobserve after waiting. Never accept a proposal based on changed state,
        # changed measured context, or disappeared contracts.
        now = robot.observe()
        if (state_flags(now) != flags or
            (hasattr(memory,"observe") and memory.observe(now) != observation)):
            return reject("state or observation changed during assistance")
        try:
            live = bind(robot.available_skills())
            if [b.describe() for b in live] != [b.describe() for b in offers]:
                return reject("skill availability changed during assistance")
            selected = score_proposal(s, offers, actions)
        except (ValueError, KeyError, TypeError):
            return reject("proposed sequence violates live contracts or goal")
        remaining, current = list(actions), selected
        outside = not any(p["actions"] == actions for p in eligible)
        event({"kind":"ASSIST_SELECTED","request_id":request["request_id"],
               "actions":list(actions),"outside_offered_candidates":outside,
               "provider":provider_name,"rank_cost":selected["rank_cost"]})
        return [selected]
    def record(row):
        nonlocal count, plans, current, remaining, terminal, attempts, verified, reason
        k = row["kind"]
        if k == "plan":
            plans = row["plan_count"]
        if k in ("executed","unsafe_after"):
            count = row["step"]
            ok = k == "executed" and bool(row.get("verified",False))
            history.append({"step":count,"action":row["action"],"verified":ok,"unsafe":k=="unsafe_after"})
            if current is not None:
                attempts += 1; verified += int(ok)
                event({"kind":"ASSIST_ACTION_RESULT","request_id":request["request_id"],
                       "step":count,"action":row["action"],"verified":ok,
                       "safe_after":k=="executed","retained_outcome":k=="executed"})
                if not ok or row["action"] != remaining[0] or row.get("predicted_after") != row.get("observed_after"):
                    remaining = []; terminal = True; reason = "assisted action failed or state changed"
                else:
                    remaining = remaining[1:]
                current = None
        audit(row)
    result = run_recovery(robot, choose, TaggedExperience(memory, tag), legacy_memory,
                          record, log, max_steps, max_plans)
    event({"kind":"ASSIST_EPISODE_RESULT","request_id":request["request_id"] if request else None,
           "result":result,"assisted_actions":attempts,"assisted_verified":verified,
           "total_actions":count,"reason":reason,"external_help_needed":result!="SUCCESS"})
    return result
