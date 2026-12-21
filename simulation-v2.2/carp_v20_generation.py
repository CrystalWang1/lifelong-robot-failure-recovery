"""V1.4.3 bounded assisted replanning after a safe, failed grasp.
Simulation only; the original registry, scorer, coordinator and motion loop
are unchanged. A failed grasp is never reoffered in this episode.
"""
import json
from uuid import uuid4
from carp_v09a_registry import state_flags, bind, CATALOG
from carp_v09b_planner import feasible, run_recovery
from carp_v13_assistance import TaggedExperience
from carp_v14_generation import MAX_DEPTH, score_path
from carp_v15_capabilities import parse_capabilities, expand, parse_expanded
from carp_v20_diagnostics import rank,diagnostic_intents

def generative_recovery(robot, planning, score_proposal, memory, legacy_memory,
                        audit, emit, provider, provider_name, assist_after=5,
                        log=print, max_steps=10, max_plans=6, max_assistance_rounds=2):
    """Use original V09B action loop and V11B leased robot; at most two bounded assistance rounds/episode."""
    if provider_name not in ("off","none","human","llm_via_operator","ollama","openai","library","auto"):
        raise ValueError("Unsupported provider")
    if not 1 <= max_steps <= 10 or not 0 <= assist_after < max_steps or not 1 <= max_plans <= 6:
        raise ValueError("Invalid bounded recovery budget")
    if type(max_assistance_rounds) is not int or not 1 <= max_assistance_rounds <= 2:
        raise ValueError("Invalid assistance round budget")
    count = plans = attempts = verified = 0
    request = current = None
    remaining = []
    history = []
    request_ids = []
    excluded = set()
    replan_pending = None
    terminal = False
    reason = None
    def event(row):
        emit(row)
        log("[V20 ASSIST] " + json.dumps(row, allow_nan=False))
    def reject(why, kind="ASSIST_REJECTED"):
        nonlocal terminal, reason
        terminal, reason = True, why
        event({"kind":kind,"request_id":request["request_id"],"reason":why})
        return []
    def tag():
        if current is None:
            return {}
        return {"assistance_request_id":request["request_id"],
                "assistance_source":request["provider"],
                "assisted_action":current["actions"][0],"assisted_step":count+1}
    def replan_allowed():
        # Production simulation entry point uses V11B's LeasedRobot.
        # Direct calls without a lease are only used by mock loop tests.
        lease = getattr(robot, "_lease", None)
        return lease is None or lease.may_execute()
    def choose(s, offers):
        nonlocal request, current, terminal, remaining, reason, replan_pending
        current = None
        if terminal:
            return []
        if replan_pending is not None and (
            not replan_allowed() or state_flags(s) != replan_pending["observed_after"]
        ):
            terminal, reason = True, "replan state or execution permission changed"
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
        if replan_pending is None and ranked and count < assist_after and plans < max_plans - 1:
            return ranked
        if len(request_ids) >= max_assistance_rounds:
            terminal, reason = True, "assistance round limit"
            return []
        # Narrow eligibility, not the underlying live registry or scorer.
        # Previously failed grasp variants cannot be proposed again.
        allowed = [b for b in offers if b.name not in excluded]
        eligible = [p for p in ranked if 1 <= len(p["actions"]) <= max_steps-count
                    and not excluded.intersection(p["actions"])]
        flags = state_flags(s)
        observation = memory.observe(s) if hasattr(memory, "observe") else {}
        request = {"request_id":uuid4().hex,
            "reason":"safe_failed_grasp_replan" if replan_pending is not None else
                     "no_ranked_candidate" if not ranked else
                     "assistance_reserve" if count >= assist_after else "plan_budget_reserve",
            "task_goal":"verified target grasp and lift; continue only after verification",
            "cell":getattr(robot,"cid",None),"state":flags,"observation":observation,
            "prior_execution":list(history),"executed_steps":count,
            "remaining_hard_steps":max_steps-count,"remaining_hard_plans":max_plans-plans,
            "provider":provider_name,"available_skills":[b.describe() for b in allowed],
            "assist_round":len(request_ids)+1,
            "previous_request_id":request_ids[-1] if request_ids else None,
            "excluded_failed_actions":sorted(excluded),
            "candidates":[{"candidate":i,"actions":p["actions"],"rank_cost":p["rank_cost"],
                            "root_prior_p":p["steps"][0]["prior_p"],
                            "root_adjusted_p":p["steps"][0]["p"]} for i,p in enumerate(eligible,1)],
            "max_sequence_length":min(MAX_DEPTH,max_steps-count),
            "reply_format":{"request_id":"copy exactly","proposals":"capability hypotheses, mechanisms and supports","new_capability_ideas":"non-executable suggestions"},
            "instruction":"Propose mechanisms and supporting capabilities, not robot-specific sequences."}
        request_ids.append(request["request_id"])
        replan_pending = None
        reason = None
        event({"kind":"NEEDS_ASSISTANCE","request":request})
        if (not allowed or not any(feasible(b,flags) for b in allowed) or
            provider is None or plans >= max_plans):
            terminal, reason = True, "no feasible start, budget or live provider"
            return []
        try:
            reply=provider(request)
            llm_count=0
            if request["provider"]=="library":
                alternatives=parse_expanded(reply,request)
            else:
                proposals,ideas=parse_capabilities(reply,request)
                expansions=expand(request,proposals)
                additions=diagnostic_intents(request,expansions)
                llm_count=len(expansions)
                event({"kind":"ASSIST_CAPABILITIES","request_id":request["request_id"],
                       "proposals":proposals,"new_capability_ideas":ideas,"expansions":expansions,"diagnostic_expansions":additions})
                alternatives=[r["actions"] for r in [*expansions,*additions]]
                if proposals and not alternatives:return reject("no live capability expansion")
        except (ValueError, TypeError, EOFError, TimeoutError, OSError):
            return reject("invalid or unavailable reply")
        event({"kind":"ASSIST_RAW_ALTERNATIVES","request_id":request["request_id"],"alternatives":alternatives})
        if not alternatives:
            terminal, reason = True, "provider declined"
            event({"kind":"ASSIST_DECLINED","request_id":request["request_id"]})
            return []
        # Reobserve after waiting. Never accept a proposal based on changed state,
        # changed measured context, or disappeared contracts.
        now = robot.observe()
        if ((request["assist_round"]==2 and not replan_allowed()) or
            state_flags(now) != flags or
            (hasattr(memory,"observe") and memory.observe(now) != observation)):
            return reject("state or observation changed during assistance")
        try:
            live = bind(robot.available_skills())
            if [b.describe() for b in live] != [b.describe() for b in offers]:
                return reject("skill availability changed during assistance")
            ranked_result=rank(request,alternatives,lambda path:score_proposal(s,offers,path),llm_count)
            event({"kind":"ASSIST_ARBITRATION","request_id":request["request_id"],**ranked_result})
            if not ranked_result["ranked"]:
                return reject("no completable LLM strategy")
            winner=ranked_result["ranked"][0]
            actions=winner["actions"]
            selected=winner["plan"]
        except (ValueError, KeyError, TypeError):
            return reject("proposed sequence violates live contracts or goal")
        remaining, current = list(actions), selected
        outside = not any(p["actions"] == actions for p in eligible)
        event({"kind":"ASSIST_SELECTED","request_id":request["request_id"],
               "actions":list(actions),"outside_offered_candidates":outside,
               "provider":request["provider"],"rank_cost":selected["rank_cost"],
               "llm_indices":winner["llm_indices"],"diagnostic_indices":winner["diagnostic_indices"],"reference":winner["reference"],"library_ids":winner["library_ids"],
               "arbitration_cost":winner["arbitration_cost"]})
        return [selected]
    def record(row):
        nonlocal count, plans, current, remaining, terminal, attempts, verified, reason, request, replan_pending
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
                # Only the narrowly defined, retained safe grasp failure may
                # trigger one fresh proposal. No unsafe, mismatched successful,
                # non-grasp, stale, or exception outcome can trigger it.
                observed = row.get("observed_after", {})
                can_replan = (
                    not ok and k == "executed" and bool(remaining)
                    and row["action"] == remaining[0]
                    and CATALOG[row["action"]].group == "grasp"
                    and observed.get("safe") is True and observed.get("grasped") is False
                    and state_flags(robot.observe()) == observed
                    and replan_allowed()
                    and provider_name!="library"
                    and len(request_ids) < max_assistance_rounds
                    and count < max_steps and plans < max_plans
                )
                if can_replan:
                    excluded.add(row["action"])
                    replan_pending = {"kind":"ASSIST_REPLAN_REQUIRED",
                        "request_id":request["request_id"],"step":count,
                        "failed_action":row["action"],"observed_after":observed,
                        "excluded_failed_actions":sorted(excluded)}
                    event(replan_pending)
                    reason = "safe failed grasp; replan pending"
                    remaining = []; request = None
                elif not ok or row["action"] != remaining[0] or row.get("predicted_after") != observed:
                    remaining = []; terminal = True; reason = "assisted action failed or state changed"
                else:
                    remaining = remaining[1:]
                current = None
        audit(row)
    result = run_recovery(robot, choose, TaggedExperience(memory, tag), legacy_memory,
                          record, log, max_steps, max_plans)
    event({"kind":"ASSIST_EPISODE_RESULT","request_id":request_ids[-1] if request_ids else None,
           "request_ids":request_ids,"assistance_rounds":len(request_ids),
           "result":result,"assisted_actions":attempts,"assisted_verified":verified,
           "total_actions":count,"reason":reason,"external_help_needed":result!="SUCCESS"})
    return result
