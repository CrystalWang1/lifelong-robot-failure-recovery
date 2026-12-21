"""V1.3: bounded automated or operator-mediated assistance for the unchanged V09B loop.
Simulation demonstration only. Select a live registry-generated plan by ID.
Never execute external text, change guards, extend hard budgets or reset a stop.
"""
import json
from uuid import uuid4
from carp_v09a_registry import state_flags
from carp_v09b_planner import run_recovery

def parse_reply(reply,request):
    if not isinstance(reply,str) or len(reply)>2048:
        raise ValueError("Expected a short JSON response")
    def unique(pairs):
        obj={}
        for key,value in pairs:
            if key in obj:raise ValueError("Duplicate response key")
            obj[key]=value
        return obj
    obj=json.loads(reply,object_pairs_hook=unique)
    if not isinstance(obj,dict) or set(obj)!={"request_id","candidate"}:
        raise ValueError("Response must contain exactly request_id and candidate")
    if obj["request_id"]!=request["request_id"]:
        raise ValueError("Response is for a different request")
    n=obj["candidate"]
    if type(n) is not int or not 0<=n<=len(request["candidates"]):
        raise ValueError("Candidate not offered")
    return n # 0 explicitly declines

class TaggedExperience:
    """Preserve ordinary measured-context learning, tag assisted actions only."""
    def __init__(self,base,tag):
        self.base=base;self.tag=tag
    def prepare(self,s,a):
        r=self.base.prepare(s,a)
        fields=self.tag()
        if fields:
            if a.name!=fields["assisted_action"]:
                raise ValueError("Assisted selected action differs from executed action")
            r={**r,**fields}
        return r
    def retain(self,r,ok):
        self.base.retain(r,ok)

def assisted_recovery(robot,planning,memory,legacy_memory,audit,emit,provider,
                      provider_name,assist_after=5,log=print,max_steps=10,max_plans=6):
    """A soft autonomous budget reserves the rest of the original hard budget.
    One request, one returned plan, revalidate its suffix before each action.
    No feasible candidate or unsuccessful assisted action -> stop/escalate.
    """
    if provider_name not in ("off","none","human","llm_via_operator","ollama","openai"):
        raise ValueError("Unsupported assistance provider")
    if not 0<=assist_after<max_steps or not 1<=max_plans<=6 or max_steps>10:
        raise ValueError("Soft threshold must be within existing hard budgets")
    count=0;plans=0;request=None;remaining=[];current=None;history=[];terminal=False
    assisted_attempts=0;assisted_verified=0;decline_reason=None
    def request_log(row):
        emit(row);log("[V13 ASSIST] "+json.dumps(row,allow_nan=False))
    def selection_tag():
        if current is None:return {}
        return {"assistance_request_id":request["request_id"],
                "assistance_source":provider_name,
                "assisted_action":current["actions"][0],"assisted_step":count+1}
    def choose(s,offers):
        nonlocal request,remaining,current,terminal,decline_reason
        current=None
        if terminal:return []
        # The unmodified planner ranks only live registry-generated paths.
        ranked=planning(s,offers)
        if provider_name=="off":return ranked
        if request is not None:
            if not remaining:
                terminal=True;decline_reason="assisted suffix exhausted without verified goal";return []
            match=next((p for p in ranked if p["actions"]==remaining),None)
            if match is None:
                terminal=True;decline_reason="assisted suffix no longer offered";return []
            current=match
            # Keep original rank_cost. Return this single admissible candidate,
            # rather than pretending its ML score outranks other candidates.
            return [match]
        if ranked and count<assist_after and plans<max_plans-1:
            return ranked
        eligible=[p for p in ranked if 1<=len(p["actions"])<=max_steps-count]
        reason=("no_supported_candidate" if not ranked else
                "assistance_reserve" if count>=assist_after else "plan_budget_reserve")
        observation=memory.observe(s) if hasattr(memory,"observe") else {}
        request={"request_id":uuid4().hex,"reason":reason,
                 "task_goal":"verified target grasp and lift; continue ordinary mission only after verification",
                 "cell":getattr(robot,"cid",None),"state":state_flags(s),
                 "observation":observation,
                 "prior_execution":list(history),"executed_steps":count,
                 "remaining_hard_steps":max_steps-count,"remaining_hard_plans":max_plans-plans,
                 "provider":provider_name,
                 "candidates":[{"candidate":i,"actions":p["actions"],"rank_cost":p["rank_cost"],
                                "root_prior_p":p["steps"][0]["prior_p"],
                                "root_adjusted_p":p["steps"][0]["p"]}
                               for i,p in enumerate(eligible,1)],
                 "reply_format":{"request_id":"copy the request_id exactly",
                                 "candidate":"integer from candidates; 0 to decline"},
                 "instruction":"Recommend one listed plan only using the observed context. No new actions, code, coordinates or safety overrides. Choose 0 if none is appropriate."}
        request_log({"kind":"NEEDS_ASSISTANCE","request":request})
        if not eligible or provider is None or plans>=max_plans:
            terminal=True;decline_reason="no feasible bounded assistance or no live provider";return []
        try:
            n=parse_reply(provider(request),request)
        except (ValueError,TypeError,EOFError,TimeoutError) as exc:
            terminal=True;decline_reason=f"invalid or unavailable reply: {type(exc).__name__}"
            request_log({"kind":"ASSIST_REJECTED","request_id":request["request_id"],"reason":decline_reason})
            return []
        if n==0:
            terminal=True;decline_reason="provider declined"
            request_log({"kind":"ASSIST_DECLINED","request_id":request["request_id"]})
            return []
        selected=eligible[n-1]
        remaining=list(selected["actions"])
        current=selected
        request_log({"kind":"ASSIST_SELECTED","request_id":request["request_id"],
                     "candidate":n,"actions":remaining.copy(),"provider":provider_name,
                     "rank_cost":selected["rank_cost"]})
        return [selected]
    def record(row):
        nonlocal count,plans,remaining,current,terminal,assisted_attempts,assisted_verified,decline_reason
        k=row["kind"]
        if k=="plan":
            plans=row["plan_count"]
        if k in ("executed","unsafe_after"):
            count=row["step"]
            ok=bool(row.get("verified",False)) and k=="executed"
            history.append({"step":count,"action":row["action"],"verified":ok,"unsafe":k=="unsafe_after"})
            if current is not None:
                assisted_attempts+=1;assisted_verified+=int(ok)
                request_log({"kind":"ASSIST_ACTION_RESULT","request_id":request["request_id"],
                             "step":count,"action":row["action"],"verified":ok,
                             "safe_after":k=="executed","retained_outcome":k=="executed"})
                if (not ok or row["action"]!=remaining[0] or
                    row.get("predicted_after")!=row.get("observed_after")):
                    remaining=[];terminal=True;decline_reason="assisted action failed or state changed"
                else:remaining=remaining[1:]
                current=None
        # In assisted plans the existing candidate validator sees one actual
        # feasible plan with its original score. Separate assistance receipts
        # preserve the complete original candidate list and selection provenance.
        audit(row)
    result=run_recovery(robot,choose,TaggedExperience(memory,selection_tag),legacy_memory,
                        record,log,max_steps,max_plans)
    request_log({"kind":"ASSIST_EPISODE_RESULT","request_id":request["request_id"] if request else None,
                 "result":result,"assisted_actions":assisted_attempts,"assisted_verified":assisted_verified,
                 "total_actions":count,"reason":decline_reason,
                 "external_help_needed":result!="SUCCESS"})
    return result
