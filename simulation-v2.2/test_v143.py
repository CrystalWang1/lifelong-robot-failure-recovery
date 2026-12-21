"""Actual V09B loop and V11B coordinator with mock adapter/API; no hardware."""
import json, unittest
from dataclasses import replace
from unittest.mock import patch
import test_v14
from test_v14 import reply
from carp_v143_generation import generative_recovery
from carp_v142_provider import AutomaticProvider
from verify_v143 import verify

FIRST=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]
SECOND=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"]
F=test_v14.Tests

class Tests(unittest.TestCase):
    setUp=F.setUp
    scorer=staticmethod(F.scorer)
    planning=F.planning
    exact=F.exact
    emit=F.emit
    audit=F.audit
    selected=F.selected
    tagged=F.tagged

    def run_case(self, provider, name="llm_via_operator", max_steps=10, rounds=2, coordinated=False):
        def adaptive(*args,**kwargs):
            return generative_recovery(*args,**kwargs,max_assistance_rounds=rounds)
        with patch.object(test_v14,"generative_recovery",adaptive):
            return F.run_case(self,provider,name,0,coordinated,max_steps)

    def requests(self):
        return [r["request"] for r in self.events if r["kind"]=="NEEDS_ASSISTANCE"]
    def replan(self,req):
        return reply(req,FIRST if req["assist_round"]==1 else SECOND)
    def test_safe_failure_replanned(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(self.replan,coordinated=True),"SUCCESS")
        r1,r2=self.requests()
        self.assertEqual(r2["previous_request_id"],r1["request_id"])
        self.assertEqual(r2["excluded_failed_actions"],["RETRY_GRASP"])
        self.assertNotIn("RETRY_GRASP",[x["name"] for x in r2["available_skills"]])
        self.assertEqual(r2["prior_execution"][-1],{"step":3,"action":"RETRY_GRASP","verified":False,"unsafe":False})
        self.assertEqual(r2["remaining_hard_steps"],7)
        self.assertEqual([r["action"] for r in self.bot.rows],FIRST+SECOND)
        self.assertEqual([r["success"] for r in self.tagged()],[1,1,0,1,1,1])
        self.assertEqual([r["mode"] for r in self.logs if r["kind"]=="plan"],["PLAN","KEEP","KEEP","REPLAN","KEEP","KEEP"])
    def test_one_round_control(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(self.replan,rounds=1),"SAFE_STOP")
        self.assertEqual(len(self.requests()),1)
    def test_first_round_success(self):
        self.assertEqual(self.run_case(self.replan),"SUCCESS")
        self.assertEqual(len(self.requests()),1)
    def test_repeat_failed_grasp_rejected_even_if_adapter_offers(self):
        initial=self.bot.available_skills
        # Mock an adapter that still offers the failed skill; V143 independently excludes it.
        def offers():
            saved=self.bot.failed
            self.bot.failed=False
            try:return initial()
            finally:self.bot.failed=saved
        self.bot.available_skills=offers
        self.bot.fail=True
        self.assertEqual(self.run_case(lambda r:reply(r,FIRST)),"SAFE_STOP")
        self.assertEqual(len(self.requests()),2)
        self.assertEqual(len(self.bot.rows),3)
        self.assertEqual(len(self.selected()),1)
    def test_unsafe_never_replans(self):
        self.bot.unsafe=True
        self.assertEqual(self.run_case(self.replan),"SAFE_STOP")
        self.assertEqual(len(self.requests()),1)
        self.assertFalse(self.tagged())
    def test_non_grasp_failure_never_replans(self):
        original=self.bot.execute
        def fail(a):
            original(a)
            self.bot.ok=False
            self.bot.rows[-1]["verified"]=False
        self.bot.execute=fail
        self.assertEqual(self.run_case(self.replan),"SAFE_STOP")
        self.assertEqual(len(self.requests()),1)
        self.assertEqual(len(self.bot.rows),1)
    def test_second_failure_stops(self):
        self.bot.fail=True
        original=self.bot.execute
        def fail(a):
            original(a)
            if a.name=="RETRY_GRASP_HIGH":
                self.bot.ok=False
                self.bot.s=replace(self.bot.s,grasped=False)
                self.bot.rows[-1]["verified"]=False
                self.bot.rows[-1]["after"]["grasped"]=False
        self.bot.execute=fail
        self.assertEqual(self.run_case(self.replan),"SAFE_STOP")
        self.assertEqual(len(self.requests()),2)
        self.assertEqual(len(self.bot.rows),6)
        self.assertEqual(sum(not r["success"] for r in self.tagged()),2)
    def test_budget_exhaustion_stops(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(self.replan,max_steps=3),"SAFE_STOP")
        self.assertEqual(len(self.requests()),1)
    def test_second_proposal_stale_state(self):
        self.bot.fail=True
        def provider(r):
            if r["assist_round"]==2:self.bot.s=replace(self.bot.s,safe=False)
            return self.replan(r)
        self.assertEqual(self.run_case(provider),"SAFE_STOP")
        self.assertEqual(len(self.selected()),1)
        self.assertEqual(len(self.bot.rows),3)
    def test_native_control_not_released_no_replan(self):
        self.bot.fail=True
        original=self.bot.execute
        def busy(a):
            original(a)
            if a.name=="RETRY_GRASP":
                self.bot.backend.servo=object()
        self.bot.execute=busy
        self.assertEqual(self.run_case(self.replan,coordinated=True),"SAFE_STOP")
        self.assertEqual(len(self.requests()),1)
        self.assertEqual(len(self.bot.rows),3)
    def test_native_control_changes_during_second_proposal(self):
        self.bot.fail=True
        def provider(r):
            if r["assist_round"]==2:self.bot.backend.servo=object()
            return self.replan(r)
        self.assertEqual(self.run_case(provider,coordinated=True),"SAFE_STOP")
        self.assertEqual(len(self.selected()),1)
        self.assertEqual(len(self.bot.rows),3)
    def test_second_proposal_declined(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(lambda r:reply(r,FIRST if r["assist_round"]==1 else [])),"SAFE_STOP")
        self.assertEqual(len(self.requests()),2)
        self.assertEqual(len(self.bot.rows),3)
    def test_entrypoint_captures_scorer(self):
        import iam_carp_v09b as engine
        import iam_carp_v143 as entry
        old_rank,old_run=engine.rank_plans,engine.run_recovery
        dataset=self.root/"cli"
        self.bot.fail=True
        def main():
            def plan(s,b):
                return engine.rank_plans(s,b,self.scorer,max_depth=5,limit=5)
            from test_v09c import Memory
            result=engine.run_recovery(self.bot,plan,self.mem,Memory(),self.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        def transport_provider(kind,model,timeout,emit):
            return self.replan
        argv=["iam_carp_v143.py","--iam-root",str(self.root),"--dataset",str(dataset),
              "--provider","ollama","--llm-model","mock","--assist-after","0","--backend","stub"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",transport_provider), \
             patch("sys.argv",argv),patch("builtins.print"):
            entry.main()
        self.assertIs(engine.rank_plans,old_rank);self.assertIs(engine.run_recovery,old_run)
        events=[json.loads(line) for line in (dataset/"assistance_v143.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["kind"]=="ASSIST_SELECTED" for e in events),2)
        self.assertEqual(len(self.tagged()),6)
    def test_full_structured_provider_and_audit(self):
        self.bot.fail=True
        def transport(url,payload,headers,timeout,local):
            req=json.loads(payload["messages"][-1]["content"])
            actions=SECOND if req["reason"]=="safe_failed_grasp_replan" else FIRST
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"actions":actions})}}
        p=AutomaticProvider("ollama","mock-local",5,self.emit,transport)
        with patch("builtins.print"):
            self.assertEqual(self.run_case(p,"ollama",coordinated=True),"SUCCESS")
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(self.root/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(self.root/"episode_outcomes_v07c.jsonl",[self.outcome])
        rows(self.root/"actions.jsonl",self.bot.rows)
        rows(self.root/"planner_v09b.jsonl",self.logs)
        rows(self.root/"assistance_v143.jsonl",self.events)
        (self.root/"release_v143.json").write_text(json.dumps({"version":"1.4.3",
            "max_assistance_rounds":2,"memory_file":str(self.mem_path),
            "provider":"ollama","llm_model":"mock-local"}))
        self.store.retain([])
        with patch("builtins.print"):summary=verify(self.root)
        self.assertEqual(summary["assisted_replan_requests"],1)
        self.assertEqual(summary["safe_failed_grasp_replan_triggers"],1)
        self.assertEqual(summary["successful_replanned_episodes"],1)
        self.assertEqual(summary["failed_assisted_outcomes_committed"],1)
        self.assertEqual(summary["verified_assisted_actions"],5)
        self.assertEqual(summary["llm_status_counts"],{"parsed":2})
        self.assertEqual(summary["coordinator"]["RESUME_MISSION"],1)
        # Tampering with the second-round relation must fail the verifier.
        self.requests()[1]["previous_request_id"]="wrong"
        rows(self.root/"assistance_v143.jsonl",self.events)
        with self.assertRaisesRegex(ValueError,"Incorrect request linkage"):
            verify(self.root)

if __name__=="__main__":unittest.main(verbosity=2)
