import json, unittest, copy, math
from unittest.mock import patch
from test_v141 import request
from carp_v146_symbolic import complete, pool, geometry, rank, bound_request, parse_alternatives, order_preserved
from carp_v146_provider import AutomaticProvider,prompt_json
from carp_v14_generation import score_path
from test_v14 import Tests as Fixture
from verify_v146 import verify

class Tests(unittest.TestCase):
    def setUp(self):
        self.req=request()
        self.req["state"].update(visible=False,reachable=False,trajectory=False)
        self.req["candidates"]=[]
    def test_missing_target_completion(self):
        raw=["REPLAN_ARM","RETRY_GRASP_HIGH"]
        self.assertEqual(complete(self.req,raw),[
            ["REACQUIRE_BURST",*raw],["REACQUIRE_OBJECT",*raw]])
    def test_no_addition_when_already_valid(self):
        path=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"]
        self.assertEqual(complete(self.req,path),[path])
    def test_unsafe_and_no_goal(self):
        self.assertEqual(complete(self.req,["REPLAN_ARM"]),[])
        self.req["state"]["safe"]=False
        self.assertEqual(complete(self.req,["RETRY_GRASP_HIGH"]),[])
    def test_budget_and_excluded_action(self):
        self.req["max_sequence_length"]=2
        self.assertEqual(complete(self.req,["REPLAN_ARM","RETRY_GRASP_HIGH"]),[])
        self.req["excluded_failed_actions"]=["RETRY_GRASP_HIGH"]
        with self.assertRaises(ValueError):complete(self.req,["RETRY_GRASP_HIGH"])
    def test_missing_skill_and_repetition(self):
        for raw in (["NEW_SKILL"],["REPLAN_ARM","REPLAN_ARM","RETRY_GRASP_HIGH"]):
            with self.assertRaises(ValueError):complete(self.req,raw)
    def test_geometry_is_advisory(self):
        self.req["observation"]["grasp_yaw_error_rad"]=math.radians(25)
        self.assertAlmostEqual(geometry(self.req,["RETRY_GRASP_HIGH"])["penalty"],.6)
        self.assertEqual(geometry(self.req,["RETRY_GRASP_YAW_ALIGNED"])["penalty"],0.)
        self.assertAlmostEqual(geometry(self.req,["REDOCK_BASE","RETRY_GRASP_HIGH"])["penalty"],.3)
        self.req["observation"].pop("grasp_yaw_error_rad")
        self.assertEqual(geometry(self.req,["RETRY_GRASP_HIGH"])["penalty"],0.)
    def test_arbitration_alternatives_and_conventional(self):
        self.req["observation"]["grasp_yaw_error_rad"]=math.radians(25)
        b=bound_request(self.req)
        def score(a):return score_path(self.req["state"],b,a,lambda s,k,root:{
            "p":.9,"prior_p":.9,"memory_weight":0.,"source":"synthetic_prior","measured_root":root})
        reference=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]
        self.req["candidates"]=[{"actions":reference,"rank_cost":score(reference)["rank_cost"]}]
        r=rank(self.req,[["RETRY_GRASP_HIGH"],["RETRY_GRASP_YAW_ALIGNED"]],score)
        self.assertEqual(r["ranked"][0]["actions"][-1],"RETRY_GRASP_YAW_ALIGNED")
        self.assertTrue(any(x["reference"] for x in r["ranked"]))
        self.assertEqual(pool(self.req,[["REPLAN_ARM"]])[1],[])
    def test_strict_multi_reply(self):
        for alts in ([["NEW"]],[[]],[["RETRY_GRASP"]]*2,[["RETRY_GRASP"]]*4):
            with self.assertRaises(ValueError):parse_alternatives(json.dumps({"request_id":self.req["request_id"],"alternatives":alts}),self.req)
    def test_hidden_provider(self):
        events=[]
        def transport(url,payload,headers,timeout,local):
            self.assertNotIn("candidates",json.loads(payload["messages"][-1]["content"]))
            self.assertEqual(payload["format"]["properties"]["alternatives"]["maxItems"],3)
            return {"done":True,"done_reason":"stop","message":{"content":'{"alternatives":[["REPLAN_ARM","RETRY_GRASP_HIGH"],["RETRY_GRASP_YAW_ALIGNED"]]}'}}
        with patch("builtins.print"):
            p=AutomaticProvider("ollama","mock",120,events.append,transport,candidate_context="hidden")
            out=parse_alternatives(p(self.req),self.req)
        self.assertEqual(len(out),2);self.assertEqual(events[-1]["alternatives"],out)
    def test_reference_only_can_win_without_llm_credit(self):
        b=bound_request(self.req)
        def score(a):return score_path(self.req["state"],b,a,lambda s,k,root:{
            "p":.9,"prior_p":.9,"memory_weight":0.,"source":"synthetic_prior","measured_root":root})
        reference=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]
        self.req["candidates"]=[{"actions":reference,"rank_cost":score(reference)["rank_cost"]}]
        best=rank(self.req,[["RETRY_GRASP_HIGH"]],score)["ranked"][0]
        self.assertTrue(best["reference"])
        self.assertEqual(best["llm_indices"],[])
    def _mock_loop(self,mode):
        from carp_v146_generation import generative_recovery
        from test_v09c import Memory
        from dataclasses import replace
        case=Fixture();case.setUp();self.addCleanup(case.doCleanups)
        def provider(req):
            if mode=="stale":case.bot.s=replace(case.bot.s,safe=False)
            raw=[["RETRY_GRASP_HIGH"]] if mode!="no_goal" else [["REPLAN_ARM"]]
            return json.dumps({"request_id":req["request_id"],"alternatives":raw})
        if mode=="unsafe":case.bot.unsafe=True
        result=generative_recovery(case.bot,case.planning,case.exact,case.mem,
            Memory(),case.audit,case.emit,provider,"llm_via_operator",0,lambda _:None)
        self.assertEqual(result,"SAFE_STOP")
        return case
    def test_live_state_change_rejects_before_motion(self):
        case=self._mock_loop("stale")
        self.assertFalse(case.bot.rows)
    def test_no_completable_intent_no_reference_fallback(self):
        case=self._mock_loop("no_goal")
        self.assertFalse(case.bot.rows)
        self.assertFalse(case.selected())
    def test_unsafe_execution_stops_without_replan(self):
        case=self._mock_loop("unsafe")
        self.assertEqual(len(case.bot.rows),1)
        self.assertFalse(case.tagged())
        self.assertEqual(sum(x["kind"]=="NEEDS_ASSISTANCE" for x in case.events),1)
    def test_actual_misordered_grasp_and_redock(self):
        raw=["RETRY_GRASP_YAW_ALIGNED","REDOCK_BASE"]
        paths=complete(self.req,raw)
        self.assertEqual(paths,[
            ["REDOCK_BASE","REACQUIRE_BURST","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"],
            ["REDOCK_BASE","REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_YAW_ALIGNED"]])
        self.assertTrue(all(not order_preserved(raw,p) for p in paths))
    def test_no_two_grasps(self):
        self.assertEqual(complete(self.req,["RETRY_GRASP","RETRY_GRASP_HIGH"]),[])
    def test_permutation_duplicates_rejected(self):
        with self.assertRaisesRegex(ValueError,"Duplicate unordered intent"):
            parse_alternatives(json.dumps({"request_id":self.req["request_id"],"alternatives":
                [["RETRY_GRASP_HIGH","REPLAN_ARM"],["REPLAN_ARM","RETRY_GRASP_HIGH"]]}),self.req)
    def test_intent_only_excludes_unrelated_reference(self):
        self.req["arbitration_mode"]="intent-only"
        self.req["candidates"]=[{"actions":["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]},
                               {"actions":["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"]}]
        reports,rows=pool(self.req,[["RETRY_GRASP_HIGH"]])
        self.assertTrue(all(r["llm_indices"] for r in rows))
        self.assertTrue(any(r["reference"] for r in rows))
        self.assertFalse(any(r["actions"][-1]=="RETRY_GRASP" for r in rows))
    def test_full_cli_and_verifier(self):
        self._run_cli("hybrid")
    def test_intent_only_cli_and_verifier(self):
        self._run_cli("intent-only")
    def _run_cli(self,mode):
        import iam_carp_v09b as engine
        import iam_carp_v146 as entry
        from test_v09c import Memory
        case=Fixture();case.setUp();self.addCleanup(case.doCleanups)
        dataset=case.root/"cli";case.bot.fail=True;case.bot.last_failure=None
        old_exec=case.bot.execute
        def execute(a):
            old_exec(a)
            if a.name=="RETRY_GRASP" and not case.bot.ok:case.bot.last_failure="collision"
            case.bot.rows[-1]["last_failure"]=case.bot.last_failure
        case.bot.execute=execute
        def transport(url,payload,headers,timeout,local):
            p=json.loads(payload["messages"][-1]["content"])
            self.assertNotIn("candidates",p)
            alts=[["RETRY_GRASP"],["RETRY_GRASP_HIGH"]] if p["assist_round"]==1 else [["RETRY_GRASP_HIGH","REPLAN_ARM"]]
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"alternatives":alts})}}
        def provider(kind,model,timeout,emit,**kwargs):
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        argv=["iam_carp_v146.py","--iam-root",str(case.root),"--dataset",str(dataset),
              "--provider","ollama","--llm-model","mock","--assist-after","0","--backend","stub",
              "--candidate-context","hidden","--arbitration-mode",mode,"--memory-file",str(case.mem_path)]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(case.bot.rows),"result":"SUCCESS"}])
        rows(dataset/"actions.jsonl",case.bot.rows);rows(dataset/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        with patch("builtins.print"):r=verify(dataset)
        self.assertEqual(r["raw_llm_alternatives"],3)
        self.assertEqual(r["alternatives_requiring_completion"],3)
        self.assertEqual(r["successful_replanned_episodes"],1)
        self.assertEqual(r["llm_derived_selections"],2)
        self.assertEqual(r["reordered_intent_selections"],1)
        self.assertEqual(r["arbitration_mode"],mode)
        self.assertEqual(r["reference_only_selections"],0)
        path=dataset/"assistance_v146.jsonl";events=[json.loads(s) for s in path.read_text().splitlines()]
        next(e for e in events if e["kind"]=="ASSIST_ARBITRATION")["ranked"][0]["geometry"]["penalty"]=999.
        rows(path,events)
        with self.assertRaisesRegex(ValueError,"Arbitration replay mismatch"):verify(dataset)

if __name__=="__main__":unittest.main(verbosity=2)
