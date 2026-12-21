"""Diagnostic and candidate-free proposal tests. Mocked adapter and API only."""
import copy, json, math, unittest
from unittest.mock import patch
from test_v141 import request
from carp_v144_provider import AutomaticProvider, project_request, prompt_json, prompt_digest
from probe_v142 import run_probe
from verify_v144 import verify
import test_v14

class Tests(unittest.TestCase):
    def setUp(self):
        self.req=request(); self.events=[]
    def test_units_and_skill_mechanisms(self):
        old=copy.deepcopy(self.req)
        p=project_request(self.req)
        self.assertEqual(self.req,old)
        self.assertAlmostEqual(p["observation"]["gripper_object_yaw_mismatch_deg"],-23.945,places=2)
        self.assertEqual(p["observation"]["dock_position_error_mm"],5.425)
        self.assertIsNone(p["observation"]["dock_yaw_error_deg"])
        skills={s[0]:s for s in p["skills"]}
        self.assertIn("same nominal orientation",skills["RETRY_GRASP_HIGH"][-1])
        self.assertIn("object yaw",skills["RETRY_GRASP_YAW_ALIGNED"][-1])
        for full,short in zip(self.req["available_skills"],p["skills"]):
            self.assertEqual(short[:4],[full["name"],full["effective_preconditions"],
                            full["success_effects"],full["symbolic_cost"]])
    def test_second_round_preserves_actual_safe_failure(self):
        self.req.update(assist_round=2,excluded_failed_actions=["RETRY_GRASP"],
                        adapter_last_failure_kind="collision")
        self.req["observation"].update(dock_yaw_error_rad=0.,
                                        grasp_yaw_error_rad=-.28714174106279744)
        self.req["prior_execution"].append({"step":2,"action":"RETRY_GRASP","verified":False,"unsafe":False})
        p=project_request(self.req)
        self.assertEqual(p["safe_failed_actions"],["RETRY_GRASP"])
        self.assertEqual(p["excluded_failed_actions"],["RETRY_GRASP"])
        self.assertEqual(p["adapter_last_failure_kind"],"collision")
        self.assertEqual(p["observation"]["dock_yaw_error_deg"],0.)
        self.assertAlmostEqual(p["observation"]["gripper_object_yaw_mismatch_deg"],-16.451,places=2)
    def test_missing_geometry_not_invented(self):
        self.req["observation"]={}
        p=project_request(self.req)
        self.assertTrue(all(x is None for x in p["observation"].values()))
        self.assertIsNone(p["adapter_last_failure_kind"])
    def test_candidate_free_omits_all_candidate_paths(self):
        p=project_request(self.req,"hidden")
        self.assertNotIn("candidates",p)
        self.assertNotIn("candidate_columns",p)
        self.assertEqual(p["candidate_context"],"hidden")
        self.assertIn("candidates",project_request(self.req,"shown"))
    def test_schema_and_choice_remain_unrestricted_within_live_skills(self):
        def transport(url,payload,headers,timeout,local):
            p=json.loads(payload["messages"][-1]["content"])
            self.assertNotIn("candidates",p)
            self.assertEqual(payload["format"]["properties"]["actions"]["items"]["enum"],
                             [d["name"] for d in self.req["available_skills"]])
            # The prompt never forces yaw selection: another valid choice
            # remains admissible (whether it works is only measured later).
            return {"done":True,"done_reason":"stop","message":{"content":
                    '{"actions":["RETRY_GRASP_HIGH"]}'}}
        p=AutomaticProvider("ollama","mock",120,self.events.append,transport,candidate_context="hidden")
        with patch("builtins.print"):
            out=run_probe(self.req,p)
        self.assertEqual(out["actions"],["RETRY_GRASP_HIGH"])
        self.assertTrue(out["outside_offered_candidates"])
        self.assertFalse(out["motion_executed"])
        self.assertEqual(self.events[-1]["prompt_sha256"],prompt_digest(prompt_json(self.req,"hidden")))
    def test_invalid_output_still_rejected(self):
        def transport(*a):
            return {"done":True,"done_reason":"stop","message":{"content":'{"actions":["NEW_PRIMITIVE"]}'}}
        p=AutomaticProvider("ollama","mock",120,self.events.append,transport,candidate_context="hidden")
        with patch("builtins.print"),self.assertRaisesRegex(ValueError,"unregistered_action"):
            p(self.req)
    def test_full_cli_candidate_free_replan_and_verifier(self):
        import iam_carp_v09b as engine
        import iam_carp_v144 as entry
        from test_v09c import Memory
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        dataset=case.root/"cli"
        case.bot.fail=True
        case.bot.last_failure=None
        old_exec=case.bot.execute
        def execute(a):
            old_exec(a)
            if a.name=="RETRY_GRASP" and not case.bot.ok:
                case.bot.last_failure="collision"
            case.bot.rows[-1]["last_failure"]=case.bot.last_failure
        case.bot.execute=execute
        first=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]
        second=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"]
        def transport(url,payload,headers,timeout,local):
            p=json.loads(payload["messages"][-1]["content"])
            self.assertNotIn("candidates",p)
            actions=first
            if p["assist_round"]==2:
                self.assertEqual(p["adapter_last_failure_kind"],"collision")
                self.assertEqual(p["excluded_failed_actions"],["RETRY_GRASP"])
                actions=second
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"actions":actions})}}
        def provider(kind,model,timeout,emit,**kwargs):
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def plan(s,b):return engine.rank_plans(s,b,case.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(case.bot,plan,case.mem,Memory(),case.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        argv=["iam_carp_v144.py","--iam-root",str(case.root),"--dataset",str(dataset),
              "--provider","ollama","--llm-model","mock","--assist-after","0","--backend","stub",
              "--candidate-context","hidden","--memory-file",str(case.mem_path)]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider), \
             patch("sys.argv",argv),patch("builtins.print"):
            entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp",
              "steps":len(case.bot.rows),"result":"SUCCESS"}])
        rows(dataset/"actions.jsonl",case.bot.rows)
        rows(dataset/"planner_v09b.jsonl",case.logs)
        case.store.retain([])
        with patch("builtins.print"):summary=verify(dataset)
        self.assertEqual(summary["candidate_free_validated_proposals"],2)
        self.assertEqual(summary["candidate_free_proposals_executed"],2)
        self.assertEqual(summary["successful_replanned_episodes"],1)
        self.assertEqual(summary["failed_assisted_outcomes_committed"],1)
        path=dataset/"assistance_v144.jsonl"
        events=[json.loads(s) for s in path.read_text().splitlines()]
        next(e for e in events if e["kind"]=="LLM_CALL_STARTED")["prompt_sha256"]="bad"
        rows(path,events)
        with self.assertRaisesRegex(ValueError,"Diagnostic prompt provenance mismatch"):
            verify(dataset)

if __name__=="__main__":unittest.main(verbosity=2)
