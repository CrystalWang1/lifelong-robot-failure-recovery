"""Compact transport regression tests; no live LLM or physics required."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from carp_v141_provider import AutomaticProvider,compact_request,ollama_timing
from carp_v09a_registry import CATALOG, BoundSkill
from carp_v14_generation import parse_reply
from verify_v14 import verify
import test_v14

def request():
    skills=[BoundSkill(c,c.preconditions).describe() for c in CATALOG.values()]
    return {
        "request_id":"0123456789abcdef0123456789abcdef",
        "task_goal":"verified target grasp and lift; continue only after verification",
        "reason":"assistance_reserve","provider":"ollama",
        "state":{"visible":True,"reachable":True,"trajectory":True,"grasped":False,
                 "viewpoint":False,"safe":True},
        "observation":{"initial_failure":"grasp","grasp_yaw_error_rad":-.417923285,
                       "state_visible":True,"dock_error_m":.005424615},
        "prior_execution":[{"step":1,"action":"REACQUIRE_OBJECT","verified":True,"unsafe":False}],
        "remaining_hard_steps":8,"remaining_hard_plans":5,"max_sequence_length":5,
        "available_skills":skills,
        "candidates":[{"candidate":1,"actions":["RETRY_GRASP_YAW_ALIGNED"],"rank_cost":.5537555194,
                       "root_adjusted_p":.6745189428,"root_prior_p":.6745189428}],
    }

class Tests(unittest.TestCase):
    def setUp(self):
        self.req=request()
        self.events=[]
    def test_projection_is_lossless_for_contracts_and_nonmutating(self):
        original=copy.deepcopy(self.req)
        proj=compact_request(self.req)
        self.assertEqual(self.req,original)
        self.assertEqual(proj["state"],self.req["state"])
        for full,short in zip(self.req["available_skills"],proj["skills"]):
            self.assertEqual(short[:4],[full["name"],full["effective_preconditions"],
                                      full["success_effects"],full["symbolic_cost"]])
        self.assertEqual(proj["history"][0],["REACQUIRE_OBJECT",True,False])
        self.assertLess(len(json.dumps(proj)),.65*len(json.dumps(self.req)))
    def test_ollama_payload_and_timings(self):
        def transport(url,payload,headers,timeout,local):
            self.assertTrue(local)
            self.assertEqual(url,"http://127.0.0.1:11434/api/chat")
            self.assertEqual(payload["keep_alive"],"10m")
            self.assertEqual(payload["options"]["num_predict"],128)
            self.assertEqual(json.loads(payload["messages"][-1]["content"]),compact_request(self.req))
            return {"done":True,"done_reason":"stop","load_duration":123,"prompt_eval_count":432,
                    "eval_count":70,"message":{"content":json.dumps({
                        "request_id":self.req["request_id"],"actions":["RETRY_GRASP_YAW_ALIGNED"]})}}
        p=AutomaticProvider("ollama","mock",120,self.events.append,transport)
        with patch("builtins.print"):
            self.assertEqual(parse_reply(p(self.req),self.req),["RETRY_GRASP_YAW_ALIGNED"])
        self.assertEqual(self.events[-1]["status"],"parsed")
        self.assertEqual(self.events[-1]["ollama_timing"],
                         {"load_duration":123,"prompt_eval_count":432,"eval_count":70})
        self.assertLess(self.events[-1]["compact_request_chars"],self.events[-1]["full_request_chars"])
    def test_timeout_has_no_accepted_reply(self):
        def transport(*_):raise TimeoutError("secret")
        p=AutomaticProvider("ollama","mock",120,self.events.append,transport)
        with patch("builtins.print"),self.assertRaises(ValueError):p(self.req)
        self.assertEqual(self.events[-1]["status"],"unavailable")
        self.assertNotIn("secret",json.dumps(self.events))
    def test_incomplete_or_unregistered_proposal_still_rejected(self):
        for content,reason in [
            ({"request_id":self.req["request_id"],"actions":["NEW_SKILL"]},"stop"),
            ({"request_id":self.req["request_id"],"actions":["RETRY_GRASP"]},"length")]:
            def transport(*_):
                return {"done":True,"done_reason":reason,"message":{"content":json.dumps(content)}}
            p=AutomaticProvider("ollama","mock",120,self.events.append,transport)
            with patch("builtins.print"),self.assertRaises(ValueError):p(self.req)
            self.assertEqual(self.events[-1]["status"],"rejected")
    def test_timing_rejects_bad_fields(self):
        self.assertEqual(ollama_timing({"load_duration":2,"eval_count":-1,
                         "eval_duration":True,"prompt_eval_count":"bad","message":"private"}),
                         {"load_duration":2})
    def test_end_to_end_existing_coordinator_and_audit(self):
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        def transport(url,payload,headers,timeout,local):
            req=json.loads(payload["messages"][-1]["content"])
            self.assertIn("skills",req)
            self.assertNotIn("available_skills",req)
            return {"done":True,"done_reason":"stop",
              "prompt_eval_count":420,"eval_count":48,"message":{"content":json.dumps(
                  {"request_id":req["request_id"],"actions":test_v14.REFRESH_PLAN})}}
        p=AutomaticProvider("ollama","mock",120,case.emit,transport)
        self.assertEqual(case.run_case(p,"ollama",coordinated=True),"SUCCESS")
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(case.root/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(case.root/"episode_outcomes_v07c.jsonl",[case.outcome])
        rows(case.root/"actions.jsonl",case.bot.rows)
        rows(case.root/"planner_v09b.jsonl",case.logs)
        rows(case.root/"assistance_v14.jsonl",case.events)
        (case.root/"release_v14.json").write_text(json.dumps({"version":"1.4",
              "provider_profile":"compact_v141","memory_file":str(case.mem_path),
              "provider":"ollama","llm_model":"mock"}))
        case.store.retain([])
        with patch("builtins.print"):summary=verify(case.root)
        self.assertEqual(summary["outside_offered_episode_success"],1)
        self.assertEqual(summary["verified_assisted_actions"],3)
    def test_openai_mock_unchanged_wire_validation(self):
        def transport(url,payload,headers,timeout,local):
            self.assertFalse(local)
            self.assertEqual(headers["Authorization"],"Bearer mock-key")
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(
                    {"request_id":self.req["request_id"],"actions":["RETRY_GRASP"]})}}]}
        with patch.dict("os.environ",{"OPENAI_API_KEY":"mock-key"}),patch("builtins.print"):
            p=AutomaticProvider("openai","mock",120,self.events.append,transport)
            self.assertEqual(parse_reply(p(self.req),self.req),["RETRY_GRASP"])
        self.assertNotIn("mock-key",json.dumps(self.events))

    def test_read_only_probe_checks_contracts_and_novelty(self):
        from probe_v141 import run_probe
        def provide(req):
            return json.dumps({"request_id":req["request_id"],"actions":test_v14.REFRESH_PLAN})
        result=run_probe(self.req,provide)
        self.assertEqual(result["status"],"valid_symbolic_proposal")
        self.assertTrue(result["outside_offered_candidates"])
        self.assertFalse(result["motion_executed"])
        altered=copy.deepcopy(self.req)
        altered["available_skills"][0]["success_effects"]={"grasped":True}
        with self.assertRaises(ValueError):run_probe(altered,provide)

if __name__=="__main__":unittest.main(verbosity=2)
