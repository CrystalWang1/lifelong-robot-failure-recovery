"""V1.4.2 structured local responses: mock transport, no live robot or Ollama."""
import copy,json,unittest
from unittest.mock import patch
from carp_v142_provider import AutomaticProvider,response_schema,parse_model_actions,ResponseError
from carp_v14_generation import parse_reply
from verify_v14 import verify
from probe_v142 import run_probe
from test_v141 import request
import test_v14

class Tests(unittest.TestCase):
    def setUp(self):
        self.req=request()
        self.events=[]
    def test_schema_uses_exact_live_skills_and_budget(self):
        self.req["max_sequence_length"]=3
        s=response_schema(self.req)
        self.assertEqual(s["properties"]["actions"]["items"]["enum"],
                         [d["name"] for d in self.req["available_skills"]])
        self.assertEqual(s["properties"]["actions"]["maxItems"],3)
        self.assertFalse(s["additionalProperties"])
        self.assertEqual(s["required"],["actions"])
    def test_correlation_remains_adapter_bound(self):
        canonical,actions=parse_model_actions('{"actions":["RETRY_GRASP"]}',self.req)
        self.assertEqual(parse_reply(canonical,self.req),actions)
        self.assertEqual(json.loads(canonical)["request_id"],self.req["request_id"])
        other=copy.deepcopy(self.req);other["request_id"]="other"
        with self.assertRaises(ValueError):parse_reply(canonical,other)
        # A model-authored ID or other field is not accepted.
        with self.assertRaisesRegex(ResponseError,"unexpected_response_fields"):
            parse_model_actions('{"request_id":"fake","actions":["RETRY_GRASP"]}',self.req)
    def test_distinct_response_diagnostics(self):
        a='RETRY_GRASP'
        cases=[('not json','invalid_json'),('{"actions":[],"actions":[]}','duplicate_json_key'),
          ('{"actions":"RETRY_GRASP"}','actions_not_list'),('{"actions":[3]}','action_not_string'),
          ('{"actions":["NEW_SKILL"]}','unregistered_action'),(json.dumps({"actions":[a,a]}),'duplicate_action'),
          (json.dumps({"actions":[a]*6}),'action_budget_exceeded'),('{"plan":1}','unexpected_response_fields'),
          ('{"actions":[],"code":"x"}','unexpected_response_fields')]
        for raw,reason in cases:
            with self.subTest(reason=reason),self.assertRaisesRegex(ResponseError,reason):
                parse_model_actions(raw,self.req)
    def test_decline_returns_exact_empty_list(self):
        canonical,actions=parse_model_actions('{"actions":[]}',self.req)
        self.assertEqual(actions,[])
        self.assertEqual(parse_reply(canonical,self.req),[])
    def test_live_schema_payload_and_probe_only_debug(self):
        raw='{"actions":["RETRY_GRASP_YAW_ALIGNED"]}'
        debug=[]
        def transport(url,payload,headers,timeout,local):
            self.assertTrue(local)
            self.assertEqual(payload["format"],response_schema(self.req))
            prompt=json.loads(payload["messages"][-1]["content"])
            self.assertNotIn("request_id",prompt)
            self.assertEqual(prompt["max_steps"],5)
            self.assertEqual(payload["options"],{"temperature":0,"num_predict":128})
            self.assertEqual(payload["keep_alive"],"10m")
            return {"done":True,"done_reason":"stop","message":{"role":"assistant","content":raw},
                    "eval_count":12,"load_duration":100}
        provider=AutomaticProvider("ollama","mock",120,self.events.append,transport,debug.append)
        with patch("builtins.print"):
            out=run_probe(self.req,provider)
        self.assertEqual(out["status"],"valid_symbolic_proposal")
        self.assertFalse(out["motion_executed"])
        self.assertEqual(debug[0]["content"],raw)
        self.assertNotIn(raw,json.dumps(self.events))
        self.assertEqual(self.events[-1]["ollama_timing"]["eval_count"],12)
    def test_incomplete_response_never_accepted(self):
        def transport(*a):
            return {"done":True,"done_reason":"length","message":{"content":'{"actions":["RETRY_GRASP"]}'}}
        provider=AutomaticProvider("ollama","mock",120,self.events.append,transport)
        with patch("builtins.print"),self.assertRaisesRegex(ValueError,"incomplete_response"):
            provider(self.req)
        self.assertEqual(self.events[-1]["status"],"rejected")
    def test_invalid_action_never_accepted(self):
        def transport(*a):
            return {"done":True,"done_reason":"stop","message":{"content":'{"actions":["INVALID"]}'}}
        provider=AutomaticProvider("ollama","mock",120,self.events.append,transport)
        with patch("builtins.print"),self.assertRaisesRegex(ValueError,"unregistered_action"):
            provider(self.req)
        self.assertEqual(self.events[-1]["reason"],"unregistered_action")
    def test_timeout_still_unavailable(self):
        def transport(*a):raise TimeoutError("private")
        provider=AutomaticProvider("ollama","mock",120,self.events.append,transport)
        with patch("builtins.print"),self.assertRaises(ValueError):provider(self.req)
        self.assertEqual(self.events[-1]["status"],"unavailable")
        self.assertNotIn("private",json.dumps(self.events))
    def test_symbolically_infeasible_sequence_still_rejected(self):
        def provide(req):
            return parse_model_actions('{"actions":["REACQUIRE_OBJECT","RETRY_GRASP"]}',req)[0]
        with self.assertRaisesRegex(ValueError,"precondition failed"):
            run_probe(self.req,provide)
    def test_full_original_coordinator_and_audit(self):
        case=test_v14.Tests();case.setUp();self.addCleanup(case.doCleanups)
        def transport(url,payload,headers,timeout,local):
            self.assertTrue(local)
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps(
                {"actions":test_v14.REFRESH_PLAN})}}
        provider=AutomaticProvider("ollama","mock",120,case.emit,transport)
        self.assertEqual(case.run_case(provider,"ollama",coordinated=True),"SUCCESS")
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(case.root/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(case.root/"episode_outcomes_v07c.jsonl",[case.outcome])
        rows(case.root/"actions.jsonl",case.bot.rows)
        rows(case.root/"planner_v09b.jsonl",case.logs)
        rows(case.root/"assistance_v14.jsonl",case.events)
        (case.root/"release_v14.json").write_text(json.dumps({"version":"1.4",
            "provider_profile":"structured_v142","memory_file":str(case.mem_path),
            "provider":"ollama","llm_model":"mock"}))
        case.store.retain([])
        with patch("builtins.print"):summary=verify(case.root)
        self.assertEqual(summary["outside_offered_episode_success"],1)
        self.assertEqual(summary["verified_assisted_actions"],3)

if __name__=="__main__":unittest.main(verbosity=2)
