"""Actual V09B symbolic loop and action memory with mock robot, no robot motion."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict,replace
from carp_v13_assistance import assisted_recovery,parse_reply
from carp_v09b_planner import rank_plans
from carp_v08b_memory import StrategyMemory,SCALES
from iam_carp_v09b import LocalExperience
from carp_v09a_registry import CATALOG
from test_v09c import Robot,Memory
from summarize_v09c import audit_dynamic
from iam_carp_v11b import coordinated_recovery
from carp_v11b_interface import CoordinationInterface
from verify_v13 import verify
from carp_v13_provider import AutomaticProvider
from unittest.mock import patch

def reply(req,n):return json.dumps({"request_id":req["request_id"],"candidate":n})
def chooser(name):
    return lambda req:reply(req,next(c["candidate"] for c in req["candidates"] if c["actions"][-1]==name))

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
        self.path=Path(self.t.name)/"memory.json"
        self.store=StrategyMemory(self.path,{"family":"yaw","mock":True},True)
        self.bot=Robot();self.bot.cid=3;self.bot.episode="e";self.bot.backend=SimpleNamespace(t=1.)
        self.bot.initial_failure="grasp";self.bot.v09_geometry=lambda r:{k:.1 for k in SCALES}
        self.obs=lambda s,g,f:{**g,"initial_failure":f,**{"state_"+k:v for k,v in asdict(s).items()}}
        self.mem=LocalExperience(self.store,"yaw",self.bot,self.obs)
        self.events=[];self.log=[]
    def run_case(self,provider,name="llm_via_operator",after=2):
        def score(s,a,root):
            p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
            return dict(p=p,prior_p=p,memory_weight=0.,source="empirical_local" if root else "synthetic_prior",measured_root=root)
        r=assisted_recovery(self.bot,lambda s,b:rank_plans(s,b,score),
            self.mem,Memory(),lambda row:self.log.append({"episode":"e","cell":3,**row}),
            self.events.append,provider,name,after,lambda _:None)
        out=[{"episode":"e","cell":3,"steps":len(self.bot.rows),"result":r}]
        audit_dynamic(self.log,self.bot.rows,out)
        return r
    def tagged(self):return [r for r in self.store.records if "assistance_request_id" in r]
    def test_verified_alternative_reopens_and_adjusts_probability(self):
        r=self.run_case(chooser("RETRY_GRASP_HIGH"))
        self.assertEqual(r,"SUCCESS");self.assertEqual(len(self.bot.rows),3)
        self.assertEqual(self.bot.rows[-1]["action"],"RETRY_GRASP_HIGH")
        rec=self.tagged()[0]
        self.assertEqual(rec["strategy"],CATALOG["RETRY_GRASP_HIGH"].identity)
        self.assertEqual(rec["success"],1);self.assertEqual(rec["assisted_step"],3)
        self.store.retain([]) # same commit mechanism as V09B after completed trial
        reopened=StrategyMemory(self.path,{"family":"yaw","mock":True},True)
        est=reopened.estimate("yaw",rec["strategy"],rec["observation"],.4,0.)
        self.assertGreater(est["p"],.4);self.assertGreater(est["weight"],0)
        self.assertEqual(len(reopened.records),3)
    def test_failed_action_is_not_success(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(chooser("RETRY_GRASP")),"SAFE_STOP")
        self.assertEqual(len(self.tagged()),1);self.assertEqual(self.tagged()[0]["success"],0)
    def test_unsafe_assisted_action_not_retained(self):
        def provider(req):
            self.bot.unsafe=True
            return chooser("RETRY_GRASP")(req)
        self.assertEqual(self.run_case(provider),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_invalid_candidate_refuses(self):
        self.assertEqual(self.run_case(lambda req:reply(req,99)),"SAFE_STOP")
        self.assertEqual(len(self.bot.rows),2);self.assertFalse(self.tagged())
    def test_decline(self):
        self.assertEqual(self.run_case(lambda req:reply(req,0)),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_stale_reply(self):
        self.assertEqual(self.run_case(lambda req:json.dumps({"request_id":"old","candidate":1})),"SAFE_STOP")
        self.assertEqual(len(self.bot.rows),2);self.assertFalse(self.tagged())
    def test_no_provider(self):
        self.assertEqual(self.run_case(None,"none"),"SAFE_STOP")
        self.assertTrue(any(r["kind"]=="NEEDS_ASSISTANCE" for r in self.events));self.assertFalse(self.tagged())
    def test_off(self):
        self.assertEqual(self.run_case(None,"off"),"SUCCESS")
        self.assertFalse(any(r["kind"]=="NEEDS_ASSISTANCE" for r in self.events));self.assertFalse(self.tagged())
    def test_assisted_multistep(self):
        self.assertEqual(self.run_case(chooser("RETRY_GRASP_HIGH"),after=0),"SUCCESS")
        self.assertEqual(len(self.tagged()),3)
        self.assertEqual(len({r["assistance_request_id"] for r in self.tagged()}),1)
    def test_state_changed_while_waiting(self):
        def provider(req):
            self.bot.s=replace(self.bot.s,safe=False)
            return reply(req,1)
        self.assertEqual(self.run_case(provider),"SAFE_STOP")
        self.assertEqual(len(self.bot.rows),2);self.assertFalse(self.tagged())
    def test_full_coordinator_and_committed_memory_audit(self):
        from unittest.mock import patch
        root=Path(self.t.name);self.bot.backend.servo=None
        def score(s,a,root):
            p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
            return dict(p=p,prior_p=p,memory_weight=0.,source="empirical_local" if root else "synthetic_prior",measured_root=root)
        def emit(row):
            self.events.append({"episode":"e","cell":3,**row})
        def transport(url,payload,headers,timeout,local):
            self.assertTrue(local)
            req=json.loads(payload["messages"][-1]["content"])
            return {"done":True,"done_reason":"stop","message":{"content":chooser("RETRY_GRASP_HIGH")(req)}}
        auto=AutomaticProvider("ollama","mock-local",5,emit,transport)
        def run(leased,planning,memory,legacy_memory,audit,log,max_steps,max_plans):
            return assisted_recovery(leased,planning,memory,legacy_memory,audit,emit,
                auto,"ollama",2,log,max_steps,max_plans)
        with patch("builtins.print"):
            result=coordinated_recovery(run,CoordinationInterface(("iam_sim",)),root,self.bot,
                lambda s,b:rank_plans(s,b,score),self.mem,Memory(),
                lambda e:self.log.append({"episode":"e","cell":3,**e}),lambda _:None)
        require_result="SUCCESS"
        self.assertEqual(result,require_result)
        outcome={"episode":"e","cell":3,"initial_failure":"grasp","result":result,"steps":len(self.bot.rows)}
        def rows(p,rr):p.write_text("".join(json.dumps(x)+"\n" for x in rr),encoding="utf-8")
        rows(root/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(root/"episode_outcomes_v07c.jsonl",[outcome])
        rows(root/"actions.jsonl",self.bot.rows);rows(root/"planner_v09b.jsonl",self.log)
        rows(root/"assistance_v13.jsonl",self.events)
        (root/"release_v13.json").write_text(json.dumps({"version":"1.3","memory_file":str(self.path),"provider":"ollama","llm_model":"mock-local"}),encoding="utf-8")
        self.store.retain([])
        with patch("builtins.print"):summary=verify(root)
        self.assertEqual(summary["llm_calls"],1)
        self.assertEqual(summary["llm_status_counts"],{"accepted":1})
        self.assertEqual(summary["assisted_outcomes_committed"],1)
        self.assertEqual(summary["successful_assisted_outcomes_committed"],1)
        self.assertEqual(summary["coordinator"]["RESUME_MISSION"],1)
        # A fabricated label must fail the audit.
        d=json.loads(self.path.read_text())
        next(r for r in d["records"] if "assistance_request_id" in r)["success"]=0
        self.path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Stored outcome differs"):verify(root)
    def test_response_schema(self):
        req={"request_id":"x","candidates":[{}]}
        for x in ('{"request_id":"x","candidate":true}','{"request_id":"x","candidate":1,"code":"motion"}','not json'):
            with self.assertRaises(ValueError):parse_reply(x,req)

    def test_automatic_invalid_and_network_fail_closed(self):
        for failure in ("invalid","timeout"):
            with self.subTest(failure=failure):
                self.bot=Robot();self.bot.cid=3;self.bot.episode="e"
                self.bot.backend=SimpleNamespace(t=1.)
                self.bot.initial_failure="grasp";self.bot.v09_geometry=lambda r:{k:.1 for k in SCALES}
                self.mem=LocalExperience(self.store,"yaw",self.bot,self.obs)
                self.events=[];self.log=[]
                def transport(url,payload,headers,timeout,local):
                    req=json.loads(payload["messages"][-1]["content"])
                    if failure=="timeout":raise TimeoutError("network secret")
                    return {"done":True,"message":{"content":reply(req,999)}}
                provider=AutomaticProvider("ollama","mock",1,self.events.append,transport)
                self.assertEqual(self.run_case(provider,"ollama"),"SAFE_STOP")
                self.assertEqual(len(self.bot.rows),2)
                self.assertFalse(self.tagged())
                self.assertEqual([r["status"] for r in self.events if r["kind"]=="LLM_CALL_RESULT"],
                                 ["rejected" if failure=="invalid" else "unavailable"])
                self.assertNotIn("network secret",json.dumps(self.events))
    def test_openai_format_and_selection(self):
        request={"request_id":"x","candidates":[{"actions":["RETRY_GRASP"]}]}
        def transport(url,payload,headers,timeout,local):
            self.assertEqual(url,"https://api.openai.com/v1/chat/completions")
            self.assertEqual(headers["Authorization"],"Bearer test-key")
            self.assertFalse(local)
            self.assertEqual(payload["response_format"],{"type":"json_object"})
            return {"choices":[{"finish_reason":"stop","message":{"content":reply(request,1)}}]}
        with patch.dict("os.environ",{"OPENAI_API_KEY":"test-key"}):
            provider=AutomaticProvider("openai","mock-cloud",5,self.events.append,transport)
            self.assertEqual(parse_reply(provider(request),request),1)
        self.assertNotIn("test-key",json.dumps(self.events))
    def test_no_candidate_never_calls_api(self):
        provider=AutomaticProvider("ollama","mock-local",5,self.events.append,
                                   lambda *args: self.fail("Unexpected call"))
        with self.assertRaises(ValueError):provider({"request_id":"x","candidates":[]})
        self.assertEqual(self.events,[])
    def test_duplicate_reply_rejected(self):
        with self.assertRaises(ValueError):
            parse_reply('{"request_id":"x","candidate":0,"candidate":1}',
                        {"request_id":"x","candidates":[{}]})

if __name__=="__main__":unittest.main(verbosity=2)
