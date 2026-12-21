"""Simulation-independent tests of actual V09B loop, V11B coordinator and V14 provider."""
import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict, replace
from unittest.mock import patch
from carp_v14_generation import generative_recovery, score_path, parse_reply
from carp_v14_provider import AutomaticProvider
from carp_v09b_planner import rank_plans
from carp_v08b_memory import StrategyMemory, SCALES
from iam_carp_v09b import LocalExperience
from test_v09c import Robot, Memory
from summarize_v09c import audit_dynamic
from iam_carp_v11b import coordinated_recovery
from carp_v11b_interface import CoordinationInterface
from verify_v14 import verify

REFRESH_PLAN=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP_HIGH"]

def reply(req, actions):
    return json.dumps({"request_id":req["request_id"],"actions":actions})

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(); self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name);self.mem_path=self.root/"memory.json"
        self.store=StrategyMemory(self.mem_path,{"family":"yaw","mock":True},True)
        self.bot=Robot()
        self.bot.cid=3;self.bot.episode="e";self.bot.backend=SimpleNamespace(t=1.,servo=None)
        self.bot.initial_failure="grasp";self.bot.v09_geometry=lambda r:{k:.1 for k in SCALES}
        self.mem=LocalExperience(self.store,"yaw",self.bot,
            lambda s,g,f:{**g,"initial_failure":f,**{"state_"+k:v for k,v in asdict(s).items()}})
        self.events=[];self.logs=[]
    @staticmethod
    def scorer(s,a,root):
        p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
        return {"p":p,"prior_p":p,"memory_weight":0.,
                "source":"empirical_local" if root else "synthetic_prior","measured_root":root}
    def planning(self,s,b):return rank_plans(s,b,self.scorer)
    def exact(self,s,b,actions):return score_path(s,b,actions,self.scorer)
    def emit(self,row):self.events.append({"episode":"e","cell":3,**row})
    def audit(self,row):self.logs.append({"episode":"e","cell":3,**row})
    def run_case(self,provider,name="llm_via_operator",after=2,coordinated=False,max_steps=10):
        def run(bot,planning,memory,legacy,audit,log,max_steps,max_plans):
            return generative_recovery(bot,planning,self.exact,memory,legacy,audit,self.emit,
                   provider,name,after,log,max_steps,max_plans)
        if coordinated:
            with patch("builtins.print"):
                result=coordinated_recovery(run,CoordinationInterface(("iam_sim",)),self.root,self.bot,
                    self.planning,self.mem,Memory(),self.audit,lambda _:None,max_steps,6)
        else:
            result=run(self.bot,self.planning,self.mem,Memory(),self.audit,lambda _:None,max_steps,6)
        self.outcome={"episode":"e","cell":3,"initial_failure":"grasp","steps":len(self.bot.rows),"result":result}
        audit_dynamic(self.logs,self.bot.rows,[self.outcome])
        return result
    def selected(self):return [e for e in self.events if e["kind"]=="ASSIST_SELECTED"]
    def tagged(self):return [r for r in self.store.records if "assistance_request_id" in r]
    def test_novel_refresh_path(self):
        def provide(req):
            self.assertNotIn(REFRESH_PLAN,[c["actions"] for c in req["candidates"]])
            return reply(req,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide),"SUCCESS")
        self.assertEqual([a["action"] for a in self.bot.rows[2:]],REFRESH_PLAN)
        self.assertEqual(len(self.tagged()),3)
        self.assertTrue(self.selected()[0]["outside_offered_candidates"])
        self.assertEqual(sum(r["success"] for r in self.tagged()),3)
        self.assertEqual(len(self.store.records),5)
    def test_offered_path_is_not_novel(self):
        self.assertEqual(self.run_case(lambda r:reply(r,r["candidates"][0]["actions"])),"SUCCESS")
        self.assertFalse(self.selected()[0]["outside_offered_candidates"])
    def test_unregistered_skill(self):
        self.assertEqual(self.run_case(lambda r:reply(r,["MOVE_JOINTS"])),"SAFE_STOP")
        self.assertFalse(self.selected());self.assertFalse(self.tagged())
    def test_invalid_order(self):
        self.assertEqual(self.run_case(lambda r:reply(r,["REACQUIRE_OBJECT","RETRY_GRASP"])),"SAFE_STOP")
        self.assertFalse(self.tagged());self.assertEqual(len(self.bot.rows),2)
    def test_no_goal(self):
        self.assertEqual(self.run_case(lambda r:reply(r,["REACQUIRE_OBJECT"])),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_duplicate_skill(self):
        self.assertEqual(self.run_case(lambda r:reply(r,["REACQUIRE_OBJECT","REACQUIRE_OBJECT","RETRY_GRASP"])),"SAFE_STOP")
    def test_decline(self):
        self.assertEqual(self.run_case(lambda r:reply(r,[])),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_over_budget(self):
        self.assertEqual(self.run_case(lambda r:reply(r,REFRESH_PLAN),max_steps=4),"SAFE_STOP")
        self.assertEqual(len(self.bot.rows),2)
    def test_stale_response(self):
        self.assertEqual(self.run_case(lambda r:json.dumps({"request_id":"old","actions":REFRESH_PLAN})),"SAFE_STOP")
    def test_changed_state(self):
        def provide(r):
            self.bot.s=replace(self.bot.s,safe=False)
            return reply(r,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_changed_geometry(self):
        def provide(r):
            self.bot.v09_geometry=lambda _: {k:.2 for k in SCALES}
            return reply(r,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_changed_offer(self):
        def provide(r):
            original=self.bot.available_skills
            self.bot.available_skills=lambda:[a for a in original() if a.name!="RETRY_GRASP_HIGH"]
            return reply(r,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_suffix_disappears_after_execution(self):
        initial=self.bot.available_skills
        self.bot.available_skills=lambda:[a for a in initial() if len(self.bot.rows)<3 or a.name!="RETRY_GRASP_HIGH"]
        self.assertEqual(self.run_case(lambda r:reply(r,REFRESH_PLAN)),"SAFE_STOP")
        self.assertEqual(len(self.tagged()),1)
        self.assertTrue(any(e["kind"]=="ASSIST_SUFFIX_REJECTED" for e in self.events))
    def test_failed_assisted_action_retained_as_failure(self):
        self.bot.fail=True
        self.assertEqual(self.run_case(lambda r:reply(r,["RETRY_GRASP"])),"SAFE_STOP")
        self.assertEqual(self.tagged()[0]["success"],0)
    def test_unsafe_outcome_not_retained(self):
        def provide(r):
            self.bot.unsafe=True
            return reply(r,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide),"SAFE_STOP")
        self.assertFalse(self.tagged())
    def test_no_ranked_candidates_but_live_contracts(self):
        self.planning=lambda s,b:[]
        def provide(r):
            self.assertFalse(r["candidates"])
            return reply(r,REFRESH_PLAN)
        self.assertEqual(self.run_case(provide,after=0),"SUCCESS")
        self.assertTrue(self.selected()[0]["outside_offered_candidates"])
    def test_no_offers_no_api(self):
        self.bot.available_skills=lambda:[]
        self.assertEqual(self.run_case(lambda r:self.fail("unexpected call"),after=0),"SAFE_STOP")
    def test_off_autonomous_unchanged(self):
        self.assertEqual(self.run_case(None,"off"),"SUCCESS")
        self.assertFalse(self.selected())
    def test_duplicate_key_and_extra_code(self):
        req={"request_id":"x","available_skills":[{"name":"RETRY_GRASP"}],"remaining_hard_steps":1}
        for raw in ('{"request_id":"x","actions":[],"actions":["RETRY_GRASP"]}',
                    '{"request_id":"x","actions":["RETRY_GRASP"],"code":"run"}'):
            with self.assertRaises(ValueError):parse_reply(raw,req)
    def test_provider_timeout(self):
        def transport(*args):raise TimeoutError("private")
        p=AutomaticProvider("ollama","mock",1,self.emit,transport)
        with patch("builtins.print"):
            self.assertEqual(self.run_case(p,"ollama"),"SAFE_STOP")
        self.assertFalse(self.tagged())
        self.assertNotIn("private",json.dumps(self.events))
    def test_full_mock_ollama_coordinator_persistent_audit(self):
        def transport(url,payload,headers,timeout,local):
            self.assertTrue(local)
            req=json.loads(payload["messages"][-1]["content"])
            return {"done":True,"done_reason":"stop","message":{"content":reply(req,REFRESH_PLAN)}}
        p=AutomaticProvider("ollama","mock-local",5,self.emit,transport)
        self.assertEqual(self.run_case(p,"ollama",coordinated=True),"SUCCESS")
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(self.root/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(self.root/"episode_outcomes_v07c.jsonl",[self.outcome])
        rows(self.root/"actions.jsonl",self.bot.rows)
        rows(self.root/"planner_v09b.jsonl",self.logs)
        rows(self.root/"assistance_v14.jsonl",self.events)
        (self.root/"release_v14.json").write_text(json.dumps({"version":"1.4","memory_file":str(self.mem_path),
                                                             "provider":"ollama","llm_model":"mock-local"}))
        self.store.retain([])
        with patch("builtins.print"):summary=verify(self.root)
        self.assertEqual(summary["outside_offered_proposals"],1)
        self.assertEqual(summary["outside_offered_episode_success"],1)
        self.assertEqual(summary["verified_assisted_actions"],3)
        self.assertEqual(summary["successful_assisted_outcomes_committed"],3)
        self.assertEqual(summary["llm_status_counts"],{"parsed":1})
        self.assertEqual(summary["coordinator"]["RESUME_MISSION"],1)
        # Falsified memory label must be rejected.
        data=json.loads(self.mem_path.read_text())
        next(r for r in data["records"] if "assistance_request_id" in r)["success"]=0
        self.mem_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"Stored outcome differs"):verify(self.root)

    def test_entrypoint_captures_original_scorer_and_restores_engine(self):
        import iam_carp_v09b as engine
        import iam_carp_v14 as entry
        old_rank,old_run=engine.rank_plans,engine.run_recovery
        dataset=self.root/"cli"
        def main():
            def plan(s,b):
                return engine.rank_plans(s,b,self.scorer,max_depth=5,limit=5)
            result=engine.run_recovery(self.bot,plan,self.mem,Memory(),self.audit,lambda _:None)
            self.assertEqual(result,"SUCCESS")
        def transport_provider(kind,model,timeout,emit):
            return lambda req:reply(req,REFRESH_PLAN)
        argv=["iam_carp_v14.py","--iam-root",str(self.root),"--dataset",str(dataset),
              "--provider","ollama","--llm-model","mock","--assist-after","2","--backend","stub"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",transport_provider), \
             patch("sys.argv",argv),patch("builtins.print"):
            entry.main()
        self.assertIs(engine.rank_plans,old_rank);self.assertIs(engine.run_recovery,old_run)
        events=[json.loads(line) for line in (dataset/"assistance_v14.jsonl").read_text().splitlines()]
        self.assertTrue(next(e for e in events if e["kind"]=="ASSIST_SELECTED")["outside_offered_candidates"])
        self.assertEqual(len(self.tagged()),3)

    def test_cloud_transport_mock(self):
        req={"request_id":"x","available_skills":[{"name":"RETRY_GRASP"}],"remaining_hard_steps":1}
        def transport(url,payload,headers,timeout,local):
            self.assertEqual(url,"https://api.openai.com/v1/chat/completions")
            self.assertFalse(local)
            self.assertEqual(headers["Authorization"],"Bearer mock-key")
            self.assertEqual(payload["response_format"],{"type":"json_object"})
            return {"choices":[{"finish_reason":"stop","message":{"content":reply(req,["RETRY_GRASP"])}}]}
        with patch.dict("os.environ",{"OPENAI_API_KEY":"mock-key"}),patch("builtins.print"):
            p=AutomaticProvider("openai","mock",5,self.emit,transport)
            self.assertEqual(parse_reply(p(req),req),["RETRY_GRASP"])
        self.assertNotIn("mock-key",json.dumps(self.events))

if __name__=="__main__":unittest.main(verbosity=2)
