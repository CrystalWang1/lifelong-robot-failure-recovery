import copy, unittest
from unittest.mock import patch
import experiment_llm_discovery as e

class RescueTests(unittest.TestCase):
    def request(self):
        return {**{k:None for k in e.MATCH_KEYS},"cell":3,"assist_round":1,
                "state":{"safe":True,"grasped":False},"reason":"assistance_reserve",
                "excluded_failed_actions":[],"candidates":[],"observation":{},"available_skills":[],
                "request_id":"r","provider":"ollama","routing_reason":"consult_first"}

    def test_route_and_transport(self):
        q=self.request()
        self.assertEqual(e.policy("local"),"local-first")
        self.assertEqual(e.policy("escalate"),"consult-first")
        self.assertEqual(e.route({"provider":"local","consultation_policy":e.policy("local")},q),("local","explicit_local"))
        self.assertEqual(e.route({"provider":"ollama","consultation_policy":e.policy("escalate")},q),("ollama","consult_first"))
        with patch("carp_v20_provider.post_json",return_value={"done":True}) as send:
            payload={"model":"qwen3:1.7b","options":{"temperature":0}}
            self.assertEqual(e.no_think_transport("url",payload,{},120,True),{"done":True})
            send.assert_called_once_with("url",{**payload,"think":False},{},120,True)
            self.assertNotIn("think",payload)
            with self.assertRaises(ValueError):e.no_think_transport("url",payload,{},120,False)

    def test_schedule(self):
        rows=e.schedule(2302000,2)
        self.assertEqual(len(rows),12)
        self.assertEqual(len({r["seed"] for r in rows}),6)
        self.assertEqual(len({r["dataset"] for r in rows}),12)
        self.assertEqual(sum(r["arm"]=="local" for r in rows[::2]),3)

    def case(self):
        q=self.request(); local={**q,"provider":"local","request_id":"l"}
        l={"success":False,"collisions":0,"unsafe_actions":0,"scene_offsets":{"a":[1]},
           "events":[{"kind":"NEEDS_ASSISTANCE","request":local,"episode":"l"}],
           "outcomes":[{"episode":"l","result":"SAFE_STOP"}]}
        a={"success":True,"collisions":0,"unsafe_actions":0,"scene_offsets":{"a":[1]},
           "events":[{"kind":"NEEDS_ASSISTANCE","request":q,"episode":"a"},
                     {"kind":"LLM_CALL_RESULT","request_id":"r","status":"parsed","proposals":[{"mechanism":"ALIGN_GRASP_ORIENTATION"}]},
                     {"kind":"ASSIST_SELECTED","request_id":"r","llm_indices":[0],"actions":["RETRY_GRASP_YAW_ALIGNED"]},
                     {"kind":"ASSIST_ACTION_RESULT","request_id":"r","action":"RETRY_GRASP_YAW_ALIGNED",
                      "verified":True,"safe_after":True,"retained_outcome":True}],
           "outcomes":[{"episode":"a","result":"SUCCESS"}]}
        return l,a

    @patch.object(e,"local_intents",return_value=[])
    def test_evidence_and_rejections(self,_):
        l,a=self.case()
        self.assertTrue(e.evaluate_pair(l,a)["novel_rescue"])
        for target,change in [
            ("receipt",{"verified":False}),("receipt",{"safe_after":False}),
            ("reply",{"status":"declined"}),("selection",{"llm_indices":[]}),
            ("context",{"remaining_hard_steps":99}),("assisted",{"collisions":1}),
            ("local",{"success":True}),("local",{"unsafe_actions":1})]:
            x,y=copy.deepcopy((l,a))
            obj={"receipt":y["events"][3],"reply":y["events"][1],"selection":y["events"][2],
                 "context":y["events"][0]["request"],"assisted":y,"local":x}[target]
            obj.update(change)
            self.assertFalse(e.evaluate_pair(x,y)["verified_rescues"],target)
        a["scene_offsets"]={"a":[2]}
        with self.assertRaises(ValueError):e.evaluate_pair(l,a)

    @patch.object(e,"local_intents",return_value=[{"actions":["RETRY_GRASP_YAW_ALIGNED"]}])
    @patch.object(e,"complete",return_value=[["RETRY_GRASP_YAW_ALIGNED"]])
    def test_shared_path_not_novel(self,*_):
        l,a=self.case(); r=e.evaluate_pair(l,a)
        self.assertTrue(r["verified_rescues"]);self.assertFalse(r["novel_rescue"])


    @patch.object(e,"local_intents",return_value=[])
    def test_novel_diagnostic_not_success(self,_):
        l,a=self.case()
        a["success"]=False
        a["events"].append({"kind":"ASSIST_ARBITRATION","request_id":"r",
            "ranked":[{"actions":["RETRY_GRASP_YAW_ALIGNED"],"llm_indices":[0]}]})
        result=e.evaluate_pair(l,a)
        self.assertEqual(result["outcome"],"both_failed")
        self.assertEqual(result["first_consultation"]["outside_both_pools"],[["RETRY_GRASP_YAW_ALIGNED"]])
        self.assertEqual(result["verified_rescues"],[])
        self.assertFalse(result["novel_rescue"])

    def test_actual_loop_early_consultation(self):
        from test_v14 import Tests as Fixture
        from test_v09c import Skill, Memory
        from carp_v09a_registry import CATALOG
        from carp_v21_generation import generative_recovery
        from carp_v09b_planner import rank_plans
        from carp_v14_generation import score_path
        from dataclasses import replace, asdict
        import json
        for arm in ("local","ollama"):
            c=Fixture();c.setUp();self.addCleanup(c.doCleanups)
            c.bot.v09_geometry=lambda r: {k:0.01 for k in c.bot.v09_geometry_keys}
            from carp_v08b_memory import SCALES
            c.bot.v09_geometry_keys=SCALES
            names=["REDOCK_BASE","REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH"]
            c.bot.available_skills=lambda:[Skill(n,dict(CATALOG[n].preconditions),dict(CATALOG[n].legacy_effects),CATALOG[n].cost) for n in names]
            original=c.bot.execute
            # Mock only: grasp fails unless base correction occurred.
            def execute(a):
                if CATALOG[a.name].group=="grasp" and not c.bot.s.viewpoint:
                    before=c.bot.s
                    c.bot.s=replace(before,visible=False,reachable=False,trajectory=False)
                    c.bot.ok=False
                    c.bot.rows.append({"episode":"e","cell":3,"step":len(c.bot.rows)+1,"action":a.name,
                        "before":asdict(before),"after":asdict(c.bot.s),"safe_after":True,"verified":False})
                else:original(a)
            c.bot.execute=execute
            def scorer(s,a,root):
                row=c.scorer(s,a,root)
                if a.name in ("RETRY_GRASP","RETRY_GRASP_HIGH"):
                    p=.99 if s["viewpoint"] and a.name=="RETRY_GRASP_HIGH" else .10
                    row.update(p=p,prior_p=p)
                return row
            def emit(row):
                if row["kind"]=="NEEDS_ASSISTANCE":
                    q=row["request"]
                    q["arbitration_mode"]="intent-only"
                    q["provider"],q["routing_reason"]=e.route({"provider":arm,"consultation_policy":"local-first" if arm=="local" else "consult-first"},q)
                c.emit(row)
            calls=[]
            def provider(q):
                calls.append(q["assist_round"])
                return json.dumps({"request_id":q["request_id"],"proposals":[{"hypothesis":"base_pose_error",
                      "mechanism":"INCREASE_APPROACH_CLEARANCE","supports":["CORRECT_BASE_ALIGNMENT"]}],"new_capability_ideas":[]})
            result=generative_recovery(c.bot,lambda s,b:rank_plans(s,b,scorer),
                lambda s,b,p:score_path(s,b,p,scorer),c.mem,Memory(),c.audit,emit,provider,arm,
                assist_after=0,log=lambda x:None)
            self.assertEqual(calls,[] if arm=="local" else [1])
            self.assertEqual(result,"SAFE_STOP" if arm=="local" else "SUCCESS")
            if arm=="ollama":
                self.assertIn("REDOCK_BASE",[a["action"] for a in c.bot.rows])

if __name__=="__main__":unittest.main()
