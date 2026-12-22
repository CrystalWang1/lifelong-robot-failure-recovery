import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from carp_extended_skill import ExtendedProvider,parse_definitions,definitions_by_request,prompt_digest,prompt_json
import experiment_extended_skill as exp
from carp_v09a_registry import CATALOG
from test_v09c import Skill,Memory
from carp_v16_library import LIMITS

def definition():
    return {"skill_name":"FRESH_TARGET_PICK","hypothesis":"target_localization","mechanism":"NOMINAL_GRASP",
            "supports":["REFRESH_TARGET_POSITION"],"preconditions":{"safe":True,"grasped":False},
            "expected_effects":{"safe":True,"grasped":True}}

class ExtendedTests(unittest.TestCase):
    def request(self):
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"]
        from carp_v09a_registry import BoundSkill
        return {"request_id":"r","state":{"safe":True,"grasped":False,"visible":False,"reachable":False,"trajectory":False,"viewpoint":False},
                "available_skills":[BoundSkill(CATALOG[n],CATALOG[n].preconditions).describe() for n in names]}
    def test_parser(self):
        q=self.request(); d=definition()
        self.assertEqual(parse_definitions(json.dumps({"skills":[d]}),q)[0],[d])
        for change in ({"preconditions":{"safe":False,"grasped":False}},{"preconditions":{"safe":True,"grasped":False,"visible":True}},
                       {"expected_effects":{"safe":True,"grasped":False}},{"mechanism":"UNREGISTERED"},
                       {"supports":["UNKNOWN"]},{"code":"move"}):
            with self.assertRaises((ValueError,TypeError)):parse_definitions(json.dumps({"skills":[{**d,**change}]}),q)
        self.assertEqual(parse_definitions('{"skills":[]}',q)[0],[])
    def test_schedule(self):
        s=exp.source_rows(2303000,3)
        plan={"transfer_seeds":[2303003,2303004]}
        self.assertEqual(len(s),3)
        self.assertEqual(exp.replay_rows(plan,[]),[])
        self.assertEqual([x["phase"] for x in exp.replay_rows(plan,[{"scope":{"seed":2303000}}])],["repeat","transfer","transfer"])
    def mock_trial(self,root,plan,row,registry=None):
        from test_v14 import Tests as Fixture
        import iam_carp_v09b as engine
        import iam_carp_v21 as entry
        from dataclasses import asdict
        c=Fixture();c.setUp();self.addCleanup(c.doCleanups)
        dataset=root/row["dataset"];c.mem_path=dataset/"memory.json";c.store.path=c.mem_path
        c.bot.v09_geometry=lambda r:{k:.01 for k in LIMITS}
        c.bot.initial_failure="grasp"
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH"]
        c.bot.available_skills=lambda:[Skill(n,dict(CATALOG[n].preconditions),dict(CATALOG[n].legacy_effects),CATALOG[n].cost) for n in names]
        def transport(url,payload,headers,timeout,local):
            self.assertIs(payload["think"],False)
            self.assertIn("skills",payload["format"]["properties"])
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"skills":[definition()]})}}
        def provider(*args,**kwargs):return ExtendedProvider(*args,transport=transport,**kwargs)
        def main():
            def planner(s,b):return engine.rank_plans(s,b,c.scorer,max_depth=5,limit=5)
            result.append(engine.run_recovery(c.bot,planner,c.mem,Memory(),c.audit,lambda _:None))
        result=[]
        argv=["iam_carp_v21.py","--iam-root",plan["iam_root"],"--dataset",str(dataset),
              "--scenario","dock","--assist-after","0","--backend","pybullet","--seed",str(row["seed"]),
              "--llm-model",plan["model"],"--llm-timeout",str(plan["timeout"])]
        if row["phase"]=="learn":argv+=["--provider","ollama","--consultation-policy","consult-first"]
        else:argv+=["--provider","library","--skill-library",str(root/exp.LIBRARY),"--reuse-policy","similar"]
        with patch.dict(exp.PROFILES,{"dock":exp.PROFILE}),patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"seed":row["seed"],"success":result[0]=="SUCCESS","collisions_total":0,"transfers_ok":int(result[0]=="SUCCESS"),"transfers_planned":1}}])
        rows(dataset/"scenes.jsonl",[{"scenario":"dock","seed":row["seed"],"offsets":{"mock":[1]}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(c.bot.rows),"result":result[0]}])
        rows(dataset/"actions.jsonl",c.bot.rows);rows(dataset/"planner_v09b.jsonl",c.logs)
        c.store.retain([])
        return exp.audit(plan,row,root,registry)
    def test_full_mock_acquire_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan={"iam_root":str(root),"model":"mock","timeout":45}
            learn={"phase":"learn","seed":2303000,"dataset":"learn_2303000"}
            result=self.mock_trial(root,plan,learn)
            self.assertTrue(result["mission_success"])
            self.assertEqual(result["proposed_definitions"],1)
            self.assertEqual(len(result["learned"]),1)
            registry=exp.registry_from([result]);exp.write_json(root/exp.LIBRARY,registry)
            rec=registry["records"][0]
            self.assertEqual(rec["extended_skill"]["name"],"FRESH_TARGET_PICK")
            self.assertEqual(rec["extended_skill"]["verified_effects"]["grasped"],True)
            self.assertEqual(rec["actions"],["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP"])
            replay=self.mock_trial(root,plan,{"phase":"repeat","seed":2303000,"dataset":"repeat_2303000"},registry)
            self.assertEqual(replay["llm_calls"],0)
            self.assertTrue(replay["mission_success"])
            self.assertEqual(replay["verified_reuse"][0]["skill_id"],rec["skill_id"])
            transfer=self.mock_trial(root,plan,{"phase":"transfer","seed":2303003,"dataset":"transfer_2303003"},registry)
            self.assertTrue(transfer["verified_reuse"][0]["cross_seed"])
            # The registry must not route a skill from an unsafe starting state.
            from carp_v16_library import matches
            from carp_extended_skill import records_from_verified
            from summarize_v07a import read
            root_learn=root/learn["dataset"]
            ev=read(root_learn/"assistance_v21.jsonl")
            q=next(e["request"] for e in ev if e["kind"]=="NEEDS_ASSISTANCE")
            blocked={**q,"state":{**q["state"],"safe":False}}
            self.assertEqual(matches(registry,blocked,rec["scope"],"similar"),[])
            self.assertEqual(records_from_verified(root_learn,{"mission_success":False,"collisions":0},ev,[],[]),[])
            self.assertEqual(records_from_verified(root_learn,{"mission_success":True,"collisions":1},ev,[],[]),[])
            # Tamper with a validated proposal: must fail native+extension audit.
            f=root/learn["dataset"]/"assistance_v21.jsonl"
            events=[json.loads(l) for l in f.read_text().splitlines()]
            next(e for e in events if e["kind"]=="EXTENDED_SKILL_DEFINITIONS")["definitions"][0]["expected_effects"]["grasped"]=False
            f.write_text("".join(json.dumps(e)+"\n" for e in events))
            with self.assertRaises(ValueError):exp.audit(plan,learn,root)

if __name__=="__main__":unittest.main()
