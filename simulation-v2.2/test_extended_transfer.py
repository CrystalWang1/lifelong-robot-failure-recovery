import contextlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from carp_extended_skill import ExtendedProvider
from carp_extended_retrieval import lookup
import experiment_extended_skill as exp
import experiment_extended_transfer as transfer
from carp_v09a_registry import CATALOG
from test_v09c import Skill,Memory
from carp_v16_library import LIMITS
from test_extended_skill import definition
from summarize_v07a import read

class TransferTests(unittest.TestCase):
    def mock_trial(self,root,plan,row,registry=None):
        from test_v14 import Tests as Fixture
        import iam_carp_v09b as engine
        import iam_carp_v21 as entry
        from dataclasses import asdict
        c=Fixture();c.setUp();self.addCleanup(c.doCleanups)
        dataset=root/row["dataset"];c.mem_path=dataset/"memory.json";c.store.path=c.mem_path
        c.bot.v09_geometry=lambda r:{k:(.01 if row["phase"]=="learn" else .25) for k in LIMITS}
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
        else:argv+=["--provider","library","--skill-library",str(root/exp.LIBRARY),"--reuse-policy","functional"]
        with patch.object(entry,"lookup",lookup) if row["phase"]!="learn" else contextlib.nullcontext(),patch.dict(exp.PROFILES,{"dock":exp.PROFILE}),patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"seed":row["seed"],"success":result[0]=="SUCCESS","collisions_total":0,"transfers_ok":int(result[0]=="SUCCESS"),"transfers_planned":1}}])
        rows(dataset/"scenes.jsonl",[{"scenario":"dock","seed":row["seed"],"offsets":{"mock":[1]}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":"grasp","steps":len(c.bot.rows),"result":result[0]}])
        rows(dataset/"actions.jsonl",c.bot.rows);rows(dataset/"planner_v09b.jsonl",c.logs)
        c.store.retain([])
        return exp.audit(plan,row,root,registry) if row["phase"]=="learn" else transfer.audit(plan,row,root,registry)

    def test_fresh_replay_and_contract_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan={"iam_root":str(root),"model":"mock","timeout":45}
            row={"phase":"learn","seed":2303000,"dataset":"learn_2303000"}
            learned=self.mock_trial(root,plan,row)
            registry=exp.registry_from([learned]);exp.write_json(root/exp.LIBRARY,registry)
            self.assertEqual(len(registry["records"]),1)
            rec=registry["records"][0]
            trial=self.mock_trial(root,plan,{"phase":"transfer","seed":2303005,"dataset":"fresh_2303005"},registry)
            self.assertTrue(trial["mission_success"])
            self.assertEqual(trial["llm_calls"],0)
            self.assertEqual(trial["verified_reuse"][0]["skill_id"],rec["skill_id"])
            self.assertTrue(trial["verified_reuse"][0]["beyond_legacy_geometry"])
            ev=read(root/row["dataset"]/"assistance_v21.jsonl")
            q=next(e["request"] for e in ev if e["kind"]=="NEEDS_ASSISTANCE")
            for flag in ("safe","visible","reachable","trajectory","grasped","viewpoint"):
                blocked={**q,"state":{**q["state"],flag:not q["state"][flag]}}
                matches,audit=lookup(registry,blocked,rec["scope"],"functional")
                self.assertEqual(matches,[])
                self.assertEqual(audit[0]["reason"],"extended_precondition_mismatch")
            damaged={**rec,"extended_skill":{**rec["extended_skill"],"status":"unverified"}}
            self.assertEqual(lookup({**registry,"records":[damaged]},q,rec["scope"],"functional")[0],[])
            self.assertEqual(lookup(registry,{**q,"remaining_hard_steps":1},rec["scope"],"functional")[0],[])
            self.assertEqual(lookup(registry,{**q,"excluded_failed_actions":[rec["actions"][0]],"available_skills":[d for d in q["available_skills"] if d["name"]!=rec["actions"][0]]},rec["scope"],"functional")[0],[])
    def test_predeclared_fresh_schedule(self):
        source={"sources":[{"seed":2303000}],"transfer_seeds":[2303001]}
        with patch.object(transfer,"seed_check",return_value={"missing":[]}):
            self.assertEqual(len(transfer.schedule(source,2303005,4)),4)
            with self.assertRaises(ValueError):transfer.schedule(source,2303001,2)
            with self.assertRaises(ValueError):transfer.schedule(source,2303005,0)

if __name__=="__main__":unittest.main()
