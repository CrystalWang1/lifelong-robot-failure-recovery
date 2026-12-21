"""Mock V2.0 execution, interleaved scope-specific acquisition, held-out reuse."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_v14
from test_v09c import Skill,Memory
from carp_v09a_registry import CATALOG
from carp_v20_provider import AutomaticProvider
from carp_v16_library import LIMITS
from continual_v20 import EMPTY,make_plan,schedule,run_experiment,read_json,write_json,semantic_profile
from verify_continual_v20 import verify_experiment

class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name)
        self.plan=make_plan(["yaw","dock","perception"],2300300,1,1,EMPTY,self.root,"mock",45,backend="stub",check_folds=False)
    def launch(self,plan,row,dataset,library,log):
        import iam_carp_v09b as engine
        import iam_carp_v20 as entry
        c=test_v14.Tests();c.setUp();self.addCleanup(c.doCleanups)
        c.root=Path(plan["iam_root"]);c.mem_path=dataset/"memory.json";c.store.path=c.mem_path
        family=row["family"]
        geo={k:.1 for k in LIMITS}
        geo.update(dock_error_m=.06 if family=="dock" else .005,dock_yaw_error_rad=.01,
                   grasp_yaw_error_rad=.4 if family=="yaw" else .01)
        c.bot.v09_geometry=lambda r:geo
        c.bot.initial_failure="perception" if family=="perception" else "grasp"
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH","RETRY_GRASP_YAW_ALIGNED","REDOCK_BASE","REACQUIRE_BURST"]
        c.bot.available_skills=lambda:[Skill(n,dict(CATALOG[n].preconditions),dict(CATALOG[n].legacy_effects),CATALOG[n].cost) for n in names]
        # Explicit mock LLM outcomes exercise three distinct semantic profiles.
        mechanism,supports=("ALIGN_GRASP_ORIENTATION",[])
        def transport(url,payload,headers,timeout,local):
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"proposals":[
                {"hypothesis":"unknown","mechanism":mechanism,"supports":supports}],"new_capability_ideas":[]})}}
        def provider(kind,model,timeout,emit,**kwargs):
            if row["phase"]=="test" and row["arm"]=="continual":raise AssertionError("LLM called during learned reuse")
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def planner(s,b):return engine.rank_plans(s,b,c.scorer,max_depth=5,limit=5)
            self.assertEqual(engine.run_recovery(c.bot,planner,c.mem,Memory(),c.audit,lambda _:None),"SUCCESS")
        argv=["iam_carp_v20.py","--iam-root",str(c.root),"--dataset",str(dataset),"--provider","auto",
              "--scenario",family,"--assist-after","0","--backend","stub","--seed",str(row["seed"]),
              "--reuse-policy","functional","--arbitration-mode","intent-only","--skill-library",str(library),
              "--llm-model","mock","--memory-file",str(c.mem_path)]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":True,"collisions_total":0,"transfers_ok":1}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":c.bot.initial_failure,"steps":len(c.bot.rows),"result":"SUCCESS"}])
        rows(dataset/"actions.jsonl",c.bot.rows);rows(dataset/"planner_v09b.jsonl",c.logs)
        c.store.retain([]);log.write_text("mock",encoding="utf-8")
        return 0
    def experiment(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_experiment(self.root/"experiment",self.plan,EMPTY,self.launch)
    def test_three_family_full_learning_cycle(self):
        report=self.experiment()
        self.assertTrue(report["complete_and_verified"])
        self.assertEqual(report["planned_trials"],12)
        self.assertEqual(report["final_continual_records"],3)
        div=report["capability_diversity"]
        self.assertEqual(div["families_with_new_records"],["dock","perception","yaw"])
        self.assertEqual(div["distinct_new_action_paths_global"],3)
        self.assertEqual(div["distinct_new_semantic_profiles_global"],3)
        self.assertEqual(len(div["newly_acquired_skill_ids_verified_in_test"]),3)
        self.assertEqual(div["families_with_new_skill_reuse_in_test"],["dock","perception","yaw"])
        self.assertEqual(report["phases"]["test"]["frozen"]["llm_calls"],3)
        self.assertGreater(report["phases"]["train"]["continual"]["diagnostic_only_successes"],0)
        self.assertEqual(report["phases"]["test"]["continual"]["llm_calls"],0)
        self.assertEqual(report["phases"]["test"]["continual"]["observed_failure_counts"],{"grasp":2,"perception":1})
        for f in self.plan["families"]:
            self.assertEqual(report["per_family"][f]["test"]["continual"]["cross_seed_library_successes"],1)
        self.assertEqual(verify_experiment(self.root/"experiment"),report)
    def test_diagnostic_provenance_and_tamper(self):
        self.experiment();root=self.root/"experiment"
        lib=read_json(root/"continual_library.json")
        self.assertTrue(any(r["source"]["origin"]=="diagnostic" for r in lib["records"]))
        ledger=[json.loads(l) for l in (root/"runs.jsonl").read_text().splitlines()]
        r=next(r for r in ledger if r["family"]=="perception" and r["phase"]=="train" and r["arm"]=="continual")
        p=root/r["dataset"]/"assistance_v20.jsonl";events=[json.loads(l) for l in p.read_text().splitlines()]
        request=next(e["request"] for e in events if e["kind"]=="NEEDS_ASSISTANCE")
        request["diagnostic_evidence"]["effective_failure"]="navigation"
        p.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError,"Diagnostic evidence mismatch"):verify_experiment(root)
    def test_prompt_candidate_free_and_invalid_reply(self):
        from test_v141 import request
        from carp_v20_provider import AutomaticProvider,project_request
        q=request();q["scenario_profile"]="perception"
        proj=project_request(q)
        self.assertNotIn("candidates",proj);self.assertNotIn("skills",proj)
        self.assertIn("diagnostic_evidence",proj)
        events=[]
        def bad(*args):return {"done":True,"done_reason":"stop","message":{"content":"not json"}}
        provider=AutomaticProvider("ollama","mock",45,events.append,bad)
        with patch("builtins.print"),self.assertRaises(ValueError):provider(q)
        self.assertEqual(events[-1]["status"],"rejected")
    def test_ledger_family_tamper(self):
        self.experiment();p=self.root/"experiment"/"runs.jsonl"
        rows=[json.loads(l) for l in p.read_text().splitlines()]
        rows[0]["family"]="dock"
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"Trial order"):verify_experiment(p.parent)
    def test_catalog_evidence_tamper(self):
        self.experiment();p=self.root/"experiment"/"runs.jsonl"
        rows=[json.loads(l) for l in p.read_text().splitlines()]
        row=next(r for r in rows if r["phase"]=="test" and r["arm"]=="continual")
        row["metrics"]["verified_library_skill_ids"]=[]
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError,"Trial metrics mismatch"):verify_experiment(p.parent)
    def test_scope_split_and_interleaving(self):
        p=make_plan(["yaw","dock","perception"],10,2,1,EMPTY,self.root,"mock",45,backend="stub",check_folds=False)
        scenes=p["scenes"]
        self.assertEqual([r["family"] for r in scenes[:6]],["yaw","dock","perception","dock","perception","yaw"])
        self.assertEqual(len({r["seed"] for r in scenes}),9)
        self.assertEqual(sum(r["promotion_allowed"] for r in schedule(p)),6)
        self.assertTrue(all(not r["promotion_allowed"] for r in schedule(p) if r["phase"]=="test"))
    def test_duplicate_families_and_initial_overlap(self):
        with self.assertRaisesRegex(ValueError,"distinct"):
            make_plan(["yaw","yaw"],10,1,1,EMPTY,self.root,"mock",45,check_folds=False)
        initial={"records":[{"scope":{"seed":2300300}}]}
        with self.assertRaisesRegex(ValueError,"already"):
            make_plan(["yaw"],2300300,1,1,initial,self.root,"mock",45,check_folds=False)
    def test_diagnosis_not_causal_and_burst_alternative(self):
        from test_v141 import request
        from carp_v20_diagnostics import diagnose,diagnostic_intents,penalty
        q=request();q["scenario_profile"]="perception";q["observation"]["initial_failure"]="perception"
        q["observation"]["dock_error_m"]=.005
        evidence=diagnose(q)
        self.assertTrue(evidence["hypotheses"][0]["supported"])
        llm=[{"actions":["RETRY_GRASP_YAW_ALIGNED"],"capability_indices":[0]}]
        adds=diagnostic_intents(q,llm)
        self.assertTrue(any("REACQUIRE_BURST" in r["actions"] for r in adds))
        self.assertEqual(penalty(q,["RETRY_GRASP_YAW_ALIGNED"])["penalty"],.2)
        self.assertEqual(penalty(q,["REACQUIRE_BURST","RETRY_GRASP_YAW_ALIGNED"])["penalty"],0.)
        self.assertEqual(diagnostic_intents(q,[]),[])
        q["observation"]["initial_failure"]="collision"
        self.assertFalse(next(r for r in diagnose(q)["hypotheses"] if r["hypothesis"]=="approach_clearance")["supported"])
    def test_missing_support_not_invented(self):
        from test_v141 import request
        from carp_v20_diagnostics import diagnostic_intents,penalty
        q=request();q["observation"]["initial_failure"]="perception"
        q["available_skills"]=[s for s in q["available_skills"] if s["name"]!="REACQUIRE_BURST"]
        rows=diagnostic_intents(q,[{"actions":["RETRY_GRASP_YAW_ALIGNED"],"capability_indices":[0]}])
        self.assertTrue(all("REACQUIRE_BURST" not in r["actions"] for r in rows))
        self.assertEqual(penalty(q,["RETRY_GRASP_YAW_ALIGNED"])["penalty"],0.)
    def test_semantic_support_labels_are_action_derived(self):
        p=semantic_profile({"actions":["REACQUIRE_BURST","REPLAN_ARM","RETRY_GRASP"]})
        self.assertEqual(p["grasp_mechanism"],"NOMINAL_GRASP")
        self.assertEqual(p["support_capabilities"],["ARM_PATH_CHECK","REFRESH_TARGET_POSITION","ROBUST_TARGET_POSITION"])
    def test_failed_runs_counted(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report=run_experiment(self.root/"failed",self.plan,EMPTY,lambda *args:1)
        self.assertFalse(report["complete_and_verified"])
        self.assertEqual(report["attempted_trials"],12)
        self.assertEqual(report["capability_diversity"]["learned_records"],0)
        self.assertEqual(report["per_family"]["perception"]["test"]["frozen"]["invalid_or_incomplete"],1)

if __name__=="__main__":unittest.main(verbosity=2)
