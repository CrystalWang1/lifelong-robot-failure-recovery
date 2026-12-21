"""Mock V2.0 execution, interleaved scope-specific acquisition, held-out reuse."""
import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import test_v14
from test_v09c import Skill,Memory
from carp_v09a_registry import CATALOG
from carp_v20_provider import AutomaticProvider
from carp_v16_library import LIMITS
from continual_v21 import EMPTY,make_plan,schedule,run_experiment,read_json,write_json,semantic_profile
from verify_continual_v21 import verify_experiment

class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name)
        self.plan=make_plan(["yaw","dock","perception"],2300300,1,1,EMPTY,self.root,"mock",45,backend="stub",check_folds=False)
    def launch(self,plan,row,dataset,library,log):
        import iam_carp_v09b as engine
        import iam_carp_v21 as entry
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
            raise AssertionError("LLM called despite locally completable path")
            return AutomaticProvider(kind,model,timeout,emit,transport,**kwargs)
        def main():
            def planner(s,b):return engine.rank_plans(s,b,c.scorer,max_depth=5,limit=5)
            self.assertEqual(engine.run_recovery(c.bot,planner,c.mem,Memory(),c.audit,lambda _:None),"SUCCESS")
        argv=["iam_carp_v21.py","--iam-root",str(c.root),"--dataset",str(dataset),"--provider","auto",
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
        self.assertEqual(report["capability_diversity"]["families_with_new_skill_reuse_in_test"],["dock","perception","yaw"])
        for phase in ("train","test"):
            for arm in ("frozen","continual"):
                self.assertEqual(report["phases"][phase][arm]["llm_calls"],0)
        self.assertEqual(verify_experiment(self.root/"experiment"),report)
    def test_diagnostic_provenance_and_tamper(self):
        self.experiment();root=self.root/"experiment"
        lib=read_json(root/"continual_library.json")
        self.assertTrue(any(r["source"]["origin"]=="diagnostic" for r in lib["records"]))
        ledger=[json.loads(l) for l in (root/"runs.jsonl").read_text().splitlines()]
        r=next(r for r in ledger if r["family"]=="perception" and r["phase"]=="train" and r["arm"]=="continual")
        p=root/r["dataset"]/"assistance_v21.jsonl";events=[json.loads(l) for l in p.read_text().splitlines()]
        request=next(e["request"] for e in events if e["kind"]=="NEEDS_ASSISTANCE")
        request["diagnostic_evidence"]["effective_failure"]="navigation"
        p.write_text("".join(json.dumps(e)+"\n" for e in events))
        with self.assertRaisesRegex(ValueError,"Diagnostic evidence mismatch"):verify_experiment(root)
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



class RecoveryTests(unittest.TestCase):
    def run_trial(self,fail_action=None,provider_mode="local",transport_mode="invalid",unsafe=False,changed=False,initial="collision",name="trial",rounds=2,offer_burst=True):
        import iam_carp_v09b as engine
        import iam_carp_v21 as entry
        from verify_v21 import verify
        from dataclasses import asdict,replace
        c=test_v14.Tests();c.setUp();self.addCleanup(c.doCleanups)
        dataset=c.root/name;c.mem_path=dataset/"memory.json";c.store.path=c.mem_path
        geo={k:.01 for k in LIMITS}
        c.bot.v09_geometry=lambda r:geo
        c.bot.initial_failure=initial
        names=["REACQUIRE_OBJECT","REACQUIRE_BURST","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH"]
        if not offer_burst:names.remove("REACQUIRE_BURST")
        c.bot.available_skills=lambda:[Skill(n,dict(CATALOG[n].preconditions),dict(CATALOG[n].legacy_effects),CATALOG[n].cost) for n in names]
        original=c.bot.execute
        def execute(a):
            if a.name==fail_action:
                before=c.bot.s
                c.bot.s=replace(before,visible=False,reachable=False,trajectory=False,safe=not unsafe)
                c.bot.ok=False
                c.bot.rows.append({"episode":"e","cell":3,"step":len(c.bot.rows)+1,"action":a.name,
                    "before":asdict(before),"after":asdict(c.bot.s),"safe_after":c.bot.s.safe,"verified":False,"last_failure":"perception"})
                c.bot.last_failure="perception"
            else:original(a)
        c.bot.execute=execute
        # Prefer single-read first when no diagnosis requires robust consensus.
        def scorer(s,a,root):
            row=c.scorer(s,a,root)
            if a.name=="REACQUIRE_BURST":row.update(p=.5,prior_p=.5)
            return row
        def transport(*args):
            if changed:c.bot.s=replace(c.bot.s,safe=False)
            if transport_mode=="timeout":raise TimeoutError("mock timeout")
            if transport_mode=="decline":body={"proposals":[],"new_capability_ideas":[]}
            elif transport_mode=="valid":body={"proposals":[{"hypothesis":"unknown","mechanism":"NOMINAL_GRASP","supports":[]}],"new_capability_ideas":[]}
            else:return {"done":True,"done_reason":"stop","message":{"content":"wrong"}}
            return {"done":True,"done_reason":"stop","message":{"content":json.dumps(body)}}
        def provider(kind,model,timeout,emit,**kw):return AutomaticProvider(kind,model,timeout,emit,transport,**kw)
        result=[]
        def main():
            def planner(s,b):return engine.rank_plans(s,b,scorer,max_depth=5,limit=5)
            result.append(engine.run_recovery(c.bot,planner,c.mem,Memory(),c.audit,lambda _:None))
        argv=["iam_carp_v21.py","--iam-root",str(c.root),"--dataset",str(dataset),"--provider",provider_mode,
              "--scenario","perception","--assist-after","0","--backend","stub","--seed","1","--assist-rounds",str(rounds),
              "--llm-model","mock","--consultation-policy","consult-first" if provider_mode=="ollama" else "local-first"]
        with patch.object(engine,"main",main),patch.object(entry,"AutomaticProvider",provider),patch("sys.argv",argv),patch("builtins.print"):entry.main()
        def rows(path,data):path.write_text("".join(json.dumps(x)+"\n" for x in data))
        rows(dataset/"trials.jsonl",[{"metrics":{"success":result[0]=="SUCCESS","collisions_total":0,"transfers_ok":int(result[0]=="SUCCESS")}}])
        rows(dataset/"episode_outcomes_v07c.jsonl",[{"episode":"e","cell":3,"initial_failure":initial,"steps":len(c.bot.rows),"result":result[0]}])
        rows(dataset/"actions.jsonl",c.bot.rows);rows(dataset/"planner_v09b.jsonl",c.logs)
        c.store.retain([])
        with contextlib.redirect_stdout(io.StringIO()):report=verify(dataset)
        return report,c.bot.rows,dataset

    def test_safe_single_failure_repaired_by_burst_without_llm(self):
        r,rows,d=self.run_trial("REACQUIRE_OBJECT")
        self.assertTrue(r["mission_success"])
        self.assertEqual(r["llm_calls"],0)
        self.assertEqual(r["successful_perception_repairs"],1)
        self.assertEqual([a["action"] for a in rows],["REACQUIRE_OBJECT","REACQUIRE_BURST","REPLAN_ARM","RETRY_GRASP"])
        self.assertEqual(r["failed_assisted_outcomes_committed"],1)
    def test_failed_consensus_cannot_downgrade(self):
        r,rows,d=self.run_trial("REACQUIRE_BURST",initial="perception")
        self.assertFalse(r["mission_success"])
        self.assertEqual([x["action"] for x in rows],["REACQUIRE_BURST"])
        self.assertEqual(r["safe_failed_perception_replan_triggers"],0)
    def test_invalid_model_response_local_success(self):
        r,rows,d=self.run_trial(provider_mode="ollama")
        self.assertTrue(r["mission_success"])
        self.assertEqual(r["llm_status_counts"],{"rejected":1})
        self.assertEqual(r["invalid_llm_local_selections"],1)
        self.assertEqual(r["llm_derived_selections"],0)
    def test_timeout_local_success(self):
        r,rows,d=self.run_trial(provider_mode="ollama",transport_mode="timeout")
        self.assertTrue(r["mission_success"])
        self.assertEqual(r["llm_status_counts"],{"unavailable":1})
        self.assertEqual(r["llm_derived_selections"],0)
    def test_model_decline_local_success(self):
        r,rows,d=self.run_trial(provider_mode="ollama",transport_mode="decline")
        self.assertTrue(r["mission_success"]);self.assertEqual(r["llm_status_counts"],{"declined":1})
    def test_unsafe_failure_never_replans(self):
        r,rows,d=self.run_trial("REACQUIRE_OBJECT",unsafe=True)
        self.assertFalse(r["mission_success"]);self.assertEqual(r["safe_failed_perception_replan_triggers"],0)
        self.assertEqual(r["assisted_outcomes_committed"],0)
    def test_changed_state_never_executes_fallback(self):
        r,rows,d=self.run_trial(provider_mode="ollama",changed=True)
        self.assertFalse(r["mission_success"]);self.assertEqual(len(rows),0)
    def test_round_limit(self):
        r,rows,d=self.run_trial("REACQUIRE_OBJECT",rounds=1)
        self.assertFalse(r["mission_success"]);self.assertEqual(len(rows),1)
    def test_missing_robust_alternative_stops(self):
        r,rows,d=self.run_trial("REACQUIRE_OBJECT",offer_burst=False)
        self.assertFalse(r["mission_success"]);self.assertEqual(len(rows),1)
        self.assertEqual(r["safe_failed_perception_replan_triggers"],0)
    def test_reported_perception_without_robust_skill_stops(self):
        r,rows,d=self.run_trial(initial="perception",offer_burst=False)
        self.assertFalse(r["mission_success"]);self.assertEqual(len(rows),0)
    def test_valid_model_but_no_robust_skill_stops(self):
        r,rows,d=self.run_trial(initial="perception",offer_burst=False,provider_mode="ollama",transport_mode="valid")
        self.assertFalse(r["mission_success"]);self.assertEqual(len(rows),0)
        self.assertEqual(r["llm_status_counts"],{"parsed":1})
    def test_repair_audit_tampering(self):
        r,rows,d=self.run_trial("REACQUIRE_OBJECT")
        p=d/"assistance_v21.jsonl";events=[json.loads(l) for l in p.read_text().splitlines()]
        next(x for x in events if x["kind"]=="ASSIST_REPLAN_REQUIRED")["repair_kind"]="grasp"
        p.write_text("".join(json.dumps(x)+"\n" for x in events))
        from verify_v21 import verify
        with self.assertRaises(ValueError):verify(d)

if __name__=="__main__":unittest.main(verbosity=2)
