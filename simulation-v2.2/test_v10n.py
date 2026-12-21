"""Protocol and audit tests. Fixtures exercise logic without moving a robot."""
import copy,json,math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from carp_v10n_experiment import *
from carp_v09c_release import sha
from carp_v08b_memory import StrategyMemory
from summarize_v10n import summarize,matched_checkpoint,first_checkpoint
from test_v09c import traces

def model_manifest():
    return {"support":{"local":{"A":{"ranges":{k:[-.5,.5] if k=="cell_yaw_rad" else [0.,1.] for k in FIELDS}}}}}

def geom():
    g={k:.1 for k in FIELDS};g["cell_yaw_rad"]=math.radians(40)
    g["arm_q"]=[0.]*6
    return g

class Tests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(schedule(2700000,2),[("yaw",2700000),("yaw",2700001),("perception",2710000),("perception",2710001)])
        self.assertEqual([block(x,4) for x in range(4)],["early","early","late","late"])
        with self.assertRaises(ValueError):schedule(2700000,3)
    def test_profiles(self):
        for f in FAMILIES:
            for arm in ARMS:
                mod,args=engine_args(arm,f,17,"iam","out","mem","pybullet")
                self.assertEqual(mod,"iam_carp_v09b")
                self.assertEqual("--adaptive" in args,arm=="dynamic_aem")
                self.assertEqual("--measure-perception" in args,f=="perception")
                for k,v in zip(KEYS,PROFILES[f]):self.assertEqual(args[args.index("--"+k)+1],str(v))
                self.assertEqual(args[args.index("--collision-filter")+1],"on")
                self.assertEqual(args[args.index("--scene-policy")+1],"valid")
    def test_novel_valid_sampling(self):
        rows=iter([{3:(0,0,math.radians(x))} for x in (10,40,41)])
        called=[]
        def assess(model,off):
            called.append(off)
            return {},[],[(3,4)] if len(called)==1 else []
        r=choose_novel(None,lambda:next(rows),"valid",3,assess)
        self.assertEqual(r[-1],3);self.assertTrue(within_band(r[0]));self.assertEqual(len(called),2)
        with self.assertRaises(RuntimeError):choose_novel(None,lambda:{3:(0,0,0)},"valid",2,assess)
        with self.assertRaises(ValueError):choose_novel(None,lambda:{3:(0,0,0)},"legacy",2,assess)
    def test_novelty(self):
        bounds=global_bounds(model_manifest());verify_band_novel(bounds)
        out,missing=outside_fields(geom(),bounds)
        self.assertEqual(out,["cell_yaw_rad"]);self.assertEqual(missing,[])
        g=geom();g["cell_yaw_rad"]=None
        self.assertEqual(outside_fields(g,bounds),([],["cell_yaw_rad"]))
        bounds["cell_yaw_rad"][1]=1.
        with self.assertRaises(ValueError):verify_band_novel(bounds)
    def test_persistent_update(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"m.json";scope={"family":"yaw"}
            obs={"initial_failure":"grasp","state_visible":True,**geom()}
            cold=StrategyMemory(path,scope,False)
            self.assertEqual(cold.estimate("yaw","a",obs,.4,0.)["weight"],0)
            aem=StrategyMemory(path,scope,True)
            aem.retain([{"family":"yaw","strategy":"a","observation":obs,"success":1,"seconds":1.}])
            warm=StrategyMemory(path,scope,True)
            self.assertGreater(warm.estimate("yaw","a",obs,.4,0.)["p"],.4)
            self.assertEqual(StrategyMemory(path,scope,False).estimate("yaw","a",obs,.4,0.)["weight"],0)
    def test_match_and_missing(self):
        c={"before":{},"geometry":geom(),"initial_failure":"grasp"}
        self.assertTrue(matched_checkpoint(c,copy.deepcopy(c)))
        d=copy.deepcopy(c);d["geometry"]["arm_q"][0]=.1
        self.assertFalse(matched_checkpoint(c,d))
        self.assertFalse(matched_checkpoint(c,None))
    def test_summary_full_fixture(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);model=root/"models_v07b/manifest.json";model.parent.mkdir()
            def file(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v),encoding="utf-8")
            def rows(p,v):p.write_text("".join(json.dumps(x)+"\n" for x in v),encoding="utf-8")
            file(model,model_manifest());seed=2600000;per=2;seq=schedule(seed,per);hs={"models_v07b/manifest.json":sha(model)}
            file(root/"benchmark_config.json",{"version":"1.0N","phase":"pilot","backend":"stub",
                  "arms":ARMS,"families":FAMILIES,"seed":seed,"per_family":per,"schedule":seq,
                  "settings":PROFILES,"yaw_band_deg":YAW_BAND,"padded_empirical_envelope":global_bounds(model_manifest()),"hashes":hs})
            for j,(f,s) in enumerate(seq):
                i=j%per
                for arm in ARMS:
                    folder=root/f/f"seed_{s}"/arm
                    file(folder/"status.json",{"family":f,"seed":s,"policy":"expanded","exit_code":0,"has_trial":True,"experiment_arm":arm,
                          "index":i,"block":block(i,per)})
                    _,args=engine_args(arm,f,s,"iam",str(folder),"memory","stub")
                    file(folder/"novel_release.json",{"version":"1.0N","arm":arm,"family":f,"seed":s,"backend":"stub","engine":"iam_carp_v09b",
                         "profile":PROFILES[f],"yaw_band_deg":YAW_BAND,"engine_argv":args})
                    rows(folder/"trials.jsonl",[{"metrics":{"seed":s,"success":True,"collisions_total":0,"transfers_ok":1,"transfers_planned":1,"cycle_time_s":40}}])
                    rows(folder/"scenes.jsonl",[{"seed":s,"scenario":f,"policy":"valid","outside":[],"clearance_conflicts":[],"offsets":{"3":[0,0,math.radians(40)]}}])
                    rows(folder/"policy.jsonl",[{"policy":"expanded"}])
                    log,actions,outcomes=traces()
                    for a in actions:a["geometry_before"]=geom()
                    for o in outcomes:o["initial_failure"]="grasp"
                    for e in log:
                        if e["kind"]=="plan":
                            for c in e["candidates"]:
                                c["steps"][0]["source"]="synthetic_prior"
                                c["steps"][0]["reason"]="Out of support: cell_yaw_rad"
                    n=len(actions);before=i*n if arm=="dynamic_aem" else 0
                    if before:
                        # A real prior-memory weight can exist at mission start.
                        # Keep p unchanged to exercise support without adjustment.
                        for c in log[0]["candidates"]:c["steps"][0]["memory_weight"]=1.
                    rows(folder/"actions.jsonl",actions);rows(folder/"planner_v09b.jsonl",log)
                    rows(folder/"episodes_fixture.jsonl",outcomes);rows(folder/"episode_outcomes_v07c.jsonl",outcomes)
                    (folder/"console.txt").write_text("[V09B MEMORY] "+json.dumps({"before":before,"after":before+n,"persistent":arm=="dynamic_aem"}),encoding="utf-8")
                    if arm=="dynamic_aem":file(root/f/arm/"memory.json",{"scope":{"family":f,"backend":"stub","version":"0.9B-action","hashes":hs},"records":[{"family":f}]*(before+n)})
            with patch("summarize_v10n.HERE",root),patch("builtins.print"):
                report=summarize(root)
            self.assertEqual(report["valid_missions"],8)
            self.assertEqual(report["overall"]["ood_matched_first_checkpoint"]["observed"],4)
            self.assertEqual(report["overall"]["ood_matched_first_checkpoint"]["persistent_memory_supported"],2)
            self.assertEqual(report["streams"]["overall"]["change_in_aem_minus_spc_success_gap_pp"],0.)
            self.assertTrue((root/"paired_v10n.csv").exists())
            # Tampering with the recorded scene must invalidate the entire audit.
            p=root/"yaw"/f"seed_{seed}"/"dynamic_aem"/"scenes.jsonl"
            d=json.loads(p.read_text());d["offsets"]["3"][2]=0.;rows(p,[d])
            with patch("summarize_v10n.HERE",root),patch("builtins.print"),self.assertRaisesRegex(RuntimeError,"held-out yaw band"):
                summarize(root)
if __name__=="__main__":unittest.main(verbosity=2)
