"""Release tests: real symbolic search/controller, simulated adapter, no physical motion."""
import copy,json,tempfile,unittest
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from unittest.mock import patch
from carp_v09a_registry import CATALOG
from carp_v09b_planner import rank_plans,run_recovery
from carp_v09c_release import ARMS,DISPATCH,child_args,scenes
from summarize_v09c import audit_dynamic,parse_memory,compare,main

@dataclass(frozen=True)
class State:
    visible: bool=False
    reachable: bool=False
    trajectory: bool=False
    grasped: bool=False
    viewpoint: bool=False
    safe: bool=True
@dataclass(frozen=True)
class Skill:
    name: str
    pre: dict
    effects: dict
    cost: float
    def feasible(self,s):return s.safe and all(getattr(s,k)==v for k,v in self.pre.items())

class Robot:
    def __init__(self,fail=False,unsafe=False):
        self.s=State();self.rows=[];self.fail=fail;self.unsafe=unsafe
        self.failed=False;self.stopped=False
    def observe(self):return self.s
    def available_skills(self):
        names=["REACQUIRE_OBJECT","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH"]
        if self.failed:names.remove("RETRY_GRASP")
        return [Skill(n,dict(CATALOG[n].preconditions),dict(CATALOG[n].legacy_effects),CATALOG[n].cost) for n in names]
    def execute(self,a):
        before=self.s;self.ok=True
        if self.unsafe:self.s=replace(self.s,safe=False);self.ok=False
        elif self.fail and not self.failed and a.name=="RETRY_GRASP":
            self.failed=True;self.ok=False;self.s=replace(self.s,visible=False,reachable=False,trajectory=False)
        else:self.s=replace(self.s,**dict(CATALOG[a.name].success_effects))
        self.rows.append({"episode":"e","cell":3,"step":len(self.rows)+1,"action":a.name,
                          "before":asdict(before),"after":asdict(self.s),"safe_after":self.s.safe,"verified":self.ok})
    def verify(self,*a):return self.ok
    def goal(self,s):return s.safe and s.grasped
    def safe_stop(self):self.stopped=True

class Memory:
    def prepare(self,*a):return a
    def retain(self,*a):pass

def traces(fail=False,unsafe=False,max_steps=10):
    r=Robot(fail,unsafe);logs=[]
    def scorer(s,a,root):
        p={"RETRY_GRASP":.95,"RETRY_GRASP_HIGH":.65}.get(a.name,.9)
        return {"p":p,"prior_p":p,"memory_weight":0.,"source":"empirical_local" if root else "synthetic_prior","measured_root":root}
    outcome=run_recovery(r,lambda s,b:rank_plans(s,b,scorer),Memory(),Memory(),
        lambda e:logs.append({"episode":"e","cell":3,**e}),lambda x:None,max_steps=max_steps)
    return logs,r.rows,[{"episode":"e","cell":3,"steps":len(r.rows),"result":outcome}]

class Tests(unittest.TestCase):
    def test_dispatch(self):
        for a in ARMS:
            mod,args=child_args(a,"perception",17,"iam","out","memory","pybullet")
            self.assertEqual(mod,DISPATCH[a][0]);self.assertEqual("--adaptive" in args,a in ("checkpoint_aem","dynamic_aem"))
            self.assertEqual("--memory-file" in args,a!="legacy")
            self.assertEqual(args[args.index("--collision-filter")+1],"on")
            self.assertIn("--direct",args);self.assertIn("--measure-perception",args)
    def test_schedule(self):
        self.assertEqual(scenes(["yaw","dock"],2500000,2),[("yaw",2500000),("yaw",2500001),("dock",2520000),("dock",2520001)])
        with self.assertRaises(ValueError):scenes(["yaw","yaw"],2500000,3)
    def test_keep(self):
        st,le,_=audit_dynamic(*traces())
        self.assertEqual(st["KEEP"],2);self.assertEqual(st["executed"],3);self.assertEqual(le,{3:1,2:1,1:1})
    def test_replan(self):
        st,_,examples=audit_dynamic(*traces(fail=True))
        self.assertGreater(st["REPLAN"],0);self.assertEqual(examples[0]["result"],"SUCCESS")
    def test_stop(self):
        self.assertEqual(audit_dynamic(*traces(unsafe=True))[0]["unsafe_after"],1)
        self.assertEqual(audit_dynamic(*traces(max_steps=1))[0]["executed"],1)
    def test_bad_action(self):
        logs,rows,out=traces();rows[0]["action"]="REPLAN_ARM"
        with self.assertRaisesRegex(ValueError,"Selected/executed"):audit_dynamic(logs,rows,out)
    def test_bad_cost(self):
        logs,rows,out=traces();logs[0]["candidates"][0]["rank_cost"]+=.1
        with self.assertRaisesRegex(ValueError,"Rank cost"):audit_dynamic(logs,rows,out)
    def test_bad_future_source(self):
        logs,rows,out=traces();logs[0]["candidates"][0]["steps"][1]["source"]="empirical_local"
        with self.assertRaisesRegex(ValueError,"Future state"):audit_dynamic(logs,rows,out)
    def test_bad_keep(self):
        logs,rows,out=traces(fail=True)
        next(e for e in logs if e.get("mode")=="REPLAN")["mode"]="KEEP"
        with self.assertRaisesRegex(ValueError,"Invalid KEEP"):audit_dynamic(logs,rows,out)
    def test_memory(self):
        self.assertEqual(parse_memory('[V09B MEMORY] {"before":98,"after":100,"persistent":true}',"dynamic_aem",98,4),{"before":98,"after":100})
        self.assertEqual(parse_memory('[V09B MEMORY] {"before":0,"after":4,"persistent":false}',"dynamic_spc",99,4),{"before":0,"after":4})
        with self.assertRaisesRegex(ValueError,"chronology"):parse_memory('[V09B MEMORY] {"before":0,"after":4,"persistent":true}',"dynamic_aem",99,4)
    def test_paired(self):
        a=[{"success":True,"seconds":4,"actions":2},{"success":False,"seconds":2,"actions":1}]
        b=[{"success":True,"seconds":5,"actions":3},{"success":True,"seconds":6,"actions":2}]
        v=compare(a,b);self.assertEqual(v["success_delta_percentage_points"],50);self.assertEqual(v["mean_paired_cycle_delta_both_success_s"],1)
    def test_complete_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);f="yaw";seed=2300000
            cfg={"version":"0.9C","families":[f],"seed":seed,"per_family":1,"schedule":[[f,seed]],"arms":list(ARMS),"phase":"pilot","backend":"stub"}
            def file(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj),encoding="utf-8")
            def rows(p,objs):p.write_text("".join(json.dumps(x)+"\n" for x in objs),encoding="utf-8")
            file(root/"benchmark_config.json",cfg)
            for arm in ARMS:
                folder=root/f/f"seed_{seed}"/arm
                file(folder/"status.json",{"family":f,"seed":seed,"policy":DISPATCH[arm][1],"exit_code":0,"has_trial":True,"experiment_arm":arm})
                file(folder/"release.json",{"version":"0.9C","arm":arm,"family":f,"seed":seed,"backend":"stub","engine":DISPATCH[arm][0]})
                rows(folder/"trials.jsonl",[{"metrics":{"seed":seed,"success":True,"collisions_total":0,"transfers_ok":1,"transfers_planned":1,"cycle_time_s":40}}])
                rows(folder/"scenes.jsonl",[{"seed":seed,"scenario":f,"policy":"valid","outside":[],"clearance_conflicts":[],"offsets":{}}])
                rows(folder/"policy.jsonl",[{"policy":DISPATCH[arm][1]}])
                n=0
                if arm.startswith("dynamic"):
                    logs,actions,outcomes=traces(fail=True);n=len(actions)
                    rows(folder/"planner_v09b.jsonl",logs);rows(folder/"actions.jsonl",actions)
                    rows(folder/"episodes_test.jsonl",outcomes);rows(folder/"episode_outcomes_v07c.jsonl",outcomes)
                console=""
                if arm.startswith("dynamic"):console="[V09B MEMORY] "+json.dumps({"before":0,"after":n,"persistent":arm=="dynamic_aem"})
                elif arm=="checkpoint_aem":console='[V08B MEMORY] {"before":0,"after":0,"verified_outcomes":0}'
                (folder/"console.txt").write_text(console,encoding="utf-8")
                if arm in ("checkpoint_aem","dynamic_aem"):file(root/f/arm/"memory.json",{"scope":{"family":f},"records":[{}]*n})
            with patch("sys.argv",["summarize_v09c.py",str(root)]),patch("builtins.print"):main()
            self.assertEqual(json.loads((root/"summary_v09c.json").read_text())["valid_missions"],4)
            self.assertTrue((root/"demo_trace_v09c.json").exists())

if __name__=="__main__":unittest.main(verbosity=2)
