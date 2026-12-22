import copy
import unittest
from detection.failure_detector import load_config
from experiments.run_fault_injection import Trial, SCENARIOS, inject, suite_summary
from test_failure_detector import frame

def execute(name, mutate=None, cadence=.2):
    trial=Trial(name,load_config())
    i=0
    while i*cadence<trial.total_sec:
        t=round(i*cadence,6)
        sample=frame(t)
        if mutate:sample=mutate(t,sample)
        trial.step(t,sample)
        i+=1
    return trial

class InjectionTests(unittest.TestCase):
    def test_all_positive_lifecycles(self):
        for name,(_,_,expected) in SCENARIOS.items():
            if not expected:continue
            with self.subTest(name=name):
                r=execute(name).result()
                self.assertEqual(r["result"],"pass",r)
                self.assertEqual(r["control_target_opens"],0)
                self.assertEqual(r["injected_target_opens"],1)
                self.assertEqual(r["injected_target_resolutions"],1)
                self.assertGreaterEqual(r["detection_latency_sec"],0)
                self.assertGreaterEqual(r["resolution_latency_sec"],2)

    def test_negative_control(self):
        r=execute("brief_camera_stale").result()
        self.assertEqual(r["result"],"pass",r)
        self.assertEqual(r["injected_target_opens"],0)
        self.assertGreaterEqual(r["target_evaluations"]["injected:fault"],1)

    def test_source_immutability(self):
        sample=frame(1)
        original=copy.deepcopy(sample)
        for name in SCENARIOS:
            inject(sample,name,load_config())
            self.assertEqual(sample,original)

    def test_real_connection_failure_inconclusive(self):
        r=execute("connection_mask",lambda t,x:None if 12<=t<13 else x).result()
        self.assertEqual(r["result"],"inconclusive")
        self.assertIn("underlying live HTTP failure",r["inconclusive_reasons"])

    def test_control_target_fault_inconclusive(self):
        def change(t,x):
            if 11<=t<16:x["sensors"]["camera"]["age_sec"]=4
            return x
        r=execute("camera_stale",change).result()
        self.assertEqual(r["result"],"inconclusive")
        self.assertGreater(r["control_target_opens"],0)

    def test_duplicate_uptime_inconclusive(self):
        def change(t,x):
            if t==12.2:x["uptime_sec"]=12
            return x
        r=execute("camera_missing",change).result()
        self.assertEqual(r["result"],"inconclusive")
        self.assertIn("duplicate adapter uptime",r["inconclusive_reasons"])

    def test_missing_phase_inconclusive(self):
        t=Trial("camera_missing",load_config())
        for i in range(10):t.step(i*.2,frame(i*.2))
        self.assertEqual(t.result()["result"],"inconclusive")

    def test_non_target_events_reported(self):
        r=execute("lidar_quality",lambda t,x:{**x,"system":{"cpu_percent":100,"memory_percent":20}}).result()
        self.assertEqual(r["result"],"pass")
        self.assertIn("F10:cpu_percent",r["control_other_opened_rules"])
        self.assertIn("F10:cpu_percent",r["injected_other_opened_rules"])
        self.assertEqual(r["additional_non_target_rules"],[])

    def test_full_cli_writes_report(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import json
        from experiments import run_fault_injection as runner
        clock=[0.0]
        def sleep(dt):clock[0]+=dt
        def receive(url,timeout):
            clock[0]+=.01
            return frame(clock[0])
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner.time,"monotonic",lambda:clock[0]), patch.object(runner.time,"sleep",sleep), patch.object(runner,"get_telemetry",receive), patch("sys.argv",["run_fault_injection","--output",tmp]), patch("builtins.print"):
            runner.main()
            directories=list(Path(tmp).iterdir())
            self.assertEqual(len(directories),1)
            folder=directories[0]
            report=json.loads((folder/"summary.json").read_text())
            self.assertEqual(report["counts"],{"pass":5})
            self.assertEqual(report["completed_trials"],5)
            self.assertTrue((folder/"results.csv").exists())
            for trial in report["trials"]:
                self.assertTrue((folder/trial["trial_id"]/"events.jsonl").exists())
                self.assertTrue((folder/trial["trial_id"]/"observations.jsonl").exists())

    def test_summary_excludes_inconclusive_denominator(self):
        a=execute("camera_stale").result()
        b=execute("camera_missing",lambda t,x:None if t==12 else x).result()
        neg=execute("brief_camera_stale").result()
        s=suite_summary([a,b,neg],3,load_config(),False)
        self.assertEqual(s["evaluable_positive_trials"],1)
        self.assertEqual(s["positive_full_lifecycle_passes"],1)
        self.assertEqual(s["evaluable_negative_trials"],1)
        self.assertEqual(s["negative_trials_without_target_warning"],1)

if __name__=="__main__":unittest.main()
