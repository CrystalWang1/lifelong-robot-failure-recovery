from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from recovery.camera_recovery import RobotIO, Evidence, run, parse, healthy

class Clock:
    def __init__(self):self.t=0.0
    def now(self):return self.t
    def sleep(self,dt):self.t+=dt

class Log:
    def __init__(self,clock): self.clock=clock;self.events=[]
    def emit(self,event,**data):
        self.events.append((event,data))
        return self.clock.now()

class FakeIO:
    def __init__(self,clock,active=True,can_resume=True,ack=True,jpeg_ok=True,static=False):
        self.clock=clock
        self.active=active
        self.can_resume=can_resume
        self.ack=ack
        self.jpeg_ok=jpeg_ok
        self.static=static
        self.n=100
        self.age=0.01 if active else 3
        self.commands=[]
    def telemetry(self):
        if self.active and not self.static:
            self.n+=2
            self.age=.04
        elif not self.active:
            self.age+=.25
        return {"uptime":self.clock.now()+100,"camera_status":"receiving" if self.active else "stale",
                "camera_age":self.age,"camera_count":self.n,"camera_rate":15,
                "jpeg_status":"receiving" if self.active else "stale","jpeg_age":self.age,
                "jpeg_count":self.n,"jpeg_rate":8,"jpeg_errors":0}
    def capture(self,enabled):
        self.commands.append(enabled)
        self.clock.sleep(.5)
        if not enabled:self.active=False;self.age=1.4
        elif self.can_resume:self.active=True;self.age=.04
        return {"service_response_observed":self.ack,"reported_success_flag":False,
                "returncode":0,"operation":"resume_capture" if enabled else "pause_capture"}
    def jpeg(self):
        return {"valid_jpeg":self.jpeg_ok and self.active,"sequence":self.n,
                "age_sec":self.age,"size_bytes":20000}

def execute(mode,**kwargs):
    clock=Clock();logger=Log(clock);io=FakeIO(clock,**kwargs)
    result=run(mode,io,logger,clock.now,clock.sleep)
    return result,io,logger

class CameraRecoveryTests(unittest.TestCase):
    def test_probe_read_only(self):
        r,io,_=execute("probe")
        self.assertEqual(r["status"],"healthy")
        self.assertEqual(io.commands,[])

    def test_trial_complete_with_false_service_flag(self):
        r,io,_=execute("trial")
        self.assertEqual(r["status"],"verified",r)
        self.assertEqual(io.commands,[False,True])
        self.assertFalse(r["resume_response"]["reported_success_flag"])
        self.assertTrue(r["verification_passed"])
        self.assertGreaterEqual(r["verification_latency_sec"],2)
        self.assertFalse(r["fallback_attempted"])

    def test_recover_only_does_not_pause(self):
        r,io,_=execute("recover",active=False)
        self.assertEqual(r["status"],"verified",r)
        self.assertEqual(io.commands,[True])

    def test_recover_healthy_refuses_action(self):
        r,io,_=execute("recover")
        self.assertEqual(r["status"],"precondition_not_verified")
        self.assertEqual(io.commands,[])

    def test_failed_restoration_fallback(self):
        r,io,_=execute("trial",can_resume=False)
        self.assertEqual(r["status"],"recovery_not_verified")
        self.assertEqual(io.commands,[False,True,True])
        self.assertTrue(r["fallback_attempted"])
        self.assertFalse(r["verification_passed"])

    def test_unconfirmed_stop_fallback(self):
        r,io,_=execute("trial",ack=False)
        self.assertEqual(r["status"],"fault_injection_response_unconfirmed")
        self.assertEqual(io.commands,[False,True])

    def test_unconfirmed_resume_not_success(self):
        r,io,_=execute("recover",active=False,ack=False)
        self.assertEqual(r["status"],"restored_action_unconfirmed")
        self.assertTrue(r["verification_passed"])

    def test_cached_frames_do_not_pass_baseline(self):
        r,io,_=execute("trial",static=True)
        self.assertEqual(r["status"],"baseline_not_verified")
        self.assertEqual(io.commands,[])

    def test_bad_jpeg_no_trial(self):
        r,io,_=execute("trial",jpeg_ok=False)
        self.assertEqual(r["status"],"baseline_not_verified")
        self.assertEqual(io.commands,[])

    def test_bad_jpeg_post_recovery(self):
        r,io,_=execute("recover",active=False,jpeg_ok=False)
        self.assertEqual(r["status"],"recovery_not_verified")
        self.assertTrue(r["command_sent"])

    def test_invalid_schema(self):
        with self.assertRaises(ValueError):parse({"schema_version":2,"motion_interface":True})
        with self.assertRaises(ValueError):parse({"schema_version":1,"motion_interface":False})

    def test_parse_live_telemetry(self):
        x=parse({"schema_version":2,"mode":"observation_only","motion_interface":False,"uptime_sec":2,
                 "sensors":{"camera":{"status":"receiving","message_count":31,"age_sec":.01,"rate_hz":15}},
                 "camera_jpeg":{"status":"receiving","encoded_count":20,"age_sec":.02,"rate_hz":8,"error_count":0}})
        self.assertTrue(healthy(x))
        self.assertEqual(x["jpeg_count"],20)

    def test_service_cli_fixed_and_false_flag(self):
        from subprocess import CompletedProcess
        with patch("recovery.camera_recovery.subprocess.run") as call:
            call.return_value=CompletedProcess([],0,"response: std_srvs.srv.SetBool_Response(success=False, message='Start Capturing')","")
            result=RobotIO("127.0.0.1").capture(True)
            self.assertTrue(result["service_response_observed"])
            self.assertFalse(result["reported_success_flag"])
            self.assertEqual(call.call_args.args[0],["ros2","service","call","/set_capture","std_srvs/srv/SetBool","{data: true}"])
            self.assertFalse(call.call_args.kwargs.get("shell",False))

    def test_summary_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=Evidence(tmp,"probe")
            e.emit("test",value=1)
            e.finish({"status":"healthy"})
            self.assertEqual(json.loads((e.folder/"summary.json").read_text())["status"],"healthy")
            self.assertTrue(e.log_path.exists())

if __name__=="__main__":
    unittest.main()
