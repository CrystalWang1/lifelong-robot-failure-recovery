import copy
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from detection.failure_detector import FailureDetector, load_config, delta_angle
from event_logging.event_logger import EventLogger
from replay_experiment import adapt, replay

def frame(t=0, yaw=0, raw_yaw=0):
    c = load_config()
    sensors = {name: {"status":"receiving","rate_hz":s["min_hz"]*1.3,"age_sec":0.01,
                      "data":{}} for name,s in c["sensors"].items() if name!="camera_jpeg"}
    sensors["lidar"]["data"] = {"valid_percent":98}
    sensors["odometry"]["data"] = {"yaw_deg":yaw}
    sensors["odometry_raw"]["data"] = {"yaw_deg":raw_yaw,"linear_velocity":[0,0,0],"angular_velocity":[0,0,0]}
    sensors["imu_filtered"]["data"] = {"acceleration_magnitude":9.80665}
    sensors["imu_steady_state"]["data"] = {"steady":True}
    return {"schema_version":2,"mode":"observation_only","motion_interface":False,
            "uptime_sec":t,"system":{"cpu_percent":40,"memory_percent":23},"sensors":sensors,
            "camera_jpeg":{"status":"receiving","age_sec":0.05,"rate_hz":9,"error_count":0}}

def run(d, start, end, make=frame):
    events=[]
    for i in range(start,end+1):
        events.extend(d.step(i,make(i)))
    return events

def keys(events,phase="opened"):
    return [e["rule"] for e in events if e["phase"]==phase]

class Tests(unittest.TestCase):
    def test_nominal_stationary(self):
        d=FailureDetector(stationary=True)
        self.assertEqual(run(d,0,80),[])
        self.assertTrue(d.stationary_eligible)

    def test_missing(self):
        d=FailureDetector()
        def f(t):
            data=frame(t)
            del data["sensors"]["lidar"]
            return data
        e=run(d,0,10,f)
        self.assertIn("F01:lidar",keys(e))
        self.assertNotIn("F02:lidar",keys(e))

    def test_stale(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["sensors"]["camera"]["age_sec"]=2; return x
        self.assertIn("F02:camera",keys(run(d,0,9,f)))
        self.assertIn("F02:camera",keys(run(d,10,13),"resolved"))

    def test_rate_persistence_and_hysteresis(self):
        d=FailureDetector()
        def f(t,hz=6):
            x=frame(t); x["sensors"]["camera"]["rate_hz"]=hz; return x
        run(d,0,5)
        self.assertEqual(run(d,6,9,f),[])
        self.assertEqual(run(d,10,10),[])
        opened=run(d,11,16,f)
        self.assertEqual(keys(opened),["F03:camera"])
        self.assertEqual(run(d,17,20,lambda t:f(t,8.2)),[])
        resolved=run(d,21,23,lambda t:f(t,9))
        self.assertEqual(keys(resolved,"resolved"),["F03:camera"])
        self.assertEqual(opened[0]["event_id"],resolved[0]["event_id"])

    def test_jpeg_counter(self):
        d=FailureDetector()
        def f(t,n):
            x=frame(t); x["camera_jpeg"]["error_count"]=n; return x
        self.assertEqual(d.step(0,f(0,5)),[])
        e=d.step(1,f(1,6))
        self.assertEqual(keys(e),["F04:jpeg_errors"])
        self.assertEqual(keys(run(d,2,4,lambda t:f(t,6)),"resolved"),["F04:jpeg_errors"])

    def test_lidar_quality(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["sensors"]["lidar"]["data"]["valid_percent"]=75; return x
        self.assertEqual(keys(run(d,0,4,f)),["F05:lidar_validity"])

    def test_drift_and_divergence(self):
        d=FailureDetector(stationary=True)
        e=run(d,0,130,lambda t:frame(t,yaw=t*.062))
        self.assertIn("F06:heading_drift",keys(e))
        self.assertIn("F08:heading_divergence",keys(e))
        self.assertNotIn("F07:heading_jump",keys(e))

    def test_wrap(self):
        self.assertEqual(delta_angle(-179,179),2)
        d=FailureDetector(stationary=True)
        e=run(d,0,70,lambda t:frame(t,yaw=((179+t*.01+180)%360)-180,raw_yaw=179))
        self.assertEqual(e,[])

    def test_jump(self):
        d=FailureDetector(stationary=True)
        d.step(0,frame(0,yaw=179))
        self.assertEqual(d.step(1,frame(1,yaw=-179)),[])
        self.assertIn("F07:heading_jump",keys(d.step(2,frame(2,yaw=-140))))

    def test_steady_and_acceleration(self):
        d=FailureDetector(stationary=True)
        def f(t):
            x=frame(t)
            x["sensors"]["imu_filtered"]["data"]["acceleration_magnitude"]=9.46
            x["sensors"]["imu_steady_state"]["data"]["steady"]=False
            return x
        self.assertEqual(set(keys(run(d,0,12,f))),{"F09:imu_not_steady","F11:acceleration_bias"})

    def test_stationary_gate(self):
        for declared in (False,True):
            d=FailureDetector(stationary=declared)
            def f(t):
                x=frame(t,yaw=t*.1)
                x["sensors"]["odometry_raw"]["data"]["linear_velocity"]=[.1,0,0]
                x["sensors"]["imu_steady_state"]["data"]["steady"]=False
                x["sensors"]["imu_filtered"]["data"]["acceleration_magnitude"]=9.46
                return x
            self.assertEqual(run(d,0,80,f),[])
            self.assertFalse(d.stationary_eligible)

    def test_missing_velocity_unknown(self):
        d=FailureDetector(stationary=True)
        x=frame(0); x["sensors"]["odometry_raw"]["data"].pop("linear_velocity")
        d.step(0,x)
        self.assertFalse(d.stationary_eligible)
        self.assertEqual(d.report()["rule_coverage"]["F06:heading_drift"]["evaluated"],0)

    def test_resources(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["system"]={"cpu_percent":90,"memory_percent":84}; return x
        self.assertEqual(set(keys(run(d,0,11,f))),{"F10:cpu_percent","F10:memory_percent"})

    def test_connection(self):
        d=FailureDetector()
        for t in (0,1): self.assertEqual(d.step(t,None),[])
        self.assertEqual(keys(d.step(2,None)),["F12:connection"])
        d.step(3,frame(3)); d.step(4,None)
        self.assertEqual(keys(run(d,5,7),"resolved"),["F12:connection"])

    def test_gap_breaks_persistence(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["system"]["cpu_percent"]=95; return x
        self.assertEqual(run(d,0,9,f),[])
        self.assertEqual(run(d,25,33,f),[])
        self.assertIn("F10:cpu_percent", keys(run(d,34,35,f)))

    def test_unknown_does_not_resolve(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["sensors"]["lidar"]["data"]["valid_percent"]=30; return x
        self.assertIn("F05:lidar_validity",keys(run(d,0,4,f)))
        def unknown(t):
            x=frame(t); x["sensors"]["lidar"]["data"]={}; return x
        self.assertEqual(run(d,5,10,unknown),[])
        self.assertIn("F05:lidar_validity",[e["rule"] for e in d.report()["active_events"]])

    def test_restart_interrupts(self):
        d=FailureDetector()
        def f(t):
            x=frame(t); x["system"]["cpu_percent"]=99; return x
        run(d,0,11,f)
        e=d.step(12,frame(0))
        self.assertIn("F10:cpu_percent",keys(e,"interrupted"))
        self.assertNotIn("F10:cpu_percent",keys(e,"resolved"))

    def test_replay_unknown_rule_coverage(self):
        d=FailureDetector(stationary=True,replay=True)
        row={"LiDAR":"10","Yaw":"40","RawYaw":"0","Receiving":"9","Steady":"False","AccelMagnitude":"9.46"}
        e=run(d,0,12,lambda t:adapt(row))
        self.assertIn("F09:imu_not_steady",keys(e))
        self.assertIn("F11:acceleration_bias",keys(e))
        for key in ("F01:camera","F02:camera","F03:camera","F12:connection"):
            self.assertEqual(d.coverage.get(key,{}).get("evaluated",0),0)
        self.assertFalse(any(k.startswith(("F01:","F02:")) for k in keys(e)))

    def test_replay_csv_and_logger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"synthetic.csv"
            with path.open("w",newline="",encoding="utf-8") as out:
                w=csv.DictWriter(out,fieldnames=["Timestamp","Yaw","RawYaw","Steady","AccelMagnitude","JPEG_Age"])
                w.writeheader()
                start=datetime(2026,1,1,tzinfo=timezone.utc)
                for t in range(125):
                    w.writerow({"Timestamp":(start+timedelta(seconds=t)).isoformat(),
                                "Yaw":t*.062,"RawYaw":0,"Steady":False,"AccelMagnitude":9.46,"JPEG_Age":.1})
            d=FailureDetector(stationary=True,replay=True)
            log=EventLogger(tmp,"synthetic")
            report=replay(path,d,log)
            self.assertEqual(report["samples"],125)
            self.assertEqual({k for k in report["event_counts"] if k.startswith("opened:")},
                             {"opened:F06:heading_drift","opened:F08:heading_divergence","opened:F09:imu_not_steady","opened:F11:acceleration_bias"})
            self.assertTrue(log.finish(report).exists())
            self.assertEqual(len(log.path.read_text().splitlines()),4)

    def test_duplicate_adapter_sample(self):
        d=FailureDetector(stationary=True)
        d.step(0,frame(0))
        x=frame(0,yaw=50)
        self.assertEqual(d.step(1,x),[])
        self.assertFalse(d.stationary_eligible)
        self.assertEqual(d.step(2,frame(2,yaw=50)),[])

    def test_http_schema(self):
        from unittest.mock import patch, MagicMock
        from detection.failure_monitor import get_telemetry
        import json
        with patch("detection.failure_monitor.urlopen") as open_url:
            response=MagicMock()
            response.__enter__.return_value=response
            open_url.return_value=response
            response.read.return_value=json.dumps(frame(1)).encode()
            self.assertEqual(get_telemetry("http://example.invalid/telemetry",2)["schema_version"],2)
            response.read.return_value=b'{"schema_version":2,"motion_interface":true}'
            with self.assertRaises(ValueError):
                get_telemetry("http://example.invalid/telemetry",2)

    def test_timestamp_order(self):
        d=FailureDetector()
        d.step(0,frame(0))
        with self.assertRaises(ValueError): d.step(0,frame(0))

if __name__=="__main__":
    unittest.main()
