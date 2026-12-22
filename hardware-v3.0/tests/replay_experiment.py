"""Replay actual experiment CSV without inventing missing telemetry fields."""
import argparse
import json
import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from detection.failure_detector import FailureDetector, load_config, DEFAULT_CONFIG
from event_logging.event_logger import EventLogger

def number(row, column):
    try:
        value = float(row[column])
        return value if __import__("math").isfinite(value) else None
    except (ValueError, TypeError, KeyError):
        return None

def adapt(row):
    sensors = {}
    for name, column in (("lidar","LiDAR"), ("camera","Camera"), ("odometry","Odom"),
                         ("odometry_raw","RawOdom"), ("imu_filtered","IMU")):
        sensors[name] = {"rate_hz": number(row,column), "data": {}}
    sensors["lidar"]["data"]["valid_percent"] = number(row,"LiDAR_Valid")
    sensors["odometry"]["data"]["yaw_deg"] = number(row,"Yaw")
    sensors["odometry_raw"]["data"]["yaw_deg"] = number(row,"RawYaw")
    sensors["imu_filtered"]["data"]["acceleration_magnitude"] = number(row,"AccelMagnitude")
    steady = row.get("Steady","").strip().lower()
    sensors["imu_steady_state"] = {"data":{"steady": {"true": True, "false": False}.get(steady)}}
    return {"uptime_sec": number(row,"Uptime"),
            "sensors": sensors,
            "system": {"cpu_percent": number(row,"CPU"), "memory_percent": number(row,"Memory")},
            "camera_jpeg": {"rate_hz": number(row,"JPEG"), "age_sec":number(row,"JPEG_Age"),
                            "error_count":number(row,"JPEG_Errors")}}

def replay(path, detector, logger):
    transitions = {}
    start = None
    count = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "Timestamp" not in reader.fieldnames:
            raise ValueError("CSV must contain Timestamp with ISO 8601 timestamps")
        for row in reader:
            stamp = datetime.fromisoformat(row["Timestamp"].replace("Z","+00:00"))
            if start is None:
                start = stamp
            t = (stamp - start).total_seconds()
            events = detector.step(t, adapt(row))
            logger.write(events)
            for e in events:
                name = e["phase"] + ":" + e["rule"]
                transitions[name] = transitions.get(name,0)+1
            count += 1
    if not count:
        raise ValueError("CSV has no data rows")
    result = detector.report()
    result.update({"input_csv":str(path), "samples":count, "duration_sec":t,
                   "event_counts":transitions, "config":detector.c,
                   "limitations":[
                       "CSV does not establish individual stream status or freshness except JPEG age.",
                       "Missing columns remain unknown; aggregate Receiving does not imply per-stream freshness.",
                       "No connection failures can be inferred from a successful-sample CSV.",
                       "Stationarity in replay is operator-declared; raw velocities are not recorded.",
                       "Events are based on recorded sample cadence, not the original ROS message cadence."
                   ]})
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--output",type=Path,default=ROOT/"runtime"/"failure_detection")
    p.add_argument("--stationary",action="store_true",help="Declare that the recorded experiment was stationary")
    args=p.parse_args()
    detector=FailureDetector(load_config(args.config),stationary=args.stationary,replay=True)
    logger=EventLogger(args.output,"replay")
    result=replay(args.csv,detector,logger)
    print(json.dumps({"samples":result["samples"],"duration_sec":result["duration_sec"],
                      "event_counts":result["event_counts"],"active_rules":[e["rule"] for e in result["active_events"]]},indent=2))
    print("Summary:",logger.finish(result))
    print("Unknown evidence is not a pass; see rule_coverage in summary.json.")

if __name__=="__main__":
    main()
