"""Controlled telemetry-copy injection on live MentorPi observations.

Read-only GETs; no ROS publishers, robot control, sensor disconnection or
modification of the real telemetry. A matched shadow detector gets every
unmodified response. Both detectors are newly initialized for each trial.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from detection.failure_detector import FailureDetector, load_config, DEFAULT_CONFIG
from detection.failure_monitor import get_telemetry

# (target rule, nominal perturbation length, should open)
SCENARIOS = {
    "camera_missing": ("F01:camera", 8.0, True),
    "camera_stale": ("F02:camera", 8.0, True),
    "lidar_quality": ("F05:lidar_validity", 8.0, True),
    "connection_mask": ("F12:connection", 8.0, True),
    "brief_camera_stale": ("F02:camera", 0.8, False),
}

def inject(sample, scenario, config):
    if sample is None or scenario=="connection_mask":
        return None
    result=deepcopy(sample)
    if scenario=="camera_missing":
        result["sensors"].pop("camera",None)
    elif scenario in ("camera_stale","brief_camera_stale"):
        camera=result["sensors"].setdefault("camera",{})
        camera["status"]="stale"
        camera["age_sec"]=config["sensors"]["camera"]["max_age"]+1.0
    elif scenario=="lidar_quality":
        # Modify the summary metric used by F05, not actual scan points.
        lidar=result["sensors"].setdefault("lidar",{})
        lidar.setdefault("data",{})["valid_percent"]=max(0,config["lidar_valid_min_pct"]-30)
    else:
        raise ValueError("Unknown scenario")
    return result

def observed(sample, target):
    """Minimal evidence used in a target rule; no raw images or scan arrays."""
    if target=="F12:connection":
        return {"request_available":sample is not None}
    if sample is None:
        return None
    name="lidar" if target=="F05:lidar_validity" else "camera"
    value=sample.get("sensors",{}).get(name)
    if not isinstance(value,dict):
        return {"present":False}
    def scalar(v):
        if isinstance(v,float) and not math.isfinite(v):
            return None
        return v if isinstance(v,(str,int,float,bool)) or v is None else None
    return {"present":True,"status":scalar(value.get("status")),
            "age_sec":scalar(value.get("age_sec")),
            "rate_hz":scalar(value.get("rate_hz")),
            "valid_percent": scalar((value.get("data") or {}).get("valid_percent"))}

class Trial:
    def __init__(self,name,config,baseline_sec=10,recovery_sec=8):
        self.name=name
        self.rule,self.fault_sec,self.expect_open=SCENARIOS[name]
        self.baseline_sec=max(float(baseline_sec),config["startup_grace_sec"]+3)
        self.recovery_sec=max(float(recovery_sec),config["clear_sec"]+4)
        if not self.expect_open and self.fault_sec >= config["stale_sec"]:
            raise ValueError("Negative-control duration must be below stale persistence threshold")
        positive_min={"camera_missing":config["missing_sec"],"camera_stale":config["stale_sec"],
                      "lidar_quality":config["lidar_valid_sec"],
                      "connection_mask":config["connection_failures"]/config["poll_hz"]}
        if self.expect_open and self.fault_sec<=positive_min[name]+1:
            raise ValueError("Fault duration too short for configured persistence")
        self.config=config
        # Stationary localization checks excluded from this narrowly targeted experiment.
        self.control=FailureDetector(config,stationary=False)
        self.treated=FailureDetector(config,stationary=False)
        self.events=[]
        self.phase_samples=Counter()
        self.coverage=Counter()
        self.real_failures=0
        self.gaps=0
        self.restarts=0
        self.duplicates=0
        self.prev_time=None
        self.prev_uptime=None
        self.first_fault=self.first_recovery=None
        self.total_sec=self.baseline_sec+self.fault_sec+self.recovery_sec

    def phase(self,t):
        if t<self.baseline_sec: return "baseline"
        if t<self.baseline_sec+self.fault_sec: return "fault"
        return "recovery"

    def step(self,t,sample,error=None):
        phase=self.phase(t)
        if self.prev_time is not None and t-self.prev_time>self.config["max_sample_gap_sec"]:
            self.gaps+=1
        self.prev_time=t
        self.phase_samples[phase]+=1
        if sample is None:
            self.real_failures+=1
        else:
            uptime=sample.get("uptime_sec")
            if isinstance(uptime,(int,float)) and not isinstance(uptime,bool):
                if self.prev_uptime is not None and uptime<self.prev_uptime:self.restarts+=1
                if self.prev_uptime is not None and uptime==self.prev_uptime:self.duplicates+=1
                self.prev_uptime=uptime
        if phase=="fault" and self.first_fault is None:self.first_fault=t
        if phase=="recovery" and self.first_recovery is None:self.first_recovery=t
        treated=inject(sample,self.name,self.config) if phase=="fault" else sample
        injected_error=("controlled_telemetry_mask" if phase=="fault" and sample is not None and treated is None else error)
        entries=[]
        for arm,detector,data,err in (("control",self.control,sample,error),("injected",self.treated,treated,injected_error)):
            before=detector.coverage.get(self.rule,{}).get("evaluated",0)
            events=detector.step(t,data,connection_error=err)
            after=detector.coverage.get(self.rule,{}).get("evaluated",0)
            self.coverage[(arm,phase)]+=after-before
            for event in events:
                row={"arm":arm,"phase_at_event":phase,**event}
                self.events.append(row)
                entries.append(row)
        obs={"time_sec":t,"phase":phase,"real_request_success":sample is not None,
             "real_error":error,"control":observed(sample,self.rule),"injected":observed(treated,self.rule)}
        return entries,obs

    def result(self):
        target=[e for e in self.events if e["rule"]==self.rule]
        opened=[e for e in target if e["arm"]=="injected" and e["phase"]=="opened"]
        resolved=[e for e in target if e["arm"]=="injected" and e["phase"]=="resolved"]
        control_open=[e for e in target if e["arm"]=="control" and e["phase"]=="opened"]
        actual_fault=None if self.first_fault is None or self.first_recovery is None else self.first_recovery-self.first_fault
        invalid=[]
        if self.real_failures:invalid.append("underlying live HTTP failure")
        if self.gaps:invalid.append("sampling gap exceeded threshold")
        if self.restarts:invalid.append("adapter restart")
        if self.duplicates:invalid.append("duplicate adapter uptime")
        if any(self.phase_samples[k]==0 for k in ("baseline","fault","recovery")):invalid.append("missing experiment phase")
        if any(self.coverage[(arm,phase)]<1 for arm in ("control","injected") for phase in ("baseline","fault","recovery")):
            invalid.append("target rule not evaluated in all phases")
        if control_open:invalid.append("target warning also opened in unmodified control")
        if not self.expect_open and actual_fault is not None and actual_fault>=self.config["stale_sec"]:
            invalid.append("brief perturbation lasted at least persistence threshold")
        if self.expect_open and actual_fault is not None and actual_fault<self.fault_sec-1:
            invalid.append("effective perturbation shortened")
        success=False
        if self.expect_open:
            success=(len(opened)==1 and opened[0]["phase_at_event"]=="fault" and
                     len(resolved)==1 and resolved[0]["phase_at_event"]=="recovery" and
                     resolved[0]["event_id"]==opened[0]["event_id"])
        else:
            success=not opened
        status="inconclusive" if invalid else "pass" if success else "fail"
        other=[e for e in self.events if e["rule"]!=self.rule and e["phase"]=="opened"]
        control_other=sorted({e["rule"] for e in other if e["arm"]=="control"})
        treated_other=sorted({e["rule"] for e in other if e["arm"]=="injected"})
        return {"scenario":self.name,"target_rule":self.rule,"expected_open":self.expect_open,
                "result":status,"inconclusive_reasons":invalid,
                "first_fault_sec":self.first_fault,"first_recovery_sec":self.first_recovery,
                "effective_fault_sec":actual_fault,
                "detected_sec":opened[0]["time_sec"] if opened else None,
                "resolved_sec":resolved[0]["time_sec"] if resolved else None,
                "detection_latency_sec":opened[0]["time_sec"]-self.first_fault if opened and self.first_fault is not None and opened[0]["phase_at_event"]=="fault" else None,
                "resolution_latency_sec":resolved[0]["time_sec"]-self.first_recovery if resolved and self.first_recovery is not None and resolved[0]["phase_at_event"]=="recovery" else None,
                "injected_target_opens":len(opened),"injected_target_resolutions":len(resolved),
                "control_target_opens":len(control_open),"control_other_opened_rules":control_other,
                "injected_other_opened_rules":treated_other,
                "additional_non_target_rules":sorted(set(treated_other)-set(control_other)),
                "real_request_failures":self.real_failures,"duplicate_uptime_samples":self.duplicates,
                "sample_gaps":self.gaps,"adapter_restarts":self.restarts,
                "phase_samples":dict(self.phase_samples),
                "target_evaluations":{f"{a}:{p}":v for (a,p),v in self.coverage.items()}}

def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def write_line(file,data):
    file.write(json.dumps(data,allow_nan=False)+"\n")
    file.flush()

def suite_summary(results,planned,config,aborted):
    counts=Counter(r["result"] for r in results)
    positives=[r for r in results if r["expected_open"] and r["result"]!="inconclusive"]
    negatives=[r for r in results if not r["expected_open"] and r["result"]!="inconclusive"]
    return {"protocol":"step44a_live_telemetry_copy_injection",
            "live_robot_source":True,"physical_fault_injected":False,"motion_interface":False,
            "automatic_recovery":False,"stationary_localization_checks":False,
            "planned_trials":planned,"completed_trials":len(results),"aborted":aborted,
            "counts":dict(counts),"evaluable_positive_trials":len(positives),
            "positive_full_lifecycle_passes":sum(r["result"]=="pass" for r in positives),
            "evaluable_negative_trials":len(negatives),
            "negative_trials_without_target_warning":sum(r["result"]=="pass" for r in negatives),
            "config":config,"trials":results,
            "limitations":["Faults are injected only into local copies of live telemetry, not physical sensors.",
                           "Resolution means restored unmodified input satisfied the detector's clear rule, not autonomous physical repair.",
                           "Connection mask tests response withholding locally, not actual Wi-Fi outage.",
                           "LiDAR injection changes valid_percent summary metric, not raw scan points.",
                           "Pilot sample size is not a population accuracy estimate; inconclusive trials are retained."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot",default="192.168.68.103")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--output",type=Path,default=ROOT/"runtime"/"fault_injection")
    p.add_argument("--scenario",choices=["all",*SCENARIOS],default="all")
    args=p.parse_args()
    if not 1<=args.repeats<=20:p.error("--repeats must be 1–20")
    c=load_config(args.config)
    if not 0<c["poll_hz"]<=20:p.error("invalid poll_hz")
    scenarios=list(SCENARIOS) if args.scenario=="all" else [args.scenario]
    directory=args.output/(datetime.now(timezone.utc).strftime("step44a_%Y%m%dT%H%M%SZ_")+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False)
    url=f"http://{args.robot}:8082/telemetry"
    print("READ-ONLY LIVE TELEMETRY COPY INJECTION. No robot motion or physical sensor modification.",flush=True)
    print("Evidence directory:",directory,flush=True)
    write_json(directory/"manifest.json",{"protocol":"step44a_live_telemetry_copy_injection","url":url,
        "repeats":args.repeats,"scenarios":scenarios,"config_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "detector_sha256":hashlib.sha256((ROOT/"detection"/"failure_detector.py").read_bytes()).hexdigest(),"config":c})
    results=[]
    aborted=False
    try:
        for repeat in range(1,args.repeats+1):
            for name in scenarios:
                trial=Trial(name,c)
                trial_id=f"{repeat:02d}_{name}"
                folder=directory/trial_id
                folder.mkdir()
                print(f"TRIAL {trial_id}: {trial.rule} | expected_open={trial.expect_open}",flush=True)
                start=time.monotonic()
                prev_phase=None
                with (folder/"observations.jsonl").open("w",encoding="utf-8") as samples,(folder/"events.jsonl").open("w",encoding="utf-8") as events:
                    while time.monotonic()-start<trial.total_sec:
                        begin=time.monotonic()
                        try:
                            data=get_telemetry(url,2)
                            error=None
                        except (OSError,ValueError,TypeError,HTTPException) as ex:
                            data=None
                            error=str(ex)
                        t=time.monotonic()-start
                        transitions,obs=trial.step(t,data,error)
                        if obs["phase"]!=prev_phase:
                            print(f"  {obs['phase'].upper()} t={t:.2f}s",flush=True)
                            prev_phase=obs["phase"]
                        write_line(samples,obs)
                        for event in transitions:
                            write_line(events,event)
                            print(f"  {event['arm']:8} {event['phase']:11} {event['rule']} t={event['time_sec']:.2f}s",flush=True)
                        time.sleep(max(0,1/c["poll_hz"]-(time.monotonic()-begin)))
                result={"trial_id":trial_id,**trial.result()}
                results.append(result)
                write_json(folder/"result.json",result)
                print(f"  RESULT: {result['result'].upper()} | detection={result['detection_latency_sec']}s | resolution={result['resolution_latency_sec']}s",flush=True)
                if result["inconclusive_reasons"]:print("  Reasons:",result["inconclusive_reasons"],flush=True)
    except KeyboardInterrupt:
        aborted=True
        print("Stopped by operator. Partial trial logs retained; unfinished trial excluded from completed counts.",flush=True)
    except Exception:
        aborted=True
        raise
    finally:
        summary=suite_summary(results,len(scenarios)*args.repeats,c,aborted)
        write_json(directory/"summary.json",summary)
        columns=["trial_id","scenario","target_rule","expected_open","result","effective_fault_sec","detection_latency_sec","resolution_latency_sec","injected_target_opens","injected_target_resolutions","control_target_opens","real_request_failures","inconclusive_reasons"]
        with (directory/"results.csv").open("w",newline="",encoding="utf-8") as out:
            writer=csv.DictWriter(out,fieldnames=columns,extrasaction="ignore")
            writer.writeheader()
            for r in results:writer.writerow({**r,"inconclusive_reasons":"; ".join(r["inconclusive_reasons"])})
        print("SUMMARY:",json.dumps({k:summary[k] for k in ("planned_trials","completed_trials","counts","evaluable_positive_trials","positive_full_lifecycle_passes","evaluable_negative_trials","negative_trials_without_target_warning","aborted")}),flush=True)
        print("Saved:",directory/"summary.json",flush=True)

if __name__=="__main__":
    main()
