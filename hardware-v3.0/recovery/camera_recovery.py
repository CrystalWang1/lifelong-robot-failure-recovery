"""Operator-supervised, camera-only recovery skill for MentorPi.

No ROS motion publishers, arbitrary shell input, firmware or calibration edits.
Trial mode intentionally pauses camera capture only after operator confirmation
and verification that both camera streams are initially healthy. Recovery mode
never pauses capture. All actions are bounded and explicitly logged.
"""
import argparse
from datetime import datetime, timezone
from http.client import HTTPException
import ipaddress
import json
import math
from pathlib import Path
import re
import subprocess
import time
from urllib.request import urlopen
import uuid

SKILL_ID="REACQUIRE_CAMERA"
VERSION="0.1.0"
MAX_AGE=1.0
PERSISTENCE=2.0
POLL_INTERVAL=0.25
CLI_TIMEOUT=10
ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT=ROOT/"recovery_evidence"

def numeric(value):
    if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
        return float(value)
    return None

def count(value):
    n=numeric(value)
    return int(n) if n is not None and n>=0 and n.is_integer() else None

def utc():
    return datetime.now(timezone.utc).isoformat()

class Evidence:
    def __init__(self, root, mode):
        self.start=time.monotonic()
        self.folder=Path(root)/(utc().replace(":","").replace("+0000","Z").split(".")[0]+"_"+mode+"_"+uuid.uuid4().hex[:8])
        self.folder.mkdir(parents=True,exist_ok=False)
        self.log_path=self.folder/"events.jsonl"
    def emit(self, event, **data):
        row={"event":event,"utc":utc(),"elapsed_sec":round(time.monotonic()-self.start,6),**data}
        with self.log_path.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if event!="sample":
            print(f"{event}: {json.dumps(data,allow_nan=False)}",flush=True)
        return row["elapsed_sec"]
    def finish(self,result):
        p=self.folder/"summary.json"
        p.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("SUMMARY:",json.dumps(result,allow_nan=False),flush=True)
        print("Saved:",p,flush=True)

class RobotIO:
    def __init__(self, robot_ip):
        self.base="http://"+str(ipaddress.IPv4Address(robot_ip))+":8082"
    def telemetry(self):
        with urlopen(self.base+"/telemetry",timeout=2) as response:
            raw=response.read(4_000_001)
        if len(raw)>4_000_000:
            raise ValueError("telemetry response too large")
        return parse(json.loads(raw))

    def jpeg(self):
        with urlopen(self.base+"/camera.jpg",timeout=2) as response:
            raw=response.read(4_000_001)
            kind=response.headers.get("Content-Type","").split(";")[0].strip().lower()
            seq=count(float(response.headers.get("X-Frame-Sequence","nan")))
            age=numeric(float(response.headers.get("X-Frame-Age-Sec","nan")))
        # Structural/transport verification only, not semantic or pixel-level image validation.
        return {"valid_jpeg":kind=="image/jpeg" and 4<=len(raw)<=4_000_000 and raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9"),
                "sequence":seq,"age_sec":age,"size_bytes":len(raw)}

    def capture(self,enabled):
        # Fixed argument vector. No shell, user-supplied service name or arbitrary command.
        cmd=["ros2","service","call","/set_capture","std_srvs/srv/SetBool","{data: true}" if enabled else "{data: false}"]
        begin=time.monotonic()
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=CLI_TIMEOUT,check=False)
            out=(p.stdout or "")+"\n"+(p.stderr or "")
            match=re.search(r"SetBool_Response\(success=(True|False),",out)
            message="Start Capturing" if enabled else "Stop Capturing"
            return {"operation":"resume_capture" if enabled else "pause_capture",
                    "returncode":p.returncode,"service_response_observed":p.returncode==0 and message in out,
                    "reported_success_flag":None if not match else match.group(1)=="True",
                    "expected_message":message,"output":out[-4000:],"duration_sec":time.monotonic()-begin}
        except (OSError,subprocess.TimeoutExpired) as exc:
            return {"operation":"resume_capture" if enabled else "pause_capture","returncode":None,
                    "service_response_observed":False,"reported_success_flag":None,
                    "error":str(exc),"duration_sec":time.monotonic()-begin}

def parse(data):
    if not isinstance(data,dict) or data.get("schema_version")!=2 or data.get("mode")!="observation_only" or data.get("motion_interface") is not False:
        raise ValueError("Unexpected or non-observation-only telemetry schema")
    sensors=data.get("sensors")
    if not isinstance(sensors,dict):raise ValueError("Missing sensors")
    camera=sensors.get("camera")
    jpeg=data.get("camera_jpeg")
    if not isinstance(camera,dict) or not isinstance(jpeg,dict):raise ValueError("Camera/JPEG channels unavailable")
    return {"uptime":numeric(data.get("uptime_sec")), "camera_status":camera.get("status"),
            "camera_age":numeric(camera.get("age_sec")), "camera_count":count(camera.get("message_count")),
            "camera_rate":numeric(camera.get("rate_hz")), "jpeg_status":jpeg.get("status"),
            "jpeg_age":numeric(jpeg.get("age_sec")), "jpeg_count":count(jpeg.get("encoded_count")),
            "jpeg_rate":numeric(jpeg.get("rate_hz")),"jpeg_errors":count(jpeg.get("error_count"))}

def complete(s):
    return all(s.get(k) is not None for k in ("uptime","camera_age","camera_count","jpeg_age","jpeg_count","jpeg_errors")) and s["uptime"]>=0

def healthy(s):
    return complete(s) and all(s[k+"_status"]=="receiving" and 0<=s[k+"_age"]<=MAX_AGE for k in ("camera","jpeg"))

def stale(s):
    return complete(s) and all(s[k+"_age"]>MAX_AGE and s[k+"_status"] in ("stale","receiving") for k in ("camera","jpeg"))

def progressed(new,old):
    return new["camera_count"]>=old["camera_count"]+2 and new["jpeg_count"]>=old["jpeg_count"]+2

def monotonic_sample(new,old):
    return new["uptime"]>old["uptime"] and all(new[k]>=old[k] for k in ("camera_count","jpeg_count","jpeg_errors"))

def usable(s):
    return isinstance(s,dict) and complete(s) and s["camera_age"]>=0 and s["jpeg_age"]>=0

class Verifier:
    def __init__(self,io,evidence,clock=time.monotonic,sleep=time.sleep):
        self.io=io
        self.evidence=evidence
        self.clock=clock
        self.sleep=sleep

    def wait(self,condition,seconds,origin=None):
        """Fresh consecutive sample window + counters; no pass based on cached data."""
        begin=self.clock()
        window=None
        first=None
        prev=origin
        final=None
        while self.clock()-begin<seconds:
            try:
                s=self.io.telemetry()
            except (OSError,ValueError,TypeError,HTTPException) as exc:
                self.evidence.emit("sample",phase=condition,error=str(exc))
                window=first=None
                self.sleep(POLL_INTERVAL)
                continue
            now=self.clock()
            self.evidence.emit("sample",phase=condition,observation=s)
            if now-begin>seconds:
                break
            if not usable(s):
                window=first=None
            elif prev is not None and (s["uptime"]<prev["uptime"] or any(s[k]<prev[k] for k in ("camera_count","jpeg_count","jpeg_errors"))):
                return {"verified":False,"reason":"adapter_restart_or_counter_reset","last":s}
            elif prev is not None and (not monotonic_sample(s,prev) or s["uptime"]-prev["uptime"]>2):
                window=first=None
            else:
                ok=stale(s) if condition=="stale" else healthy(s)
                if condition=="healthy" and origin is not None:
                    ok=ok and s["jpeg_errors"]==origin["jpeg_errors"] and progressed(s,origin)
                if not ok:
                    window=first=None
                else:
                    if window is None or (first is not None and (
                        (condition=="stale" and (s["camera_count"]!=first["camera_count"] or s["jpeg_count"]!=first["jpeg_count"])) or
                        (condition=="healthy" and s["jpeg_errors"]!=first["jpeg_errors"]))):
                        window=now
                        first=s
                    if now-window>=PERSISTENCE:
                        stable=(s["camera_count"]==first["camera_count"] and s["jpeg_count"]==first["jpeg_count"]) if condition=="stale" else progressed(s,first)
                        if stable:
                            return {"verified":True,"reason":condition+"_window_verified","last":s,"window_sec":now-window}
            if usable(s):prev=s
            final=s
            self.sleep(POLL_INTERVAL)
        return {"verified":False,"reason":condition+"_verification_timeout","last":final}

    def verify_jpeg(self):
        try:
            j=self.io.jpeg()
        except (OSError,ValueError,TypeError,HTTPException) as exc:
            j={"valid_jpeg":False,"error":str(exc)}
        good=(j.get("valid_jpeg") is True and j.get("sequence") is not None and
              numeric(j.get("age_sec")) is not None and 0<=j["age_sec"]<=MAX_AGE)
        self.evidence.emit("jpeg_probe",verified=good,**j)
        return good

def run(mode,io,evidence,clock=time.monotonic,sleep=time.sleep):
    """One bounded skill invocation, or one explicit camera-only trial.

    No successful skill result is possible from an unverified precondition or
    merely a successful service return code. The fallback is outside evaluation.
    """
    v=Verifier(io,evidence,clock,sleep)
    result={"skill_id":SKILL_ID,"skill_version":VERSION,"mode":mode,
            "operator_supervised":True,"motion_commands":False,"autonomous_selection":False,
            "status":"inconclusive","precondition_verified":False,"verification_passed":False,
            "command_sent":False,"fallback_attempted":False}
    needs_restore=False
    try:
        if mode=="probe":
            r=v.wait("healthy",8)
            result.update(status="healthy" if r["verified"] and v.verify_jpeg() else "not_verified",probe=r)
            return result
        if mode=="trial":
            baseline=v.wait("healthy",8)
            result["baseline"]=baseline
            if not baseline["verified"] or not v.verify_jpeg():
                result["status"]="baseline_not_verified"
                return result
            # Mark before issuing stop so a timeout/uncertain response still triggers restoration.
            needs_restore=True
            result["pause_request_sec"]=evidence.emit("fault_injection_request",operation="pause_capture")
            pause=io.capture(False)
            result["pause_response_sec"]=evidence.emit("fault_injection_response",**pause)
            result["pause_response"]=pause
            if not pause["service_response_observed"]:
                result["status"]="fault_injection_response_unconfirmed"
                return result
        # For trial AND recovery-only, require observed stale streams (not merely response flag).
        pre=v.wait("stale",12,origin=result.get("baseline",{}).get("last"))
        result["precondition"]=pre
        result["precondition_verified"]=pre["verified"]
        if not pre["verified"]:
            result["status"]="precondition_not_verified"
            return result
        result["precondition_verified_sec"]=evidence.emit("precondition_verified",last=pre["last"])
        result["command_sent"]=True
        result["resume_request_sec"]=evidence.emit("recovery_request",operation="resume_capture")
        resp=io.capture(True)
        result["resume_response_sec"]=evidence.emit("recovery_response",**resp)
        result["resume_response"]=resp
        verified=v.wait("healthy",15,origin=pre["last"])
        result["verification"]=verified
        jpeg_ok=verified["verified"] and v.verify_jpeg()
        result["verification_passed"]=bool(verified["verified"] and jpeg_ok)
        if result["verification_passed"]:
            result["verified_sec"]=evidence.emit("recovery_verified",last=verified["last"])
            result["verification_latency_sec"]=round(result["verified_sec"]-result["resume_request_sec"],6)
            needs_restore=False
            if resp["service_response_observed"]:
                result["status"]="verified"
            else:
                result["status"]="restored_action_unconfirmed"
        else:
            result["status"]="recovery_not_verified"
        return result
    except KeyboardInterrupt:
        result["status"]="aborted_by_operator"
        return result
    except Exception as exc:
        result["status"]="exception"
        result["error"]=str(exc)
        return result
    finally:
        if needs_restore:
            # Trial-only safety fallback. Never counted as skill success.
            result["fallback_attempted"]=True
            # A log-write failure must not prevent the camera-resume attempt.
            try:
                evidence.emit("operator_trial_fallback_request",operation="resume_capture")
            except OSError:
                pass
            fallback=io.capture(True)
            result["fallback_response"]=fallback
            try:
                evidence.emit("operator_trial_fallback_response",**fallback)
            except OSError:
                print("Fallback result (log unavailable):",fallback,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("probe","recover","trial"),default="probe")
    p.add_argument("--confirm-stationary",action="store_true",help="Operator has secured platform, disabled movement behaviors, and authorized camera-only test")
    p.add_argument("--robot-ip",default="127.0.0.1",help="IPv4 address of the trusted observation adapter")
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args()
    if args.mode!="probe" and not args.confirm_stationary:
        p.error("Camera actions require --confirm-stationary")
    io=RobotIO(args.robot_ip)
    logger=Evidence(args.output,args.mode)
    logger.emit("session_start",mode=args.mode,skill_id=SKILL_ID,skill_version=VERSION,
                operator_confirmed=args.confirm_stationary,telemetry_base=io.base)
    result=run(args.mode,io,logger)
    logger.finish(result)
    return 0 if result["status"] in ("verified","healthy") else 1

if __name__=="__main__":
    raise SystemExit(main())
