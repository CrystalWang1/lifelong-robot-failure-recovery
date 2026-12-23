"""Run isolated synthetic lifecycle cases; no physical robot interfaces."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .native_lifecycle_contract import CASES,check_environment,check_pins,check_profile
from .verify_native_lifecycle import verify


def worker(case,root):
    # Repeat checks before importing ROS.
    check_environment()
    check_pins()
    check_profile()
    from .native_lifecycle_fixture import Trial
    trial=None
    result={"completed":False,"cleanup_completed":False,"error":None}
    try:
        trial=Trial(case,root)
        trial.run()
        result["completed"]=True
    except BaseException as exc:
        result["error"]=repr(exc)
    finally:
        if trial is not None:
            try:
                trial.close()
                result["cleanup_completed"]=True
            except BaseException as exc:
                result["cleanup_error"]=repr(exc)
        with (root/"fixture_result.json").open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
    return 0 if result["completed"] and result["cleanup_completed"] else 1


def stop_group(proc):
    """Only the fresh POSIX session we created; never use pkill or ROS shutdown globally."""
    if proc.poll() is not None:
        # The owned group can outlive its worker, e.g. on unexpected SIGKILL.
        try:os.killpg(proc.pid,signal.SIGCONT); os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    else:
        try:os.killpg(proc.pid,signal.SIGCONT); os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:proc.wait(timeout=6)
        except subprocess.TimeoutExpired:pass
    # Escalate only for this owned group if anything remains.
    try:os.killpg(proc.pid,0)
    except ProcessLookupError:return
    time.sleep(.5)
    try:os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    proc.wait(timeout=5)


def run(root,cases):
    check_environment()
    check_pins()
    check_profile()
    if os.name!="posix":
        raise RuntimeError("live runner requires the Ubuntu ROS container")
    root.mkdir(parents=True,exist_ok=False)
    plan={"cases":cases,"environment":{k:os.environ[k] for k in ("ROS_DOMAIN_ID","ROS_LOCALHOST_ONLY","RMW_IMPLEMENTATION")}}
    with (root/"plan.json").open("x",encoding="utf-8") as f:json.dump(plan,f,indent=2)
    for case in cases:
        d=root/case
        d.mkdir()
        print("START",case,CASES[case],flush=True)
        proc=None
        try:
            with (d/"fixture_console.txt").open("x",encoding="utf-8") as f:
                proc=subprocess.Popen([sys.executable,"-m","experiments.run_native_lifecycle","--worker",case,"--output",str(d)],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
                code=proc.wait(timeout=85)
            if code!=0:
                raise RuntimeError(case+" fixture failed; see "+str(d))
            # A clean worker should have no remaining child/process group.
            try:os.killpg(proc.pid,0)
            except ProcessLookupError:pass
            else:raise RuntimeError(case+" left an owned process group")
        except BaseException:
            if proc is not None:stop_group(proc)
            raise
        report=verify(root,[case])
        print(json.dumps(report,indent=2),flush=True)
        if not report["verified"]:
            raise RuntimeError(case+" evidence verification failed; cohort stopped")
        time.sleep(2)
    r=verify(root,cases)
    with (root/"verification.json").open("x",encoding="utf-8") as f:json.dump(r,f,indent=2)
    return 0 if r["verified"] else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--case",choices=list(CASES),action="append")
    p.add_argument("--worker",choices=list(CASES),help=argparse.SUPPRESS)
    a=p.parse_args()
    def interrupted(*_):raise KeyboardInterrupt("termination requested")
    signal.signal(signal.SIGTERM,interrupted)
    if a.worker:
        # Internal mode requires its own process group, as launched by run().
        if os.name!="posix" or os.getpid()!=os.getpgrp():
            p.error("worker must run in an isolated process group")
        return worker(a.worker,a.output)
    if a.case and len(a.case)!=len(set(a.case)):
        p.error("duplicate case")
    return run(a.output,a.case or list(CASES))
if __name__=="__main__":raise SystemExit(main())
