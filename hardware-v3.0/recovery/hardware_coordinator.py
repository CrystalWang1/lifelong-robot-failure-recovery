"""Step 46: operator-authorized, one-shot camera recovery on MentorPi.

Only the known camera skill can be dispatched. Observe mode never issues commands.
Trial mode pauses capture as an experimental intervention, not a learned action.
The existing detector and camera skill are unchanged.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
import time
from urllib.request import urlopen
import uuid

from detection.failure_detector import FailureDetector, load_config, DEFAULT_CONFIG
from recovery import camera_recovery as camera

VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path(__file__).with_name("coordinator_registry.json")
TARGET = frozenset(("F02:camera", "F02:camera_jpeg"))
MAX_SNAPSHOT_AGE = 1.0


class Blocked(RuntimeError):
    pass


class Evidence:
    def __init__(self, output, mode):
        self.start = time.monotonic()
        self.folder = Path(output) / ("step46_" + mode + "_" +
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()

    def emit(self, event, **data):
        with self.lock:
            row = {"event": event, "utc": datetime.now(timezone.utc).isoformat(),
                   "elapsed_sec": round(time.monotonic()-self.start, 6), **data}
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            if event not in ("sample", "detector_sample"):
                print(event + ": " + json.dumps(data, allow_nan=False), flush=True)
        return row["elapsed_sec"]

    def save(self, name, data):
        path = self.folder / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path


def raw_telemetry(base):
    with urlopen(base + "/telemetry", timeout=2) as r:
        raw = r.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("Oversized telemetry response")
    data = json.loads(raw)
    parsed = camera.parse(data)
    if not camera.usable(parsed):
        raise ValueError("Incomplete camera observation")
    return data, parsed


def validate_registry(path=REGISTRY):
    r = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if r.get("registry_version") != 1 or len(r.get("skills", [])) != 1:
        raise Blocked("Unexpected skill registry")
    s = r["skills"][0]
    if (s.get("skill_id") != camera.SKILL_ID or s.get("skill_version") != camera.VERSION
            or set(s.get("required_active_rules", [])) != TARGET
            or s.get("execution_scope") != "operator_authorized_controlled_trial_only"
            or s.get("motion_allowed") is not False or s.get("autonomous_execution") is not False
            or s.get("experience_requires_independent_detector_resolution") is not True):
        raise Blocked("Registry does not authorize the fixed camera skill")
    return s


class Observer:
    """Separate polling thread; reads the raw schema and runs the existing detector."""
    def __init__(self, base, log, config=None):
        self.base, self.log = base, log
        self.detector = FailureDetector(config, stationary=False)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.events, self.errors = [], []
        self.report = self.detector.report()
        self.latest = None
        self.last_success = None
        self.samples = self.successful = 0
        self.fatal = None

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(4)
        if self.thread.is_alive():
            self.fatal = "Detector thread did not stop"

    def snapshot(self):
        with self.lock:
            return copy.deepcopy({"report": self.report, "events": self.events,
                "errors": self.errors, "fatal": self.fatal, "sample": self.latest,
                "samples": self.samples, "successful": self.successful,
                "age": None if self.last_success is None else time.monotonic()-self.last_success,
                "elapsed": time.monotonic()-self.log.start})

    def _loop(self):
        prev, last_t = None, None
        try:
            while not self.stop.is_set():
                begin = time.monotonic()
                data = parsed = None
                errors = []
                try:
                    data, parsed = raw_telemetry(self.base)
                except Exception as exc:
                    errors.append("telemetry: " + str(exc))
                now = time.monotonic()
                t = now-self.log.start
                if last_t is not None and t-last_t > self.detector.c["max_sample_gap_sec"]:
                    errors.append("detector sample gap")
                last_t = t
                if parsed is not None and prev is not None:
                    if not camera.monotonic_sample(parsed, prev):
                        errors.append("adapter uptime or camera counters did not advance monotonically")
                    elif parsed["uptime"]-prev["uptime"] > self.detector.c["max_sample_gap_sec"]:
                        errors.append("adapter uptime gap")
                if parsed is not None:
                    prev = parsed
                transitions = self.detector.step(t, data, connection_error="; ".join(errors) or None)
                report = copy.deepcopy(self.detector.report())
                self.log.emit("detector_sample", t=t, observation=parsed, errors=errors,
                              active=report["active_events"],
                              rule_coverage=report["rule_coverage"])
                for e in transitions:
                    self.log.emit("detector_transition", transition=e)
                with self.lock:
                    self.samples += 1
                    self.events.extend(copy.deepcopy(transitions))
                    self.errors.extend(errors)
                    self.report = report
                    if parsed is not None:
                        self.successful += 1
                        self.latest = parsed
                        self.last_success = now
                self.stop.wait(max(0, 1/self.detector.c["poll_hz"]-(time.monotonic()-begin)))
        except Exception as exc:
            with self.lock:
                self.fatal = str(exc)
            try:
                self.log.emit("detector_fatal", error=str(exc))
            except OSError:
                pass


def active(s):
    return {e["rule"]: e for e in s["report"]["active_events"]}


def integrity(s):
    if s["fatal"] or s["errors"]:
        raise Blocked("Detector stream integrity failure: " + str(s["fatal"] or s["errors"][-1]))
    return s["age"] is not None and s["age"] <= MAX_SNAPSHOT_AGE


def baseline_ready(s, config):
    return (integrity(s) and s["elapsed"] >= config["startup_grace_sec"] + 2
            and not active(s) and not s["events"] and camera.healthy(s["sample"] or {})
            and all(s["report"]["rule_coverage"].get(k, {}).get("evaluated", 0) >= 3 for k in TARGET))


def select(s, after=0):
    if not integrity(s):
        return None
    current = active(s)
    if set(current)-TARGET:
        raise Blocked("Unrelated active warnings: " + str(sorted(set(current)-TARGET)))
    if set(current) != TARGET or not camera.stale(s["sample"] or {}):
        return None
    if any(current[k]["opened_sec"] < after for k in TARGET):
        raise Blocked("Camera warning previously active before controlled fault")
    ids = {k: current[k]["event_id"] for k in sorted(TARGET)}
    history = [e for e in s["events"] if e["time_sec"] >= after]
    opened = {e["rule"]: e["event_id"] for e in history if e["phase"] == "opened"}
    if (opened != ids or len(history) != len(TARGET)
            or any(e["session_id"] != s["report"]["session_id"] for e in history)):
        raise Blocked("Unexpected detector event history")
    return {"session_id": s["report"]["session_id"], "event_ids": ids,
            "selected_at_sec": s["elapsed"], "fault_request_sec": after}


def verify_resolution(s, selected):
    if not integrity(s):
        return None
    if s["report"]["session_id"] != selected["session_id"]:
        raise Blocked("Detector session changed")
    wanted = selected["event_ids"]
    matching = []
    for e in s["events"]:
        if e["time_sec"] < selected["fault_request_sec"]:
            continue
        if (e["rule"] not in wanted or e["event_id"] != wanted[e["rule"]]
                or e["session_id"] != selected["session_id"] or e["phase"] == "interrupted"):
            raise Blocked("Unexpected, replaced, or interrupted detector event")
        if e["phase"] == "resolved":
            matching.append(e)
    if not active(s) and {e["rule"] for e in matching} == TARGET and camera.healthy(s["sample"] or {}):
        return matching
    return None


def wait_for(observer, predicate, seconds, clock=time.monotonic, sleep=time.sleep):
    deadline = clock()+seconds
    while clock() < deadline:
        result = predicate(observer.snapshot())
        if result:
            return result
        sleep(.2)
    raise Blocked("Timed out waiting for required detector evidence")


class GuardedIO:
    """Recheck event IDs at the last point before the skill issues resume."""
    def __init__(self, io, observer, selected):
        self.io, self.observer, self.selected = io, observer, selected

    def telemetry(self):
        return self.io.telemetry()

    def jpeg(self):
        return self.io.jpeg()

    def capture(self, enabled):
        if enabled is not True:
            raise Blocked("Recovery skill may only resume capture")
        now = select(self.observer.snapshot(), self.selected["fault_request_sec"])
        if (not now or now["session_id"] != self.selected["session_id"]
                or now["event_ids"] != self.selected["event_ids"]):
            raise Blocked("Original detector selection no longer active")
        return self.io.capture(True)


def run_trial(observer, io, log, config, *, authorized=False,
              skill_run=camera.run, clock=time.monotonic, sleep=time.sleep):
    result = {"status": "blocked", "coordinator_version": VERSION, "skill_id": camera.SKILL_ID,
              "skill_version": camera.VERSION, "operator_supervised": True,
              "controlled_camera_interruption": True, "motion_commands": False,
              "autonomous_execution": False, "stationary_localization_checks": False,
              "operator_authorized": authorized, "experience_eligible": False,
              "fallback_attempted": False, "pause_attempted": False}
    restore = False
    try:
        if not authorized:
            raise Blocked("Operator authorization required")
        result["probe"] = skill_run("probe", io, log, clock, sleep)
        if result["probe"]["status"] != "healthy":
            raise Blocked("Camera baseline probe failed")
        wait_for(observer, lambda s: baseline_ready(s, config), 15, clock, sleep)
        log.emit("baseline_verified", observation=observer.snapshot()["sample"])
        restore = True
        result["pause_attempted"] = True
        after = log.emit("controlled_fault_request", operation="pause_capture")
        result["pause_response"] = io.capture(False)
        log.emit("controlled_fault_response", **result["pause_response"])
        if not result["pause_response"].get("service_response_observed"):
            raise Blocked("Pause action response unconfirmed")
        chosen = wait_for(observer, lambda s: select(s, after), 12, clock, sleep)
        result["selection"] = chosen
        log.emit("skill_selected", skill_id=camera.SKILL_ID, **chosen)
        skill = skill_run("recover", GuardedIO(io, observer, chosen), log, clock, sleep)
        result["skill"] = skill
        if skill.get("verification_passed") is True:
            restore = False
        if not (skill.get("status") == "verified" and skill.get("precondition_verified") is True
                and skill.get("verification_passed") is True and skill.get("command_sent") is True
                and skill.get("fallback_attempted") is False):
            raise Blocked("Camera recovery skill was not fully verified")
        matched = wait_for(observer, lambda s: verify_resolution(s, chosen), 10, clock, sleep)
        result["detector_resolutions"] = matched
        log.emit("independent_resolution_verified", transitions=matched)
        result.update(status="verified", experience_eligible=True)
    except KeyboardInterrupt:
        result.update(status="aborted_by_operator", reason="Interrupted")
    except Exception as exc:
        result["reason"] = str(exc)
        log.emit("trial_not_verified", reason=str(exc))
    finally:
        if restore:
            result["fallback_attempted"] = True
            # Outside evaluation: restore experiment intervention even if logging fails.
            try:
                log.emit("safety_fallback_request", operation="resume_capture")
            except OSError:
                pass
            try:
                result["fallback_response"] = io.capture(True)
                result["fallback_probe"] = skill_run("probe", io, log, clock, sleep)
            except Exception as exc:
                result["fallback_error"] = str(exc)
            result["manual_restoration_required"] = result.get("fallback_probe", {}).get("status") != "healthy"
            try:
                log.emit("safety_fallback_result", response=result.get("fallback_response"),
                         manual_restoration_required=result["manual_restoration_required"])
            except OSError:
                pass
    return result


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("observe", "trial"), default="observe")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--confirm-stationary", action="store_true")
    p.add_argument("--authorize-camera-recovery", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT/"coordinator_evidence")
    args = p.parse_args()
    authorized = args.confirm_stationary and args.authorize_camera_recovery
    if args.mode == "trial" and not authorized:
        p.error("Trial requires both --confirm-stationary and --authorize-camera-recovery")
    if not 8 <= args.seconds <= 300:
        p.error("--seconds must be 8–300")
    s = validate_registry()
    config = load_config()
    io = camera.RobotIO("127.0.0.1")
    log = Evidence(args.output, args.mode)
    log.emit("session_start", mode=args.mode, operator_authorized=authorized,
             stationary_localization_checks=False, motion_commands=False, registry=s,
             detector_sha256=fingerprint(ROOT/"detection"/"failure_detector.py"),
             thresholds_sha256=fingerprint(DEFAULT_CONFIG),
             skill_sha256=fingerprint(camera.__file__),
             registry_sha256=fingerprint(REGISTRY))
    observer = Observer(io.base, log, config)
    observer.start()
    result = {"status": "inconclusive", "experience_eligible": False}
    try:
        if args.mode == "trial":
            result = run_trial(observer, io, log, config, authorized=authorized)
        else:
            deadline = time.monotonic()+args.seconds
            while time.monotonic() < deadline:
                time.sleep(.25)
            snap = observer.snapshot()
            result = {"status": "observation_complete" if integrity(snap) else "observation_unverified",
                      "experience_eligible": False, "motion_commands": False,
                      "candidate": select(snap), "note": "No camera commands sent"}
    except KeyboardInterrupt:
        result["status"] = "aborted_by_operator"
    except Exception as exc:
        result.update(status="blocked", reason=str(exc), experience_eligible=False)
    finally:
        observer.close()
    final = observer.snapshot()
    result["detector_final"] = final
    if result["experience_eligible"]:
        try:
            if not verify_resolution(final, result["selection"]):
                raise Blocked("Final resolution check failed")
        except Exception as exc:
            result.update(status="blocked", reason=str(exc), experience_eligible=False)
    path = log.save("summary.json", result)
    if result["experience_eligible"]:
        log.save("verified_experience.json", {
            "experience_id": uuid.uuid4().hex, "schema_version": 1,
            "record_type": "verified_supervised_controlled_camera_recovery",
            "eligible_for_autonomous_execution": False, "online_learning_performed": False,
            "operator_supervised": True, "source_run": log.folder.name,
            "skill_id": camera.SKILL_ID, "skill_version": camera.VERSION,
            "selection": result["selection"], "skill_result": result["skill"],
            "detector_resolutions": result["detector_resolutions"],
            "evidence_files": ["events.jsonl", "summary.json"]})
    print("RESULT:", result["status"], "| verified experience:", result["experience_eligible"], flush=True)
    if result.get("manual_restoration_required"):
        print("MANUAL CHECK REQUIRED: camera restoration could not be confirmed.", flush=True)
    print("Saved:", path, flush=True)
    return 0 if result["status"] in ("verified", "observation_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
