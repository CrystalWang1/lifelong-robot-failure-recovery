"""Local read-only failure monitor + snapshot server; uses the validated detector."""
import argparse
import copy
from collections import Counter, deque
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit
from detection.failure_detector import FailureDetector, load_config, DEFAULT_CONFIG
from detection.failure_monitor import get_telemetry
from event_logging.event_logger import EventLogger

ROOT = Path(__file__).resolve().parents[1]
HISTORY_LIMIT = 100

class SnapshotStore:
    """Publish immutable snapshots; HTTP readers never access detector state."""
    def __init__(self, detector, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.history = deque(maxlen=HISTORY_LIMIT)
        self.opening = {}
        self.counts = Counter()
        self.samples = self.successful = 0
        self.last_success = None
        self.updated = None
        self.snapshot = {"api_version": 1, "session_id": detector.session_id,
                         "mode": "observation_only", "motion_interface": False,
                         "automatic_recovery": False, "monitor_state": "waiting",
                         "stationary_declared": detector.stationary,
                         "stationary_eligible": False, "samples": 0,
                         "successful_requests": 0, "duration_sec": 0,
                         "telemetry_connected": None, "active_events": [],
                         "event_counts": {}, "history": [], "rule_coverage": {}}

    def update(self, detector, events, t, success, error=None):
        self.samples += 1
        self.successful += int(success)
        now = self.clock()
        for event in events:
            self.history.appendleft(copy.deepcopy(event))
            self.counts[event["phase"] + ":" + event["rule"]] += 1
            if event["phase"] == "opened":
                self.opening[event["event_id"]] = copy.deepcopy(event)
            elif event["phase"] in ("resolved", "interrupted"):
                self.opening.pop(event["event_id"], None)
        report = detector.report()
        active = []
        for event in report["active_events"]:
            original = self.opening.get(event["event_id"], {})
            active.append({**event,
                           "severity": original.get("severity", "warning"),
                           "opening_evidence": original.get("evidence", {}),
                           "duration_sec": max(0, t-event["opened_sec"])})
        snapshot = {"api_version": 1, "session_id": report["session_id"],
                    "mode": "observation_only", "motion_interface": False,
                    "automatic_recovery": False, "monitor_state": "running",
                    "stationary_declared": report["stationary_declared"],
                    "stationary_eligible": report["stationary_eligible"],
                    "samples": self.samples, "successful_requests": self.successful,
                    "duration_sec": t, "telemetry_connected": bool(success),
                    "last_error": error, "active_events": active,
                    "history": list(self.history), "event_counts": dict(self.counts),
                    "rule_coverage": report["rule_coverage"]}
        with self.lock:
            self.snapshot = copy.deepcopy(snapshot)
            self.updated = now
            if success:
                self.last_success = now

    def read(self):
        with self.lock:
            out = copy.deepcopy(self.snapshot)
            now = self.clock()
            out["snapshot_age_sec"] = None if self.updated is None else max(0, now-self.updated)
            out["last_success_age_sec"] = None if self.last_success is None else max(0, now-self.last_success)
            return out

def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path != "/failures":
                self.send_error(404)
                return
            body = json.dumps(store.read(), allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *args):
            pass
    return Handler

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default="192.168.68.103")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path, default=ROOT/"runtime"/"failure_detection")
    p.add_argument("--seconds", type=float, default=0, help="0 = until Ctrl+C")
    p.add_argument("--stationary", action="store_true", help="Declare a physically stationary test only")
    args = p.parse_args()
    if args.seconds < 0:
        p.error("--seconds must be nonnegative")
    c = load_config(args.config)
    rate = c["poll_hz"]
    if not 0 < rate <= 20:
        p.error("poll_hz must be in (0, 20]")
    detector = FailureDetector(c, stationary=args.stationary)
    store = SnapshotStore(detector)
    # Bind before starting the run; an occupied port cannot create misleading logs.
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(store)) as server:
        logger = EventLogger(args.output, "dashboard_live")
        web = threading.Thread(target=server.serve_forever, daemon=True)
        web.start()
        url = f"http://{args.robot}:8082/telemetry"
        start = time.monotonic()
        heartbeat = 0
        print(f"Failure service: http://127.0.0.1:{args.port}/failures", flush=True)
        print(f"Read-only observation | {url} | target {rate} Hz | stationary declared: {args.stationary}", flush=True)
        print("No motion interface; automatic recovery disabled. Logs:", logger.directory, flush=True)
        try:
            while not args.seconds or time.monotonic()-start < args.seconds:
                begin = time.monotonic()
                try:
                    data = get_telemetry(url, 2)
                    error = None
                except (OSError, ValueError, TypeError, HTTPException) as ex:
                    data = None
                    error = str(ex)
                t = time.monotonic()-start
                events = detector.step(t, data, connection_error=error)
                logger.write(events)
                store.update(detector, events, t, data is not None, error)
                if t >= heartbeat:
                    active = [e["rule"] for e in store.read()["active_events"]]
                    print(f"t={t:.1f}s successful={store.successful}/{store.samples} stationary_eligible={detector.stationary_eligible} active={active}", flush=True)
                    heartbeat = t+10
                time.sleep(max(0, 1/rate-(time.monotonic()-begin)))
        except KeyboardInterrupt:
            print("Monitor stopped by operator.")
        finally:
            server.shutdown()
            web.join(timeout=3)
            result = detector.report()
            result.update({"samples":store.samples,"successful_requests":store.successful,
                           "duration_sec":time.monotonic()-start,"event_counts":dict(store.counts),"config":c})
            print("Summary:",logger.finish(result),flush=True)

if __name__ == "__main__":
    main()
