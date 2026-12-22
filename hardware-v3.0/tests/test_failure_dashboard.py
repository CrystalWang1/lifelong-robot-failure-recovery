"""Regression tests for step 43 addition; no physical robot needed."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen, Request

from detection.failure_detector import FailureDetector
from detection.failure_service import SnapshotStore, handler_for
from dashboard.dashboard_server import make_handler
from test_failure_detector import frame

@contextmanager
def server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as web:
        worker = threading.Thread(target=web.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{web.server_port}"
        finally:
            web.shutdown()
            worker.join(timeout=3)

def get(url):
    with urlopen(url, timeout=2) as response:
        return json.load(response)

def observe(detector, store, t, sample):
    events = detector.step(t, sample)
    store.update(detector, events, t, sample is not None)
    return events

class FailureDashboardTests(unittest.TestCase):
    def test_waiting_and_age(self):
        d = FailureDetector()
        clock = [10]
        s = SnapshotStore(d, clock=lambda:clock[0])
        self.assertEqual(s.read()["monitor_state"], "waiting")
        self.assertIsNone(s.read()["snapshot_age_sec"])
        observe(d,s,0,frame(0))
        clock[0] += 5
        self.assertEqual(s.read()["snapshot_age_sec"],5)
        self.assertFalse(s.read()["automatic_recovery"])

    def test_live_open_and_resolve_evidence(self):
        d = FailureDetector(stationary=True)
        s = SnapshotStore(d)
        for t in range(12):
            x=frame(t)
            x["sensors"]["imu_steady_state"]["data"]["steady"]=False
            observe(d,s,t,x)
        snap=s.read()
        self.assertEqual(snap["successful_requests"],12)
        self.assertEqual(len(snap["active_events"]),1)
        warning=snap["active_events"][0]
        self.assertEqual(warning["rule"],"F09:imu_not_steady")
        self.assertEqual(warning["duration_sec"],1)
        self.assertEqual(warning["opening_evidence"]["steady"],False)
        for t in range(12,15):
            observe(d,s,t,frame(t))
        snap=s.read()
        self.assertEqual(snap["active_events"],[])
        self.assertEqual(snap["history"][0]["phase"],"resolved")
        self.assertEqual(snap["history"][0]["event_id"],warning["event_id"])
        self.assertEqual(snap["event_counts"]["opened:F09:imu_not_steady"],1)

    def test_connection_failure_and_recovery(self):
        d=FailureDetector()
        s=SnapshotStore(d)
        observe(d,s,0,frame(0))
        for t in range(1,4):
            observe(d,s,t,None)
        snap=s.read()
        self.assertFalse(snap["telemetry_connected"])
        self.assertEqual(snap["samples"],4)
        self.assertEqual(snap["successful_requests"],1)
        self.assertEqual(snap["active_events"][0]["rule"],"F12:connection")
        for t in range(4,7):
            observe(d,s,t,frame(t))
        self.assertTrue(s.read()["telemetry_connected"])
        self.assertEqual(s.read()["active_events"],[])

    def test_snapshot_isolation(self):
        d=FailureDetector()
        s=SnapshotStore(d)
        observe(d,s,0,frame(0))
        snap=s.read()
        snap["rule_coverage"].clear()
        self.assertGreater(len(s.read()["rule_coverage"]),0)

    def test_service_and_dashboard_http(self):
        d=FailureDetector()
        s=SnapshotStore(d)
        observe(d,s,0,frame(0))
        with server(handler_for(s)) as service:
            self.assertEqual(get(service+"/failures")["samples"],1)
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(service+"/failures",data=b"{}"),timeout=2)
            self.assertEqual(e.exception.code,501)
            with self.assertRaises(HTTPError) as e:
                urlopen(service+"/motion",timeout=2)
            self.assertEqual(e.exception.code,404)
            html=(Path(__file__).resolve().parents[1]/"dashboard"/"index.html").read_bytes()
            with server(make_handler(service,service+"/failures",html)) as dashboard:
                self.assertEqual(get(dashboard+"/failures")["session_id"],d.session_id)
                with urlopen(dashboard+"/",timeout=2) as response:
                    self.assertIn(b"Physical failure detection",response.read())
                with self.assertRaises(HTTPError):
                    urlopen(dashboard+"/motion",timeout=2)

    def test_dashboard_service_unavailable(self):
        # Closed local server ensures unavailability without depending on a chosen port.
        d=FailureDetector()
        s=SnapshotStore(d)
        with server(handler_for(s)) as service:
            pass
        with server(make_handler(service,service+"/failures",b"test")) as dashboard:
            with self.assertRaises(HTTPError) as e:
                urlopen(dashboard+"/failures",timeout=3)
            self.assertEqual(e.exception.code,503)

if __name__=="__main__":
    unittest.main()
