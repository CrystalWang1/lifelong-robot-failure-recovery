"""Poll the observation adapter independently of the dashboard. GET only."""
import argparse
from http.client import HTTPException
import json
import time
from pathlib import Path
from urllib.request import urlopen
from detection.failure_detector import FailureDetector, load_config, DEFAULT_CONFIG
from event_logging.event_logger import EventLogger

ROOT = Path(__file__).resolve().parents[1]

def get_telemetry(url, timeout):
    with urlopen(url, timeout=timeout) as response:
        payload = response.read(4_000_001)
    if len(payload) > 4_000_000:
        raise ValueError("Telemetry response exceeds limit")
    data = json.loads(payload)
    if (not isinstance(data, dict) or data.get("schema_version") != 2
        or data.get("mode") != "observation_only" or data.get("motion_interface") is not False
        or not isinstance(data.get("sensors"), dict)):
        raise ValueError("Unexpected telemetry schema or mode")
    return data

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", default="192.168.68.103")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output", type=Path, default=ROOT / "runtime" / "failure_detection")
    p.add_argument("--seconds", type=float, default=0, help="0 = until Ctrl+C")
    p.add_argument("--stationary", action="store_true", help="Operator declares robot secured and stationary throughout test")
    args = p.parse_args()
    if args.seconds < 0:
        p.error("--seconds must be nonnegative")
    c = load_config(args.config)
    rate = c["poll_hz"]
    if not 0 < rate <= 20:
        p.error("poll_hz must be in (0, 20]")
    detector = FailureDetector(c, stationary=args.stationary)
    logger = EventLogger(args.output, "live")
    url = f"http://{args.robot}:8082/telemetry"
    print(f"Read-only monitor: {url} | target {rate} Hz | stationary declared: {args.stationary}", flush=True)
    print("No motion interface or automatic recovery. Logs:", logger.directory, flush=True)
    start = time.monotonic()
    next_heartbeat = 0
    samples = successful = 0
    transitions = {}
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            begin = time.monotonic()
            try:
                data = get_telemetry(url, 2)
                error = None
            except (OSError, ValueError, TypeError, HTTPException) as ex:
                data = None
                error = str(ex)
            t = time.monotonic() - start
            samples += 1
            successful += data is not None
            events = detector.step(t, data, connection_error=error)
            logger.write(events)
            for e in events:
                key = e["phase"] + ":" + e["rule"]
                transitions[key] = transitions.get(key, 0) + 1
            if t >= next_heartbeat:
                active = [e["rule"] for e in detector.report()["active_events"]]
                print(f"t={t:.1f}s successful={successful}/{samples} stationary_eligible={detector.stationary_eligible} active={active}", flush=True)
                next_heartbeat = t + 10
            time.sleep(max(0, 1/rate - (time.monotonic()-begin)))
    except KeyboardInterrupt:
        print("Monitor stopped by operator.")
    finally:
        summary = detector.report()
        summary.update({"samples": samples, "successful_requests": successful,
                        "duration_sec": time.monotonic()-start, "event_counts": transitions, "config": c})
        print("Summary:", logger.finish(summary), flush=True)

if __name__ == "__main__":
    main()
