"""Read-only, deterministic time-persistent detection for ML-CARP V3.0.

Input is schema-2 telemetry. Time is supplied by the caller (monotonic seconds).
Unknown evidence interrupts persistence but never silently resolves an event.
No control, planning, motor or LLM interfaces are provided.
"""
from collections import deque
from pathlib import Path
import json
import math
import uuid

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "failure_thresholds.json"

def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

def obj(x):
    return x if isinstance(x, dict) else {}

def num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None

def delta_angle(a, b):
    return (a - b + 180) % 360 - 180

def norm(v):
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(num(x) is None for x in v):
        return None
    return math.hypot(*v)

class FailureDetector:
    def __init__(self, config=None, *, stationary=False, replay=False):
        self.c = config if config is not None else load_config()
        self.stationary = stationary
        self.replay = replay
        self.states = {}
        self.coverage = {}
        self.events = []
        self.start = self.last = self.uptime = None
        self.bad_requests = 0
        self.last_jpeg_errors = None
        self.heading = deque()
        self.last_yaw = self.last_raw = None
        self.unwrapped_yaw = self.unwrapped_raw = 0.0
        self.segment_start = None
        self.stationary_eligible = False
        self.session_id = uuid.uuid4().hex

    def _state(self, key):
        return self.states.setdefault(key, {"pending": None, "clear": None, "active": None})

    def _emit(self, key, phase, t, evidence, state, reason=None):
        active = state["active"]
        event = {
            "session_id": self.session_id, "event_id": active["event_id"],
            "code": key.split(":")[0], "rule": key, "phase": phase,
            "time_sec": round(t, 6), "opened_sec": active["opened_sec"],
            "duration_sec": round(max(0, t - active["opened_sec"]), 6),
            "severity": "warning", "evidence": evidence,
            "mode": "replay" if self.replay else "live_observation",
            "automatic_recovery": False
        }
        if reason:
            event["reason"] = reason
        self.events.append(event)

    def _check(self, key, condition, t, persistence, evidence=None):
        state = self._state(key)
        cov = self.coverage.setdefault(key, {"evaluated": 0, "unknown": 0, "trigger_samples": 0})
        if condition is None:
            cov["unknown"] += 1
            state["pending"] = state["clear"] = None
            return
        cov["evaluated"] += 1
        evidence = evidence or {}
        if condition:
            cov["trigger_samples"] += 1
            state["clear"] = None
            if state["active"] is None:
                if state["pending"] is None:
                    state["pending"] = t
                if t - state["pending"] >= persistence:
                    state["active"] = {"event_id": uuid.uuid4().hex, "opened_sec": t,
                                       "condition_since_sec": state["pending"]}
                    self._emit(key, "opened", t, {**evidence, "condition_since_sec": state["pending"]}, state)
            return
        state["pending"] = None
        if state["active"] is not None:
            if state["clear"] is None:
                state["clear"] = t
            if t - state["clear"] >= self.c["clear_sec"]:
                self._emit(key, "resolved", t, evidence, state)
                state["active"] = None
                state["clear"] = None

    def _reset_heading(self):
        self.heading.clear()
        self.last_yaw = self.last_raw = None
        self.unwrapped_yaw = self.unwrapped_raw = 0.0
        self.segment_start = None

    def _interrupt(self, t, reason, *, close=False):
        self._reset_heading()
        self.stationary_eligible = False
        self.last_jpeg_errors = None
        for key, state in self.states.items():
            if key == "F12:connection":
                continue
            state["pending"] = state["clear"] = None
            if close and state["active"] is not None:
                self._emit(key, "interrupted", t, {}, state, reason)
                state["active"] = None

    def _limit(self, key, value, threshold, recovery, t, duration, *, low=False, evidence=None):
        state = self._state(key)
        limit = recovery if state["active"] else threshold
        condition = None if value is None else (value < limit if low else value > limit)
        self._check(key, condition, t, duration,
                    {"value": value, "trigger_threshold": threshold, "recovery_threshold": recovery, **(evidence or {})})

    def _heading_checks(self, t, yaw, raw_yaw, eligible):
        c = self.c
        if not eligible or yaw is None:
            self._reset_heading()
            for key in ("F06:heading_drift", "F07:heading_jump", "F08:heading_divergence"):
                self._check(key, None, t, 0)
            return
        if self.last_yaw is None:
            self.segment_start = t
            jump = None
        else:
            jump = delta_angle(yaw, self.last_yaw)
            self.unwrapped_yaw += jump
        self.last_yaw = yaw
        self._limit("F07:heading_jump", abs(jump) if jump is not None else None,
                    c["heading_jump_deg"], c["heading_jump_deg"], t, 0, evidence={"delta_deg": jump})
        if raw_yaw is None:
            self.last_raw = None
            self.unwrapped_raw = 0
            self.raw_reference = None
        elif self.last_raw is None:
            self.raw_reference = self.unwrapped_yaw
            self.last_raw = raw_yaw
        else:
            self.unwrapped_raw += delta_angle(raw_yaw, self.last_raw)
            self.last_raw = raw_yaw
        difference = (self.unwrapped_yaw - self.raw_reference - self.unwrapped_raw
                      if raw_yaw is not None and self.raw_reference is not None else None)
        self._limit("F08:heading_divergence", abs(difference) if difference is not None else None,
                    c["heading_divergence_deg"], c["heading_divergence_recover_deg"],
                    t, c["heading_divergence_sec"], evidence={"relative_difference_deg": difference})
        self.heading.append((t, self.unwrapped_yaw))
        window = c["heading_window_sec"]
        while len(self.heading) > 1 and self.heading[1][0] <= t - window:
            self.heading.popleft()
        duration = t - self.heading[0][0]
        drift = (self.unwrapped_yaw - self.heading[0][1]) * 60 / duration if duration >= window else None
        self._limit("F06:heading_drift", abs(drift) if drift is not None else None,
                    c["heading_drift_deg_per_min"], c["heading_drift_recover_deg_per_min"],
                    t, c["heading_drift_persistence_sec"], evidence={"signed_deg_per_min": drift, "window_sec": duration})

    def step(self, t, telemetry=None, *, connection_error=None):
        """Return only lifecycle events emitted by this observation."""
        t = float(t)
        if not math.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Sample times must be finite and strictly increasing")
        self.events = []
        if self.start is None:
            self.start = t
        if self.last is not None and t - self.last > self.c["max_sample_gap_sec"]:
            self._interrupt(t, "sample_gap")
        self.last = t
        if telemetry is None:
            self.bad_requests += 1
            self._interrupt(t, "connection_unavailable")
            self._check("F12:connection", self.bad_requests >= self.c["connection_failures"] or self._state("F12:connection")["active"] is not None, t, 0,
                        {"consecutive_failures": self.bad_requests, "error": connection_error})
            return self.events
        self.bad_requests = 0
        if not self.replay:
            self._check("F12:connection", False, t, 0, {"consecutive_failures": 0})
        uptime = num(telemetry.get("uptime_sec"))
        if uptime is not None and self.uptime is not None and uptime < self.uptime:
            self._interrupt(t, "adapter_restart", close=True)
            self.start = t
        if not self.replay and uptime is not None and uptime == self.uptime:
            # Repeated response is not fresh evidence, even if its reported ages are low.
            self._interrupt(t, "duplicate_adapter_sample")
            return self.events
        self.uptime = uptime
        c = self.c
        sensors = dict(obj(telemetry.get("sensors")))
        sensors["camera_jpeg"] = obj(telemetry.get("camera_jpeg"))
        grace = t - self.start < c["startup_grace_sec"]
        usable = {}
        for name, spec in c["sensors"].items():
            entry = obj(sensors.get(name))
            status = entry.get("status")
            age = num(entry.get("age_sec"))
            rate = num(entry.get("rate_hz"))
            if self.replay:
                missing = None
                stale = None if age is None else age > spec["max_age"]
                fresh = age is None or not stale
            else:
                # An absent required entry, or an explicit no-data status, is missing.
                missing = (True if not entry or status in ("waiting", "missing", "no_data", "not_received")
                           else False if status in ("receiving", "stale") else None)
                stale = (True if status == "stale" or (age is not None and age > spec["max_age"])
                         else False if age is not None and age >= 0 and missing is False else None)
                fresh = (status == "receiving" and age is not None and 0 <= age <= spec["max_age"])
            if age is not None and age < 0:
                stale = None
                fresh = False
            self._check("F01:"+name, None if grace else missing, t, c["missing_sec"], {"status": status})
            self._check("F02:"+name, None if grace or missing else stale, t, c["stale_sec"],
                        {"age_sec": age, "max_age_sec": spec["max_age"], "status": status})
            self._limit("F03:"+name, rate if fresh and not grace and rate is not None and rate >= 0 else None,
                        spec["min_hz"], spec["min_hz"]*c["rate_recovery_ratio"], t, c["rate_sec"], low=True)
            usable[name] = obj(entry.get("data")) if fresh else {}
        jpeg = sensors["camera_jpeg"]
        errors = num(jpeg.get("error_count"))
        increased = None if errors is None or errors < 0 or self.last_jpeg_errors is None or errors < self.last_jpeg_errors else errors > self.last_jpeg_errors
        if errors is not None and errors >= 0:
            self.last_jpeg_errors = errors
        else:
            self.last_jpeg_errors = None
        self._check("F04:jpeg_errors", increased, t, 0, {"error_count": errors})
        valid = num(usable["lidar"].get("valid_percent"))
        self._limit("F05:lidar_validity", valid if valid is not None and 0 <= valid <= 100 else None,
                    c["lidar_valid_min_pct"], c["lidar_valid_recover_pct"], t, c["lidar_valid_sec"], low=True)
        odom, raw = usable["odometry"], usable["odometry_raw"]
        lin, ang = norm(raw.get("linear_velocity")), norm(raw.get("angular_velocity"))
        # Replay eligibility depends on operator-declared experiment context, not fabricated velocity.
        self.stationary_eligible = self.stationary and (self.replay or (
            lin is not None and ang is not None and lin <= c["stationary_linear_max_m_s"]
            and ang <= c["stationary_angular_max_rad_s"]))
        self._heading_checks(t, num(odom.get("yaw_deg")), num(raw.get("yaw_deg")), self.stationary_eligible)
        steady = usable["imu_steady_state"].get("steady")
        self._check("F09:imu_not_steady", not steady if self.stationary_eligible and isinstance(steady, bool) else None,
                    t, c["imu_not_steady_sec"], {"steady": steady})
        system = obj(telemetry.get("system"))
        for name, limit in (("cpu_percent", c["cpu_limit_pct"]), ("memory_percent", c["memory_limit_pct"])):
            value = num(system.get(name))
            self._limit("F10:"+name, value if value is not None and 0 <= value <= 100 else None,
                        limit, limit-c["resource_recovery_margin_pct"], t, c["resource_persistence_sec"])
        accel = num(usable["imu_filtered"].get("acceleration_magnitude"))
        if accel is None:
            accel = norm(usable["imu_filtered"].get("linear_acceleration"))
        deviation = abs(accel - c["gravity_m_s2"]) if accel is not None and self.stationary_eligible else None
        self._limit("F11:acceleration_bias", deviation, c["acceleration_error_m_s2"],
                    c["acceleration_recover_m_s2"], t, c["acceleration_persistence_sec"],
                    evidence={"acceleration_m_s2": accel})
        return self.events

    def report(self):
        return {"session_id": self.session_id, "mode": "replay" if self.replay else "live_observation",
                "stationary_declared": self.stationary, "stationary_eligible": self.stationary_eligible,
                "active_events": [{"rule": key, **s["active"]} for key, s in self.states.items() if s["active"]],
                "rule_coverage": self.coverage, "automatic_recovery": False}
