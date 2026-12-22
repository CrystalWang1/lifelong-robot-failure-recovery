# ML-CARP V3.0 — Step 43: live failure dashboard

This upgrade preserves the existing RGB, LiDAR, localization, resource and sensor health displays. It adds the physical failure console. It does not alter the 22-test detector, thresholds, observation adapter, ROS2 stack, event logger or any motion interfaces.

## Install and validate

Stop the old dashboard with Ctrl+C. Back up dashboard/index.html and dashboard/dashboard_server.py outside the project. Extract this ZIP into hardware-v3.0 (overwriting only the two existing dashboard files). The package adds detection/failure_service.py, tests/test_failure_dashboard.py, and these docs. Run from hardware-v3.0:

```powershell
py -3.12 -m unittest discover -s tests -p "test_failure*.py" -v
```

Expected: 28 tests pass (22 existing and 6 new).

## Run in two Windows terminals

Keep the robot adapter running on port 8082. Do not use motion commands or joystick control during this test. Secure the robot in a stationary test condition before declaring --stationary. Stop the previous standalone failure monitor if it is operating; run only one detector session.

Terminal 4:

```powershell
py -3.12 -m detection.failure_service --robot 192.168.68.103 --stationary
```

Terminal 7 (from hardware-v3.0):

```powershell
py -3.12 dashboard/dashboard_server.py --robot 192.168.68.103
```

Open or refresh http://127.0.0.1:8765. Wait about 90–150 seconds for stationary drift/divergence windows to mature. Terminal 2 can inspect the endpoint:

```powershell
$f = Invoke-RestMethod "http://127.0.0.1:8765/failures"
$f | Select-Object samples,successful_requests,stationary_eligible,telemetry_connected,snapshot_age_sec,automatic_recovery
$f.active_events | ConvertTo-Json -Depth 5
```

When testing ends, stop the failure service with Ctrl+C so the full summary is written. Logs are stored in runtime/failure_detection/dashboard_live_<timestamp>_<id>/, not in the deployed dashboard source. Archive reviewed evidence separately.

## Design

The independent failure service performs HTTP GET observations on the trusted LAN at the configured 5 Hz target. It binds its read-only snapshot endpoint to 127.0.0.1:8766. The dashboard server binds to 127.0.0.1:8765 and proxies its fixed /failures path to that local service; the browser polls at about 1 Hz. Existing robot camera and telemetry paths are retained. There are no motion or recovery endpoints. No external packages are required.

The active table displays opening evidence, not a new measurement, and duration computed at the latest snapshot. Warnings are not verified root causes. The last 100 transitions are retained in the dashboard view; the JSONL file contains the full transition log. Active warning count is distinct from cumulative event count. Loss of robot telemetry displays a disconnected status; loss or staleness of the local service displays unknown counts rather than zero. The sensor-specific evidence may be unavailable when telemetry is disconnected. Unknown evaluations are not healthy passes.

The service is a new session on each start. Prior open events are not silently restored from a different experimental session. Leave --stationary off if the robot is not confirmed stationary. This implementation does not enable automatic recovery, change thresholds, or validate navigation.

## Verification scope

28 Python tests passed locally; existing detector tests and new service/proxy tests used synthetic observations and loopback HTTP. JavaScript syntax and browser-independent DOM rendering checks passed with synthetic events. A full visual browser session could not be launched in the build environment, so actual dashboard display and end-to-end MentorPi testing are pending. On the live robot, double-check the polling load against prior dashboard-only measurements.
