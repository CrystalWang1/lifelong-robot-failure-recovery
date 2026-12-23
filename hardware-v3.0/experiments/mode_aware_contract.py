"""Step 50E synthetic mode-aware validation contract.

Offline-safe. No ROS imports, device access or actuator interfaces.
"""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "/mlcarp_s50e"

ENV = {
    "ROS_DOMAIN_ID": "74",
    "ROS_LOCALHOST_ONLY": "1",
    "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
}

PINNED = {
    "safety/mode_aware_policy.py":
        "953124c5d06cf88a15df9754f0882e4b124045e429d452c93b7a8d49c0c7f3db",
    "safety/mode_aware_observer.py":
        "73bad892561580df165ddfb40fdcf27296fcc2f64c871c388ce77102b163e08a",
    "safety/verify_mode_aware.py":
        "411aaf4bfd0605cfa3048bf746d97c75ed9f7f469e1f8714077b749affa14db1",
    "config/native_control_profiles_v1.json":
        "7f9a7249b597dc8a8a6d2966ad480baf90f265cfcdd3791e07ff71b5c1b6a07d",
}

ROUTES = (
    "/cmd_vel",
    "/app/cmd_vel",
    "/controller/cmd_vel",
    "/ros_robot_controller/set_motor",
)

WIRE_TOPICS = {
    route: NAMESPACE + route for route in ROUTES
}

CASES = {
    "M01": "stable topology, silence and zero commands",
    "M02": "velocity and motor activity",
    "M03": "multiple active velocity routes",
    "M04": "unexpected publishers and receivers",
    "M05": "publisher restart and graph epoch reset",
    "M06": "activity expiration and invalid messages",
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_pins():
    for path, digest in PINNED.items():
        if sha(ROOT / path) != digest:
            raise RuntimeError("baseline source differs: " + path)

def check_environment():
    for key, value in ENV.items():
        if os.environ.get(key) != value:
            raise RuntimeError(
                "refusing ROS initialization: expected "
                + key + "=" + value
            )

    for key in (
        "ROS_DISCOVERY_SERVER",
        "FASTDDS_DEFAULT_PROFILES_FILE",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "RMW_FASTRTPS_USE_QOS_FROM_XML",
        "ROS_AUTOMATIC_DISCOVERY_RANGE",
        "ROS_STATIC_PEERS",
    ):
        if os.environ.get(key):
            raise RuntimeError(
                "refusing discovery override: " + key
            )

    for directory in (Path.cwd(), ROOT):
        for name in (
            "DEFAULT_FASTRTPS_PROFILES.xml",
            "DEFAULT_FASTDDS_PROFILES.xml",
        ):
            if (directory / name).exists():
                raise RuntimeError("refusing DDS profile override")

def allowed_topic(name):
    return (
        name in WIRE_TOPICS.values()
        or name in ("/rosout", "/parameter_events")
    )

def wire_topic(route):
    if route not in WIRE_TOPICS:
        raise ValueError("unknown logical route")
    return WIRE_TOPICS[route]
