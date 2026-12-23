"""Offline-safe synthetic profile and isolation checks for Step 50E Phase 2A."""
import copy
import json
import os
from pathlib import Path
from .mode_aware_contract import ROOT, ENV, NAMESPACE, WIRE_TOPICS, check_environment, check_pins
from safety.mode_aware_policy import DEFAULT, FLAGS, load_profile

T = "/controller/cmd_vel"
M = "/ros_robot_controller/set_motor"
V = "/cmd_vel"
UNKNOWN = "NATIVE_MODE_UNKNOWN"
ACTIVE = "NATIVE_COMMAND_ACTIVITY_UNATTRIBUTED"
AMBIGUOUS = "UNKNOWN_OR_CONFLICTING_CONTROL"
PROFILE = "synthetic_74"

def config_bytes(case):
    """Same logical policy; only M03 enables one explicit synthetic optional source."""
    check_pins()
    _, p = load_profile()
    p = copy.deepcopy(p)
    if case == "M03":
        p["topics"][V]["optional"] = ["/synthetic_velocity"]
    return (json.dumps({"schema_version": 1, "default_profile": PROFILE,
                        "profiles": {PROFILE: p}}, sort_keys=True, indent=2)+"\n").encode()

def check_runtime():
    """Must be inside a fresh isolated Linux container; never the factory container."""
    check_environment()
    check_pins()
    if os.name != "posix" or not Path("/.dockerenv").exists():
        raise RuntimeError("requires isolated Docker container")
    if not os.statvfs("/").f_flag & os.ST_RDONLY:
        raise RuntimeError("refusing runtime: root filesystem must be read-only")
    status = dict(line.split(":",1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    if int(status.get("CapEff","1").strip(),16)!=0 or status.get("NoNewPrivs","0").strip()!="1":
        raise RuntimeError("refusing runtime: require dropped capabilities and no-new-privileges")
    if {p.name for p in Path("/sys/class/net").iterdir()} != {"lo"}:
        raise RuntimeError("refusing runtime: only loopback interface permitted")
    for glob in ("ttyUSB*", "ttyACM*", "i2c-*", "video*", "gpiochip*", "spidev*", "input", "mem", "gpiomem*"):
        if list(Path("/dev").glob(glob)):
            raise RuntimeError("refusing runtime: hardware device visible: "+glob)
    # The documented container has a read-only root and only source/evidence mounts.
    # This check is complementary to, not a substitute for, the launch constraints.
    if Path("/var/run/docker.sock").exists():
        raise RuntimeError("refusing runtime: Docker control socket visible")
    return {"environment": dict(ENV), "interfaces": ["lo"], "hardware_device_check": True}

def wire_name(logical):
    if not logical.startswith("/") or "/" in logical[1:]:
        raise ValueError("invalid synthetic logical node")
    return NAMESPACE + logical
