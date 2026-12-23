"""Offline-safe experiment contract; no ROS imports or device APIs."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/native_recovery_synthetic_v3.json"
NAMESPACE = "/mlcarp_s50c"
A = NAMESPACE + "/navigate_to_pose"
B = NAMESPACE + "/navigate_through_poses"
BT = NAMESPACE + "/behavior_tree_log"
PROFILE = "synthetic_73"
ENV = {"ROS_DOMAIN_ID": "73", "ROS_LOCALHOST_ONLY": "1", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}
FLAGS = ("native_failure_confirmed", "native_recovery_confirmed", "recovery_eligibility_review",
         "intervention_authorized", "physical_motion_enabled", "motion_commands", "autonomous_execution")
CASES = {
    "S01": "incomplete infrastructure", "S02": "healthy infrastructure, no navigation",
    "S03": "two idle servers without task evidence", "S04": "single active goal",
    "S05": "increasing recovery counter", "S06": "behavior tree evidence",
    "S07": "successful task", "S08": "aborted task", "S09": "historical abort",
    "S10": "canceling", "S11": "canceled", "S12": "concurrent goals",
    "S13": "duplicate action servers", "S14": "server restart",
    "S15": "stale feedback", "S16": "regressing counter",
    "S17": "interrupted observation", "S18": "repeated terminal status",
}
# The original artifacts are pinned, not copied or edited by the runner.
PINNED = {'recovery/native_recovery_observer_v3.py': 'dc1a6d6a59463e6d155635a25a18cc40518d5cf1ca880d5bcd068d69b72c2e3d', 'recovery/native_recovery_assessor_v3.py': 'de1089471cf8475a5239bff84207ce07f7fc187a2ec5ab8da9091353a581d339', 'recovery/native_task_tracker_v3.py': '882520b7406826a4f38b37db216de9376ca8a65ee7b57f647da3f7cb917c4bea', 'config/native_recovery_capabilities_v3.json': '5357eb5ca0f26526bb690c3e8a27cfc2bd8808ab9b2498da9bef67f0755e7843'}
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_environment():
    for k,v in ENV.items():
        if os.environ.get(k) != v:
            raise RuntimeError("refusing ROS initialization: expected "+k+"="+v)
    if any(Path(name).exists() for name in ("DEFAULT_FASTRTPS_PROFILES.xml", "DEFAULT_FASTDDS_PROFILES.xml")):
        raise RuntimeError("refusing local DDS profile override")
    # Explicit participant/discovery overrides can undermine the assumed isolation.
    for k in ("ROS_DISCOVERY_SERVER", "FASTDDS_DEFAULT_PROFILES_FILE", "FASTRTPS_DEFAULT_PROFILES_FILE",
              "RMW_FASTRTPS_USE_QOS_FROM_XML", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_STATIC_PEERS"):
        if os.environ.get(k):
            raise RuntimeError("refusing custom discovery override: "+k)

def check_profile():
    if sha(CONFIG) != "21a13f66e25fa5093f30a3981fecfc079e499074b3b2e61f5a205050ce814c6e":
        raise RuntimeError("synthetic profile bytes differ from experiment contract")
    from recovery.native_recovery_assessor_v3 import load_profile
    name,p = load_profile(CONFIG, PROFILE)
    if name != PROFILE or set(p["actions"]) != {A,B} or p["behavior_tree_topic"] != BT:
        raise RuntimeError("unexpected synthetic profile")
    if any(not n.startswith(NAMESPACE+"/") for k in ("required_nodes","application_nodes","navigation_nodes") for n in p[k]):
        raise RuntimeError("non-synthetic profile node")
    return p

def check_pins():
    for path,digest in PINNED.items():
        if sha(ROOT/path) != digest:
            raise RuntimeError("baseline source differs: "+path)

def safe_rows(path):
    """Only accept complete newline-terminated JSON records during concurrent writes."""
    if not Path(path).exists():
        return []
    raw=Path(path).read_bytes()
    return [json.loads(x) for x in raw.split(b"\n")[:-1] if x.strip()]

def allowed_topic(name):
    return name in ("/rosout","/parameter_events",BT) or any(
        name == a+"/_action/"+suffix for a in (A,B) for suffix in ("status","feedback"))
