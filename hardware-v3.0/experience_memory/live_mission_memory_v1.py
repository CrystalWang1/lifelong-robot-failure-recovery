"""Archive candidate physical evidence separately; no verified memory admission.

Until independent source and safety provenance are implemented and validated,
E4 is unavailable. A candidate cannot be promoted by an operator flag.
"""
import hashlib
import json
from pathlib import Path
from recovery.mission_recovery_v1 import require

def archive_candidate(output,record):
    require(record.get("kind")=="external_continuation_evidence_candidate_v1"
            and record.get("physical_recovery_verified") is False
            and record.get("physical_memory_eligible") is False
            and record.get("external_source_authenticated") is False,
            "not an unadmitted external evidence candidate")
    raw=json.dumps(record,sort_keys=True,indent=2,allow_nan=False).encode("utf-8")
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:f.write(raw)
    return {"candidate_sha256":hashlib.sha256(raw).hexdigest(),"physical_memory_eligible":False}
