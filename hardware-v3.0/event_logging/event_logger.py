"""Append-only JSON Lines writer; create a unique run directory per session."""
from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

class EventLogger:
    def __init__(self, output_root, prefix):
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.directory = Path(output_root) / f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.path = self.directory / "events.jsonl"
        self.path.touch(exist_ok=False)

    def write(self, events):
        with self.path.open("a", encoding="utf-8") as f:
            for event in events:
                f.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
        for e in events:
            print(f'{e["phase"].upper():11} {e["rule"]:30} t={e["time_sec"]:.2f}s', flush=True)

    def finish(self, report):
        target = self.directory / "summary.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return target
