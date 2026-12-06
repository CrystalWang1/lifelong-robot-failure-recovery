from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
STAGE6 = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer")

OUT = STAGE6 / "results" / "experiment6A03_stage5_memory_source_audit.txt"
OUT_JSON = STAGE6 / "results" / "experiment6A03_stage5_memory_source_audit.json"

KEYWORDS = (
    "5a", "5b", "5d", "memory", "episode", "final",
    "teacher", "continual", "bounded"
)

def preview_csv(path: Path):
    try:
        df = pd.read_csv(path, nrows=5)
        return {
            "path": str(path),
            "rows_previewed": len(df),
            "columns": list(df.columns),
        }
    except Exception as e:
        return {"path": str(path), "error": repr(e)}

def preview_json(path: Path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            return {
                "path": str(path),
                "top_level_keys": list(obj.keys()),
            }
        return {
            "path": str(path),
            "json_type": type(obj).__name__,
        }
    except Exception as e:
        return {"path": str(path), "error": repr(e)}

def main():
    if not STAGE5.exists():
        raise FileNotFoundError(STAGE5)

    candidates = []
    for folder in [
        STAGE5 / "results",
        STAGE5 / "data",
        STAGE5 / "models",
        STAGE5 / "config",
    ]:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and any(k in p.name.lower() for k in KEYWORDS):
                candidates.append(p)

    candidates = sorted(candidates, key=lambda p: str(p).lower())

    report = {
        "stage5_root": str(STAGE5),
        "n_candidates": len(candidates),
        "files": [],
    }

    lines = [
        "=" * 120,
        "STAGE 6A-03 PRECHECK: STAGE 5 MEMORY-SOURCE AUDIT",
        "=" * 120,
        f"Stage5 root: {STAGE5}",
        f"Candidate files: {len(candidates)}",
        "",
    ]

    for p in candidates:
        suffix = p.suffix.lower()
        size = p.stat().st_size
        lines.append(f"{p}  [{size} bytes]")

        item = {
            "path": str(p),
            "suffix": suffix,
            "size_bytes": size,
        }

        if suffix == ".csv":
            info = preview_csv(p)
            item["csv"] = info
            if "columns" in info:
                lines.append("  columns:")
                lines.append("    " + ", ".join(info["columns"]))
        elif suffix == ".json":
            info = preview_json(p)
            item["json"] = info
            if "top_level_keys" in info:
                lines.append("  json keys:")
                lines.append("    " + ", ".join(info["top_level_keys"]))
        elif suffix in (".joblib", ".pkl", ".pickle", ".parquet"):
            lines.append("  binary/data artifact; not opened in this audit")

        report["files"].append(item)
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n".join(lines))
    print("Saved:", OUT)
    print("Saved:", OUT_JSON)
    print()
    print("STATUS: PASS_STAGE6A03_MEMORY_SOURCE_AUDIT")
    print("Paste the section showing Stage5A/5B/5D episode or memory CSV columns.")

if __name__ == "__main__":
    main()
