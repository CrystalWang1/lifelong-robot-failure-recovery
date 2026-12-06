from __future__ import annotations

import json
import re
from pathlib import Path

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE4 = Path(r"C:\robot_research\robot_recovery_stage4_episodic_memory")

CANDIDATES = [
    STAGE3 / "experiments" / "14G_true_ood_validation.py",
    STAGE3 / "experiments" / "14G_true_ood_prospective_validation.py",
    STAGE3 / "experiments" / "experiment14G_true_ood.py",
    STAGE3 / "experiments" / "14G_true_ood.py",
]

OUT = STAGE4 / "results" / "experiment07A_stage3_14G_source_audit.json"

def main():
    found = [p for p in CANDIDATES if p.exists()]

    # Fallback: search filenames containing 14G under Stage 3 experiments.
    if not found:
        found = sorted((STAGE3 / "experiments").glob("*14G*.py"))

    print("=" * 100)
    print("STAGE 4 EXPERIMENT 07A: AUDIT STAGE 3 TRUE-OOD GENERATOR")
    print("=" * 100)

    if not found:
        print("STATUS: FAIL_SOURCE_NOT_FOUND")
        print("No Python source containing '14G' found under:")
        print(STAGE3 / "experiments")
        raise SystemExit(1)

    print("Candidate source files:")
    for p in found:
        print(" ", p)

    records = []

    for path in found:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        seed_hits = []
        output_hits = []
        slip_hits = []
        main_hits = []

        for i, line in enumerate(lines, start=1):
            low = line.lower()

            if (
                "2530027" in line
                or "2630027" in line
                or "2730027" in line
                or "2830027" in line
                or "2930027" in line
                or "seed_bases" in low
                or "seed_base" in low
                or "seeds =" in low
            ):
                seed_hits.append({"line": i, "text": line.rstrip()})

            if (
                "experiment14g" in low
                or "14g_" in low
                or ".csv" in low
                or ".json" in low
            ):
                output_hits.append({"line": i, "text": line.rstrip()})

            if (
                "0.09" in line
                or "0.13" in line
                or "slip" in low
                or "post_grasp" in low
            ):
                slip_hits.append({"line": i, "text": line.rstrip()})

            if "__main__" in line or re.search(r"\bdef\s+main\s*\(", line):
                main_hits.append({"line": i, "text": line.rstrip()})

        rec = {
            "path": str(path),
            "n_lines": len(lines),
            "seed_hits": seed_hits,
            "output_hits": output_hits[:80],
            "slip_hits": slip_hits[:80],
            "main_hits": main_hits,
        }
        records.append(rec)

        print()
        print("-" * 100)
        print(path.name)
        print("-" * 100)

        print("\nSeed-related lines:")
        if seed_hits:
            for h in seed_hits:
                print(f"  L{h['line']}: {h['text']}")
        else:
            print("  NONE")

        print("\nOutput-related lines:")
        if output_hits:
            for h in output_hits[:40]:
                print(f"  L{h['line']}: {h['text']}")
        else:
            print("  NONE")

        print("\nSlip/OOD-related lines:")
        if slip_hits:
            for h in slip_hits[:40]:
                print(f"  L{h['line']}: {h['text']}")
        else:
            print("  NONE")

        print("\nEntrypoint lines:")
        if main_hits:
            for h in main_hits:
                print(f"  L{h['line']}: {h['text']}")
        else:
            print("  NONE")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "experiment": "07A",
                "candidate_files": [str(p) for p in found],
                "records": records,
                "status": "PASS_SOURCE_AUDITED",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("Audit saved:", OUT)
    print("STATUS: PASS_SOURCE_AUDITED")
    print()
    print("Next: use these exact patch points to create a fresh-seed prospective Stage 4 test")
    print("without changing the frozen Stage 3 gate or the frozen Experiment 06 memory policy.")

if __name__ == "__main__":
    main()
