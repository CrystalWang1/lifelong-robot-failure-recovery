"""Validate every shipped file against the SHA-256 manifest."""
from pathlib import Path
import hashlib
import sys

root = Path(__file__).resolve().parent
manifest = root / "SHA256SUMS"
failures = []
count = 0
for line in manifest.read_text(encoding="utf-8").splitlines():
    digest, relative = line.split("  ", 1)
    path = root / relative
    count += 1
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        failures.append(relative)
if failures or not count:
    print("FAILED:", failures or "empty manifest")
    sys.exit(1)
print(f"Verified {count} release files.")
