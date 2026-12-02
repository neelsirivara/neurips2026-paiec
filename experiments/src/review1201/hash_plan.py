"""Record the SHA-256 and time of CONFIRM2_PLAN.md and of the CONFIRM2 code before the first run."""
import hashlib
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "review1201"
files = [OUT / "CONFIRM2_PLAN.md", HERE / "confirm2.py", HERE / "confirm2_report.py"]
target = OUT / "CONFIRM2_PLAN.sha256"
if target.exists():
    raise SystemExit("already recorded; not overwriting")
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in files]
lines.append(f"recorded {time.strftime('%Y-%m-%d %H:%M:%S %Z')} ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}), "
             "before any CONFIRM2 run")
target.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(target.read_text(encoding="utf-8"))
