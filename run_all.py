"""
Runs the whole study and puts every table and figure in the results/ folder.

    python run_all.py

Order: the main experiment first, then the three follow-up scripts that Sections 4 and 5 use.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

start = time.time()
subprocess.run([sys.executable, str(ROOT / "section4_results.py"), "--out", str(OUT)], check=True)
for script in ("extra_baseline_check.py", "extra_failure_sources.py", "extra_robustness.py"):
    print(f"\n{script}", flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], cwd=OUT, check=True)
print(f"\nFinished in {(time.time() - start) / 60:.1f} minutes. Everything is in {OUT}")
