#   1. preprocessing.py : audit, cleaning, EDA, time-series diagnostics, features  
#   2. splits.py        : final test partition + temporal / spatial / random folds (saved once)
#   3. prep_checks.py   : 5.3.1-5.3.3 checks on the temporal folds (scaling, selection, outliers)
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
env = dict(os.environ, MPLBACKEND="Agg")

for step in ["preprocessing.py", "splits.py", "prep_checks.py"]:
    print("\n" + "=" * 70 + "\n RUNNING src/" + step + "\n" + "=" * 70, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "src", step)], cwd=ROOT, env=env, check=True)

print("\nDone")
