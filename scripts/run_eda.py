# runs part 1 in order:
# 1- preprocessing.py : data checks, exploration, time series analysis, features
# 2- splits.py : saves the shared folds
# 3- prep_checks.py : scaling, feature selection and outlier checks
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
env = dict(os.environ, MPLBACKEND="Agg")

for step in ["preprocessing.py", "splits.py", "prep_checks.py"]:
    print("\n" + "=" * 70 + "\n RUNNING src/" + step + "\n" + "=" * 70, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "src", step)], cwd=ROOT, env=env, check=True)

print("\nDone")
