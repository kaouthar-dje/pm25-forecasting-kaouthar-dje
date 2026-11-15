# runs preprocessing.py, features.py and splits.py in order
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
env = dict(os.environ, MPLBACKEND="Agg")

for step in ["preprocessing.py", "features.py", "splits.py"]:
    print("\n" + "=" * 70 + "\n RUNNING src/" + step + "\n" + "=" * 70, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "src", step)], cwd=ROOT, env=env, check=True)

print("\nDone")