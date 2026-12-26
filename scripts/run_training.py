# runs part 2: model training, validation and test
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
env = dict(os.environ, MPLBACKEND="Agg")
print("=" * 70 + "\n RUNNING src/train_prophet.py\n" + "=" * 70, flush=True)
subprocess.run([sys.executable, os.path.join(ROOT, "src", "train_prophet.py")] + sys.argv[1:],
               cwd=ROOT, env=env, check=True)
print("\nDone")
