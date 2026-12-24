# =====================================================================================
# this is for part 2 (model training, validation, test and evaluation - deadline 12 dec 2026)
# new file: it does not exist in part 1.
# =====================================================================================
# part 2 (milestone 12 dec): model training, validation, test and evaluation - G13 prophet
# run from the project root:  python scripts/run_training.py          (full run, ~40 configurations)
#                             python scripts/run_training.py --quick  (4 configurations, quick check)
# needs the outputs of part 1 (python scripts/run_eda.py) and:  pip install prophet
import os
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
env = dict(os.environ, MPLBACKEND="Agg")
print("=" * 70 + "\n RUNNING src/train_prophet.py\n" + "=" * 70, flush=True)
subprocess.run([sys.executable, os.path.join(ROOT, "src", "train_prophet.py")] + sys.argv[1:],
               cwd=ROOT, env=env, check=True)
print("\nDone")
