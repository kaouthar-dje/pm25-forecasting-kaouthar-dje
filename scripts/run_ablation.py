# runs part 3, step 3: ablation study -> results/B13-14/ablation.csv
import logging
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ablation import run_ablation

logging.getLogger("cmdstanpy").disabled = True  # hides the long "Chain [1]" messages
run_ablation()
print("\nDone")
