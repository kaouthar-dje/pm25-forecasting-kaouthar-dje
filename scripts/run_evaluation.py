# runs part 3, step 1: statistical tests -> results/B13-14/comparisons.csv
# needs predictions.csv, created by scripts/run_training.py
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from test_evaluation import run_statistical_tests
print(run_statistical_tests()[["analysis", "cv_scheme", "metric", "model_id", "delta", "delta_ci_lower", "delta_ci_upper",
                               "p_value", "p_value_corrected", "effect_size"]].round(4).to_string(index=False))
print("\nDone")
