# runs part 3, step 2: feature importance, stability and local cases
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from explainability import run_explainability

run_explainability()
print("\nDone")