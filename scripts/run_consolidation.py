# last step: gathers the csv files into results/consolidated/
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from consolidation import consolidate

consolidate()
print("\nDone")
