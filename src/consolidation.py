# result consolidation (brief 9.2 / 9.3)
# gathers the standard csv files of every results/BXX-YY/ folder into results/consolidated/
import glob
import os
import shutil

import pandas as pd

from config import RESULTS_DIR

CONSOLIDATED_DIR = os.path.join(RESULTS_DIR, "consolidated")

# files made per group
GROUP_FILES = ["results", "hyperparameters", "feature_importance", "comparisons",
               "experiments", "ablation", "ranking_stability"]
# files already common to the whole project
COMMON_FILES = ["Exploratory_Data", "Exploratory_temporal"]


def consolidate():
    os.makedirs(CONSOLIDATED_DIR, exist_ok=True)
    groups = sorted(d for d in glob.glob(os.path.join(RESULTS_DIR, "B*-*")) if os.path.isdir(d))
    if not groups:
        raise FileNotFoundError("no results/BXX-YY/ folder found")

    for name in GROUP_FILES:
        parts = []
        for folder in groups:
            path = os.path.join(folder, name + ".csv")
            if not os.path.exists(path):
                raise FileNotFoundError(path + " is missing, run the training and part 3 scripts first")
            # dtype=str keeps every value exactly as written by the group
            part = pd.read_csv(path, dtype=str, keep_default_na=False)
            if "binome_id" not in part.columns:
                part["binome_id"] = os.path.basename(folder)
            parts.append(part)
        table = pd.concat(parts, ignore_index=True)
        table.to_csv(os.path.join(CONSOLIDATED_DIR, name + ".csv"), index=False, encoding="utf-8")
        print("%-20s %5d rows from %d group(s)" % (name, len(table), len(groups)))

    for name in COMMON_FILES:
        shutil.copyfile(os.path.join(RESULTS_DIR, name + ".csv"), os.path.join(CONSOLIDATED_DIR, name + ".csv"))
        print("%-20s copied" % name)
