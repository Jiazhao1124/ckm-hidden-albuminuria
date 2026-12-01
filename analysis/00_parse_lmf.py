"""Re-read follow-up months from the CDC 2019 public-use linked mortality files (NHANES 1999-2018).

The original extraction (extraction/add_mortality_cardiac.py) read PERMTH_INT and PERMTH_EXM from
columns 42-44 and 45-47. The NCHS file layout places them at columns 43-45 and 46-48 (1-based).
This script writes the corrected values used by 01_clean_nhanes.py.

usage: python 00_parse_lmf.py <dir with NHANES_*_MORT_2019_PUBLIC.dat> <output csv>
"""
import glob
import os
import sys
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
# 0-based, end-exclusive column positions (NCHS 2019 public-use LMF layout)
COLS = [(0, 14), (42, 45), (45, 48)]
NAMES = ["SEQN", "PERMTH_INT_fix", "PERMTH_EXM_fix"]
frames = []
for f in sorted(glob.glob(os.path.join(SRC, "NHANES_*_MORT_2019_PUBLIC.dat"))):
    d = pd.read_fwf(f, colspecs=COLS, names=NAMES, dtype=str)
    frames.append(d)
d = pd.concat(frames, ignore_index=True)
for c in NAMES:
    d[c] = pd.to_numeric(d[c].str.strip().replace({"": None, ".": None}), errors="coerce")
d = d.dropna(subset=["SEQN"]).astype({"SEQN": int})
d[["SEQN", "PERMTH_EXM_fix", "PERMTH_INT_fix"]].to_csv(OUT, index=False)
print(f"{len(d)} records written to {OUT}")
