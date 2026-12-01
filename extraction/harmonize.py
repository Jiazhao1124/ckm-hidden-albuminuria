"""Add harmonised analysis columns (across cycles where the source variable was renamed)."""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nhanes_out")
path = os.path.join(OUT, "nhanes_wide_1999_2018_full.csv")
df = pd.read_csv(path)


def coalesce(cols):
    present = [c for c in cols if c in df.columns]
    out = df[present[0]].copy()
    for c in present[1:]:
        out = out.fillna(df[c])
    return out


def bp_series(prefix_sys, prefix_dia):
    """Mean of the 2nd and 3rd readings, falling back to 1st, across BPX/BPXO."""
    sys_cols = [f"{prefix_sys}{i}" for i in (2, 3, 1)]
    dia_cols = [f"{prefix_dia}{i}" for i in (2, 3, 1)]
    have = [c for c in sys_cols if c in df.columns]
    have_d = [c for c in dia_cols if c in df.columns]
    if not have:
        return None, None
    s = pd.concat([df[c] for c in have], axis=1).mean(axis=1, skipna=True)
    d = pd.concat([df[c] for c in have_d], axis=1).mean(axis=1, skipna=True)
    return s, d


sbp_bp, dbp_bp = bp_series("BPXSY", "BPXDI")
sbp_o, dbp_o = bp_series("BPXOSY", "BPXODI")

df["SBP_MEAN"] = np.where(df["CYCLE_YEAR"] == 2017, sbp_o.fillna(sbp_bp), sbp_bp.fillna(sbp_o)).round(1)
df["DBP_MEAN"] = np.where(df["CYCLE_YEAR"] == 2017, dbp_o.fillna(dbp_bp), dbp_bp.fillna(dbp_o)).round(1)
df["BP_DEVICE"] = np.where(df["CYCLE_YEAR"] == 2017, "oscillometric", "auscultatory")
df.loc[df["SBP_MEAN"].isna(), "BP_DEVICE"] = np.nan

df["CREAT"] = coalesce(["LBXSCR", "LBDSCR"]).round(3)              # mg/dL
df["HDL"] = coalesce(["LBDHDD", "LBXHDD", "LBDHDL"]).round(2)      # mg/dL
df["CRP"] = coalesce(["LBXHSCRP", "LBXCRP"]).round(3)              # mg/L
df["TG"] = df["LBXTR"].round(1)                                    # mg/dL
df["TC"] = df["LBXTC"].round(1)                                    # mg/dL
df["GLU"] = df["LBXGLU"].round(1)                                  # mg/dL
df["HBA1C"] = df["LBXGH"].round(2)                                 # %
df["UA"] = df["LBXSUA"].round(2)                                   # mg/dL
df["ALB_URINE"] = df["URXUMA"]                                      # mg/L
df["CREAT_URINE"] = df["URXUCR"]                                   # mg/dL
uacr = df["URXUMA"] / df["URXUCR"] * 100
uacr = uacr.replace([np.inf, -np.inf], np.nan)
df["UACR"] = uacr.where((uacr >= 0) & (uacr < 100000)).round(2)     # mg/g

order_front = ["SEQN", "CYCLE", "CYCLE_YEAR", "SBP_MEAN", "DBP_MEAN", "BP_DEVICE"]
new = ["CREAT", "HDL", "CRP", "TG", "TC", "GLU", "HBA1C", "UA", "ALB_URINE", "CREAT_URINE", "UACR"]
rest = [c for c in df.columns if c not in order_front + new]
df = df[order_front + new + rest]
df.to_csv(path, index=False, encoding="utf-8-sig")

print("shape", df.shape)
print("UACR median %.1f mg/g, p95 %.1f" % (df["UACR"].median(), df["UACR"].quantile(0.95)))
print("SBP mean %.1f, DBP mean %.1f" % (df["SBP_MEAN"].mean(), df["DBP_MEAN"].mean()))
print("BP device:", df["BP_DEVICE"].value_counts(dropna=False).to_dict())
print("CREAT non-null", int(df["CREAT"].notna().sum()), "HDL", int(df["HDL"].notna().sum()),
      "CRP", int(df["CRP"].notna().sum()))
