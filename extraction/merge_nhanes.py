"""Merge the ten per-cycle CSVs into one analysis-ready dataset."""
import glob, os, re
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nhanes_out")
LABELS = {1999: "1999-2000", 2001: "2001-2002", 2003: "2003-2004", 2005: "2005-2006",
          2007: "2007-2008", 2009: "2009-2010", 2011: "2011-2012", 2013: "2013-2014",
          2015: "2015-2016", 2017: "2017-2018"}

frames = []
for f in sorted(glob.glob(os.path.join(OUT, "nhanes_*.csv"))):
    m = re.search(r"nhanes_(\d{4})\.csv$", f)
    if not m:
        continue
    year = int(m.group(1))
    df = pd.read_csv(f)
    df["CYCLE"] = LABELS[year]
    df["CYCLE_YEAR"] = year
    frames.append(df)
    print(f"{LABELS[year]}: {df.shape[0]} rows, {df.shape[1]} cols")

long = pd.concat(frames, ignore_index=True, sort=False)
long["SEQN"] = pd.to_numeric(long["SEQN"], errors="coerce").astype("Int64")

# drop the site's own bookkeeping columns; keep our cycle markers
long = long.drop(columns=[c for c in ["YEAR_CYCLE", "year"] if c in long.columns])

# stable column order: identifiers, cycle, then the rest alphabetically
first = ["SEQN", "CYCLE", "CYCLE_YEAR"]
rest = [c for c in long.columns if c not in first]
long = long[first + rest]

long_path = os.path.join(OUT, "nhanes_long_1999_2018.csv")
long.to_csv(long_path, index=False, encoding="utf-8-sig")

# one row per person: every NHANES cycle has a single row per SEQN, so wide == long sorted
wide = long.sort_values(["CYCLE_YEAR", "SEQN"]).reset_index(drop=True)
wide_path = os.path.join(OUT, "nhanes_wide_1999_2018.csv")
wide.to_csv(wide_path, index=False, encoding="utf-8-sig")

print("\nmerged:", wide.shape)
print("cycles:", wide["CYCLE"].value_counts().sort_index().to_dict())
print("SEQN unique:", wide["SEQN"].nunique())

# data dictionary
rows = []
for c in wide.columns:
    nonnull = int(wide[c].notna().sum())
    rows.append({"column": c, "non_null": nonnull, "non_null_pct": round(100 * nonnull / len(wide), 2),
                 "dtype": str(wide[c].dtype)})
dict_path = os.path.join(OUT, "data_dictionary.csv")
pd.DataFrame(rows).to_csv(dict_path, index=False, encoding="utf-8-sig")
print("written:", long_path, wide_path, dict_path, sep="\n  ")
