"""Add the 2019 public-use mortality linkage and the 1999-2000 cardiac biomarkers."""
import io, os, urllib.request
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nhanes_out")
UA = {"User-Agent": "Mozilla/5.0 Chrome/120"}

MORT = {1999: "1999_2000", 2001: "2001_2002", 2003: "2003_2004", 2005: "2005_2006",
        2007: "2007_2008", 2009: "2009_2010", 2011: "2011_2012", 2013: "2013_2014",
        2015: "2015_2016", 2017: "2017_2018"}
MORT_URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
            "NHANES_{span}_MORT_2019_PUBLIC.dat")

# public-use LMF fixed-width layout (1-based, inclusive)
SPEC = {"SEQN": (1, 6), "ELIGSTAT": (15, 15), "MORTSTAT": (16, 16), "UCOD_LEADING": (17, 19),
        "DIABETES": (20, 20), "HYPERTEN": (21, 21), "PERMTH_INT": (42, 44), "PERMTH_EXM": (45, 47)}


def fetch_mortality():
    frames = []
    for year, span in MORT.items():
        raw = urllib.request.urlopen(urllib.request.Request(MORT_URL.format(span=span), headers=UA), timeout=120).read()
        lines = raw.decode("latin-1").splitlines()
        rows = []
        for ln in lines:
            if not ln.strip():
                continue
            row = {k: ln[a - 1:b].strip() for k, (a, b) in SPEC.items()}
            rows.append(row)
        df = pd.DataFrame(rows)
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce").astype("Int64")
        df["CYCLE_YEAR"] = year
        frames.append(df)
        print("mortality", year, len(df), "deaths:", int((df["MORTSTAT"] == "1").sum()))
    mort = pd.concat(frames, ignore_index=True)
    for c in ["ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "DIABETES", "HYPERTEN", "PERMTH_INT", "PERMTH_EXM"]:
        mort[c] = pd.to_numeric(mort[c].replace({"": None, ".": None}), errors="coerce").astype("Int64")
    return mort


def fetch_cardiac():
    out = {}
    for name, year in [("SSBNP_A", 1999), ("SSTROP_A", 1999)]:
        url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/{name}.XPT"
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
        df = pd.read_sas(io.BytesIO(raw), format="xport")
        df.columns = [c.upper() for c in df.columns]
        out[name] = df
        print("cardiac", name, df.shape, list(df.columns)[:14])
    bnp, trop = out["SSBNP_A"], out["SSTROP_A"]
    # keep SEQN + measurement columns only, drop survey-design duplicates
    def slim(df):
        keep = [c for c in df.columns if c == "SEQN" or c.startswith(("LBX", "SS", "WTS"))]
        return df[keep]
    merged = slim(bnp).merge(slim(trop), on="SEQN", how="outer", suffixes=("", "_TROP"))
    merged["SEQN"] = pd.to_numeric(merged["SEQN"], errors="coerce").astype("Int64")
    return merged


if __name__ == "__main__":
    mort = fetch_mortality()
    card = fetch_cardiac()
    main = pd.read_csv(os.path.join(OUT, "nhanes_wide_1999_2018.csv"))
    main["SEQN"] = pd.to_numeric(main["SEQN"], errors="coerce").astype("Int64")

    final = main.merge(mort, on=["SEQN", "CYCLE_YEAR"], how="left")
    # SSBNP_A / SSTROP_A cover 1999-2002 together; SEQN is unique across cycles
    final = final.merge(card.drop(columns=["CYCLE_YEAR"], errors="ignore"), on="SEQN", how="left", suffixes=("", "_card"))

    # coalesce the duplicate cardiac-weight columns created by the two merges
    for base in ["WTSSCB2Y", "WTSSCB4Y"]:
        cols = [c for c in final.columns if c == base or c.startswith(base + "_")]
        if len(cols) > 1:
            final[base] = final[cols].bfill(axis=1).iloc[:, 0]
            final = final.drop(columns=[c for c in cols if c != base])

    final.to_csv(os.path.join(OUT, "nhanes_wide_1999_2018_full.csv"), index=False, encoding="utf-8-sig")
    print("\nfinal:", final.shape)
    print("death rows:", int((final.get("MORTSTAT") == 1).sum()))
    print("NT-proBNP non-null:", int(final.filter(like="LBXBNP").notna().any(axis=1).sum()) if any(c.startswith("LBXBNP") for c in final.columns) else "n/a")
    print(list(final.columns)[-20:])
