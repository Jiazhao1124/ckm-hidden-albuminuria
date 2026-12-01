"""Build the manuscript tables from the derived datasets and weighted results."""
import json
import numpy as np
import pandas as pd

OUT = "ckm_out"
LIBS = [("NHANES", "nhanes"), ("CHARLS 2011", "charls2011"), ("CHARLS 2015", "charls2015"),
        ("HRS 2016", "hrs2016"), ("SHARE W6", "share6"), ("CLHLS 2011", "clhls2011")]


def load(lib):
    return pd.read_csv(f"{OUT}/{lib}_derived.csv", low_memory=False)


def table1():
    rows = []
    for name, lib in LIBS:
        d = load(lib)
        e = pd.to_numeric(d["egfr_cr"], errors="coerce")
        e = e.fillna(pd.to_numeric(d["egfr_cys"], errors="coerce"))
        rows.append({
            "Cohort": name, "N": len(d),
            "Age, mean (SD)": f"{d.age.mean():.1f} ({d.age.std():.1f})",
            "Female, %": f"{100 * d.female.mean():.1f}",
            "BMI, mean (SD)": (f"{pd.to_numeric(d.bmi, errors='coerce').mean():.1f} "
                               f"({pd.to_numeric(d.bmi, errors='coerce').std():.1f})"
                               if d.bmi.notna().any() else "NA"),
            "SBP, mean (SD)": (f"{pd.to_numeric(d.sbp, errors='coerce').mean():.1f} "
                               f"({pd.to_numeric(d.sbp, errors='coerce').std():.1f})"
                               if d.sbp.notna().any() else "NA"),
            "T2D, %": f"{100 * d.t2d.mean():.1f}" if d.t2d.notna().any() else "NA",
            "Hypertension, %": (f"{100 * d.hypertension_final.mean():.1f}"
                                if d.hypertension_final.notna().any() else "NA"),
            "eGFR, mean (SD)": f"{e.mean():.1f} ({e.std():.1f})" if e.notna().any() else "NA",
            "UACR, median (IQR)": (f"{d.uacr.median():.0f} "
                                   f"({d.uacr.quantile(.25):.0f}-{d.uacr.quantile(.75):.0f})"
                                   if d.uacr.notna().any() else "NA"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/table1_baseline.csv", index=False, encoding="utf-8-sig")
    return df


def table2():
    w = pd.read_csv(f"{OUT}/weighted_prevalence.csv")
    piv = w.pivot(index="indicator", columns="library", values="weighted_pct")
    piv = piv.reindex(columns=[l for _, l in LIBS])
    piv.columns = [n for n, _ in LIBS]
    piv.to_csv(f"{OUT}/table2_weighted_prevalence.csv", encoding="utf-8-sig")
    return piv


def table3():
    rows = []
    for name, lib in LIBS:
        d = load(lib)
        s = d["ckm_stage"]
        rows.append({"Cohort": name,
                     "0": round(100 * (s == "0").mean(), 1),
                     "1": round(100 * (s == "1").mean(), 1),
                     "2": round(100 * (s == "2").mean(), 1),
                     "3": round(100 * (s == "3").mean(), 1),
                     "4a": round(100 * (s == "4a").mean(), 1),
                     "4b": round(100 * (s == "4b").mean(), 1),
                     "Missing": round(100 * s.isna().mean(), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/table3_ckm_stage.csv", index=False, encoding="utf-8-sig")
    return df


def table4():
    p = pd.read_csv(f"{OUT}/albuminuria_model_performance.csv")
    a = pd.read_csv(f"{OUT}/albuminuria_model_application.csv")
    p.to_csv(f"{OUT}/table4_model_performance.csv", index=False, encoding="utf-8-sig")
    a.to_csv(f"{OUT}/table5_transported_risk.csv", index=False, encoding="utf-8-sig")
    return p, a


if __name__ == "__main__":
    print(table1().to_string(index=False))
    print()
    print(table2().to_string())
    print()
    print(table3().to_string(index=False))
    p, a = table4()
    print()
    print(p[["version", "n_train", "events_train", "auc_test", "cal_slope", "brier_test"]].to_string(index=False))
    print()
    print(a.to_string(index=False))
