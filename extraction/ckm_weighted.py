"""Design-weighted prevalence for the CKM derived indicators.

NHANES uses Taylor-series linearisation with strata (cycle x SDMVSTRA) and PSU (SDMVPSU),
cycle weights divided by the number of cycles. Other cohorts use their person/sub-sample
weight with the available cluster variable (community / country); where no design variable
exists only the weighted point estimate is reported.
"""
import os
import numpy as np
import pandas as pd

OUT = "ckm_out"

INDICATORS = [
    ("t2d", "T2D", "lab"),
    ("prediabetes", "Prediabetes", "lab"),
    ("hypertension_final", "Hypertension (2026)", "exam"),
    ("hypertriglyceridemia_150", "Hypertriglyceridaemia (>=150)", "fasting"),
    ("overweight", "Overweight/obesity (BMI>=25)", "exam"),
    ("abdominal_obesity", "Abdominal obesity (88/102 cm)", "exam"),
    ("abdominal_obesity_asia", "Abdominal obesity (Asian cut-off)", "exam"),
    ("mets", "Metabolic syndrome", "exam"),
    ("ckd", "CKD (eGFR<60)", "lab"),
    ("albuminuria_a2a3", "Albuminuria A2/A3", "lab"),
    ("prevent_ge20", "PREVENT 10y >=20%", "lab"),
    ("ckm_stage3_4", "CKM stage 3-4", "exam"),
]


def _prep(lib):
    """Return df with columns: y-indicators, w, psu, strata."""
    d = pd.read_csv(f"{OUT}/{lib}_derived.csv", low_memory=False)
    d["ckd"] = (pd.to_numeric(d["egfr_cr"], errors="coerce") < 60)
    d.loc[d["egfr_cr"].isna(), "ckd"] = (pd.to_numeric(d["egfr_cys"], errors="coerce") < 60)
    d["albuminuria_a2a3"] = np.where(d["albuminuria"].isna(), np.nan,
                                     d["albuminuria"].isin(["A2", "A3"]).astype(float))
    _p = pd.to_numeric(d["prevent_10y_cvd"], errors="coerce")
    d["prevent_ge20"] = np.where(_p.isna(), np.nan, (_p >= 0.20).astype(float))
    d["ckm_stage3_4"] = np.where(d["ckm_stage"].isna(), np.nan,
                                 d["ckm_stage"].isin(["3", "4a", "4b"]).astype(float))

    if lib == "nhanes":
        w = pd.read_csv("nhanes_out/nhanes_wide_1999_2018_full.csv", low_memory=False,
                        usecols=["SEQN", "WTMEC2YR", "WTSAF2YR", "SDMVPSU", "SDMVSTRA", "CYCLE_YEAR"])
        d = d.merge(w, left_on="id", right_on="SEQN", how="left", suffixes=("", "_w"))
        d["w"] = pd.to_numeric(d["WTMEC2YR"], errors="coerce") / d["CYCLE_YEAR"].nunique()
        d["w_fast"] = pd.to_numeric(d["WTSAF2YR"], errors="coerce") / d["CYCLE_YEAR"].nunique()
        d["psu"] = d["CYCLE_YEAR"].astype(str) + "_" + d["SDMVPSU"].astype(str)
        d["strata"] = d["CYCLE_YEAR"].astype(str) + "_" + d["SDMVSTRA"].astype(str)
    elif lib.startswith("charls"):
        year = "c2011" if "2011" in lib else "c2015"
        wcol = f"{year}_indweight" if year == "c2011" else f"{year}_indvweight"
        bcol = f"{year}_bioweight1" if year == "c2011" else f"{year}_biomarkerweight"
        c = pd.read_csv(f"cohort_out/charls_{year}.csv", low_memory=False,
                        usecols=["ID", wcol, bcol, f"{year}_communityid"])
        c = c.rename(columns={"ID": "id", wcol: "w", bcol: "w_biomk",
                              f"{year}_communityid": "psu"})
        d = d.merge(c, on="id", how="left")
        d["w_fast"] = d["w_biomk"]
        d["strata"] = "1"
    elif lib == "share6":
        s = pd.read_csv("cohort_out/share_share6.csv", low_memory=False,
                        usecols=["mergeid", "share6_cciwdbs", "share6_country"])
        s = s.rename(columns={"mergeid": "id", "share6_cciwdbs": "w", "share6_country": "psu"})
        d = d.merge(s, on="id", how="left")
        d["w_fast"] = d["w"]
        d["strata"] = "1"
    elif lib == "hrs2016":
        h = pd.read_csv("cohort_out/hrs_hrs2016.csv", low_memory=False,
                        usecols=["HHID", "PN", "hrs2016_pvbswgtr"])
        h["id"] = h["HHID"].astype(str) + "-" + h["PN"].astype(str)
        h = h.rename(columns={"hrs2016_pvbswgtr": "w"})[["id", "w"]]
        d = d.merge(h, on="id", how="left")
        d["w_fast"] = d["w"]
        d["psu"] = np.nan
        d["strata"] = "1"
    else:  # clhls
        d["w"] = 1.0
        d["w_fast"] = 1.0
        d["psu"] = np.nan
        d["strata"] = "1"
    return d


def weighted_prop(y, w, psu=None, strata=None):
    """Weighted proportion with Taylor-series linearisation; returns (p, se, n, n_psu)."""
    m = pd.notna(y) & pd.notna(w) & (w > 0)
    y = y[m].astype(float).to_numpy()
    w = w[m].astype(float).to_numpy()
    if len(y) == 0 or w.sum() == 0:
        return np.nan, np.nan, 0, 0
    p = float((w * y).sum() / w.sum())
    if psu is None:
        return p, np.nan, len(y), 0
    psu = psu[m].astype(str).to_numpy()
    strata = (strata[m].astype(str).to_numpy() if strata is not None
              else np.zeros(len(y), dtype=object))
    z = w * (y - p)                       # per-observation contribution
    dfz = pd.DataFrame({"z": z, "psu": psu, "h": strata, "w": w})
    psu_tot = dfz.groupby(["h", "psu"], sort=False)["z"].sum().reset_index()
    var = 0.0
    for h, g in psu_tot.groupby("h"):
        nh = len(g)
        if nh < 2:
            continue
        var += nh / (nh - 1) * float(((g["z"] - g["z"].mean()) ** 2).sum())
    var = var / (w.sum() ** 2)
    return p, float(np.sqrt(var)), len(y), len(psu_tot)


def main(min_age=0, suffix=""):
    rows = []
    for lib in ["nhanes", "charls2011", "charls2015", "share6", "hrs2016", "clhls2011"]:
        d = _prep(lib)
        if min_age:
            d = d[pd.to_numeric(d["age"], errors="coerce") >= min_age].copy()
        for col, label, kind in INDICATORS:
            if col not in d.columns or d[col].isna().all():
                continue
            w = d["w_fast"] if kind == "fasting" else d["w"]
            psu = d["psu"] if d["psu"].notna().any() else None
            p, se, n, npsu = weighted_prop(d[col], w, psu, d["strata"])
            if np.isnan(p):
                continue
            lo = max(0, p - 1.96 * se) if not np.isnan(se) else np.nan
            hi = min(1, p + 1.96 * se) if not np.isnan(se) else np.nan
            rows.append({"library": lib, "indicator": label, "n_unweighted": n,
                         "weighted_pct": round(100 * p, 1),
                         "ci_low": round(100 * lo, 1) if not np.isnan(lo) else None,
                         "ci_high": round(100 * hi, 1) if not np.isnan(hi) else None,
                         "n_psu": npsu,
                         "design": ("taylor" if npsu else ("weighted_only" if d["w"].max() > 1 else "unweighted"))})
        print("done", lib, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/weighted_prevalence{suffix}.csv", index=False, encoding="utf-8-sig")
    print(out.pivot(index="indicator", columns="library", values="weighted_pct").to_string())


if __name__ == "__main__":
    main(0, "")
    main(50, "_50plus")
