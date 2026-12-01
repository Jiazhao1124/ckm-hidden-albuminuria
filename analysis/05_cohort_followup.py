import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pydeps"))
"""Prognostic gradient of each cohort's operational CKM staging.
CHARLS 2015->2018, HRS 2016->2020, SHARE W6->W8: incident self-reported heart disease or stroke
among CVD-free adults 50-79.  CLHLS 2011->2018: all-cause mortality by questionnaire stage
(>=65 y), compared with the same questionnaire-only staging emulated in NHANES."""
import json, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
import ckm_core as C

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
CO, RES = sys.argv[1], sys.argv[2]
bcols = ["female", "asian", "htn_dx", "htn_med", "dm_dx", "dm_med", "lipid_med", "smoke", "cvd", "dialysis", "mort_elig"]


def fixb(d):
    for c in bcols:
        if c in d.columns:
            d[c] = d[c].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    return d


def wlogit(df, y, xs, w):
    X = sm.add_constant(df[xs].astype(float))
    m = sm.GLM(df[y].astype(float), X, family=sm.families.Binomial(), var_weights=df[w] / df[w].mean()).fit(cov_type="cluster", cov_kwds={"groups": df.psu}) if "psu" in df and df.psu.notna().all() else sm.GLM(df[y].astype(float), X, family=sm.families.Binomial(), var_weights=df[w] / df[w].mean()).fit(cov_type="HC0")
    ci = m.conf_int()
    return {x: (float(np.exp(m.params[x])), float(np.exp(ci.loc[x, 0])), float(np.exp(ci.loc[x, 1])), float(m.pvalues[x])) for x in xs}


rows = []
specs = {"CHARLS 2015": ("charls_2015_imputed_input", "nouacr"), "HRS 2016": ("hrs_2016_imputed_input", "hrs"),
         "SHARE W6": ("share_w6_imputed_input", "share")}
extra = {}
for name, (fn, prof) in specs.items():
    d = fixb(pd.read_csv(f"{RES}/{fn}.csv", low_memory=False))
    d["stage"] = C.stage_profile(d, prof).stage
    d = d[(~d.cvd.fillna(True).astype(bool)) & d.inc_cvd.notna()].copy()
    d["g01"] = (d.stage <= 1).astype(float); d["g2"] = (d.stage == 2).astype(float); d["g3"] = (d.stage == 3).astype(float)
    d["fem"] = d.female.astype(float)
    xs = ["age", "fem", "g2"] + (["g3"] if d.g3.sum() >= 20 else [])
    dd = d[d.stage <= 3] if "g3" in xs else d[d.stage <= 2]
    res = wlogit(dd, "inc_cvd", xs, "w")
    for g, lab in [("g01", "Stage 0-1"), ("g2", "Stage 2"), ("g3", "Stage 3")]:
        sub = dd[dd[g] == 1]
        if len(sub) == 0:
            continue
        r = res.get(g, (1.0, 1.0, 1.0)) if g != "g01" else (1.0, 1.0, 1.0)
        rows.append({"cohort": name, "outcome": "incident CVD (self-report)", "group": lab, "n": len(sub),
                     "events": int(sub.inc_cvd.sum()), "risk_pct": round(100 * np.average(sub.inc_cvd, weights=sub.w), 1),
                     "OR": round(r[0], 2), "lo": round(r[1], 2), "hi": round(r[2], 2), "p": r[3] if len(r)>3 else None})
    # within stage 2: predicted albuminuria probability (per 10 percentage points)
    s2 = d[d.stage == 2].copy()
    s2["p10"] = s2.p_alb * 10
    extra[f"{name}_stage2_palb_OR_per10pp"] = wlogit(s2, "inc_cvd", ["age", "fem", "p10"], "w")["p10"]
    if name == "HRS 2016":
        h = d[d.stage <= 2].copy()
        h = h[h.ntprobnp.notna()]
        h["nt"] = (h.ntprobnp >= 125).astype(float)
        extra["HRS_ntprobnp_ge125_pct_stage02"] = float(np.average(h.nt, weights=h.w))
        extra["HRS_ntprobnp_n"] = len(h)
        extra["HRS_ntprobnp_OR"] = wlogit(h, "inc_cvd", ["age", "fem", "nt"], "w")["nt"]
        extra["HRS_ntprobnp_risk"] = [float(np.average(h.inc_cvd[h.nt == k], weights=h.w[h.nt == k])) for k in (0, 1)]

# CLHLS mortality by questionnaire stage vs NHANES emulation of the same profile
cl = fixb(pd.read_csv(f"{CO}/clhls_2011_clean.csv", low_memory=False))
cl = cl[(cl.age >= 65) & cl.questionnaire_ok & cl.death.notna() & cl.fu_months.notna()].copy()
cl["stage"] = C.stage_profile(cl, "clhls").stage
nh = fixb(pd.read_csv(f"{RES}/nhanes_staged.csv", low_memory=False))
nh = nh[(nh.age >= 65) & (nh.mort_elig == True) & nh.death.notna()].copy()
nh["stage"] = C.stage_profile(nh, "clhls").stage


def coxq(df, wcol):
    x = pd.DataFrame({"t": df.fu_months / 12, "e": df.death.astype(float), "age": df.age,
                      "fem": df.female.astype(float), "s2": (df.stage == 2).astype(float),
                      "s4": (df.stage == 4).astype(float), "w": df[wcol] / df[wcol].mean()}).dropna()
    m = CoxPHFitter().fit(x, "t", "e", weights_col="w", robust=True)
    out = {}
    for v in ["s2", "s4"]:
        r = m.summary.loc[v]
        out[v] = (float(np.exp(r["coef"])), float(np.exp(r["coef lower 95%"])), float(np.exp(r["coef upper 95%"])))
    return out


extra["CLHLS_n"] = len(cl); extra["CLHLS_deaths"] = int(cl.death.sum())
extra["CLHLS_age_mean"] = float(cl.age.mean())
extra["CLHLS_stage_dist"] = cl.stage.value_counts(normalize=True).sort_index().round(4).to_dict()
extra["CLHLS_cox"] = coxq(cl, "w")
extra["NHANES65_clhlsprofile_cox"] = coxq(nh, "w_mec")
extra["NHANES65_n"] = len(nh)
pd.DataFrame(rows).to_csv(f"{RES}/cohort_followup.csv", index=False)
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in extra.items()},
          open(f"{RES}/cohort_followup_extra.json", "w"), indent=1, default=str)
print(pd.DataFrame(rows).to_string()); print(json.dumps(extra, indent=1, default=str))
