"""Design-based P values for the manuscript tables.
- Table 1: diabetes vs no diabetes (survey-weighted regression, cluster-robust variance on masked PSU within strata)
- Table 4: Cox models (model 1 all adults and diabetes; model 2; 2-year landmark)
- Table 5: cohort logistic models (stage vs stage 0-1; within stage 2 per 10 pp predicted albuminuria)
- Table S3: hidden albuminuria A1 vs A2-A3 characteristics; subgroup P for trend / heterogeneity
Two-sided; no multiplicity adjustment.  Usage: python 14_pvalues.py <out_dir> <results_dir>"""
import json, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter
import ckm_core as CK

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
CO, RES = sys.argv[1], sys.argv[2]
TF = {True: True, False: False, "True": True, "False": False}
s = pd.read_csv(f"{RES}/nhanes_staged.csv", low_memory=False)
for c in ["female", "cvd", "mort_elig", "t2d", "smoke", "htn_med", "lipid_med", "dm_dx", "dm_med"]:
    s[c] = s[c].map(TF).astype("boolean")
s["t2d"] = s.t2d.fillna(False).astype(bool)
s["clu"] = pd.factorize(s.strata.astype(str) + "_" + s.psu.astype(str))[0]
out = {}


def wreg(df, formula, family=None, term=None, wald=None):
    """survey-weighted GLM with cluster-robust SE; returns P for `term` or joint Wald P for terms matching `wald`."""
    d = df.copy(); d["ww"] = d.w_mec / d.w_mec.mean()
    mod = smf.glm(formula, data=d, family=family or sm.families.Gaussian(), var_weights=d.ww)
    fit = mod.fit(cov_type="cluster", cov_kwds={"groups": d.loc[mod.data.row_labels, "clu"].values})
    if wald:
        names = [n for n in fit.params.index if n.startswith(wald)]
        R_ = np.zeros((len(names), len(fit.params)))
        for i, nm in enumerate(names):
            R_[i, list(fit.params.index).index(nm)] = 1
        return float(fit.wald_test(R_, scalar=True).pvalue)
    return float(fit.pvalues[term])


# ---------------------------------------------------------------- Table 1
s["dm"] = s.t2d.astype(float)
s["luacr"] = np.log(s.uacr)
s["egfr60"] = (s.egfr_cr < 60).astype(float)
s["A2"] = (s.a == 2).astype(float); s["A3"] = (s.a == 3).astype(float)
for c in ["female", "smoke", "htn_med", "lipid_med", "cvd"]:
    s[c + "_f"] = s[c].astype(float)
t1 = {}
for lab, var, kind in [("age", "age", "c"), ("female", "female_f", "b"), ("race", "race", "m"), ("bmi", "bmi", "c"), ("sbp", "sbp", "c"),
                       ("hba1c", "hba1c", "c"), ("egfr", "egfr_cr", "c"), ("uacr", "luacr", "c"), ("egfr_lt60", "egfr60", "b"),
                       ("alb_a2", "A2", "b"), ("alb_a3", "A3", "b"), ("smoke", "smoke_f", "b"), ("bp_med", "htn_med_f", "b"),
                       ("lipid_med", "lipid_med_f", "b"), ("cvd", "cvd_f", "b")]:
    d = s.dropna(subset=[var])
    if kind == "c":
        t1[lab] = wreg(d, f"{var} ~ dm", term="dm")
    elif kind == "b":
        t1[lab] = wreg(d, f"{var} ~ dm", family=sm.families.Binomial(), term="dm")
    else:
        t1[lab] = wreg(d, "dm ~ C(race)", family=sm.families.Binomial(), wald="C(race)")
out["table1"] = t1

# ---------------------------------------------------------------- Table 4: Cox
m = s[(s.mort_elig == True) & s.death.notna()].copy()
m["fu_y"] = m.fu_months.clip(lower=0.5) / 12
m["fem"] = m.female.astype(float)
for r_ in ["NH Black", "Hispanic", "NH Asian", "Other"]:
    m["r_" + r_.replace(" ", "_")] = (m.race == r_).astype(float)
m["smk"] = m.smoke.astype(float); m["bpm"] = m.htn_med.fillna(False).astype(float); m["lpm"] = m.lipid_med.fillna(False).astype(float)
m["tchdl"] = m.tc / m.hdl
base = ["age", "fem", "r_NH_Black", "r_Hispanic", "r_NH_Asian", "r_Other"]
full = base + ["smk", "sbp", "bpm", "hba1c", "egfr_cr", "bmi", "tchdl", "lpm"]
m["g01"] = (m.st_full <= 1).astype(float); m["galb"] = ((m.st_full == 2) & (m.a >= 2)).astype(float); m["g3"] = (m.st_full == 3).astype(float)


def cox(df, cov, groups, ev):
    x = df[cov + groups + ["fu_y", ev, "w_mec", "sp"]].dropna().copy()
    x["ww"] = x.w_mec / x.w_mec.mean(); x = x.drop(columns="w_mec")
    x = x.drop(columns=[c for c in cov if x[c].std() == 0])
    f = CoxPHFitter().fit(x, "fu_y", ev, weights_col="ww", cluster_col="sp", robust=True)
    return {g: [round(float(np.exp(f.summary.loc[g, "coef"])), 2), float(f.summary.loc[g, "p"])] for g in groups}


cx = {}
allf = m[(m.cvd == False) & (m.st_full <= 3)]
dmf = allf[allf.t2d & (allf.st_full >= 2)]
for ev in ["death", "death_cvd"]:
    cx[f"all_{ev}"] = cox(allf, base, ["g01", "galb", "g3"], ev)
    cx[f"dm_{ev}_m1"] = cox(dmf, base, ["galb", "g3"], ev)
    cx[f"dm_{ev}_m2"] = cox(dmf, full, ["galb", "g3"], ev)
    lm = dmf[dmf.fu_y > 2].copy(); lm["fu_y"] = lm.fu_y - 2
    cx[f"dm_{ev}_lm"] = cox(lm, base, ["galb", "g3"], ev)
out["table4"] = cx

# ---------------------------------------------------------------- Table 5: cohort logistic
TFb = lambda v: v.map(TF).astype("boolean")
def glmfit(df, X):
    """Weighted logistic model; community-clustered variance where PSU identifiers exist (CHARLS), otherwise HC0."""
    m = sm.GLM(df.inc_cvd.astype(float), X, family=sm.families.Binomial(), var_weights=df.w / df.w.mean())
    if "psu" in df and df.psu.notna().all():
        return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.psu.astype(str))[0]})
    return m.fit(cov_type="HC0")
t5 = {}
for name, fn, prof in [("CHARLS 2015", "charls_2015_imputed_input", "nouacr"), ("HRS 2016", "hrs_2016_imputed_input", "hrs"),
                       ("SHARE W6", "share_w6_imputed_input", "share")]:
    d = pd.read_csv(f"{RES}/{fn}.csv", low_memory=False)
    for c in ["female", "cvd", "htn_dx", "htn_med", "dm_dx", "dm_med", "lipid_med", "smoke", "asian"]:
        if c in d:
            d[c] = TFb(d[c])
    d["stage"] = CK.stage_profile(d, prof).stage
    d = d[(~d.cvd.fillna(True).astype(bool)) & d.inc_cvd.notna()].copy()
    d["fem"] = d.female.astype(float); d["g2"] = (d.stage == 2).astype(float); d["g3"] = (d.stage == 3).astype(float)
    xs = ["age", "fem", "g2"] + (["g3"] if d.g3.sum() >= 20 else [])
    dd = d[d.stage <= 3] if "g3" in xs else d[d.stage <= 2]
    X = sm.add_constant(dd[xs].astype(float))
    f = glmfit(dd, X)
    r = {g: float(f.pvalues[g]) for g in xs if g.startswith("g")}
    s2 = d[d.stage == 2].copy(); s2["p10"] = s2.p_alb * 10
    X = sm.add_constant(s2[["age", "fem", "p10"]].astype(float))
    f = glmfit(s2, X)
    r["p10"] = float(f.pvalues["p10"])
    t5[name] = r
out["table5"] = t5

# ---------------------------------------------------------------- Table S3: hidden albuminuria
g = s[s.t2d & (s.st_free == 2)].copy()
g["hid"] = (g.a >= 2).astype(float)
ch = {}
for lab, var, kind in [("Age, years", "age", "c"), ("Women, %", "female_f", "b"), ("HbA1c, %", "hba1c", "c"),
                       ("Systolic blood pressure, mmHg", "sbp", "c"), ("BMI, kg/m²", "bmi", "c"), ("eGFR, mL/min/1.73 m²", "egfr_cr", "c"),
                       ("Self-reported diabetes diagnosis, %", "dm_dx", "b"), ("Glucose-lowering medication, %", "dm_med", "b"),
                       ("Antihypertensive medication, %", "htn_med_f", "b"), ("Lipid-lowering medication, %", "lipid_med_f", "b"),
                       ("Current smoking, %", "smoke_f", "b")]:
    d = g.copy(); d[var] = d[var].astype(float); d = d.dropna(subset=[var])
    ch[lab] = wreg(d, f"{var} ~ hid", term="hid") if kind == "c" else wreg(d, f"{var} ~ hid", family=sm.families.Binomial(), term="hid")
sg = {}
g["age3"] = np.select([g.age < 50, g.age < 65], [0, 1], 2)
g["a1c3"] = np.select([g.hba1c < 7, g.hba1c < 9], [0, 1], 2)
g["egfr3"] = np.select([g.egfr_cr >= 90, g.egfr_cr >= 60], [0, 1], 2)
B = sm.families.Binomial()
sg["Age"] = ("trend", wreg(g, "hid ~ age3", B, term="age3"))
sg["Sex"] = ("difference", wreg(g, "hid ~ female_f", B, term="female_f"))
sg["Race and ethnicity"] = ("heterogeneity", wreg(g, "hid ~ C(race)", B, wald="C(race)"))
sg["HbA1c"] = ("trend", wreg(g, "hid ~ a1c3", B, term="a1c3"))
g["sbp130"] = (g.sbp >= 130).astype(float)
sg["Systolic blood pressure"] = ("difference", wreg(g, "hid ~ sbp130", B, term="sbp130"))
sg["eGFR"] = ("trend", wreg(g, "hid ~ egfr3", B, term="egfr3"))
g["bmi30"] = (g.bmi >= 30).astype(float)
sg["BMI"] = ("difference", wreg(g, "hid ~ bmi30", B, term="bmi30"))
gd = g[g.dm_dx.notna()].copy(); gd["dx"] = gd.dm_dx.astype(float)
sg["Diagnosis"] = ("difference", wreg(gd, "hid ~ dx", B, term="dx"))
g["late"] = (g.cycle >= 2009).astype(float)
sg["Period"] = ("difference", wreg(g, "hid ~ late", B, term="late"))
out["s3_chars"] = ch; out["s3_subgroups"] = sg
json.dump(out, open(f"{RES}/pvalues.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
