"""Additional analyses for the expanded manuscript:
(1) participant flow counts (NHANES sequential exclusions; cohort flows)
(2) who carries hidden albuminuria: characteristics and subgroup prevalence in diabetes at UACR-free stage 2
(3) mortality robustness: fully adjusted Cox model and 2-year landmark exclusion
Usage: python 09_extra_analyses.py <out_dir_with_clean_files> <results_dir>"""
import json, sys, warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import ckm_core as C

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
CO, RES = sys.argv[1], sys.argv[2]
TF = {True: True, False: False, "True": True, "False": False}
out = {}

# ---------------------------------------------------------------- (1) NHANES flow
d = pd.read_csv(f"{CO}/nhanes_clean.csv", low_memory=False)
a = d[(d.age >= 30) & (d.age <= 79)].copy()
steps = [("eGFR", "egfr_cr"), ("UACR", "uacr"), ("HbA1c", "hba1c"), ("blood pressure", "sbp"), ("BMI", "bmi"),
         ("total or HDL cholesterol", ["tc", "hdl"]), ("CVD history", "cvd"), ("smoking status", "smoke")]
flow = {"adults_20plus_nonpregnant": len(d), "aged_30_79": len(a), "excl_age": len(d) - len(a), "missing": []}
x = a
for lab, c in steps:
    cols = c if isinstance(c, list) else [c]
    keep = x.dropna(subset=cols)
    flow["missing"].append([lab, len(x) - len(keep)])
    x = keep
flow["excl_weight0"] = int((x.w_mec <= 0).sum()); x = x[x.w_mec > 0]
flow["analytic"] = len(x)
s = pd.read_csv(f"{RES}/nhanes_staged.csv", low_memory=False)
for c in ["female", "cvd", "mort_elig", "t2d", "dm_dx", "htn_med", "lipid_med", "smoke", "dm_med"]:
    s[c] = s[c].map(TF).astype("boolean")
flow["diabetes"] = int(s.t2d.sum())
flow["mort_linked"] = int(((s.mort_elig == True) & s.death.notna()).sum())
flow["cvd_free"] = int((s.cvd == False).sum())
flow["diabetes_cvd_free"] = int(((s.cvd == False) & s.t2d).sum())
flow["diabetes_cvdfree_linked_s2s3"] = int(((s.cvd == False) & s.t2d & (s.mort_elig == True) & s.death.notna() & s.st_full.between(2, 3)).sum())
flow["cardiac_1999_2004"] = int((s.w_card.notna() & s.ntprobnp.notna() & s.hstnt.notna()).sum())
flow["train_1999_2010"] = int((s.cycle <= 2009).sum())
flow["test_2011_2018"] = int((s.cycle >= 2011).sum())
flow["validation_50_79"] = int(((s.cycle >= 2011) & s.age.between(50, 79)).sum())
out["nhanes_flow"] = flow

# cohort flows
def B(v): return v.map(TF).astype("boolean")
cf = {}
for name, fn, extra in [("CHARLS 2015", "charls_2015", ["sbp", "bmi", "tc", "hdl", "cvd"]),
                        ("CHARLS 2011", "charls_2011", ["sbp", "bmi", "tc", "hdl", "cvd"]),
                        ("HRS 2016", "hrs_2016", ["hba1c"]), ("SHARE W6", "share_w6", ["bmi_self", "cvd"])]:
    c = pd.read_csv(f"{CO}/{fn}_clean.csv", low_memory=False)
    c["has_labs"] = B(c.has_labs).fillna(False).astype(bool)
    r = {"total": len(c)}
    c = c[(c.age >= 50) & (c.age <= 79)]; r["aged_50_79"] = len(c)
    c = c[c.has_labs & c.w.notna() & (c.w > 0)]; r["blood_and_weight"] = len(c)
    c = c.dropna(subset=extra); r["complete"] = len(c)
    imp = pd.read_csv(f"{RES}/{fn}_imputed_input.csv", low_memory=False)
    r["analytic"] = len(imp)
    cv = B(imp.cvd).fillna(True).astype(bool)
    r["cvd_free"] = int((~cv).sum()); r["cvd_free_followed"] = int(((~cv) & imp.inc_cvd.notna()).sum())
    cf[name] = r
cl = pd.read_csv(f"{CO}/clhls_2011_clean.csv", low_memory=False)
r = {"total": len(cl)}
cl = cl[cl.age >= 65]; r["aged_65plus"] = len(cl)
cl = cl[B(cl.questionnaire_ok).fillna(False).astype(bool)]; r["questionnaire_complete"] = len(cl)
cl = cl[cl.death.notna() & cl.fu_months.notna()]; r["vital_status_known"] = len(cl)
r["deaths"] = int(cl.death.sum())
cf["CLHLS 2011"] = r
out["cohort_flow"] = cf

# ---------------------------------------------------------------- (2) who carries hidden albuminuria
g = s[s.t2d & (s.st_free == 2)].copy()
g["hid"] = (g.a >= 2).astype(float)
w = g.w_mec
def wm(v, m): ok = m & v.notna(); return float(np.average(v[ok], weights=w[ok]))
def wp(v, m): ok = m & v.notna(); return float(100 * np.average(v[ok].astype(float), weights=w[ok]))
chars = []
for lab, col, kind in [("Age, years", "age", "m"), ("Women, %", "female", "p"), ("HbA1c, %", "hba1c", "m"),
                       ("Systolic blood pressure, mmHg", "sbp", "m"), ("BMI, kg/m²", "bmi", "m"),
                       ("eGFR, mL/min/1.73 m²", "egfr_cr", "m"), ("Self-reported diabetes diagnosis, %", "dm_dx", "p"),
                       ("Glucose-lowering medication, %", "dm_med", "p"), ("Antihypertensive medication, %", "htn_med", "p"),
                       ("Lipid-lowering medication, %", "lipid_med", "p"), ("Current smoking, %", "smoke", "p")]:
    row = [lab]
    for m in [g.hid == 0, g.hid == 1]:
        row.append(round(wm(g[col].astype(float), m), 1) if kind == "m" else round(wp(g[col].astype(float), m), 1))
    chars.append(row)
out["hidden_chars"] = {"n_A1": int((g.hid == 0).sum()), "n_A23": int((g.hid == 1).sum()), "rows": chars}
h = g[g.hid == 1]
out["hidden_chars"]["pct_egfr_ge60"] = round(100 * float(np.average(h.egfr_cr >= 60, weights=h.w_mec)), 1)
out["hidden_chars"]["pct_egfr_ge90"] = round(100 * float(np.average(h.egfr_cr >= 90, weights=h.w_mec)), 1)

sub = []
def sp(lab, m):
    p, se, n = C.svy_prop(g.hid[m], w[m], g.strata[m], g.psu[m])
    sub.append([lab, int(n), round(100 * p, 1), round(100 * max(p - 1.96 * se, 0), 1), round(100 * (p + 1.96 * se), 1)])
sp("All", pd.Series(True, index=g.index))
for lab, m in [("Age 30–49 y", g.age < 50), ("Age 50–64 y", g.age.between(50, 64)), ("Age 65–79 y", g.age >= 65),
               ("Men", g.female == False), ("Women", g.female == True),
               ("Non-Hispanic White", g.race == "NH White"), ("Non-Hispanic Black", g.race == "NH Black"),
               ("Hispanic", g.race == "Hispanic"), ("Non-Hispanic Asian", g.race == "NH Asian"),
               ("HbA1c <7.0%", g.hba1c < 7), ("HbA1c 7.0–8.9%", (g.hba1c >= 7) & (g.hba1c < 9)), ("HbA1c ≥9.0%", g.hba1c >= 9),
               ("SBP <130 mmHg", g.sbp < 130), ("SBP ≥130 mmHg", g.sbp >= 130),
               ("eGFR ≥90", g.egfr_cr >= 90), ("eGFR 60–89", (g.egfr_cr >= 60) & (g.egfr_cr < 90)), ("eGFR <60", g.egfr_cr < 60),
               ("BMI <30 kg/m²", g.bmi < 30), ("BMI ≥30 kg/m²", g.bmi >= 30),
               ("Diagnosed diabetes", g.dm_dx == True), ("No self-reported diagnosis", g.dm_dx == False), ("Diagnosis history missing", g.dm_dx.isna()),
               ("1999–2008", g.cycle <= 2007), ("2009–2018", g.cycle >= 2009)]:
    sp(lab, m.fillna(False).astype(bool))
out["hidden_subgroups"] = sub

# ---------------------------------------------------------------- (3) robustness of mortality associations (diabetes, CVD-free)
m = s[(s.mort_elig == True) & s.death.notna() & s.t2d & (s.cvd == False) & s.st_full.between(2, 3)].copy()
m["fu_y"] = m.fu_months.clip(lower=0.5) / 12
m["g_alb"] = ((m.st_full == 2) & (m.a >= 2)).astype(float); m["g_s3"] = (m.st_full == 3).astype(float)
m["fem"] = m.female.astype(float)
for r_ in ["NH Black", "Hispanic", "NH Asian", "Other"]:
    m["r_" + r_.replace(" ", "_")] = (m.race == r_).astype(float)
m["smk"] = m.smoke.astype(float); m["bpm"] = m.htn_med.fillna(False).astype(float); m["lpm"] = m.lipid_med.fillna(False).astype(float)
m["tchdl"] = m.tc / m.hdl
m["ww"] = m.w_mec / m.w_mec.mean()
base = ["age", "fem", "r_NH_Black", "r_Hispanic", "r_NH_Asian", "r_Other"]
full = base + ["smk", "sbp", "bpm", "hba1c", "egfr_cr", "bmi", "tchdl", "lpm"]
def cox(df, cov, ev):
    x = df[cov + ["g_alb", "g_s3", "fu_y", ev, "ww", "sp"]].dropna()
    x = x.drop(columns=[c for c in cov if x[c].std() == 0])
    f = CoxPHFitter().fit(x, "fu_y", ev, weights_col="ww", cluster_col="sp", robust=True)
    res = {}
    for gname in ["g_alb", "g_s3"]:
        r = f.summary.loc[gname]
        res[gname] = [round(float(np.exp(r["coef"])), 2), round(float(np.exp(r["coef lower 95%"])), 2), round(float(np.exp(r["coef upper 95%"])), 2)]
    res["n"] = len(x); res["events"] = int(x[ev].sum())
    return res
rob = {}
for ev in ["death", "death_cvd"]:
    rob[f"{ev}_model1"] = cox(m, base, ev)
    rob[f"{ev}_model2"] = cox(m, full, ev)
    lm = m[m.fu_y > 2].copy(); lm["fu_y"] = lm.fu_y - 2
    rob[f"{ev}_landmark2y_model1"] = cox(lm, base, ev)
out["robustness_diabetes"] = rob
json.dump(out, open(f"{RES}/extra_analyses.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
