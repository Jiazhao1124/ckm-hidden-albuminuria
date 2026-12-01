"""Table 2: characteristics of the four cohort analytic samples (ages 50-79; CLHLS >=65)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore"); pd.set_option("future.no_silent_downcasting", True)
RES, CO = sys.argv[1], sys.argv[2]
B = lambda s: s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 1: 1.0, 0: 0.0, 1.0: 1.0, 0.0: 0.0})
def wm(x, w):
    m = x.notna() & w.notna(); return np.average(x[m], weights=w[m]) if m.sum() else np.nan
rows = []
for name, fn in [("CHARLS 2015", f"{RES}/charls_2015_imputed_input.csv"), ("HRS 2016", f"{RES}/hrs_2016_imputed_input.csv"),
                 ("SHARE wave 6", f"{RES}/share_w6_imputed_input.csv")]:
    d = pd.read_csv(fn, low_memory=False); w = d.w
    eg = d.egfr_cys if name.startswith("SHARE") else d.egfr_cr
    rows.append({"cohort": name, "n": len(d), "age": wm(d.age, w), "female": 100*wm(B(d.female), w),
                 "diabetes": 100*wm(B(d.t2d), w), "hypertension": 100*wm(B(d.htn_any), w),
                 "egfr_lt60": 100*wm((eg < 60).astype(float).where(eg.notna()), w), "cvd": 100*wm(B(d.cvd), w),
                 "followup_n": int((~B(d.cvd).fillna(1).astype(bool) & d.inc_cvd.notna()).sum()),
                 "incident_cvd": int(d.inc_cvd[~B(d.cvd).fillna(1).astype(bool)].sum())})
c = pd.read_csv(f"{CO}/clhls_2011_clean.csv", low_memory=False)
c = c[(c.age >= 65) & B(c.questionnaire_ok).astype(bool) & c.death.notna() & c.fu_months.notna()]
rows.append({"cohort": "CLHLS 2011", "n": len(c), "age": c.age.mean(), "female": 100*B(c.female).mean(),
             "diabetes": 100*B(c.dm_dx).mean(), "hypertension": 100*B(c.htn_dx).mean(), "egfr_lt60": np.nan,
             "cvd": 100*B(c.cvd).mean(), "followup_n": len(c), "incident_cvd": int(c.death.sum())})
t = pd.DataFrame(rows).round(1); print(t.to_string()); t.to_csv(f"{RES}/table2_cohorts.csv", index=False)
