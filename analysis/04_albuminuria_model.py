import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pydeps"))
"""Albuminuria (log-UACR) models trained in NHANES, one predictor set per cohort profile;
temporal validation; multiple imputation of UACR in CHARLS, HRS, SHARE (and CLHLS for
albuminuria prevalence only); corrected CKM staging pooled by Rubin's rules."""
import json, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
import ckm_core as C

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
NH, CO, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
M = 20
rng = np.random.default_rng(20261025)

bcols = ["female", "asian", "htn_dx", "htn_med", "dm_dx", "dm_med", "lipid_med", "smoke", "cvd", "dialysis"]


def fixb(d):
    for c in bcols:
        if c in d.columns:
            d[c] = d[c].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
    return d


nh = fixb(pd.read_csv(NH, low_memory=False))
nh = nh[(nh.age >= 30) & nh.uacr.notna() & (nh.uacr > 0)].copy()
nh["lu"] = np.log(nh.uacr)
nh["t2d_full"] = C.stage_profile(nh, "full").t2d
nh["t2d_hrs"] = C.stage_profile(nh, "hrs").t2d
nh["htn_any"] = nh.htn_dx.fillna(False) | nh.htn_med.fillna(False)
nh["bmi_s"] = nh.bmi_self


def prep(d, version):
    x = pd.DataFrame(index=d.index)
    x["age"] = d.age.clip(30, 90); x["fem"] = d.female.astype(float)
    x["cvd"] = d.cvd.fillna(False).astype(float)
    if version == "charls":
        x["bmi"] = d.bmi.clip(15, 50); x["sbp"] = d.sbp.clip(80, 220)
        x["htnmed"] = d.htn_med.fillna(False).astype(float); x["dm"] = d.t2d.astype(float)
        x["a1c"] = d.hba1c.clip(4, 14); x["tc"] = d.tc.clip(100, 350); x["hdl"] = d.hdl.clip(20, 120)
        x["egfr"] = d.egfr_cr.clip(10, 140); x["smk"] = d.smoke.astype(float)
        f = ("lu ~ cr(age, df=3) + fem + cr(bmi, df=3) + cr(sbp, df=3) + htnmed + dm + cr(a1c, df=3)"
             " + tc + hdl + cr(egfr, df=4) + smk + cvd + dm:cr(a1c, df=3)")
    elif version == "hrs":
        x["htn"] = d.htn_dx.fillna(False).astype(float); x["dm"] = d.t2d.astype(float)
        x["a1c"] = d.hba1c.clip(4, 14); x["tc"] = d.tc.clip(100, 350); x["hdl"] = d.hdl.clip(20, 120)
        x["egfr"] = d.egfr_cr.clip(10, 140)
        f = "lu ~ cr(age, df=3) + fem + htn + dm + cr(a1c, df=3) + tc + hdl + cr(egfr, df=4) + cvd"
    elif version == "share":
        x["bmi"] = d.bmi_s.clip(15, 50); x["htn"] = d.htn_any.astype(float); x["dm"] = d.t2d.astype(float)
        x["a1c"] = d.hba1c.clip(4, 14); x["tc"] = d.tc.clip(100, 350); x["egfr"] = d.egfr_cys.clip(10, 140)
        f = "lu ~ cr(age, df=3) + fem + cr(bmi, df=3) + htn + dm + cr(a1c, df=3) + tc + cr(egfr, df=4) + cvd"
    else:  # clhls
        x["htn"] = d.htn_dx.fillna(False).astype(float); x["dm"] = d.dm_dx.fillna(False).astype(float)
        f = "lu ~ cr(age, df=3) + fem + htn + dm + cvd"
    return x, f


def nh_view(version):
    d = nh.copy()
    d["t2d"] = d.t2d_hrs if version == "hrs" else (C.stage_profile(d, "share").t2d if version == "share" else d.t2d_full)
    if version == "clhls":
        d = d.dropna(subset=["htn_dx", "dm_dx", "cvd"])
    x, f = prep(d, version)
    x["lu"] = d.lu; x["cycle"] = d.cycle; x["race"] = d.race; x["w"] = d.w_mec
    x["t2d_flag"] = d.t2d.astype(bool)
    return x.dropna(), f


def p_ge(mu, resid, thr):
    """P(log UACR >= thr) under mu + empirical residual distribution."""
    r = np.sort(resid)
    return 1 - np.searchsorted(r, thr - mu, side="left") / len(r)


def evaluate(fit, resid, te, label):
    mu = fit.predict(te)
    p30 = p_ge(mu.values, resid, np.log(30))
    y = (te.lu >= np.log(30)).astype(int).values
    out = {"set": label, "n": len(te), "events": int(y.sum())}
    if y.sum() > 10 and (1 - y).sum() > 10:
        out["auc"] = roc_auc_score(y, p30)
        lp = np.log(np.clip(p30, 1e-4, 1 - 1e-4) / (1 - np.clip(p30, 1e-4, 1 - 1e-4)))
        cal = smf.logit("y ~ lp", pd.DataFrame({"y": y, "lp": lp})).fit(disp=0)
        out["slope"] = cal.params["lp"]
        out["oe"] = y.mean() / p30.mean()
        out["brier"] = np.mean((y - p30) ** 2)
        out["obs_prev"] = y.mean(); out["pred_prev"] = p30.mean()
        out["r2_logUACR"] = 1 - np.sum((te.lu - mu) ** 2) / np.sum((te.lu - te.lu.mean()) ** 2)
    return out


perf, models = [], {}
for v in ["charls", "hrs", "share", "clhls"]:
    x, f = nh_view(v)
    if v == "share":
        tr, te = x[x.cycle <= 2001], x[x.cycle == 2003]
    else:
        tr, te = x[x.cycle <= 2009], x[x.cycle >= 2011]
    fit = smf.wls(f, data=tr, weights=tr.w / tr.w.mean()).fit()
    resid = (tr.lu - fit.predict(tr)).values
    perf.append({"version": v, **evaluate(fit, resid, tr, "train")})
    perf.append({"version": v, **evaluate(fit, resid, te, "temporal test")})
    if v == "charls":
        pd.DataFrame({"y": (te.lu >= np.log(30)).astype(int), "p": p_ge(fit.predict(te).values, resid, np.log(30)),
                      "t2d": te.t2d_flag.values, "race": te.race.values}).to_csv(f"{OUT}/calibration_test_charls.csv", index=False)
    perf.append({"version": v, **evaluate(fit, resid, te[te.t2d_flag], "test: diabetes")})
    if v != "share":
        perf.append({"version": v, **evaluate(fit, resid, te[te.race == "NH Asian"], "test: NH Asian")})
    # final model on all cycles
    full = smf.wls(f, data=x, weights=x.w / x.w.mean()).fit()
    models[v] = (full, (x.lu - full.predict(x)).values, f)
pd.DataFrame(perf).round(3).to_csv(f"{OUT}/albuminuria_model_performance.csv", index=False)

# ------------------------------------------------------------------ validation of the correction in NHANES test cycles
# impute UACR in NHANES 2011-2018 (ignoring measured UACR) with the CHARLS-version model trained on 1999-2010,
# then compare imputed-corrected stage distribution with the true full-staging distribution
stg = pd.read_csv(f"{OUT}/nhanes_staged.csv", low_memory=False)
stg = fixb(stg)
x, f = nh_view("charls")
trn = x[x.cycle <= 2009]
fit_tr = smf.wls(f, data=trn, weights=trn.w / trn.w.mean()).fit()
res_tr = (trn.lu - fit_tr.predict(trn)).values
tst = stg[(stg.cycle >= 2011) & (stg.age >= 50) & (stg.age <= 79)].copy()
tst["t2d"] = tst.t2d.astype(bool)
xt, _ = prep(tst, "charls")
mu_t = fit_tr.predict(xt).values
val = {"n": len(tst)}
props = {k: [] for k in ["s34", "s2_alb", "under", "s2dm_alb"]}
for m in range(M):
    uimp = np.exp(mu_t + rng.choice(res_tr, len(mu_t)))
    st_imp = C.stage_profile(tst, "full", uacr=uimp).stage.values
    ww = tst.w_mec.values
    props["s34"].append(np.average(st_imp >= 3, weights=ww))
    props["under"].append(np.average(st_imp > tst.st_free.values, weights=ww))
    s2 = tst.st_free.values == 2
    props["s2_alb"].append(np.average((uimp >= 30)[s2], weights=ww[s2]))
    dm2 = s2 & tst.t2d.values
    props["s2dm_alb"].append(np.average((uimp >= 30)[dm2], weights=ww[dm2]))
val["imputed_s34"] = float(np.mean(props["s34"])); val["true_s34"] = float(np.average(tst.st_full >= 3, weights=tst.w_mec))
val["imputed_under"] = float(np.mean(props["under"])); val["true_under"] = float(np.average(tst.st_full > tst.st_free, weights=tst.w_mec))
s2 = tst.st_free == 2
val["imputed_s2_alb"] = float(np.mean(props["s2_alb"]))
val["true_s2_alb"] = float(np.average((tst.uacr >= 30)[s2], weights=tst.w_mec[s2]))
dm2 = s2 & tst.t2d.values
val["s2dm_n"] = int(dm2.sum())
val["true_s2dm_alb"] = float(np.average((tst.uacr >= 30)[dm2], weights=tst.w_mec[dm2]))
val["imputed_s2dm_alb"] = float(np.mean(props["s2dm_alb"]))
for k in ["s34", "under", "s2_alb", "s2dm_alb"]:
    val[f"imputed_{k}_range"] = [float(np.min(props[k])), float(np.max(props[k]))]
json.dump(val, open(f"{OUT}/correction_validation_nhanes.json", "w"), indent=1)
print("validation", val)

# ------------------------------------------------------------------ apply to cohorts (ages 50-79)
coh = {"CHARLS 2015": ("charls_2015", "charls", "nouacr", "full"),
       "CHARLS 2011": ("charls_2011", "charls", "nouacr", "full"),
       "HRS 2016": ("hrs_2016", "hrs", "hrs", "hrs"),
       "SHARE W6": ("share_w6", "share", "share", "share")}


def rubin(est, var):
    est, var = np.array(est), np.array(var)
    qb = est.mean(); ub = var.mean(); b = est.var(ddof=1)
    t = ub + (1 + 1 / len(est)) * b
    return qb, np.sqrt(t)


rows = []
for name, (fn, ver, prof_obs, prof_cor) in coh.items():
    d = fixb(pd.read_csv(f"{CO}/{fn}_clean.csv", low_memory=False))
    d = d[(d.age >= 50) & (d.age <= 79) & d.has_labs & d.w.notna() & (d.w > 0)].copy()
    if name.startswith("HRS"):
        d = d[d.hba1c.notna()]
    if name.startswith("SHARE"):
        d = d[d.bmi_self.notna() & d.cvd.notna()]
    if name.startswith("CHARLS"):
        d = d.dropna(subset=["sbp", "bmi", "tc", "hdl", "cvd"])
    obs = C.stage_profile(d, prof_obs)
    d["t2d"] = obs.t2d
    d["htn_any"] = d.htn_dx.fillna(False) | d.htn_med.fillna(False)
    d["bmi_s"] = d.get("bmi_self", np.nan)
    x, _ = prep(d, ver)
    fit, resid, _ = models[ver]
    mu = fit.predict(x).values
    ok = np.isfinite(mu)
    d, mu, x = d[ok], mu[ok], x[ok]
    obs = obs[ok]
    w = d.w.values
    psu = d.psu.values if d.psu.notna().any() else None
    stv = d.strata.values if psu is not None else None
    for pop, mask in [("All", np.ones(len(d), bool)), ("Diabetes", obs.t2d.values)]:
        r = {"cohort": name, "population": pop, "n": int(mask.sum())}
        for k in range(5):
            r[f"obs_s{k}"] = C.svy_prop((obs.stage.values == k)[mask], w[mask],
                                        None if psu is None else stv[mask], None if psu is None else psu[mask])
        r["obs_s34"] = C.svy_prop((obs.stage.values >= 3)[mask], w[mask],
                                  None if psu is None else stv[mask], None if psu is None else psu[mask])
        acc = {k: ([], []) for k in ["cor_s0", "cor_s1", "cor_s2", "cor_s3", "cor_s4", "cor_s34", "under", "alb", "s2_alb"]}
        for m in range(M):
            uimp = np.exp(mu + rng.choice(resid, len(mu)))
            sc = C.stage_profile(d, prof_cor, uacr=uimp).stage.values
            for k in range(5):
                p, se, _ = C.svy_prop((sc == k)[mask], w[mask], None if psu is None else stv[mask], None if psu is None else psu[mask]); acc[f"cor_s{k}"][0].append(p); acc[f"cor_s{k}"][1].append(se ** 2)
            for key, cond, mm in [("cor_s34", sc >= 3, mask), ("under", sc > obs.stage.values, mask),
                                  ("alb", uimp >= 30, mask), ("s2_alb", uimp >= 30, mask & (obs.stage.values == 2))]:
                p, se, _ = C.svy_prop(cond[mm], w[mm], None if psu is None else stv[mm], None if psu is None else psu[mm]); acc[key][0].append(p); acc[key][1].append(se ** 2)
        for key, (e, v) in acc.items():
            r[key] = rubin(e, v)
        rows.append(r)
    d.assign(mu_logUACR=mu, p_alb=p_ge(mu, resid, np.log(30))).to_csv(f"{OUT}/{fn}_imputed_input.csv", index=False)

# CLHLS: expected albuminuria only (no eGFR -> KDIGO not assignable)
d = fixb(pd.read_csv(f"{CO}/clhls_2011_clean.csv", low_memory=False))
d = d[(d.age >= 65) & d.questionnaire_ok]
x, _ = prep(d, "clhls")
fit, resid, _ = models["clhls"]
mu = fit.predict(x).values
cl = {"n": len(d), "pred_alb": float(np.mean(p_ge(mu, resid, np.log(30)))),
      "pred_alb_dm": float(np.mean(p_ge(mu, resid, np.log(30))[d.dm_dx.fillna(False).astype(bool).values]))}
json.dump(cl, open(f"{OUT}/clhls_albuminuria_expected.json", "w"), indent=1)

tab = pd.DataFrame(rows)
for c in tab.columns:
    if c not in ("cohort", "population", "n"):
        tab[c] = tab[c].apply(lambda t: C.fmt_pct(t[0], t[1]))
tab.to_csv(f"{OUT}/cohort_correction.csv", index=False)
print(tab.to_string())
print(pd.DataFrame(perf).round(3).to_string())
print(cl)
