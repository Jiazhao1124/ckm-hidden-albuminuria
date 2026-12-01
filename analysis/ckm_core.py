"""Core definitions for the CKM re-analysis (2026 AHA/ACC/ADA/ASN guideline, Table 4).

All staging decisions use three inputs per person:
  * component flags derived from whatever a cohort (or an emulated data profile) measures
  * eGFR and, when available, UACR -> KDIGO risk
  * PREVENT-CVD 10-year risk (base or UACR-enhanced), adults 30-79 without CVD

Unknown components are treated as absent (documented limitation); profile emulation in
NHANES quantifies the consequence of each missing component.
"""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ eGFR, CKD-EPI 2021
def egfr_cr(scr, age, female):
    scr = np.asarray(scr, float); age = np.asarray(age, float); f = np.asarray(female, bool)
    k = np.where(f, 0.7, 0.9); a = np.where(f, -0.241, -0.302)
    r = scr / k
    e = 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age
    return np.where(f, e * 1.012, e)


def egfr_cys(cys, age, female):
    cys = np.asarray(cys, float); age = np.asarray(age, float); f = np.asarray(female, bool)
    r = cys / 0.8
    e = 133 * np.minimum(r, 1) ** -0.499 * np.maximum(r, 1) ** -1.328 * 0.996 ** age
    return np.where(f, e * 0.932, e)


def egfr_crcys(scr, cys, age, female):
    scr = np.asarray(scr, float); cys = np.asarray(cys, float)
    age = np.asarray(age, float); f = np.asarray(female, bool)
    k = np.where(f, 0.7, 0.9); a = np.where(f, -0.219, -0.144)
    r, rc = scr / k, cys / 0.8
    e = (135 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -0.544
         * np.minimum(rc, 1) ** -0.323 * np.maximum(rc, 1) ** -0.778 * 0.9961 ** age)
    return np.where(f, e * 0.963, e)


def g_cat(e):
    e = np.asarray(e, float)
    out = np.full(e.shape, np.nan)
    out[e >= 90] = 1; out[(e >= 60) & (e < 90)] = 2; out[(e >= 45) & (e < 60)] = 3   # G3a
    out[(e >= 30) & (e < 45)] = 4; out[(e >= 15) & (e < 30)] = 5; out[e < 15] = 6     # G3b, G4, G5
    return out


def a_cat(u):
    u = np.asarray(u, float)
    out = np.full(u.shape, np.nan)
    out[u < 30] = 1; out[(u >= 30) & (u < 300)] = 2; out[u >= 300] = 3
    return out


def kdigo(g, a):
    """0 = no CKD/low, 1 = moderate-to-high (CKM stage 2), 2 = very high (stage 3 equivalent).
    2026 guideline Table 4 footnote: moderate-high = G1-G2 A2-A3, G3a A1-A2, G3b A1;
    very high = G3a A3, G3b A2-A3, G4-G5.  Missing A is treated as A1 (UACR-free staging)."""
    g = np.asarray(g, float); a = np.asarray(a, float)
    a = np.where(np.isnan(a), 1, a)
    out = np.full(g.shape, np.nan)
    ok = ~np.isnan(g)
    out[ok] = 0
    out[ok & (g <= 2) & (a >= 2)] = 1
    out[ok & (g == 3) & (a <= 2)] = 1
    out[ok & (g == 4) & (a == 1)] = 1
    out[ok & (g == 3) & (a == 3)] = 2
    out[ok & (g == 4) & (a >= 2)] = 2
    out[ok & (g >= 5)] = 2
    return out


# ------------------------------------------------------------------ PREVENT (10-year total CVD)
_P = json.load(open(os.path.join(HERE, "prevent_exact.json")))
RANGES = {"sbp": (90, 200), "tc": (130, 320), "hdl": (20, 100), "bmi": (18.5, 39.9), "egfr": (15, 140)}


def _terms(age, sbp, bptx, tc, hdl, statin, dm, smk, egfr, bmi):
    a = (age - 55) / 10
    non = (tc - hdl) * 0.02586 - 3.5
    h = (hdl * 0.02586 - 1.3) / 0.3
    slo = (np.minimum(sbp, 110) - 110) / 20
    shi = (np.maximum(sbp, 110) - 130) / 20
    bl = (np.minimum(bmi, 30) - 25) / 5
    bh = (np.maximum(bmi, 30) - 30) / 5
    el = (np.minimum(egfr, 60) - 60) / -15
    eh = (np.maximum(egfr, 60) - 90) / -15
    t = [a, non, h, slo, shi, dm, smk, bl, bh, el, eh, bptx, statin, bptx * shi, statin * non,
         a * non, a * h, a * shi, a * dm, a * smk, a * bh, a * el]
    return np.column_stack(t)


def prevent(df, model="base", uacr=None):
    """df needs age, female, sbp, htn_med, tc, hdl, lipid_med, t2d, smoke, egfr_cr, bmi, cvd.
    Inputs clipped to PREVENT ranges.  Returns NaN when ineligible or inputs missing."""
    age = df.age.to_numpy(float)
    need = ["sbp", "tc", "hdl", "bmi", "egfr_cr"]
    ok = (age >= 30) & (age <= 79) & ~df.cvd.fillna(False).to_numpy(bool)
    for c in need:
        ok &= df[c].notna().to_numpy()
    for c in ["t2d", "smoke", "htn_med", "lipid_med"]:
        ok &= df[c].notna().to_numpy()
    cl = lambda c, k: np.clip(df[c].to_numpy(float), *RANGES[k])
    X = _terms(age, cl("sbp", "sbp"), df.htn_med.fillna(False).to_numpy(float), cl("tc", "tc"),
               cl("hdl", "hdl"), df.lipid_med.fillna(False).to_numpy(float),
               df.t2d.fillna(False).to_numpy(float), df.smoke.fillna(False).to_numpy(float),
               cl("egfr_cr", "egfr"), cl("bmi", "bmi"))
    cols = [X]
    if model == "uacr":
        u = (df.uacr if uacr is None else pd.Series(uacr, index=df.index)).to_numpy(float)
        have = np.isfinite(u) & (u > 0)
        cols += [np.where(have, np.log(np.where(have, u, 1)), 0.0), np.where(have, 0.0, 1.0)]
    cols.append(np.ones(len(df)))
    Z = np.column_stack(cols)
    fem = df.female.fillna(False).to_numpy(bool)
    bf = np.array(_P["coefs"][f"{model}_female"]); bm = np.array(_P["coefs"][f"{model}_male"])
    lp = np.where(fem, Z @ bf, Z @ bm)
    p = 1 / (1 + np.exp(-lp))
    return pd.Series(np.where(ok, p, np.nan), index=df.index)


# ------------------------------------------------------------------ staging
def assign_stage(f, kd, prev, cvd, kf, subclin=None):
    """f: DataFrame of booleans adipose, predm, htn, t2d, tg_high, mets (unknown -> False).
    kd: KDIGO code (0/1/2, NaN unknown -> 0).  prev: PREVENT-CVD (NaN -> not >=20%).
    Returns integer stage 0,1,2,3,4 and a 4b flag column."""
    b = lambda s: pd.Series(s, index=f.index).fillna(False).astype(bool)
    kd = pd.Series(kd, index=f.index).fillna(0)
    dysf = b(f.adipose) | b(f.predm)
    metab = b(f.htn) | b(f.t2d) | b(f.tg_high) | b(f.mets)
    ckd = kd >= 1
    any_rf = dysf | metab | ckd
    risk_eq = (kd >= 2) | (pd.Series(prev, index=f.index) >= 0.20).fillna(False)
    if subclin is not None:
        risk_eq = risk_eq | b(subclin)
    st = pd.Series(0, index=f.index)
    st[dysf] = 1
    st[metab | ckd] = 2
    st[risk_eq & any_rf] = 3
    st[b(cvd)] = 4
    return st, (b(cvd) & b(kf))


def weighted_kappa(a, b, w, k=5):
    """Linear-weighted Cohen's kappa with survey weights."""
    a = np.asarray(a, int); b = np.asarray(b, int); w = np.asarray(w, float)
    O = np.zeros((k, k))
    np.add.at(O, (a, b), w)
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    W = 1 - np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    return 1 - (1 - (W * O).sum()) / (1 - (W * E).sum())


# ------------------------------------------------------------------ survey-weighted proportion
def svy_prop(y, w, strata=None, psu=None):
    """Weighted proportion with Taylor-linearised SE (with-replacement PSU approximation).
    Falls back to Kish effective-n binomial SE when no design is given."""
    y = np.asarray(y, float); w = np.asarray(w, float)
    m = np.isfinite(y) & np.isfinite(w) & (w > 0)
    y, w = y[m], w[m]
    if len(y) == 0:
        return np.nan, np.nan, 0
    p = np.sum(w * y) / np.sum(w)
    if strata is None or psu is None:
        neff = w.sum() ** 2 / np.sum(w ** 2)
        se = np.sqrt(p * (1 - p) / max(neff, 1))
        return p, se, int(m.sum())
    st = np.asarray(strata)[m]; ps = np.asarray(psu)[m]
    z = w * (y - p) / np.sum(w)
    dfz = pd.DataFrame({"st": st, "ps": ps, "z": z}).groupby(["st", "ps"]).z.sum().reset_index()
    var = 0.0
    for _, g in dfz.groupby("st"):
        n_h = len(g)
        if n_h > 1:
            var += n_h / (n_h - 1) * np.sum((g.z - g.z.mean()) ** 2)
    return p, np.sqrt(var), int(m.sum())


def fmt_pct(p, se=None, d=1):
    if not np.isfinite(p):
        return "—"
    if se is None or not np.isfinite(se):
        return f"{100*p:.{d}f}"
    lo, hi = max(0, p - 1.96 * se), min(1, p + 1.96 * se)
    return f"{100*p:.{d}f} ({100*lo:.{d}f}–{100*hi:.{d}f})"


# ------------------------------------------------------------------ data profiles
PROFILES = ["full", "full_base", "nouacr", "hrs", "share", "clhls"]


def _col(d, c):
    return d[c] if c in d.columns else pd.Series(np.nan, index=d.index)


def stage_profile(d, profile, uacr=None, subclin=None):
    """Stage every row of d under a measurement profile.
    full      : all components, UACR in KDIGO and PREVENT-UACR model (reference)
    full_base : as full but PREVENT base equation (isolates the CKD pathway)
    nouacr    : CHARLS-like; everything except UACR, PREVENT base equation
    hrs       : HRS-like; labs + self-reported hypertension, no BP/BMI/waist/meds/smoking
    share     : SHARE-like; self-reported BMI, self-reported/treated BP, HbA1c (no FPG),
                cystatin-C eGFR, no UACR, no PREVENT
    clhls     : questionnaire only (hypertension, diabetes, CVD)
    Returns DataFrame with t2d, kd, prevent, stage, stage4b."""
    g = lambda c: pd.to_numeric(_col(d, c), errors="coerce")
    bo = lambda c: _col(d, c).astype("boolean")
    fem = d.female.fillna(False).astype(bool)
    asian = _col(d, "asian").fillna(False).astype(bool)
    hba1c, fpg, tg, hdl = g("hba1c"), g("fpg"), g("tg"), g("hdl")
    if profile == "share":
        fpg = pd.Series(np.nan, index=d.index)
    if profile in ("full", "full_base", "nouacr", "share"):
        t2d = bo("dm_dx").fillna(False) | bo("dm_med").fillna(False) | (hba1c >= 6.5) | (fpg >= 126)
    elif profile == "hrs":
        t2d = (hba1c >= 6.5) | (fpg >= 126)
    else:
        t2d = bo("dm_dx").fillna(False)
    t2d = pd.Series(t2d, index=d.index).fillna(False).astype(bool)
    if profile == "clhls":
        predm = pd.Series(False, index=d.index)
    else:
        predm = (~t2d) & (((hba1c >= 5.7) & (hba1c < 6.5)) | ((fpg >= 100) & (fpg < 126))).fillna(False)
    bmi = g("bmi_self") if profile == "share" else g("bmi")
    waist = g("waist")
    if profile in ("full", "full_base", "nouacr", "share"):
        bmi_cut = np.where(asian, 23, 25)
        adipose = (bmi >= bmi_cut).fillna(False)
        if profile != "share":
            wc = np.where(fem, np.where(asian, 80, 88), np.where(asian, 90, 102))
            adipose = adipose | (waist >= wc).fillna(False)
    else:
        adipose = pd.Series(False, index=d.index)
    sbp, dbp = g("sbp"), g("dbp")
    if profile in ("full", "full_base", "nouacr"):
        htn = ((sbp >= 130) | (dbp >= 80)).fillna(False) | bo("htn_med").fillna(False)
    elif profile == "share":
        htn = bo("htn_dx").fillna(False) | bo("htn_med").fillna(False)
    else:
        htn = bo("htn_dx").fillna(False)
    htn = pd.Series(htn, index=d.index).astype(bool)
    if profile == "clhls":
        tg_high = pd.Series(False, index=d.index); mets = pd.Series(False, index=d.index)
    else:
        # SHARE dried-blood-spot triglycerides are non-fasting and biased upward: not used
        tg_high = pd.Series(False, index=d.index) if profile == "share" else (tg >= 150).fillna(False)
        comp = [tg_high, pd.Series(np.where(fem, hdl < 50, hdl < 40), index=d.index) & hdl.notna(), htn,
                ((fpg >= 100).fillna(False) | (bo("dm_med").fillna(False) if profile != "hrs" else False))]
        if profile in ("full", "full_base", "nouacr"):
            wca = np.where(fem, 80, 90)          # AHA/NHLBI with Asian waist cut-offs (guideline footnote)
            wca = np.where(asian, wca, np.where(fem, 88, 102))
            comp.append((waist >= wca).fillna(False))
        mets = pd.concat(comp, axis=1).sum(axis=1) >= 3
    if profile == "share":
        egfr = g("egfr_cys")
    elif profile == "clhls":
        egfr = pd.Series(np.nan, index=d.index)
    else:
        egfr = g("egfr_cr")
    if uacr is not None:
        u = pd.Series(np.asarray(uacr, float), index=d.index)
    elif profile in ("full", "full_base"):
        u = g("uacr")
    else:
        u = None
    kd = kdigo(g_cat(egfr), a_cat(u) if u is not None else np.full(len(d), np.nan))
    tmp = d.copy()
    tmp["t2d"] = t2d
    tmp["cvd"] = bo("cvd").fillna(False)
    if profile == "full":
        prev = prevent(tmp, "uacr", uacr=u)
    elif profile in ("full_base", "nouacr"):
        prev = prevent(tmp, "base")
    else:
        prev = pd.Series(np.nan, index=d.index)
    f = pd.DataFrame({"adipose": adipose, "predm": predm, "htn": htn, "t2d": t2d,
                      "tg_high": tg_high, "mets": mets}, index=d.index)
    kf = (egfr < 15).fillna(False) | bo("dialysis").fillna(False)
    st, s4b = assign_stage(f, kd, prev, tmp.cvd, kf, subclin)
    out = f.copy()
    out["kd"] = kd; out["prevent"] = prev; out["stage"] = st; out["stage4b"] = s4b
    out["egfr"] = egfr
    return out
