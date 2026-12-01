"""CKM 5-library derived variables (per the CKM 5 库变量提取清单).

Standardised input schema (one row per person):
  id, age, female, bmi, waist, sbp, dbp,
  htn_dx, htn_med, dm_dx, dm_med, lipid_med,
  fpg (mg/dL), hba1c (%), tc (mg/dL), hdl (mg/dL), tg (mg/dL),
  creat (mg/dL), cysc (mg/L), uacr (mg/g), smoke, cvd
"""
import numpy as np
import pandas as pd
import prevent_model


# ---------------------------------------------------------------- eGFR (CKD-EPI 2021)
def egfr_creat(scr, age, female):
    scr, age, female = (np.asarray(x, dtype=float) for x in (scr, age, female))
    female = female.astype(bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    e = 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age
    return np.where(female, e * 1.012, e)


def egfr_cys(cys, age, female):
    cys, age, female = (np.asarray(x, dtype=float) for x in (cys, age, female))
    female = female.astype(bool)
    r = cys / 0.8
    e = 133 * np.minimum(r, 1) ** -0.499 * np.maximum(r, 1) ** -1.328 * 0.996 ** age
    return np.where(female, e * 0.932, e)


def egfr_comb(scr, cys, age, female):
    scr, cys, age, female = (np.asarray(x, dtype=float) for x in (scr, cys, age, female))
    female = female.astype(bool)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r, rc = scr / k, cys / 0.8
    e = (135 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -0.544
         * np.minimum(rc, 1) ** -0.323 * np.maximum(rc, 1) ** -0.778
         * 0.9961 ** age)
    return np.where(female, e * 0.963, e)


def g_stage(e):
    e = np.asarray(e, dtype=float)
    out = np.full(e.shape, np.nan, dtype=object)
    out[e >= 90] = "G1"
    out[(e >= 60) & (e < 90)] = "G2"
    out[(e >= 45) & (e < 60)] = "G3a"
    out[(e >= 30) & (e < 45)] = "G3b"
    out[(e >= 15) & (e < 30)] = "G4"
    out[e < 15] = "G5"
    return out


def a_stage(u):
    u = np.asarray(u, dtype=float)
    out = np.full(u.shape, np.nan, dtype=object)
    out[u < 30] = "A1"
    out[(u >= 30) & (u < 300)] = "A2"
    out[u >= 300] = "A3"
    return out


KDIGO_MAP = {("G1", "A1"): "low", ("G2", "A1"): "low",
             ("G1", "A2"): "moderate", ("G2", "A2"): "moderate", ("G3a", "A1"): "moderate",
             ("G1", "A3"): "high", ("G2", "A3"): "high", ("G3a", "A2"): "high",
             ("G3b", "A1"): "high", ("G3b", "A2"): "high",
             ("G3a", "A3"): "very_high", ("G3b", "A3"): "very_high"}


def kdigo_risk(g, a):
    out = []
    for gi, ai in zip(g, a):
        if isinstance(gi, str) and isinstance(ai, str):
            out.append("very_high" if gi in ("G4", "G5") else KDIGO_MAP.get((gi, ai), np.nan))
        else:
            out.append(np.nan)
    return np.array(out, dtype=object)


# ---------------------------------------------------------------- helpers
def _yn(s):
    """'1.Yes'/'0.No' strings or numeric 1/0 -> nullable boolean."""
    x = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[x.str.startswith("1") | x.isin(["yes", "true", "1.0"])] = True
    out[x.str.startswith("0") | x.isin(["no", "false", "0.0"])] = False
    return out.astype("boolean")



def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _b(s):
    """bool column -> nullable boolean series (NaN preserved)."""
    return s.astype("boolean") if s is not None else pd.Series(dtype="boolean")


def derive(d):
    o = pd.DataFrame(index=d.index)
    age = _num(d["age"])
    female = d["female"].astype("boolean")

    # ---------------- diabetes
    fpg, hba1c = _num(d["fpg"]), _num(d["hba1c"])
    dm_dx, dm_med = _b(d["dm_dx"]), _b(d["dm_med"])
    dm_known = (dm_dx.fillna(False) | dm_med.fillna(False))
    dm_biochem = ((fpg >= 126) | (hba1c >= 6.5))          # False where missing
    valid = dm_dx.notna() | dm_med.notna() | fpg.notna() | hba1c.notna()
    t2d = (dm_known | dm_biochem).where(valid)
    o["t2d"] = t2d
    predm = ((fpg >= 100) & (fpg < 126)) | ((hba1c >= 5.7) & (hba1c < 6.5))
    o["prediabetes"] = predm.where(valid & ~t2d.fillna(False)
                                   & (fpg.notna() | hba1c.notna()))

    # ---------------- hypertension (2026: >=130/80 or treated)
    sbp, dbp = _num(d["sbp"]), _num(d["dbp"])
    htn_med = _b(d["htn_med"])
    bp_known = sbp.notna() | dbp.notna()
    bp_high = ((sbp >= 130) | (dbp >= 80)).where(bp_known)
    htn_meas = (bp_high.fillna(False) | htn_med.fillna(False)).where(bp_known | htn_med.notna())
    htn_dx = _b(d["htn_dx"])
    htn_rep = (htn_dx.fillna(False) | htn_med.fillna(False)).where(
        htn_dx.notna() | htn_med.notna())
    o["hypertension_measured"] = htn_meas
    o["hypertension_reported"] = htn_rep
    o["hypertension_final"] = htn_meas.fillna(htn_rep)

    # ---------------- triglycerides
    tg = _num(d["tg"])
    o["hypertriglyceridemia_150"] = (tg >= 150).where(tg.notna())
    o["hypertriglyceridemia_135"] = (tg >= 135).where(tg.notna())

    # ---------------- adiposity
    bmi, waist = _num(d["bmi"]), _num(d["waist"])
    o["overweight"] = (bmi >= 25).where(bmi.notna())
    o["overweight_asia"] = (bmi >= 23).where(bmi.notna())
    is_f = female.fillna(False).astype(bool)
    o["abdominal_obesity"] = pd.Series(
        np.where(is_f, waist >= 88, waist >= 102), index=d.index).where(waist.notna())
    o["abdominal_obesity_asia"] = pd.Series(
        np.where(is_f, waist >= 80, waist >= 90), index=d.index).where(waist.notna())

    # ---------------- metabolic syndrome (AHA/NHLBI; >=3 of 5; Asian waist cut-off)
    hdl = _num(d["hdl"])
    lipid_med = _b(d["lipid_med"])
    c_waist = o["abdominal_obesity_asia"]
    c_tg = ((tg >= 150) | lipid_med.fillna(False)).where(tg.notna() | lipid_med.notna())
    c_hdl = pd.Series(np.where(is_f, hdl < 50, hdl < 40), index=d.index).where(hdl.notna())
    c_bp = ((bp_high.fillna(False)) | (dbp >= 85).where(bp_known, False)
            | htn_med.fillna(False)).where(bp_known | htn_med.notna())
    c_glu = ((fpg >= 100) | dm_med.fillna(False)).where(fpg.notna() | dm_med.notna())
    comps = pd.concat([c_waist, c_tg, c_hdl, c_bp, c_glu], axis=1)
    o["mets_components"] = comps.sum(axis=1, min_count=1)
    o["mets"] = (o["mets_components"] >= 3).where(comps.notna().sum(axis=1) >= 4)

    # ---------------- kidney
    creat, cysc, uacr = _num(d["creat"]), _num(d["cysc"]), _num(d["uacr"])
    o["egfr_cr"] = pd.Series(egfr_creat(creat, age, female), index=d.index).round(1)
    o["egfr_cys"] = pd.Series(egfr_cys(cysc, age, female), index=d.index).round(1)
    o["egfr_cr_cys"] = pd.Series(egfr_comb(creat, cysc, age, female), index=d.index).round(1)
    o["g_stage_cr"] = pd.Series(g_stage(o["egfr_cr"].to_numpy()), index=d.index).where(creat.notna())
    o["g_stage_cys"] = pd.Series(g_stage(o["egfr_cys"].to_numpy()), index=d.index).where(cysc.notna())
    o["albuminuria"] = pd.Series(a_stage(uacr.to_numpy()), index=d.index).where(uacr.notna())
    o["uacr"] = uacr
    g_for_risk = o["g_stage_cr"].where(o["g_stage_cr"].notna(), o["g_stage_cys"])
    o["kdigo_risk"] = pd.Series(kdigo_risk(g_for_risk.tolist(), o["albuminuria"].tolist()),
                                index=d.index)

    # ---------------- PREVENT 10-year risk (AHA; base / +UACR / +HbA1c)
    egfr_best = o["egfr_cr"].where(o["egfr_cr"].notna(), o["egfr_cys"])
    _d = d.copy()
    _d["_egfr_for_prevent"] = egfr_best
    o = pd.concat([o, prevent_model.compute(_d, age, female.fillna(False), t2d)], axis=1)
    o["prevent_status"] = np.where(o["prevent_eligible"].fillna(False).to_numpy(),
                                   "computed", "ineligible_or_missing_input")

    # ---------------- CKM stage (AHA 2023 operationalisation)
    cvd = _b(d["cvd"]).fillna(False)
    hf = _b(d.get("hf", pd.Series(np.nan, index=d.index))).fillna(False)
    ckd = ((egfr_best < 60) | (uacr >= 30)).fillna(False)
    adiposity = o["overweight"].fillna(False) | o["abdominal_obesity"].fillna(False)
    metabolic = (o["hypertension_final"].fillna(False) | t2d.fillna(False)
                 | (tg >= 135).fillna(False) | o["mets"].fillna(False))
    # stage-3 risk equivalents: high-risk CKD or PREVENT 10-y CVD risk >= 20%
    high_risk_ckd = ((egfr_best < 45) | (uacr >= 300)
                     | (o["prevent_10y_cvd"] >= 0.20)).fillna(False)
    stage = np.full(len(d), np.nan, dtype=object)
    stage[(~adiposity) & (~metabolic) & (~ckd)] = "0"
    stage[adiposity & (~metabolic) & (~ckd)] = "1"
    stage[(metabolic | ckd) & (~high_risk_ckd) & (~cvd) & (~hf)] = "2"
    stage[high_risk_ckd & (~cvd) & (~hf)] = "3"
    stage[cvd | hf] = "4a"
    stage[(cvd | hf) & (egfr_best < 15)] = "4b"
    have_data = (age.notna() & (bmi.notna() | sbp.notna() | fpg.notna() | hba1c.notna()
                                | htn_dx.notna() | dm_dx.notna() | cvd))
    o["ckm_stage"] = pd.Series(stage, index=d.index).where(have_data)

    # ---------------- guideline treatment indications (algorithmic)
    ascvd = _b(d.get("ascvd", pd.Series(np.nan, index=d.index))).fillna(False) | cvd
    o["tx_sglt2i"] = ((t2d.fillna(False) & (ckd | hf | ascvd)) | (hf & ~t2d.fillna(False))
                      | (ckd & (uacr >= 30))).where(have_data)
    o["tx_glp1"] = (t2d.fillna(False) & ((bmi >= 30) | ascvd)).where(have_data & t2d.notna())
    o["tx_finerenone"] = (t2d.fillna(False) & (uacr >= 30) & (egfr_best >= 25)).where(
        have_data & t2d.notna())
    return o


# ---------------------------------------------------------------- adapters
def load_nhanes():
    df = pd.read_csv("nhanes_out/nhanes_wide_1999_2018_full.csv", low_memory=False)
    d = pd.DataFrame(index=df.index)
    d["id"] = df["SEQN"]
    d["cycle"] = df["CYCLE"]
    d["age"] = _num(df["RIDAGEYR"])
    d["female"] = _num(df["RIAGENDR"]) == 2
    d["bmi"] = _num(df["BMXBMI"])
    d["waist"] = _num(df["BMXWAIST"])
    d["sbp"] = _num(df["SBP_MEAN"])
    d["dbp"] = _num(df["DBP_MEAN"])
    d["htn_dx"] = _num(df["BPQ020"]).map({1.0: True, 2.0: False})
    # BPQ050A is only asked of people told to take medication -> untreated otherwise
    if "BPQ050A" in df.columns:
        d["htn_med"] = pd.Series(np.where(_num(df["BPQ050A"]) == 1, True, False),
                                 index=df.index).where(_num(df["BPQ020"]).notna())
    else:
        d["htn_med"] = np.nan
    d["dm_dx"] = _num(df["DIQ010"]).map({1.0: True, 2.0: False})
    d["dm_med"] = (_num(df["DIQ050"]) == 1) | (_num(df["DIQ070"]) == 1)
    d["dm_med"] = d["dm_med"].where(_num(df["DIQ050"]).notna() | _num(df["DIQ070"]).notna())
    # BPQ090D/BPQ100D are only asked of people told they had high cholesterol ->
    # "not asked" means not on a lipid-lowering drug, not missing
    _lm = (_num(df["BPQ090D"]) == 1) | (_num(df["BPQ100D"]) == 1)
    d["lipid_med"] = _lm.where(_num(df["BPQ020"]).notna())
    d["fpg"] = _num(df["GLU"])
    d["hba1c"] = _num(df["HBA1C"])
    d["tc"] = _num(df["TC"])
    d["hdl"] = _num(df["HDL"])
    d["tg"] = _num(df["TG"])
    d["creat"] = _num(df["CREAT"])
    d["cysc"] = _num(df["SSCYST"])
    d["uacr"] = _num(df["UACR"])
    d["smoke"] = _num(df["SMQ040"]).isin([1, 2])
    cvd_cols = [c for c in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"] if c in df.columns]
    d["cvd"] = pd.concat([_num(df[c]) == 1 for c in cvd_cols], axis=1).any(axis=1)
    d["hf"] = _num(df["MCQ160B"]) == 1
    d["ascvd"] = pd.concat(
        [_num(df[c]) == 1 for c in ["MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"] if c in df.columns],
        axis=1).any(axis=1)
    return d


def load_charls(year="c2015"):
    df = pd.read_csv(f"cohort_out/charls_{year}.csv", low_memory=False)
    p = year + "_"

    def g(c):
        return _num(df[p + c]) if p + c in df.columns else pd.Series(np.nan, index=df.index)

    d = pd.DataFrame(index=df.index)
    d["id"] = df["ID"]
    d["cycle"] = year
    d["age"] = g("ckmage").fillna(g("age"))
    # CHARLS codes sex as strings ("1.man" / "2.woman"); fall back to the numeric 0/1 gender
    _gf = df[p + "ckmgender"].astype(str).str.lower() if p + "ckmgender" in df.columns else None
    _fem = pd.Series(np.nan, index=df.index, dtype=object)
    if _gf is not None:
        _fem[_gf.str.contains("woman")] = True
        _fem[_gf.str.contains(r"\bman\b", regex=True) & ~_gf.str.contains("woman")] = False
    _fem = _fem.astype("boolean")
    d["female"] = _fem.where(_fem.notna(), g("gender") == 1)
    # BMI: prefer measured height/weight (plausible ranges), else clip the harmonised value
    h, wq = g("qi002"), g("ql002")
    bmi_calc = (wq / (h / 100) ** 2).where(h.between(120, 220) & wq.between(25, 250))
    bmi_clean = g("ckmbmi").where(g("ckmbmi").between(10, 80))
    d["bmi"] = bmi_calc.where(bmi_calc.between(10, 80)).fillna(bmi_clean)
    d["waist"] = g("ckmwaist").where(g("ckmwaist").between(30, 200))
    d["sbp"] = g("ckmsysto")
    d["dbp"] = g("ckmdiasto")
    d["htn_dx"] = _yn(df[p + "ckmeverhadhighbloodpressure"]) if p + "ckmeverhadhighbloodpressure" in df.columns else pd.Series(np.nan, index=df.index)
    d["htn_med"] = _yn(df[p + "ckmtakesanymedsforhighbloodpressure"]) if p + "ckmtakesanymedsforhighbloodpressure" in df.columns else pd.Series(np.nan, index=df.index)
    d["dm_dx"] = _yn(df[p + "ckmeverhaddiabetes"]) if p + "ckmeverhaddiabetes" in df.columns else pd.Series(np.nan, index=df.index)
    d["dm_med"] = _yn(df[p + "ckmtakesanymedsfordiabetes"]) if p + "ckmtakesanymedsfordiabetes" in df.columns else pd.Series(np.nan, index=df.index)
    d["lipid_med"] = _yn(df[p + "ckmtakesanymedsfordyslipidemia"]) if p + "ckmtakesanymedsfordyslipidemia" in df.columns else pd.Series(np.nan, index=df.index)
    d["fpg"] = g("blglu")
    d["hba1c"] = g("blhbalc")
    d["tc"] = g("blcho")
    d["hdl"] = g("blhdl")
    d["tg"] = g("bltg")
    d["creat"] = g("blcrea").fillna(g("ckmcreatinine"))
    d["cysc"] = g("blcysc")
    d["uacr"] = np.nan
    d["smoke"] = _yn(df[p + "smoken"]) if p + "smoken" in df.columns else pd.Series(np.nan, index=df.index)
    d["cvd"] = g("ckmcvd") == 1
    d["hf"] = g("ckmeverhadheartproblem") == 1
    d["ascvd"] = (g("ckmeverhadstroke") == 1) | d["hf"]
    return d


def load_hrs():
    df = pd.read_csv("cohort_out/hrs_hrs2016.csv", low_memory=False)
    p = "hrs2016_"

    def g(c):
        return _num(df[p + c]) if p + c in df.columns else pd.Series(np.nan, index=df.index)

    d = pd.DataFrame(index=df.index)
    d["id"] = df["HHID"].astype(str) + "-" + df["PN"].astype(str)
    d["cycle"] = "hrs2016"
    d["age"] = g("pa019")
    d["female"] = g("px060r") == 2          # measured-sex variable (PA012 is not sex)
    d["bmi"] = g("pbmi")  # HRS 2016 core tables on the site carry no BMI
    d["waist"] = np.nan
    d["sbp"] = np.nan
    d["dbp"] = np.nan
    d["htn_dx"] = g("pc005").map({1.0: True, 5.0: False})
    d["htn_med"] = np.nan
    d["dm_dx"] = np.nan
    d["dm_med"] = np.nan
    d["lipid_med"] = np.nan
    d["fpg"] = g("pgluff")
    d["hba1c"] = g("pa1cadj")
    d["tc"] = g("pchol")
    d["hdl"] = g("phdld")
    d["tg"] = g("ptgf")
    d["creat"] = g("pcr")
    d["cysc"] = g("pcysc")
    d["uacr"] = np.nan
    d["smoke"] = np.nan
    d["cvd"] = (g("pc036") == 1) | (g("pc053") == 1)
    d["hf"] = g("pc036") == 1
    d["ascvd"] = d["cvd"]
    return d


def load_share(year="share6"):
    df = pd.read_csv(f"cohort_out/share_{year}.csv", low_memory=False)
    p = year + "_"

    def g(c):
        return _num(df[p + c]) if p + c in df.columns else pd.Series(np.nan, index=df.index)

    d = pd.DataFrame(index=df.index)
    d["id"] = df["mergeid"]
    d["cycle"] = year
    d["age"] = (2015 - g("dn003")).where(g("dn003").notna()).fillna(g("ageint"))
    # dn042 (1=male, 2=female) covers the full sample; the Biomarker "female" only the DBS subset
    _fem = g("dn042").map({1.0: False, 2.0: True})
    d["female"] = _fem.where(_fem.notna(), g("female") == 1)
    w, h = g("ph012"), g("ph013")
    d["bmi"] = (w / (h / 100) ** 2).where((w > 20) & (h > 100))
    d["waist"] = np.nan
    d["sbp"] = np.nan
    d["dbp"] = np.nan
    d["htn_dx"] = g("ph006d2").map({1.0: True, 0.0: False})
    d["htn_med"] = np.nan
    d["dm_dx"] = g("ph006d5").map({1.0: True, 0.0: False})
    d["dm_med"] = np.nan
    d["lipid_med"] = np.nan
    # SHARE DBS: use the *_x4 series = corrected for fieldwork/spot size/storage and
    # converted to serum equivalents (units confirmed: mg/dL, %, mg/L, g/dL).
    d["fpg"] = np.nan            # no fasting glucose in SHARE W6
    d["hba1c"] = g("a1cx4")
    d["tc"] = g("chox4")
    d["hdl"] = g("hdlx4")
    d["tg"] = g("trgx4")
    d["creat"] = np.nan          # no creatinine; cystatin C only
    d["cysc"] = g("cycx4")
    d["uacr"] = np.nan
    d["smoke"] = g("br001").map({1.0: True, 5.0: False})
    d["cvd"] = (g("ph006d1") == 1) | (g("ph006d4") == 1)
    d["hf"] = g("ph006d1") == 1
    d["ascvd"] = d["cvd"]
    return d


def load_clhls():
    df = pd.read_csv("cohort_out/clhls_clhls11.csv", low_memory=False)
    p = "clhls11_"

    def g(c):
        return _num(df[p + c]) if p + c in df.columns else pd.Series(np.nan, index=df.index)

    d = pd.DataFrame(index=df.index)
    d["id"] = df["id"]
    d["cycle"] = "clhls11"
    d["age"] = g("trueage")
    d["female"] = g("a1") == 2
    for c in ["bmi", "waist", "sbp", "dbp", "fpg", "hba1c", "tc", "hdl", "tg", "creat", "cysc", "uacr"]:
        d[c] = np.nan
    d["htn_dx"] = g("g15a114").map({1.0: True, 2.0: False})
    d["htn_med"] = np.nan
    d["dm_dx"] = g("g15b114").map({1.0: True, 2.0: False})
    d["dm_med"] = np.nan
    d["lipid_med"] = np.nan
    d["smoke"] = g("d14smoke").map({1.0: True, 2.0: False})
    d["cvd"] = (g("g15c114") == 1) | (g("g15d114") == 1)
    d["hf"] = g("g15c114") == 1
    d["ascvd"] = g("g15d114") == 1
    return d


LIBRARIES = {"nhanes": load_nhanes, "charls2015": lambda: load_charls("c2015"),
             "charls2011": lambda: load_charls("c2011"), "hrs2016": load_hrs,
             "share6": lambda: load_share("share6"), "clhls2011": load_clhls}


def build(lib):
    d = LIBRARIES[lib]()
    return pd.concat([d, derive(d)], axis=1)
