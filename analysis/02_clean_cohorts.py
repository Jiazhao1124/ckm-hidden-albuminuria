"""Clean CHARLS 2011/2015, HRS 2016, SHARE wave 6 and CLHLS 2011 into one schema.

Fixes relative to the original pipeline:
  CHARLS: sex fallback inverted (gender 0 = woman); missing codes 993/999 in BP, height,
          waist removed; waist <50 cm removed; BP = mean of 2nd/3rd readings; fasting
          glucose and triglycerides restricted to fasting participants; biomarker
          (blood) weight used; follow-up CVD from the 2018 wave.
  HRS:    diabetes, BP, BMI, smoking and medication not in the extract (documented);
          FPG/TG restricted to fasting VBS participants; disputed-record codes handled;
          incident CVD from 2018/2020 waves.
  SHARE:  medication items (ph011) now used for BP, diabetes and lipid treatment;
          negative codes removed from height/weight; incident CVD from waves 7/8.
  CLHLS:  smoking variable in the original came from the 2014 decedent interview and is
          dropped; questionnaire-only staging; mortality 2011-2018 from dth1114/dth1418.
"""
import sys
import numpy as np
import pandas as pd
import ckm_core as C

R = sys.argv[1]
OUT = sys.argv[2]
num = lambda s: pd.to_numeric(s, errors="coerce")


def yesno_str(s):
    x = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.nan, index=s.index, dtype=object)
    out[x.str.startswith("1")] = True
    out[x.str.startswith("0")] = False
    return out.astype("boolean")


def valid(s, lo, hi):
    s = num(s)
    return s.where(s.between(lo, hi))


def mean_bp(a, b, first):
    m = pd.concat([a, b], axis=1).mean(axis=1)
    return m.fillna(first)


# ------------------------------------------------------------------ CHARLS
def charls(year):
    df = pd.read_csv(f"{R}/charls_c{year}.csv", low_memory=False)
    p = f"c{year}_"
    g = lambda c: df[p + c] if p + c in df.columns else pd.Series(np.nan, index=df.index)
    d = pd.DataFrame({"id": df.ID, "cohort": f"CHARLS {year}"})
    d["age"] = num(g("age")).fillna(num(g("ckmage")))
    d["female"] = num(g("gender")) == 0
    d["asian"] = True
    h = valid(g("mheight"), 1.20, 2.10); w = valid(g("mweight"), 25, 200)
    d["bmi"] = (w / h ** 2).where(lambda s: s.between(12, 60))
    d["waist"] = valid(g("mwaist"), 50, 150)
    s1, d1 = valid(g("qa003"), 60, 260), valid(g("qa004"), 30, 150)
    s2, d2 = valid(g("qa007"), 60, 260), valid(g("qa008"), 30, 150)
    s3, d3 = valid(g("qa011"), 60, 260), valid(g("qa012"), 30, 150)
    d["sbp"] = mean_bp(s2, s3, s1); d["dbp"] = mean_bp(d2, d3, d1)
    d["htn_dx"] = yesno_str(g("ckmeverhadhighbloodpressure"))
    d["htn_med"] = yesno_str(g("ckmtakesanymedsforhighbloodpressure"))
    d["dm_dx"] = yesno_str(g("ckmeverhaddiabetes"))
    d["dm_med"] = yesno_str(g("ckmtakesanymedsfordiabetes"))
    d["lipid_med"] = yesno_str(g("ckmtakesanymedsfordyslipidemia"))
    fasting = num(g("blfasting")) == 1
    d["fasting"] = fasting
    d["fpg"] = valid(g("blglu"), 30, 700).where(fasting)
    d["hba1c"] = valid(g("blhbalc"), 3, 20)
    d["tc"] = valid(g("blcho"), 50, 700); d["hdl"] = valid(g("blhdl"), 10, 200)
    d["tg"] = valid(g("bltg"), 20, 5000).where(fasting)
    d["creat"] = valid(num(g("blcrea")).fillna(num(g("newcrea"))).fillna(num(g("ckmcreatinine"))), 0.2, 20)
    d["cysc"] = valid(num(g("blcysc")).fillna(num(g("cystatinc"))), 0.2, 10)
    d["crp"] = num(g("blcrp")); d["ua"] = num(g("blua"))
    d["smoke"] = num(g("smoken")).map({1: True, 0: False}).astype("boolean")
    heart = yesno_str(g("ckmeverhadheartproblem")); stroke = yesno_str(g("ckmeverhadstroke"))
    d["cvd"] = (heart.astype("boolean").fillna(False) | stroke.astype("boolean").fillna(False)).where(heart.notna() | stroke.notna())
    d["hf"] = np.nan
    d["w"] = num(g("bloodweight"))
    d["psu"] = df[p + "communityid"] if p + "communityid" in df.columns else np.nan
    d["strata"] = 1
    d["has_labs"] = d.creat.notna() & d.hba1c.notna()
    # follow-up to 2018: incident self-reported heart disease or stroke
    f18 = pd.read_csv(f"{R}/charls_c2018.csv", low_memory=False,
                      usecols=["ID", "c2018_da0077", "c2018_da0078"])
    f18["inc"] = ((num(f18.c2018_da0077) == 1) | (num(f18.c2018_da0078) == 1)).astype(float)
    f18.loc[num(f18.c2018_da0077).isna() & num(f18.c2018_da0078).isna(), "inc"] = np.nan
    d = d.merge(f18[["ID", "inc"]].rename(columns={"ID": "id", "inc": "inc_cvd"}), on="id", how="left")
    d["fu_years"] = 2018 - year
    return d


# ------------------------------------------------------------------ HRS
def hrs():
    df = pd.read_csv(f"{R}/hrs_hrs2016.csv", low_memory=False)
    g = lambda c: df["hrs2016_" + c]
    d = pd.DataFrame({"id": df.HHID.astype(str) + "-" + df.PN.astype(str), "cohort": "HRS 2016"})
    d["age"] = num(g("pa019")); d["female"] = num(g("px060r")) == 2; d["asian"] = False
    for c in ["bmi", "waist", "sbp", "dbp", "htn_med", "dm_dx", "dm_med", "lipid_med", "smoke", "hf"]:
        d[c] = np.nan
    yes = lambda s: num(s).map({1: True, 3: True, 5: False, 4: False})
    d["htn_dx"] = yes(g("pc005")).astype("boolean")
    fasting = num(g("pfastyn")) == 1
    d["fasting"] = fasting
    d["fpg"] = valid(g("pgluff"), 30, 700).where(fasting)
    d["hba1c"] = valid(g("pa1cadj"), 3, 20)
    d["tc"] = valid(g("pchol"), 50, 700); d["hdl"] = valid(g("phdld"), 10, 200)
    d["tg"] = valid(g("ptgf"), 20, 5000).where(fasting)
    d["creat"] = valid(g("pcr"), 0.2, 20); d["cysc"] = valid(g("pcysc"), 0.2, 10)
    d["ntprobnp"] = num(g("pntbnpe")); d["crp"] = num(g("pcrp"))
    heart, stroke = yes(g("pc036")), num(g("pc053")).map({1: True, 3: True, 5: False, 4: False, 2: False})
    d["cvd"] = (heart.astype("boolean").fillna(False) | stroke.astype("boolean").fillna(False)).where(heart.notna() | stroke.notna())
    d["w"] = num(g("pvbswgtr")).where(lambda s: s > 0)
    d["psu"] = np.nan; d["strata"] = np.nan
    d["has_labs"] = d.creat.notna() & d.w.notna()
    f18 = pd.read_csv(f"{R}/hrs_hrs2018.csv", low_memory=False)
    f20 = pd.read_csv(f"{R}/hrs_hrs2020.csv", low_memory=False)
    for f in (f18, f20):
        f["id"] = f.HHID.astype(str) + "-" + f.PN.astype(str)
    a = f18[["id", "hrs2018_qc036", "hrs2018_qc053"]].merge(
        f20[["id", "hrs2020_rc036", "hrs2020_rc053"]], on="id", how="outer")
    vals = a[["hrs2018_qc036", "hrs2018_qc053", "hrs2020_rc036", "hrs2020_rc053"]].apply(num)
    a["inc_cvd"] = (vals == 1).any(axis=1).astype(float)
    a.loc[~vals.isin([1, 5, 6, 4]).any(axis=1), "inc_cvd"] = np.nan
    d = d.merge(a[["id", "inc_cvd"]], on="id", how="left")
    d["fu_years"] = 4
    return d


# ------------------------------------------------------------------ SHARE
def share():
    df = pd.read_csv(f"{R}/share_share6.csv", low_memory=False)
    g = lambda c: num(df["share6_" + c])
    d = pd.DataFrame({"id": df.mergeid, "cohort": "SHARE W6"})
    d["age"] = (2015 - g("dn003")).where(g("dn003") > 1900)
    d["female"] = g("dn042") == 2; d["asian"] = False
    w, h = valid(g("ph012"), 30, 250), valid(g("ph013"), 120, 220)
    d["bmi_self"] = (w / (h / 100) ** 2).where(lambda s: s.between(12, 60))
    d["bmi"] = np.nan  # not measured; self-report kept separately
    for c in ["waist", "sbp", "dbp", "fpg", "creat", "hf"]:
        d[c] = np.nan
    sel = lambda c: g(c).map({1: True, 0: False}).astype("boolean")
    d["htn_dx"] = sel("ph006d2"); d["htn_med"] = sel("ph011d2")
    d["dm_dx"] = sel("ph006d5"); d["dm_med"] = sel("ph011d6"); d["lipid_med"] = sel("ph011d1")
    d["smoke"] = g("br002").map({1: True, 5: False}).astype("boolean")
    d["hba1c"] = valid(g("a1cx4"), 3, 20)
    d["tc"] = valid(g("chox4"), 50, 700); d["hdl"] = valid(g("hdlx4"), 10, 200)
    d["tg"] = valid(g("trgx4"), 20, 5000)
    d["cysc"] = valid(g("cycx4"), 0.2, 10); d["crp"] = g("crpx4")
    heart, stroke = sel("ph006d1"), sel("ph006d4")
    d["cvd"] = (heart.astype("boolean").fillna(False) | stroke.astype("boolean").fillna(False)).where(heart.notna() | stroke.notna())
    d["w"] = g("cciwdbs").where(lambda s: s > 0)
    d["psu"] = np.nan; d["strata"] = np.nan
    d["country"] = g("country")
    d["has_labs"] = d.cysc.notna() & d.hba1c.notna()
    fu = []
    for wv in (7, 8):
        f = pd.read_csv(f"{R}/share_share{wv}.csv", low_memory=False)
        f = f[["mergeid", f"share{wv}_ph006d1", f"share{wv}_ph006d4"]].copy()
        f.columns = ["id", f"h{wv}", f"s{wv}"]
        fu.append(f)
    a = fu[0].merge(fu[1], on="id", how="outer")
    v = a[["h7", "s7", "h8", "s8"]].apply(num)
    a["inc_cvd"] = (v == 1).any(axis=1).astype(float)
    a.loc[~v.isin([0, 1]).any(axis=1), "inc_cvd"] = np.nan
    d = d.merge(a[["id", "inc_cvd"]], on="id", how="left")
    d["fu_years"] = 4
    return d


# ------------------------------------------------------------------ CLHLS
def clhls():
    df = pd.read_csv(f"{R}/clhls_clhls11.csv", low_memory=False)
    g = lambda c: num(df["clhls11_" + c])
    d = pd.DataFrame({"id": df.id, "cohort": "CLHLS 2011"})
    d["age"] = g("trueage"); d["female"] = g("a1") == 2; d["asian"] = True
    q = lambda c: g(c).map({1: True, 2: False}).astype("boolean")
    d["htn_dx"] = q("g15a114"); d["dm_dx"] = q("g15b114")
    heart, stroke = q("g15c114"), q("g15d114")
    d["cvd"] = (heart.astype("boolean").fillna(False) | stroke.astype("boolean").fillna(False)).where(heart.notna() | stroke.notna())
    for c in ["bmi", "waist", "sbp", "dbp", "htn_med", "dm_med", "lipid_med", "smoke", "fpg",
              "hba1c", "tc", "hdl", "tg", "creat", "cysc", "hf"]:
        d[c] = np.nan
    d["w"] = 1.0; d["psu"] = np.nan; d["strata"] = np.nan
    d["has_labs"] = False
    d["questionnaire_ok"] = d.htn_dx.notna() & d.dm_dx.notna() & d.cvd.notna()
    # mortality: baseline fieldwork 2011 (midpoint 2011-07-01 assumed; no interview date in extract)
    base = pd.Timestamp("2011-07-01")
    dth1, dth2 = g("dth1114"), g("dth1418")

    def ddate(y, m, dd):
        y, m, dd = g(y), g(m).clip(1, 12), g(dd).clip(1, 28)
        return pd.to_datetime(dict(year=y, month=m.fillna(6), day=dd.fillna(15)), errors="coerce")
    t1 = ddate("d14vyear", "d14vmonth", "d14vday"); t2 = ddate("d18vyear", "d18vmonth", "d18vday")
    death = pd.Series(np.nan, index=df.index); end = pd.Series(pd.NaT, index=df.index)
    death[dth1 == 1] = 1; end[dth1 == 1] = t1[dth1 == 1]
    alive14 = dth1 == 0
    death[alive14 & (dth2 == 1)] = 1; end[alive14 & (dth2 == 1)] = t2[alive14 & (dth2 == 1)]
    death[alive14 & (dth2 == 0)] = 0; end[alive14 & (dth2 == 0)] = pd.Timestamp("2018-07-01")
    death[alive14 & ~dth2.isin([0, 1])] = 0; end[alive14 & ~dth2.isin([0, 1])] = pd.Timestamp("2014-07-01")
    d["death"] = death
    d["fu_months"] = ((end - base).dt.days / 30.4375).clip(lower=0.5)
    return d


frames = [charls(2011), charls(2015), hrs(), share(), clhls()]
for f in frames:
    f["egfr_cr"] = C.egfr_cr(f.creat, f.age, f.female)
    f["egfr_cys"] = C.egfr_cys(f.cysc, f.age, f.female)
    f["egfr_crcys"] = C.egfr_crcys(f.creat, f.cysc, f.age, f.female)
    name = f.cohort.iloc[0].replace(" ", "_").lower()
    f.to_csv(f"{OUT}/{name}_clean.csv", index=False)
    print(name, len(f), "labs", int(f.has_labs.sum()),
          "age", f.age.describe()[["mean", "min", "max"]].round(1).to_dict())
