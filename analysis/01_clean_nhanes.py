"""Clean NHANES 1999-2018 for the CKM re-analysis.

Fixes relative to the original pipeline:
  * adults >=20 only, pregnant women excluded (original kept all ages, mean age 31)
  * serum creatinine recalibrated for 1999-2000 and 2005-2006 (NCHS recommendation)
  * pooled MEC weight uses WTMEC4YR for 1999-2002 (original used WTMEC2YR for all)
  * DBP = 0 set to missing; self-reported height/weight codes 7777/9999 removed
  * smoking derived from SMQ020 + SMQ040; never-smokers no longer coded by default
  * 6-year cardiac-biomarker weight for 1999-2004
  * follow-up months re-read from the CDC LMF (original columns were shifted by one byte)
  * CKD-EPI 2021 creatinine-cystatin C equation uses the correct alpha (-0.219/-0.144)
"""
import sys
import numpy as np
import pandas as pd
import ckm_core as C

SRC, OUT, LMF = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(SRC, low_memory=False)
# PERMTH_* in the original file were parsed from the wrong columns (42-47 instead of 43-48);
# corrected values re-read from the CDC 2019 public-use LMF.
fix = pd.read_csv(LMF)
df = df.merge(fix, on="SEQN", how="left")
log = []
log.append(("raw rows", len(df)))

n = lambda c: pd.to_numeric(df[c], errors="coerce")
d = pd.DataFrame({"seqn": df.SEQN, "cycle": n("CYCLE_YEAR")})
d["age"] = n("RIDAGEYR")
d["female"] = n("RIAGENDR") == 2
eth1 = n("RIDRETH1"); eth3 = n("RIDRETH3")
d["race"] = eth1.map({1: "Hispanic", 2: "Hispanic", 3: "NH White", 4: "NH Black", 5: "Other"})
d.loc[eth3 == 6, "race"] = "NH Asian"
d["asian"] = eth3 == 6
edu = n("DMDEDUC2")
d["edu"] = edu.map({1: "<HS", 2: "<HS", 3: "HS", 4: ">HS", 5: ">HS"})
d["pir"] = n("INDFMPIR")
d["pregnant"] = n("RIDEXPRG") == 1

# design
d["psu"] = n("SDMVPSU"); d["strata"] = n("SDMVSTRA")
d["w_mec"] = np.where(d.cycle <= 2001, n("WTMEC4YR") * 2 / 10, n("WTMEC2YR") / 10)
d["w_fast"] = n("WTSAF2YR") / 10
d["w_card"] = np.where(d.cycle <= 2001, n("WTSSCB4Y") * 2 / 3,
                       np.where(d.cycle == 2003, n("WTSSCB2Y") / 3, np.nan))

# anthropometry, BP
d["bmi"] = n("BMXBMI"); d["waist"] = n("BMXWAIST")
h_in = n("WHD010").where(n("WHD010").between(48, 90))
w_lb = n("WHD020").where(n("WHD020").between(70, 700))
d["bmi_self"] = (w_lb * 0.4536) / (h_in * 0.0254) ** 2
d["sbp"] = n("SBP_MEAN").where(n("SBP_MEAN").between(70, 270))
d["dbp"] = n("DBP_MEAN").where(n("DBP_MEAN").between(30, 150))
d["bp_osc"] = d.cycle == 2017

# questionnaire
yn = lambda c: n(c).map({1: True, 2: False})
d["htn_dx"] = yn("BPQ020")
d["htn_med"] = (n("BPQ050A") == 1).where(n("BPQ020").isin([1, 2]))
d["dm_dx"] = yn("DIQ010")
d["dm_med"] = ((n("DIQ050") == 1) | (n("DIQ070") == 1)).where(n("DIQ010").isin([1, 2, 3]))
d["lipid_med"] = (n("BPQ100D") == 1).where(n("BPQ020").isin([1, 2]))
smq020, smq040 = n("SMQ020"), n("SMQ040")
d["smoke"] = pd.Series(np.nan, index=df.index, dtype=object)
d.loc[smq020 == 2, "smoke"] = False
d.loc[(smq020 == 1) & (smq040 == 3), "smoke"] = False
d.loc[(smq020 == 1) & smq040.isin([1, 2]), "smoke"] = True
d["smoke"] = d.smoke.astype("boolean")
mcq = {k: n(f"MCQ160{k}") for k in "BCDEF"}
d["hf"] = mcq["B"] == 1
d["chd"] = (mcq["C"] == 1) | (mcq["D"] == 1) | (mcq["E"] == 1)
d["stroke"] = mcq["F"] == 1
d["cvd"] = d.hf | d.chd | d.stroke
d["cvd"] = d.cvd.where(pd.concat(mcq.values(), axis=1).notna().any(axis=1))
d["dialysis"] = n("KIQ025") == 1

# laboratory
cr = n("CREAT")
cr = np.where(d.cycle == 1999, 1.013 * cr + 0.147, np.where(d.cycle == 2005, -0.016 + 0.978 * cr, cr))
d["creat"] = pd.Series(cr, index=df.index).where(lambda s: s.between(0.2, 20))
d["cysc"] = n("SSCYST").where(n("SSCYST").between(0.2, 10))
d["fpg"] = n("GLU").where(n("WTSAF2YR") > 0)          # fasting subsample only
d["hba1c"] = n("HBA1C").where(n("HBA1C").between(3, 20))
d["tc"] = n("TC"); d["hdl"] = n("HDL")
d["tg"] = n("TG").where(n("WTSAF2YR") > 0)
d["uacr"] = n("UACR").where(n("UACR") > 0)
d["crp"] = n("CRP"); d["ua"] = n("UA")
d["egfr_cr"] = C.egfr_cr(d.creat, d.age, d.female)
d["egfr_cys"] = C.egfr_cys(d.cysc, d.age, d.female)
d["egfr_crcys"] = C.egfr_crcys(d.creat, d.cysc, d.age, d.female)
d["ntprobnp"] = n("SSBNP"); d["hstnt"] = n("SSTNT")
abi = pd.concat([n("LEXLABPI"), n("LEXRABPI")], axis=1).min(axis=1)
d["abi_low"] = (abi < 0.9).where(abi.notna())

# mortality (public-use LMF, through 2019-12-31)
d["mort_elig"] = n("ELIGSTAT") == 1
d["death"] = n("MORTSTAT")
d["fu_months"] = n("PERMTH_EXM_fix").fillna(n("PERMTH_INT_fix"))
ucod = n("UCOD_LEADING")
d["death_cvd"] = ((d.death == 1) & ucod.isin([1, 5])).astype(float).where(d.death.notna())
d["death_ckm"] = ((d.death == 1) & ucod.isin([1, 5, 7, 9])).astype(float).where(d.death.notna())

log.append(("children <20 removed", int((d.age < 20).sum())))
d = d[d.age >= 20]
log.append(("pregnant removed", int(d.pregnant.sum())))
d = d[~d.pregnant]
log.append(("adult analytic rows", len(d)))
log.append(("creatinine 1999 median before/after", f"{np.nanmedian(n('CREAT')[df.CYCLE_YEAR==1999]):.2f}/{d.creat[d.cycle==1999].median():.2f}"))
log.append(("creatinine 2005 median before/after", f"{np.nanmedian(n('CREAT')[df.CYCLE_YEAR==2005]):.2f}/{d.creat[d.cycle==2005].median():.2f}"))
d.to_csv(OUT, index=False)
for k, v in log:
    print(f"{k}: {v}")
