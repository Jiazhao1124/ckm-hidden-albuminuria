"""AHA PREVENT 10-year risk (base / +UACR / +HbA1c), ported from `preventr` 0.12.1.

Coefficients come from `preventr/R/sysdata.rda`, parsed with the pure-Python `rdata`
reader and validated against the package's own test cases:
  base   female, 50y, SBP160, TC200, HDL45, DM, BMI35, eGFR90 -> 0.147
  hba1c  same + HbA1c 9.2                                    -> 0.181
  uacr   same + UACR 92                                      -> 0.181
"""
import json
import math
import os
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
COEF = json.load(open(os.path.join(_HERE, "prevent_coefs.json"), encoding="utf-8"))

# positional order of the terms in the R implementation (age_squared is dropped for 10-yr)
ORDER = ["age", "non", "hdl", "slo", "shi", "dm", "smk", "bl", "bh", "el", "eh",
         "bptx", "statin", "bptx_shi", "statin_non", "a_non", "a_hdl", "a_shi",
         "a_dm", "a_smk", "a_bh", "a_el"]


def _terms(age, sbp, bp_tx, tc, hdl, statin, dm, smoking, egfr, bmi):
    a = (age - 55) / 10
    non = (tc - hdl) * 0.02586 - 3.5
    h = (hdl * 0.02586 - 1.3) / 0.3
    slo = (min(sbp, 110) - 110) / 20
    shi = (max(sbp, 110) - 130) / 20
    bl = (min(bmi, 30) - 25) / 5
    bh = (max(bmi, 30) - 30) / 5
    el = (min(egfr, 60) - 60) / -15
    eh = (max(egfr, 60) - 90) / -15
    return {"age": a, "non": non, "hdl": h, "slo": slo, "shi": shi, "dm": float(dm),
            "smk": float(smoking), "bl": bl, "bh": bh, "el": el, "eh": eh,
            "bptx": float(bp_tx), "statin": float(statin),
            "bptx_shi": float(bp_tx) * shi, "statin_non": float(statin) * non,
            "a_non": a * non, "a_hdl": a * h, "a_shi": a * shi, "a_dm": a * float(dm),
            "a_smk": a * float(smoking), "a_bh": a * bh, "a_el": a * el}


def _risk(model, sex, t, uacr=None, hba1c=None, outcome="total_cvd"):
    tbl = COEF[model]
    bet = tbl["cols"][f"{sex}_{outcome}"]
    vec = [t[k] for k in ORDER]
    if model == "uacr_10yr":
        ok = uacr is not None and uacr > 0
        vec += [math.log(uacr) if ok else 0.0, 0.0 if ok else 1.0]
    elif model == "hba1c_10yr":
        ok = hba1c is not None and not (isinstance(hba1c, float) and math.isnan(hba1c))
        dm = t["dm"]
        vec += [(hba1c - 5.3) if ok and dm == 0 else 0.0,
                (hba1c - 5.3) if ok and dm == 1 else 0.0,
                0.0 if ok else 1.0]
    vec.append(1.0)
    lp = sum(b * x for b, x in zip(bet, vec))
    return 1 / (1 + math.exp(-lp))


def compute(d, age, female, t2d):
    """Return a DataFrame with PREVENT columns; NA where inputs are missing or ineligible."""
    cols = ["prevent_10y_cvd", "prevent_10y_ascvd", "prevent_10y_cvd_uacr",
            "prevent_10y_cvd_hba1c", "prevent_eligible"]
    n = len(d)
    out = pd.DataFrame(np.nan, index=d.index, columns=cols)

    num = lambda c: pd.to_numeric(d.get(c, pd.Series(np.nan, index=d.index)), errors="coerce")
    sbp, tc, hdl, bmi = num("sbp"), num("tc"), num("hdl"), num("bmi")
    hba1c, uacr = num("hba1c"), num("uacr")
    bp_tx = d.get("htn_med", pd.Series(np.nan, index=d.index)).fillna(False).astype(bool)
    statin = d.get("lipid_med", pd.Series(np.nan, index=d.index)).fillna(False).astype(bool)
    statin_known = d.get("lipid_med", pd.Series(np.nan, index=d.index)).notna()
    smoke = d.get("smoke", pd.Series(np.nan, index=d.index)).fillna(False).astype(bool)
    smoke_known = d.get("smoke", pd.Series(np.nan, index=d.index)).notna()
    cvd = d.get("cvd", pd.Series(False, index=d.index)).fillna(False).astype(bool)

    egfr = d.get("_egfr_for_prevent", pd.Series(np.nan, index=d.index))

    eligible = (age.between(30, 79) & ~cvd & sbp.notna() & tc.notna() & hdl.notna()
                & bmi.notna() & egfr.notna() & t2d.notna() & smoke_known & statin_known)
    out["prevent_eligible"] = eligible

    for i in np.where(eligible.to_numpy())[0]:
        sex = "female" if bool(female.iloc[i]) else "male"
        t = _terms(float(age.iloc[i]), float(sbp.iloc[i]), bool(bp_tx.iloc[i]),
                   float(tc.iloc[i]), float(hdl.iloc[i]), bool(statin.iloc[i]),
                   bool(t2d.iloc[i]), bool(smoke.iloc[i]), float(egfr.iloc[i]),
                   float(bmi.iloc[i]))
        out.iloc[i, out.columns.get_loc("prevent_10y_cvd")] = round(
            _risk("base_10yr", sex, t), 4)
        out.iloc[i, out.columns.get_loc("prevent_10y_ascvd")] = round(
            _risk("base_10yr", sex, t, outcome="ascvd"), 4)
        u = uacr.iloc[i]
        out.iloc[i, out.columns.get_loc("prevent_10y_cvd_uacr")] = round(
            _risk("uacr_10yr", sex, t, uacr=None if pd.isna(u) else float(u)), 4)
        h = hba1c.iloc[i]
        out.iloc[i, out.columns.get_loc("prevent_10y_cvd_hba1c")] = round(
            _risk("hba1c_10yr", sex, t, hba1c=None if pd.isna(h) else float(h)), 4)
    return out
