"""NHANES 1999-2018: staging with vs without UACR, prognosis, therapy, profile emulation."""
import json, sys, warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import ckm_core as C

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
OUT = sys.argv[2]
d = pd.read_csv(sys.argv[1], low_memory=False)
B = ["female", "asian", "htn_dx", "htn_med", "dm_dx", "dm_med", "lipid_med", "smoke", "cvd",
     "dialysis", "abi_low", "hf", "chd", "stroke", "mort_elig"]
for c in B:
    d[c] = d[c].map({True: True, False: False, "True": True, "False": False}).astype("boolean")
R = {}   # key numbers for the manuscript

# ------------------------------------------------------------------ analytic sample
flow = [("NHANES 1999-2018 participants", 101316)]
flow.append(("adults >=20 y, not pregnant", len(d)))
a = d[(d.age >= 30) & (d.age <= 79)].copy()
flow.append(("aged 30-79 y", len(a)))
req = ["egfr_cr", "uacr", "hba1c", "sbp", "bmi", "tc", "hdl", "cvd", "smoke"]
s = a.dropna(subset=req).copy()
s = s[s.w_mec > 0]
flow.append(("complete staging inputs (eGFR, UACR, HbA1c, BP, BMI, lipids, smoking, CVD)", len(s)))
pd.DataFrame(flow, columns=["step", "n"]).to_csv(f"{OUT}/flow_nhanes.csv", index=False)

S = {p: C.stage_profile(s, p) for p in ["full", "full_base", "nouacr"]}
s["t2d"] = S["full"].t2d
s["a"] = C.a_cat(s.uacr)
s["st_full"] = S["full"].stage; s["st_base"] = S["full_base"].stage; s["st_free"] = S["nouacr"].stage
s["prev_base"] = S["nouacr"].prevent; s["prev_uacr"] = S["full"].prevent
s["kd_full"] = S["full"].kd; s["kd_free"] = S["nouacr"].kd
s["sp"] = s.strata.astype(str) + "_" + s.psu.astype(str)
w, st, ps = s.w_mec, s.strata, s.psu
T = s.t2d
R["n_sample"] = len(s); R["n_t2d"] = int(T.sum())
R["n_t2d_dx"] = int((s.dm_dx == True)[T].sum())


def P(mask_y, mask_pop):
    y = mask_y.astype(float)[mask_pop]
    p, se, n = C.svy_prop(y, w[mask_pop], st[mask_pop], ps[mask_pop])
    return p, se, n


# ------------------------------------------------------------------ Table 1
def wmean(x, m):
    x = x[m]; ww = w[m]; ok = x.notna()
    return np.average(x[ok], weights=ww[ok])


def wmed(x, m):
    x = x[m]; ww = w[m]; ok = x.notna(); x, ww = x[ok].values, ww[ok].values
    o = np.argsort(x); cw = np.cumsum(ww[o]) / ww.sum()
    q = lambda p: x[o][np.searchsorted(cw, p)]
    return q(0.5), q(0.25), q(0.75)


rows = []
for lab, m in [("All adults 30-79 y", pd.Series(True, index=s.index)), ("Diabetes", T), ("No diabetes", ~T)]:
    r = {"group": lab, "n": int(m.sum())}
    r["age"] = f"{wmean(s.age, m):.1f}"
    r["female"] = C.fmt_pct(P(s.female, m)[0])
    for rc in ["NH White", "NH Black", "Hispanic", "NH Asian", "Other"]:
        r[rc] = C.fmt_pct(P(s.race == rc, m)[0])
    r["bmi"] = f"{wmean(s.bmi, m):.1f}"; r["sbp"] = f"{wmean(s.sbp, m):.1f}"
    r["hba1c"] = f"{wmean(s.hba1c, m):.2f}"; r["egfr"] = f"{wmean(s.egfr_cr, m):.1f}"
    md = wmed(s.uacr, m); r["uacr"] = f"{md[0]:.1f} ({md[1]:.1f}–{md[2]:.1f})"
    r["egfr_lt60"] = C.fmt_pct(P(s.egfr_cr < 60, m)[0])
    r["alb_a2"] = C.fmt_pct(P(s.a == 2, m)[0]); r["alb_a3"] = C.fmt_pct(P(s.a == 3, m)[0])
    r["smoke"] = C.fmt_pct(P(s.smoke, m)[0]); r["bp_med"] = C.fmt_pct(P(s.htn_med.fillna(False), m)[0])
    r["lipid_med"] = C.fmt_pct(P(s.lipid_med.fillna(False), m)[0]); r["cvd"] = C.fmt_pct(P(s.cvd, m)[0])
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/table1_nhanes.csv", index=False)

# ------------------------------------------------------------------ stage distributions
rows = []
for lab, m in [("All", pd.Series(True, index=s.index)), ("Diabetes", T)]:
    for prof, col in [("Full (UACR)", "st_full"), ("UACR-free", "st_free")]:
        r = {"population": lab, "staging": prof}
        for k in range(5):
            p, se, _ = P(s[col] == k, m); r[f"stage{k}"] = C.fmt_pct(p, se)
        p, se, _ = P(s[col] >= 3, m); r["stage3_4"] = C.fmt_pct(p, se)
        rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/stage_distribution_nhanes.csv", index=False)

# ------------------------------------------------------------------ reclassification
def reclass(m, a_col, b_col, tag):
    x = s[m]; ww = w[m]
    ct = pd.crosstab(x[a_col], x[b_col], values=ww, aggfunc="sum").fillna(0)
    ct = ct / ct.values.sum() * 100
    ctn = pd.crosstab(x[a_col], x[b_col])
    under = P(s[b_col] > s[a_col], m); over = P(s[b_col] < s[a_col], m); agree = P(s[b_col] == s[a_col], m)
    kap = C.weighted_kappa(x[a_col], x[b_col], ww)
    ct.to_csv(f"{OUT}/reclass_{tag}_pct.csv"); ctn.to_csv(f"{OUT}/reclass_{tag}_n.csv")
    return {"agree": agree, "under": under, "over": over, "kappa": kap}


all_ = pd.Series(True, index=s.index)
cvdfree = ~s.cvd.astype(bool)
for tag, m in [("all", all_), ("t2d", T), ("all_cvdfree", cvdfree), ("t2d_cvdfree", T & cvdfree)]:
    R[f"reclass_{tag}"] = reclass(m, "st_free", "st_full", tag)
    R[f"reclass_ckdpath_{tag}"] = reclass(m, "st_free", "st_base", "ckdpath_" + tag)

# albuminuria hidden within UACR-free stage 2
for tag, m in [("all", all_), ("t2d", T)]:
    m2 = m & (s.st_free == 2)
    R[f"stage2free_{tag}_n"] = int(m2.sum())
    R[f"stage2free_{tag}_a2"] = P(s.a == 2, m2); R[f"stage2free_{tag}_a3"] = P(s.a == 3, m2)
    R[f"stage2free_{tag}_a23"] = P(s.a >= 2, m2)
    m01 = m & (s.st_free <= 1)
    R[f"stage01free_{tag}_a23"] = P(s.a >= 2, m01)

# ------------------------------------------------------------------ prognosis (mortality to 2019)
mort = s[(s.mort_elig == True) & s.death.notna() & s.fu_months.notna() & (s.fu_months >= 0)].copy()
mort["fu_y"] = mort.fu_months.clip(lower=0.5) / 12
mort["grp"] = np.select([mort.st_full <= 1, (mort.st_full == 2) & (mort.a == 1),
                         (mort.st_full == 2) & (mort.a >= 2), mort.st_full == 3, mort.st_full == 4],
                        ["S0-1", "S2 A1", "S2 A2-A3", "S3", "S4"], "NA")
R["mort_n"] = len(mort); R["mort_deaths"] = int(mort.death.sum())
R["mort_cvd_deaths"] = int(mort.death_cvd.sum())
R["mort_median_fu_y"] = float(np.median(mort.fu_y))
for c in ["NH Black", "Hispanic", "NH Asian", "Other"]:
    mort["r_" + c.replace(" ", "_")] = (mort.race == c).astype(float)
cov = ["age", "female_f"] + [c for c in mort.columns if c.startswith("r_")]
mort["female_f"] = mort.female.astype(float)


def cox(df, groups, ref, event):
    x = df[df.grp.isin(groups)].copy()
    for g in groups:
        if g != ref:
            x["g_" + g] = (x.grp == g).astype(float)
    x["ww"] = x.w_mec / x.w_mec.mean()
    cols = cov + ["g_" + g for g in groups if g != ref]
    x = x[cols + ["fu_y", event, "ww", "sp"]].dropna()
    x = x.drop(columns=[c for c in cols if x[c].std() == 0])
    cph = CoxPHFitter(penalizer=0.0)
    cph.fit(x, duration_col="fu_y", event_col=event, weights_col="ww", cluster_col="sp", robust=True)
    out = {}
    for g in groups:
        if g == ref:
            continue
        r = cph.summary.loc["g_" + g]
        out[g] = (float(np.exp(r["coef"])), float(np.exp(r["coef lower 95%"])), float(np.exp(r["coef upper 95%"])))
    return out


def rate(df, g, event):
    x = df[df.grp == g]
    return 1000 * np.sum(x.w_mec * x[event]) / np.sum(x.w_mec * x.fu_y), int(x[event].sum()), len(x)


prog = []
for pop, m in [("All CVD-free", mort.st_full <= 3), ("Diabetes CVD-free", (mort.st_full <= 3) & mort.t2d)]:
    df = mort[m]
    groups = ["S2 A1", "S2 A2-A3", "S3"] if "Diabetes" in pop else ["S0-1", "S2 A1", "S2 A2-A3", "S3"]
    for ev in ["death", "death_cvd"]:
        hr = cox(df, groups, "S2 A1", ev)
        for g in groups:
            rt, ne, nn = rate(df, g, ev)
            h = hr.get(g, (1, 1, 1))
            prog.append({"population": pop, "outcome": ev, "group": g, "n": nn, "events": ne,
                         "rate_per_1000py": round(rt, 1),
                         "HR": round(h[0], 2), "lo": round(h[1], 2), "hi": round(h[2], 2)})
pd.DataFrame(prog).to_csv(f"{OUT}/prognosis_nhanes.csv", index=False)

# discrimination: does full staging (with UACR) predict death better than UACR-free staging?
def cindex(df, col, event):
    x = df.dropna(subset=[col, "fu_y", event])
    cph = CoxPHFitter().fit(x[["age", "female_f", col, "fu_y", event]], "fu_y", event)
    lp = cph.predict_partial_hazard(x[["age", "female_f", col]])
    return concordance_index(x.fu_y, -lp, x[event])


cd = {}
for pop, m in [("all", mort.st_full <= 3), ("t2d", (mort.st_full <= 3) & mort.t2d)]:
    df = mort[m].copy()
    df["st_full_a"] = df.st_full + 0.5 * (df.a >= 2)       # stage + albuminuria flag
    rng = np.random.default_rng(2026)
    for ev in ["death", "death_cvd"]:
        base = {c: cindex(df, c, ev) for c in ["st_free", "st_full", "st_full_a"]}
        diffs = []
        for b in range(200):
            bb = df.iloc[rng.integers(0, len(df), len(df))]
            diffs.append([cindex(bb, "st_full", ev) - cindex(bb, "st_free", ev),
                          cindex(bb, "st_full_a", ev) - cindex(bb, "st_free", ev)])
        diffs = np.array(diffs)
        cd[f"{pop}_{ev}"] = {**{k: round(v, 4) for k, v in base.items()},
                             "diff_full": [round(np.percentile(diffs[:, 0], q), 4) for q in (2.5, 50, 97.5)],
                             "diff_full_a": [round(np.percentile(diffs[:, 1], q), 4) for q in (2.5, 50, 97.5)]}
R["cindex"] = cd

# ------------------------------------------------------------------ therapy eligibility in diabetes (stage 2-3)
td = s[T & (s.st_full <= 3) & (s.st_full >= 2)].copy()
mtd = T & (s.st_full <= 3) & (s.st_full >= 2)
e = s.egfr_cr; u = s.uacr
sglt_full = (e >= 20) & ((e < 60) | (u >= 30)); sglt_free = (e >= 20) & (e < 60)
nsmra_full = (e >= 25) & (u >= 30)
prev75_full = s.prev_uacr >= 0.075; prev75_free = s.prev_base >= 0.075
any_full = sglt_full | nsmra_full | prev75_full.fillna(False)
any_free = sglt_free | prev75_free.fillna(False)
R["tx_n"] = int(mtd.sum())
R["tx_sglt_full"] = P(sglt_full, mtd); R["tx_sglt_free"] = P(sglt_free, mtd)
R["tx_sglt_missed"] = P(sglt_full & ~sglt_free, mtd)
R["tx_nsmra_full"] = P(nsmra_full, mtd)
R["tx_prev75_full"] = P(prev75_full.fillna(False), mtd); R["tx_prev75_free"] = P(prev75_free.fillna(False), mtd)
R["tx_prev75_up"] = P(prev75_full.fillna(False) & ~prev75_free.fillna(False), mtd)
R["tx_prev75_down"] = P(~prev75_full.fillna(False) & prev75_free.fillna(False), mtd)
R["tx_kidney_missed"] = P((sglt_full & ~sglt_free) | nsmra_full, mtd)
R["tx_any_uacr_only"] = P(any_full & ~any_free, mtd)

# ------------------------------------------------------------------ data-profile emulation
prof_rows = []
emu = {}
for prof in ["nouacr", "hrs", "share", "clhls"]:
    if prof == "share":
        m_pop = s.egfr_cys.notna() & s.bmi_self.notna() & s.w_card.notna()
        ref = s.st_full
    else:
        m_pop = pd.Series(True, index=s.index)
        ref = s.st_full
    st_p = C.stage_profile(s, prof).stage
    emu[prof] = st_p
    for pop, mm in [("All", m_pop), ("Diabetes", m_pop & T)]:
        x_w = s.w_card if prof == "share" else w
        yy = lambda cond: C.svy_prop(cond.astype(float)[mm], x_w[mm], st[mm], ps[mm])
        r = {"profile": prof, "population": pop, "n": int(mm.sum()),
             "agree": yy(st_p == ref), "under": yy(st_p < ref), "over": yy(st_p > ref),
             "kappa": C.weighted_kappa(ref[mm], st_p[mm], x_w[mm]),
             "s34_ref": yy(ref >= 3), "s34_prof": yy(st_p >= 3),
             "s0_ref": yy(ref == 0), "s0_prof": yy(st_p == 0)}
        prof_rows.append(r)
pr = pd.DataFrame(prof_rows)
for c in ["agree", "under", "over", "s34_ref", "s34_prof", "s0_ref", "s0_prof"]:
    pr[c] = pr[c].apply(lambda t: C.fmt_pct(t[0], t[1]))
pr["kappa"] = pr.kappa.round(3)
pr.to_csv(f"{OUT}/profile_emulation_nhanes.csv", index=False)

# mortality discrimination by profile (CVD-free under reference)
mort2 = mort.copy()
for prof, stp in emu.items():
    mort2["st_" + prof] = stp.reindex(mort2.index)
ci_prof = {}
for prof in ["full", "nouacr", "hrs", "share", "clhls"]:
    col = "st_full" if prof == "full" else "st_" + prof
    base = mort2[mort2.st_full <= 3]
    if prof == "share":
        base = base[base.egfr_cys.notna() & base.bmi_self.notna()]
    ci_prof[prof] = round(cindex(base, col, "death"), 4)
    if prof == "share":
        ci_prof["full_shareSubset"] = round(cindex(base, "st_full", "death"), 4)
R["cindex_profiles"] = ci_prof

# ------------------------------------------------------------------ cardiac biomarker blind spot (1999-2004)
cb = s[s.w_card.notna() & s.ntprobnp.notna() & s.hstnt.notna()].copy()
fem = cb.female.astype(bool)
cb["subclin"] = (cb.ntprobnp >= 125) | np.where(fem, cb.hstnt >= 14, cb.hstnt >= 22) | (cb.abi_low == True)
st_sub = C.stage_profile(cb, "full", subclin=cb.subclin).stage
cbw, cst, cps = cb.w_card, cb.strata, cb.psu
m = cb.st_full <= 2
R["card_n"] = len(cb); R["card_n_s02"] = int(m.sum())
R["card_up_to3_all"] = C.svy_prop((st_sub[m] == 3).astype(float), cbw[m], cst[m], cps[m])
mt = m & cb.t2d
R["card_up_to3_t2d"] = C.svy_prop((st_sub[mt] == 3).astype(float), cbw[mt], cst[mt], cps[mt])
R["card_s34_full"] = C.svy_prop((cb.st_full >= 3).astype(float), cbw, cst, cps)
R["card_s34_sub"] = C.svy_prop((st_sub >= 3).astype(float), cbw, cst, cps)
R["card_ntprobnp_only"] = C.svy_prop(((cb.ntprobnp >= 125) & m).astype(float)[m], cbw[m], cst[m], cps[m])
cm = cb[(cb.mort_elig == True) & cb.death.notna() & (cb.st_full <= 2)].copy()
cm["fu_y"] = cm.fu_months.clip(lower=0.5) / 12
cm["grp"] = np.where(st_sub.reindex(cm.index) == 3, "S2 subclinical", "S0-2")
cm["female_f"] = cm.female.astype(float)
for c in ["NH Black", "Hispanic", "NH Asian", "Other"]:
    cm["r_" + c.replace(" ", "_")] = (cm.race == c).astype(float)
cm["sp"] = cm.strata.astype(str) + "_" + cm.psu.astype(str)
cm["w_mec"] = cm.w_card
R["card_mort"] = {ev: cox(cm, ["S0-2", "S2 subclinical"], "S0-2", ev) for ev in ["death", "death_cvd"]}
R["card_mort_n"] = len(cm); R["card_mort_deaths"] = int(cm.death.sum())

# ------------------------------------------------------------------ sensitivity analyses
sens = {}
f_ = s.w_fast.notna() & s.fpg.notna() & s.tg.notna()
sens["fasting_n"] = int(f_.sum())
wf = s.w_fast
for tag, mm in [("all", f_), ("t2d", f_ & T)]:
    sens[f"fasting_under_{tag}"] = C.svy_prop((s.st_full > s.st_free).astype(float)[mm], wf[mm], st[mm], ps[mm])
    sens[f"fasting_over_{tag}"] = C.svy_prop((s.st_full < s.st_free).astype(float)[mm], wf[mm], st[mm], ps[mm])
# cystatin-based eGFR in 1999-2004
cy = s[s.egfr_crcys.notna()].copy()
cy2 = cy.copy(); cy2["egfr_cr"] = cy2.egfr_crcys
a1 = C.stage_profile(cy2, "full").stage; b1 = C.stage_profile(cy2, "nouacr").stage
sens["crcys_n"] = len(cy)
sens["crcys_under_all"] = C.svy_prop((a1 > b1).astype(float), cy.w_mec, cy.strata, cy.psu)
mt = S["full"].t2d.reindex(cy.index)
sens["crcys_under_t2d"] = C.svy_prop((a1 > b1).astype(float)[mt], cy.w_mec[mt], cy.strata[mt], cy.psu[mt])
# triglyceride threshold 135 mg/dL (2023 advisory)
R["sens"] = sens

s.to_csv(f"{OUT}/nhanes_staged.csv", index=False)


def conv(o):
    if isinstance(o, tuple):
        return [conv(i) for i in o]
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


json.dump(conv(R), open(f"{OUT}/results_nhanes.json", "w"), indent=1)
print(json.dumps(conv({k: R[k] for k in ["n_sample", "n_t2d", "reclass_all", "reclass_t2d",
                                          "reclass_ckdpath_t2d", "stage2free_t2d_a23", "cindex"]}), indent=1))
