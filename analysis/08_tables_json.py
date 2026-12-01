"""Assemble manuscript tables (strings) from result files -> tables.json."""
import json, sys, pandas as pd, numpy as np
RES, OUT = sys.argv[1], sys.argv[2]
R = json.load(open(f"{RES}/results_nhanes.json"))
X = json.load(open(f"{RES}/cohort_followup_extra.json"))
V = json.load(open(f"{RES}/correction_validation_nhanes.json"))
AU = json.load(open(f"{RES}/audit_summary.json"))
MR = pd.read_csv(f"{RES}/mortality_reanalysis.csv")
def p(t, d=1):  # (p, se, n) -> "x (lo–hi)"
    v, se = 100*t[0], 100*t[1]; return f"{v:.{d}f} ({max(v-1.96*se,0):.{d}f}–{v+1.96*se:.{d}f})"
def hr(t): return f"{t[0]:.2f} ({t[1]:.2f}–{t[2]:.2f})"
n = lambda x: f"{int(x):,}"
T = {}
# Table 1
t1 = pd.read_csv(f"{RES}/table1_nhanes.csv")
rows = [["Characteristic", "All adults", "Diabetes", "No diabetes"], ["Participants, n"] + [n(v) for v in t1.n]]
spec = [("Age, years, mean", "age", 1), ("Women, %", "female", 1), ("Non-Hispanic White, %", "NH White", 1),
        ("Non-Hispanic Black, %", "NH Black", 1), ("Hispanic, %", "Hispanic", 1), ("Non-Hispanic Asian, %", "NH Asian", 1),
        ("Other or multiracial, %", "Other", 1), ("Body mass index, kg/m², mean", "bmi", 1),
        ("Systolic blood pressure, mmHg, mean", "sbp", 1), ("HbA1c, %, mean", "hba1c", 2),
        ("eGFR, mL/min/1.73 m², mean", "egfr", 1), ("UACR, mg/g, median (IQR)", "uacr", None),
        ("eGFR <60 mL/min/1.73 m², %", "egfr_lt60", 1), ("UACR 30–299 mg/g (A2), %", "alb_a2", 1),
        ("UACR ≥300 mg/g (A3), %", "alb_a3", 1), ("Current smoking, %", "smoke", 1),
        ("Antihypertensive medication, %", "bp_med", 1), ("Lipid-lowering medication, %", "lipid_med", 1),
        ("Self-reported cardiovascular disease, %", "cvd", 1)]
for lab, c, d in spec:
    rows.append([lab] + [str(v) if d is None else f"{float(v):.{d}f}" for v in t1[c]])
T["t1"] = rows
# Table 3 mortality
pr = pd.read_csv(f"{RES}/prognosis_nhanes.csv")
lab = {"S0-1": "Stage 0–1", "S2 A1": "Stage 2, UACR <30 mg/g", "S2 A2-A3": "Stage 2, UACR ≥30 mg/g", "S3": "Stage 3"}
rows = [["Population and stage", "n", "Deaths", "Rate per 1000 PY", "HR (95% CI)", "CVD deaths", "Rate per 1000 PY", "HR (95% CI)"]]
for pop in ["All CVD-free", "Diabetes CVD-free"]:
    rows.append([("All adults without CVD" if pop.startswith("All") else "Adults with diabetes without CVD"), "", "", "", "", "", "", ""])
    for g in lab:
        a = pr[(pr.population == pop) & (pr.group == g) & (pr.outcome == "death")]
        b = pr[(pr.population == pop) & (pr.group == g) & (pr.outcome == "death_cvd")]
        if len(a) == 0: continue
        a, b = a.iloc[0], b.iloc[0]
        f = lambda r: "1 (reference)" if g == "S2 A1" else f"{r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f})"
        rows.append(["   " + lab[g], n(a.n), n(a.events), f"{a.rate_per_1000py:.1f}", f(a), n(b.events), f"{b.rate_per_1000py:.1f}", f(b)])
E = json.load(open(f"{RES}/extra_analyses.json"))
rb = E["robustness_diabetes"]
f3 = lambda t: f"{t[0]:.2f} ({t[1]:.2f}–{t[2]:.2f})"
rows.append(["Adults with diabetes without CVD: sensitivity models", "", "", "", "", "", "", ""])
for lab, k in [("Model 2 (fully adjusted)", "model2"), ("2-year landmark (model 1)", "landmark2y_model1")]:
    a_ = rb[f"death_{k}"]; b_ = rb[f"death_cvd_{k}"]
    rows.append([f"   {lab}: stage 2, UACR ≥30 mg/g", n(a_["n"]), n(a_["events"]), "", f3(a_["g_alb"]), n(b_["events"]), "", f3(b_["g_alb"])])
    rows.append([f"   {lab}: stage 3", "", "", "", f3(a_["g_s3"]), "", "", f3(b_["g_s3"])])
T["t3"] = rows
hc = E["hidden_chars"]
rows = [["Characteristic", f"UACR <30 mg/g (n={n(hc['n_A1'])})", f"UACR ≥30 mg/g (n={n(hc['n_A23'])})"]]
for r in hc["rows"]:
    rows.append([r[0], f"{r[1]:.1f}", f"{r[2]:.1f}"])
T["s4a"] = rows
rows = [["Subgroup", "n", "UACR ≥30 mg/g, % (95% CI)"]]
for r in E["hidden_subgroups"]:
    rows.append([r[0] if r[0] == "All" else "   " + r[0], n(r[1]), f"{r[2]:.1f} ({r[3]:.1f}–{r[4]:.1f})"])
T["s4b"] = rows
# Table 4 consequences of omitting UACR
ci = R["cindex"]
def dci(k, key): d = ci[k][key]; pt = ci[k]["st_full_a" if key.endswith("_a") else "st_full"] - ci[k]["st_free"]; return f"{pt:+.3f} ({d[0]:.3f} to {d[2]:.3f})"
rows = [["Measure", "All adults", "Diabetes"],
        ["Stage reclassification (reference: staging with UACR)", "", ""],
        ["   Participants, n", n(R["n_sample"]), n(R["n_t2d"])],
        ["   Same stage, %", p(R["reclass_all"]["agree"]), p(R["reclass_t2d"]["agree"])],
        ["   Lower stage without UACR, %", p(R["reclass_all"]["under"]), p(R["reclass_t2d"]["under"])],
        ["   Higher stage without UACR, %", p(R["reclass_all"]["over"]), p(R["reclass_t2d"]["over"])],
        ["   Lower stage through the KDIGO pathway only, %", p(R["reclass_ckdpath_all"]["under"]), p(R["reclass_ckdpath_t2d"]["under"], 2)],
        ["   Weighted κ", f"{R['reclass_all']['kappa']:.3f}", f"{R['reclass_t2d']['kappa']:.3f}"],
        ["Albuminuria among those at stage 2 without UACR", "", ""],
        ["   Participants, n", n(R["stage2free_all_n"]), n(R["stage2free_t2d_n"])],
        ["   UACR 30–299 mg/g, %", p(R["stage2free_all_a2"]), p(R["stage2free_t2d_a2"])],
        ["   UACR ≥300 mg/g, %", p(R["stage2free_all_a3"]), p(R["stage2free_t2d_a3"])],
        ["   UACR ≥30 mg/g, %", p(R["stage2free_all_a23"]), p(R["stage2free_t2d_a23"])],
        ["Apparent C-index, death among those without CVD (age, sex and stage score; unweighted)", "", ""],
        ["   All-cause death: staging without UACR", f"{ci['all_death']['st_free']:.3f}", f"{ci['t2d_death']['st_free']:.3f}"],
        ["   All-cause death: staging with UACR", f"{ci['all_death']['st_full']:.3f}", f"{ci['t2d_death']['st_full']:.3f}"],
        ["   All-cause death: with UACR plus fixed albuminuria score", f"{ci['all_death']['st_full_a']:.3f}", f"{ci['t2d_death']['st_full_a']:.3f}"],
        ["   CVD death: staging without UACR", f"{ci['all_death_cvd']['st_free']:.3f}", f"{ci['t2d_death_cvd']['st_free']:.3f}"],
        ["   CVD death: staging with UACR", f"{ci['all_death_cvd']['st_full']:.3f}", f"{ci['t2d_death_cvd']['st_full']:.3f}"],
        ["   CVD death: with UACR plus fixed albuminuria score", f"{ci['all_death_cvd']['st_full_a']:.3f}", f"{ci['t2d_death_cvd']['st_full_a']:.3f}"],
        ["   Δ C-index, albuminuria score vs without UACR (bootstrap 95% CI), CVD death", dci("all_death_cvd", "diff_full_a"), dci("t2d_death_cvd", "diff_full_a")]]
T["t4"] = rows
# therapy (diabetes stage 2-3)
T["t4b"] = [["Biomarker criterion (adults with diabetes at stage 2–3, n=" + n(R["tx_n"]) + ")", "With UACR, %", "Without UACR, %"],
            ["SGLT2 inhibitor, CKD criterion (eGFR ≥20 with eGFR <60 or UACR ≥30 mg/g)", p(R["tx_sglt_full"]), p(R["tx_sglt_free"])],
            ["Finerenone criterion (eGFR ≥25 and UACR ≥30 mg/g)", p(R["tx_nsmra_full"]), "not assessable"],
            ["Kidney-protective criterion identified only with UACR", p(R["tx_kidney_missed"]), "–"],
            ["PREVENT 10-year CVD risk ≥7.5%", p(R["tx_prev75_full"]), p(R["tx_prev75_free"])],
            ["Any assessed criterion met only with UACR", p(R["tx_any_uacr_only"]), "–"]]
# Table 5 cohorts
cc = pd.read_csv(f"{RES}/cohort_correction.csv"); fu = pd.read_csv(f"{RES}/cohort_followup.csv")
rows = [["Measure", "NHANES 2011–2018 (validation)", "CHARLS 2015", "HRS 2016", "SHARE wave 6"]]
g = lambda coh, pop, c: cc[(cc.cohort == coh) & (cc.population == pop)].iloc[0][c]
cohs = ["CHARLS 2015", "HRS 2016", "SHARE W6"]
rows.append(["Participants aged 50–79 years, n", n(V["n"])] + [n(g(c, "All", "n")) for c in cohs])
rows.append(["Stage 3–4, cohort profile, %", f"{100*V['true_s34']:.1f} (measured UACR)"] + [g(c, "All", "obs_s34") for c in cohs])
rows.append(["Stage 3–4 after UACR imputation, %", f"{100*V['imputed_s34']:.1f}"] + [g(c, "All", "cor_s34") for c in cohs])
rows.append(["Moved to a higher stage after imputation, %", f"{100*V['imputed_under']:.1f} (measured {100*V['true_under']:.1f})"] + [g(c, "All", "under") for c in cohs])
rows.append(["Expected UACR ≥30 mg/g, all, %", "–"] + [g(c, "All", "alb") for c in cohs])
rows.append(["Participants with diabetes, n", "–"] + [n(g(c, "Diabetes", "n")) for c in cohs])
rows.append(["Expected UACR ≥30 mg/g, diabetes, %", "–"] + [g(c, "Diabetes", "alb") for c in cohs])
rows.append(["Expected UACR ≥30 mg/g, diabetes at stage 2, %", "–"] + [g(c, "Diabetes", "s2_alb") for c in cohs])
rows.append(["Incident CVD among those free of CVD", "", "2015→2018", "2016→2018/2020", "2015→2017/2020"])
for grp in ["Stage 0-1", "Stage 2", "Stage 3"]:
    r = ["   " + grp.replace("0-1", "0–1") + ": events/n (OR, 95% CI)", "–"]
    for c in cohs:
        x = fu[(fu.cohort == c) & (fu.group == grp)]
        if len(x) == 0: r.append("–"); continue
        x = x.iloc[0]
        r.append(f"{x.events}/{x.n:,} (1, reference)" if grp == "Stage 0-1" else f"{x.events}/{x.n:,} ({x.OR:.2f}, {x.lo:.2f}–{x.hi:.2f})")
    rows.append(r)
rows.append(["   Within stage 2: OR per 10 pp predicted albuminuria", "–"] + [hr(X[f"{c}_stage2_palb_OR_per10pp"]) for c in cohs])
T["t5"] = rows
# Supplementary S1 profile emulation
pe = pd.read_csv(f"{RES}/profile_emulation_nhanes.csv")
pl = {"nouacr": "No UACR (CHARLS)", "hrs": "HRS", "share": "SHARE (1999–2004)", "clhls": "Questionnaire only (CLHLS)"}
rows = [["Profile", "Population", "n", "Same stage, %", "Lower stage, %", "Higher stage, %", "κ", "Stage 3–4: reference vs profile, %", "Stage 0: reference vs profile, %"]]
for _, r in pe.iterrows():
    rows.append([pl[r.profile], r.population, n(r.n), r.agree, r.under, r.over, f"{r.kappa:.3f}",
                 f"{r.s34_ref.split(' ')[0]} vs {r.s34_prof.split(' ')[0]}", f"{r.s0_ref.split(' ')[0]} vs {r.s0_prof.split(' ')[0]}"])
T["s1"] = rows
# S2 model performance
mp = pd.read_csv(f"{RES}/albuminuria_model_performance.csv")
vl = {"charls": "CHARLS", "hrs": "HRS", "share": "SHARE", "clhls": "CLHLS"}
rows = [["Model version", "Set", "n", "UACR ≥30, n", "AUC", "Calibration slope", "O/E", "Brier", "R² (log UACR)"]]
for _, r in mp.iterrows():
    rows.append([vl[r.version], r.set, n(r.n), n(r.events), f"{r.auc:.3f}", f"{r.slope:.2f}", f"{r.oe:.2f}", f"{r.brier:.3f}", f"{r.r2_logUACR:.2f}"])
T["s2"] = rows
# S3 cardiac and sensitivity
S = R["sens"]; cm = R["card_mort"]
T["s3"] = [["Analysis", "n", "Estimate"],
           ["Cardiac biomarkers, NHANES 1999–2004: stage 0–2 moved to stage 3, all, %", n(R["card_n_s02"]), p(R["card_up_to3_all"])],
           ["   Diabetes, %", n(R["card_up_to3_t2d"][2]), p(R["card_up_to3_t2d"])],
           ["   NT-proBNP ≥125 pg/mL alone, %", n(R["card_n_s02"]), p(R["card_ntprobnp_only"])],
           ["   Stage 3–4 without vs with cardiac biomarkers, %", n(R["card_n"]), f"{100*R['card_s34_full'][0]:.1f} vs {100*R['card_s34_sub'][0]:.1f}"],
           ["   HR, all-cause death (subclinical CVD vs none)", f"{R['card_mort_n']:,} ({R['card_mort_deaths']:,} deaths)", hr(cm["death"]["S2 subclinical"])],
           ["   HR, CVD death", "", hr(cm["death_cvd"]["S2 subclinical"])],
           ["HRS 2016: NT-proBNP ≥125 pg/mL at stage 0–2, %", n(X["HRS_ntprobnp_n"]), f"{100*X['HRS_ntprobnp_ge125_pct_stage02']:.1f}"],
           ["   Incident CVD, NT-proBNP <125 vs ≥125, %", "", f"{100*X['HRS_ntprobnp_risk'][0]:.1f} vs {100*X['HRS_ntprobnp_risk'][1]:.1f}"],
           ["   OR for incident CVD", "", hr(X["HRS_ntprobnp_OR"])],
           ["Sensitivity: fasting subsample 2003–2018, lower stage without UACR, all, %", n(AU["fasting_2003_2018_all"][2]), p(AU["fasting_2003_2018_all"])],
           ["   Diabetes, %", n(AU["fasting_2003_2018_diabetes"][2]), p(AU["fasting_2003_2018_diabetes"])],
           ["Sensitivity: creatinine–cystatin C eGFR, lower stage without UACR, all, %", n(S["crcys_n"]), p(S["crcys_under_all"])],
           ["   Diabetes, %", n(S["crcys_under_t2d"][2]), p(S["crcys_under_t2d"])],
           ["CLHLS 2011, questionnaire stage 2 vs 0–1, HR all-cause death", f"{X['CLHLS_n']:,} ({X['CLHLS_deaths']:,} deaths)", hr(X["CLHLS_cox"]["s2"])],
           ["   Questionnaire stage 4 vs 0–1", "", hr(X["CLHLS_cox"]["s4"])],
           ["NHANES ≥65 y, same questionnaire profile: stage 2 vs 0–1", n(X["NHANES65_n"]), hr(X["NHANES65_clhlsprofile_cox"]["s2"])],
           ["   Stage 4 vs 0–1", "", hr(X["NHANES65_clhlsprofile_cox"]["s4"])]]
t2 = pd.read_csv(f"{RES}/table2_cohorts.csv")
T["t2stats"] = t2.astype(object).where(t2.notna(), None).to_dict(orient="records")

# ---------------------------------------------------------------- P values (from 14_pvalues.py)
PV = json.load(open(f"{RES}/pvalues.json"))
def fp(v):
    if v is None: return ""
    return "<0.001" if v < 0.001 else (f"{v:.3f}" if v < 0.01 else f"{v:.2f}")
# Table 1: P column; race block under a header row
t1 = T["t1"]; hdr = t1[0] + ["P"]
key = {"Age, years, mean": "age", "Women, %": "female", "Body mass index, kg/m², mean": "bmi", "Systolic blood pressure, mmHg, mean": "sbp",
       "HbA1c, %, mean": "hba1c", "eGFR, mL/min/1.73 m², mean": "egfr", "UACR, mg/g, median (IQR)": "uacr", "eGFR <60 mL/min/1.73 m², %": "egfr_lt60",
       "UACR 30–299 mg/g (A2), %": "alb_a2", "UACR ≥300 mg/g (A3), %": "alb_a3", "Current smoking, %": "smoke",
       "Antihypertensive medication, %": "bp_med", "Lipid-lowering medication, %": "lipid_med", "Self-reported cardiovascular disease, %": "cvd"}
new = [hdr]
for r in t1[1:]:
    if r[0] == "Non-Hispanic White, %":
        new.append(["Race and ethnicity, %", "", "", "", fp(PV["table1"]["race"])])
    if r[0].startswith(("Non-Hispanic", "Hispanic", "Other or")):
        new.append(["   " + r[0].replace(", %", "")] + r[1:] + [""])
    else:
        new.append(r + [fp(PV["table1"].get(key.get(r[0]), None)) if r[0] in key else ""])
T["t1"] = new
# Table 4 (mortality; stored as t3): P after each HR
c4 = PV["table4"]
gmap = {"Stage 0–1": "g01", "Stage 2, UACR ≥30 mg/g": "galb", "Stage 3": "g3"}
t = T["t3"]; out_ = [t[0][:5] + ["P"] + t[0][5:] + ["P"]]
section = None
for r in t[1:]:
    if all(c == "" for c in r[1:]):
        section = r[0]; out_.append([r[0]] + [""] * 9); continue
    lab = r[0].strip()
    if section.startswith("All adults"):
        g = gmap.get(lab); pa = fp(c4["all_death"][g][1]) if g else "–"; pc = fp(c4["all_death_cvd"][g][1]) if g else "–"
    elif section.startswith("Adults with diabetes without CVD: sensitivity"):
        mk = "m2" if lab.startswith("Model 2") else "lm"; g = "galb" if "UACR" in lab else "g3"
        pa = fp(c4[f"dm_death_{mk}"][g][1]); pc = fp(c4[f"dm_death_cvd_{mk}"][g][1])
    else:
        g = gmap.get(lab); pa = fp(c4["dm_death_m1"][g][1]) if g else "–"; pc = fp(c4["dm_death_cvd_m1"][g][1]) if g else "–"
    out_.append(r[:5] + [pa] + r[5:] + [pc])
T["t3"] = out_
# Table 5: split events and OR rows, add P
c5 = PV["table5"]; cohs_ = ["CHARLS 2015", "HRS 2016", "SHARE W6"]
t = T["t5"]; out_ = []
for r in t:
    if r[0].strip().startswith(("Stage 2: events", "Stage 3: events")):
        g = "g2" if "Stage 2" in r[0] else "g3"; lab = r[0].strip().split(":")[0]
        ev, orr = [], []
        for c, cell in zip(cohs_, r[2:]):
            if cell == "–": ev.append("–"); orr.append("–"); continue
            e_, rest = cell.split(" (", 1); ev.append(e_)
            o_, ci_ = rest.rstrip(")").split(", ", 1)
            orr.append(f"{o_} ({ci_}); P {fp(c5[c][g]).replace('<', '< ') if fp(c5[c][g]).startswith('<') else '= ' + fp(c5[c][g])}")
        out_.append([f"   {lab}: events/n", "–"] + ev); out_.append([f"   {lab}: OR (95% CI); P", "–"] + orr)
    elif r[0].strip().startswith("Stage 0–1"):
        out_.append(["   Stage 0–1: events/n (reference)", "–"] + [c.split(" (")[0] if c != "–" else "–" for c in r[2:]])
    elif r[0].strip().startswith("Within stage 2"):
        out_.append(["   Within stage 2: OR per 10 pp predicted albuminuria; P", "–"] +
                    [f"{cell}; P {('< ' + fp(c5[c]['p10'])[1:]) if fp(c5[c]['p10']).startswith('<') else '= ' + fp(c5[c]['p10'])}" for c, cell in zip(cohs_, r[2:])])
    else:
        out_.append(r)
T["t5"] = out_
# Table S3 (s4a / s4b)
t = T["s4a"]; T["s4a"] = [t[0] + ["P"]] + [r + [fp(PV["s3_chars"][r[0]])] for r in t[1:]]
grp = {"Age 30–49 y": "Age", "Men": "Sex", "Non-Hispanic White": "Race and ethnicity", "HbA1c <7.0%": "HbA1c",
       "SBP <130 mmHg": "Systolic blood pressure", "eGFR ≥90": "eGFR", "BMI <30 kg/m²": "BMI", "Diagnosed diabetes": "Diagnosis", "1999–2008": "Period"}
t = T["s4b"]; out_ = [t[0] + ["P"]]
for r in t[1:]:
    k_ = grp.get(r[0].strip())
    if k_:
        kind, pv = PV["s3_subgroups"][k_]
        out_.append(r + [fp(pv) + (" (trend)" if kind == "trend" else "")])
    else:
        out_.append(r + [""])
T["s4b"] = out_
# Table 4: stage assigned without UACR (diabetes, model 1)
def mr(scheme, pop, model, out, grp):
    return MR[(MR.scheme == scheme) & (MR.population == pop) & (MR.model == model) & (MR.outcome == out) & (MR.group == grp)].iloc[0]
def hrp(r, ref):
    return ("1 (reference)", "–") if ref else (f"{r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f})", fp(r.p))
T["t3"].append(["Adults with diabetes without CVD, stage assigned without UACR"] + [""] * 9)
for grp, lab in [("ref", "Stage 2, UACR <30 mg/g"), ("galb", "Stage 2, UACR ≥30 mg/g"), ("g3", "Stage 3")]:
    a_, b_ = mr("without_uacr", "diabetes", "model1", "death", grp), mr("without_uacr", "diabetes", "model1", "death_cvd", grp)
    ha, pa = hrp(a_, grp == "ref"); hb, pb = hrp(b_, grp == "ref")
    T["t3"].append(["   " + lab, n(a_.n), n(a_.events), f"{a_.rate:.1f}", ha, pa, n(b_.events), f"{b_.rate:.1f}", hb, pb])
# Table S5: UACR-free staging, sensitivity models and direct contrasts
rows = [["Model and group", "n", "Deaths", "Rate per 1000 PY", "HR (95% CI)", "P", "CVD deaths", "Rate per 1000 PY", "HR (95% CI)", "P"]]
for model, mlab in [("model1", "Model 1 (age, sex, race and ethnicity)"), ("model2", "Model 2 (fully adjusted)"), ("landmark2y", "2-year landmark (model 1)")]:
    rows.append([mlab] + [""] * 9)
    for grp, lab in [("ref", "Stage 2, UACR <30 mg/g"), ("galb", "Stage 2, UACR ≥30 mg/g"), ("g3", "Stage 3")]:
        a_, b_ = mr("without_uacr", "diabetes", model, "death", grp), mr("without_uacr", "diabetes", model, "death_cvd", grp)
        ha, pa = hrp(a_, grp == "ref"); hb, pb = hrp(b_, grp == "ref")
        rows.append(["   " + lab, n(a_.n), n(a_.events), f"{a_.rate:.1f}", ha, pa, n(b_.events), f"{b_.rate:.1f}", hb, pb])
rows.append(["Direct contrast, CVD death, model 1: stage 2 with UACR ≥30 mg/g vs stage 3"] + [""] * 9)
for sch, lab in [("reference", "Stage assigned with UACR"), ("without_uacr", "Stage assigned without UACR")]:
    c_ = AU[f"{sch}_A23_vs_stage3"]
    rows.append(["   " + lab, "", "", "", "", "", "", "", f"{c_['exp(coef)']:.2f} ({c_['exp(coef) lower 95%']:.2f}–{c_['exp(coef) upper 95%']:.2f})", fp(c_["p"])])
T["s5"] = rows
json.dump(T, open(f"{OUT}/tables.json", "w"), indent=1, ensure_ascii=False)
for k, v in T.items():
    if k != "t2stats":
        print("==", k); [print(" | ".join(r)) for r in v]
