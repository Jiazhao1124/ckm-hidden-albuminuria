"""Publication figures (journal style: classic axes, no in-figure titles, bold panel letters,
number-at-risk table, plain flowchart). Output: PDF (vector) + 600-dpi PNG + TIFF, 174 mm wide.
Usage: python 12_figures_publication.py <results_dir> <fig_dir>"""
import json, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from lifelines import KaplanMeierFitter
import ckm_core as C
from matplotlib import font_manager as fm
import os
FONT_DIR = os.environ.get("ARIAL_DIR", "fonts")
FAMILY = "Liberation Sans"
if os.path.exists(os.path.join(FONT_DIR, "arial.ttf")):
    for f_ in os.listdir(FONT_DIR):
        if f_.lower().startswith("arial") and f_.lower().endswith(".ttf"):
            fm.fontManager.addfont(os.path.join(FONT_DIR, f_))
    FAMILY = "Arial"

warnings.filterwarnings("ignore")
pd.set_option("future.no_silent_downcasting", True)
RES, FIG = sys.argv[1], sys.argv[2]
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": FAMILY, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
# Lancet-type palette (ggsci "lancet")
# ggsci "npg" (Nature Publishing Group) palette, matching Springer Nature/BMC figures
LAN = {"blue": "#3C5488", "red": "#E64B35", "green": "#00A087", "teal": "#4DBBD5", "purple": "#8491B4",
       "salmon": "#F39B7F", "darkred": "#DC0000", "grey": "#7E6148", "black": "#00A087"}
STAGE = ["#EEF0F6", "#C5CCE2", "#8491B4", "#3C5488", "#1F2B4A"]   # sequential ramp on NPG navy, stages 0-4
TXT = ["black", "black", "white", "white", "white"]


def panel(ax, lab, x=-0.12, y=1.04):
    ax.text(x, y, lab, transform=ax.transAxes, fontsize=11.2, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(f"{FIG}/{name}.svg", bbox_inches="tight", pad_inches=0.03)
    t_ = open(f"{FIG}/{name}.svg").read().replace("Liberation Sans", "Arial")
    open(f"{FIG}/{name}.svg", "w").write(t_)
    for ext in ("pdf", "png", "tiff"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(f"{FIG}/{name}.{ext}", bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)


s = pd.read_csv(f"{RES}/nhanes_staged.csv", low_memory=False)
TF = {True: True, False: False, "True": True, "False": False}
for c in ["female", "cvd", "mort_elig", "t2d", "bmi_self"]:
    if s[c].dtype == object:
        s[c] = s[c].map(TF)
s["t2d"] = s.t2d.astype(bool)
E = json.load(open(f"{RES}/extra_analyses.json"))
R = json.load(open(f"{RES}/results_nhanes.json"))

# ============================================================== Figure 1: flowchart
F, CF = E["nhanes_flow"], E["cohort_flow"]
n = lambda v: f"{v:,}"
fig = plt.figure(figsize=(174 * MM, 205 * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 174); ax.set_ylim(0, 205); ax.axis("off")


def box(x, y, w, h, lines, fs=7.4, align="center", bold_first=False):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=0.6))
    if align == "center":
        tx, ha = x + w / 2, "center"
    else:
        tx, ha = x + 1.6, "left"
    lh = fs * 0.42
    y0 = y + h / 2 + (len(lines) - 1) * lh / 2
    for i, t in enumerate(lines):
        ax.text(tx, y0 - i * lh, t, ha=ha, va="center", fontsize=fs, fontweight="bold" if (bold_first and i == 0) else "normal")


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))


def line(x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color="black", lw=0.6, solid_capstyle="butt")


ax.text(1, 203, "A", fontsize=11.2, fontweight="bold", va="top")
cx, bw = 46, 56            # main column centre and width
ex, ew = 92, 70            # exclusion column
yb = [190, 168, 146, 120]  # main boxes (bottom y), height 9
box(cx - bw / 2, yb[0], bw, 9, ["NHANES 1999–2018 participants", f"(n = {n(101316)})"])
box(cx - bw / 2, yb[1], bw, 9, ["Non-pregnant adults aged ≥20 years", f"(n = {n(F['adults_20plus_nonpregnant'])})"])
box(cx - bw / 2, yb[2], bw, 9, ["Adults aged 30–79 years", f"(n = {n(F['aged_30_79'])})"])
box(cx - bw / 2, yb[3], bw, 11, ["Analytic sample", f"(n = {n(F['analytic'])})", f"Diabetes (n = {n(F['diabetes'])})"])
for i in range(3):
    arrow(cx, yb[i], cx, yb[i + 1] + (9 if i < 2 else 11))
exc = [(f"Excluded (n = {n(101316 - F['adults_20plus_nonpregnant'])})", ["• Age <20 years or pregnant"]),
       (f"Excluded (n = {n(F['excl_age'])})", ["• Age 20–29 or ≥80 years (outside", "  the PREVENT age range)"]),
       (f"Excluded (n = {n(sum(v for _, v in F['missing']))})", [f"• Missing {lab} (n = {n(v)})" for lab, v in F["missing"] if v > 0])]
for i, (head, items) in enumerate(exc):
    ymid = (yb[i] + yb[i + 1] + (9 if i < 2 else 11)) / 2
    h = (len(items) + 1) * 7.1 * 0.42 + 2.4
    box(ex, ymid - h / 2, ew, h, [head] + items, fs=7.1, align="left", bold_first=True)
    line(cx, ymid, ex, ymid); arrow(ex - 0.01, ymid, ex, ymid)
# analyses
ya = 92; ha_ = 17
line(cx, yb[3], cx, ya + ha_ + 4)
xs_a = [3, 37.5, 72, 106.5, 141]; wa = 31
line(xs_a[0] + wa / 2, ya + ha_ + 4, xs_a[-1] + wa / 2, ya + ha_ + 4)
alab = [["Staging with vs", "without UACR;", "profile emulation", f"n = {n(F['analytic'])}"],
        ["Mortality to", "31 Dec 2019", f"n = {n(F['mort_linked'])}", f"diabetes, no CVD: {n(F['diabetes_cvdfree_linked_s2s3'])}"],
        ["Treatment", "eligibility", "diabetes, stage 2–3", f"n = {n(F['diabetes_cvd_free'])}"],
        ["Cardiac biomarkers", "1999–2004", "NT-proBNP, hs-cTnT, ABI", f"n = {n(F['cardiac_1999_2004'])}"],
        ["UACR imputation", f"training 1999–2010", f"n = {n(F['train_1999_2010'])}", f"validation 2011–2018: {n(F['validation_50_79'])}"]]
for x0, t in zip(xs_a, alab):
    arrow(x0 + wa / 2, ya + ha_ + 4, x0 + wa / 2, ya + ha_)
    box(x0, ya, wa, ha_, t, fs=6.7)

# ---- panel B
ax.text(1, 84, "B", fontsize=11.2, fontweight="bold", va="top")
cols = [("CHARLS 2015 (China)", "CHARLS 2015"), ("HRS 2016 (USA)", "HRS 2016"), ("SHARE wave 6 (Europe)", "SHARE W6"), ("CLHLS 2011 (China)", "CLHLS 2011")]
wb = 39; xs_b = [3 + i * 43 for i in range(4)]
rows_y = [70, 55, 40, 25, 4]
for (lab, key), x0 in zip(cols, xs_b):
    r = CF[key]; xm = x0 + wb / 2
    if key != "CLHLS 2011":
        texts = [[lab, f"n = {n(r['total'])}"], ["Aged 50–79 years", f"n = {n(r['aged_50_79'])}"],
                 ["Blood data and", f"survey weight: {n(r['blood_and_weight'])}"], ["Analytic sample", f"n = {n(r['analytic'])}"],
                 ["Free of CVD, followed", f"n = {n(r['cvd_free_followed'])}", "Incident CVD (self-report)",
                  {"CHARLS 2015": "2018", "HRS 2016": "2018 or 2020", "SHARE W6": "wave 7 or 8"}[key]]]
    else:
        texts = [[lab, f"n = {n(r['total'])}"], ["Aged ≥65 years", f"n = {n(r['aged_65plus'])}"],
                 ["Complete questionnaire", f"n = {n(r['questionnaire_complete'])}"], ["Analytic sample", f"n = {n(r['vital_status_known'])}"],
                 ["All-cause death", "2011–2018", f"{n(r['deaths'])} deaths", "Questionnaire-only staging"]]
    for k, (t, y) in enumerate(zip(texts, rows_y)):
        h = 9 if k < 4 else 14
        box(x0, y, wb, h, t, fs=6.9)
        if k < 4:
            arrow(xm, y, xm, rows_y[k + 1] + (9 if k + 1 < 4 else 14))
save(fig, "Figure1")

# ============================================================== Figure 2: staging with/without UACR + KM
fig = plt.figure(figsize=(174 * MM, 82 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 0.26], wspace=0.62, hspace=0.32)
a = fig.add_subplot(gs[:, 0])
rows = []
for pop, m in [("All adults", np.ones(len(s), bool)), ("Diabetes", s.t2d.values)]:
    for lab, col in [("without UACR", "st_free"), ("with UACR", "st_full")]:
        x = s[m]; w = x.w_mec
        shares = [100 * np.average(x[col] == k, weights=w) for k in range(5)]
        hid = 100 * np.average((x[col] == 2) & (x.a >= 2), weights=w)
        rows.append((pop, lab, shares, hid))
ypos = [4.1, 3.1, 1.5, 0.5]
for yy, (pop, lab, sh, hid) in zip(ypos, rows):
    left = 0
    for k, v in enumerate(sh):
        if v <= 0:
            continue
        a.barh(yy, v, left=left, height=0.72, color=STAGE[k], edgecolor="black", linewidth=0.35)
        if k == 2 and hid:
            a.barh(yy, hid, left=left + v - hid, height=0.72, color="none", edgecolor="black", linewidth=0.35, hatch="/////")
        if v >= 6:
            a.text(left + (v - (hid or 0) if k == 2 else v) / 2, yy, f"{v:.1f}", ha="center", va="center", fontsize=6.7, color=TXT[k])
        left += v
a.set_yticks(ypos); a.set_yticklabels([f"{p}\n{l}" for p, l, _, _ in rows])
a.set_xlim(0, 100); a.set_ylim(-0.1, 4.75); a.set_xlabel("Weighted proportion (%)")
a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
hd = [Rectangle((0, 0), 1, 1, fc=STAGE[k], ec="black", lw=0.35) for k in range(5)] + [Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=0.35, hatch="/////")]
a.legend(hd, ["Stage 0", "Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 2 with UACR ≥30 mg/g"], ncol=3, frameon=False,
         loc="upper center", bbox_to_anchor=(0.42, -0.13), handlelength=1.2, columnspacing=0.9)
panel(a, "A", x=-0.30)

b = fig.add_subplot(gs[0, 1]); bt = fig.add_subplot(gs[1, 1])
m = s[(s.mort_elig == True) & s.death.notna() & s.t2d & (s.cvd == False) & s.st_free.between(2, 3)].copy()
m["t"] = m.fu_months.clip(lower=0.5) / 12
MR = pd.read_csv(f"{RES}/mortality_reanalysis.csv")
def _hr(g):
    r = MR[(MR.scheme == "without_uacr") & (MR.population == "diabetes") & (MR.model == "model1") & (MR.outcome == "death_cvd") & (MR.group == g)].iloc[0]
    pv = "P < 0.001" if r.p < 0.001 else f"P = {r.p:.3f}"
    return f"HR {r.HR:.2f} ({r.lo:.2f}–{r.hi:.2f}), {pv}"
groups = [("Stage 2, UACR <30 mg/g (reference)", (m.st_free == 2) & (m.a == 1), LAN["blue"]),
          ("Stage 2, UACR ≥30 mg/g\n" + _hr("galb"), (m.st_free == 2) & (m.a >= 2), LAN["red"]),
          ("Stage 3\n" + _hr("g3"), m.st_free == 3, LAN["black"])]
times = [0, 5, 10, 15]
risk = []
def wcif(x):
    """Weighted Aalen–Johansen cumulative incidence of CVD death; non-CVD death is a competing event."""
    q = pd.DataFrame({"t": x.t.values, "w": x.w_mec.values, "c": x.w_mec.values * x.death_cvd.values,
                      "d": x.w_mec.values * x.death.values}).groupby("t").sum().sort_index()
    atrisk = q.w[::-1].cumsum()[::-1]
    surv, cif, ts, fs = 1.0, 0.0, [0.0], [0.0]
    for tt, r in q.iterrows():
        cif += surv * r.c / atrisk[tt]; surv *= 1 - r.d / atrisk[tt]
        ts.append(tt); fs.append(100 * cif)
    return np.array(ts), np.array(fs)
for lab, mk, col in groups:
    x = m[mk]
    ts, fs = wcif(x); keep = ts <= 15
    b.step(ts[keep], fs[keep], where="post", color=col, lw=1.0, label=lab)
    risk.append([int((x.t >= t).sum()) for t in times])
b.set_xlim(0, 15.5); b.set_ylim(0, 30); b.set_xticks(times)
b.set_ylabel("Cumulative CVD death (%)"); b.set_xlabel("")
b.legend(frameon=False, loc="upper left", handlelength=1.4, fontsize=6.6, labelspacing=0.5)
pass
panel(b, "B", x=-0.30)
bt.set_xlim(0, 15.5); bt.set_ylim(-0.5, 2.6); bt.axis("off")
bt.text(-5.6, 3.1, "Number at risk", fontsize=7.3, fontweight="bold", ha="left")
for i, ((lab, _, col), rr) in enumerate(zip(groups, risk)):
    yy = 2 - i
    bt.text(-1.4, yy, {0: "UACR <30", 1: "UACR ≥30", 2: "Stage 3"}[i], ha="right", va="center", fontsize=6.9, color=col)
    for t, v in zip(times, rr):
        bt.text(t, yy, f"{v:,}", ha="center", va="center", fontsize=6.9, color=col)
bt.text(7.75, -1.2, "Follow-up (years)", ha="center", fontsize=8.4)
save(fig, "Figure2")

# ============================================================== Figure 3: measurement-profile emulation
emu = {}
plab = {"full": "Reference (all components)", "nouacr": "Without UACR (CHARLS)", "full_sh": "Reference, 1999–2004 subset",
        "share": "SHARE profile (1999–2004)", "hrs": "HRS profile", "clhls": "Questionnaire only (CLHLS)"}
for p in ["full", "nouacr", "full_sh", "share", "hrs", "clhls"]:
    sub = s[s.egfr_cys.notna() & s.bmi_self.notna() & s.w_card.notna()] if p in ("share", "full_sh") else s
    st = sub.st_full if p.startswith("full") else C.stage_profile(sub, p).stage
    ww = sub.w_card if p in ("share", "full_sh") else sub.w_mec
    emu[p] = [100 * np.average(st == k, weights=ww) for k in range(5)]
pe = pd.read_csv(f"{RES}/profile_emulation_nhanes.csv")
fig, a = plt.subplots(figsize=(174 * MM, 72 * MM))
yy = np.arange(6)[::-1]
for y_, p in zip(yy, emu):
    left = 0
    for k, v in enumerate(emu[p]):
        if v <= 0:
            continue
        a.barh(y_, v, left=left, height=0.68, color=STAGE[k], edgecolor="black", linewidth=0.35)
        if v >= 5:
            a.text(left + v / 2, y_, f"{v:.1f}", ha="center", va="center", fontsize=6.9, color=TXT[k])
        left += v
    if not p.startswith("full"):
        r = pe[(pe.profile == p) & (pe.population == "All")].iloc[0]
        a.text(101.5, y_, f"{r.agree.split(' ')[0]}%   κ = {r.kappa:.2f}", va="center", fontsize=7.2)
a.text(101.5, 5.62, "Agreement with reference", fontsize=7.2, fontweight="bold")
a.set_yticks(yy); a.set_yticklabels([plab[p] for p in emu])
a.set_xlim(0, 100); a.set_xlabel("Weighted proportion of NHANES adults aged 30–79 years (%)")
a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
a.legend([Rectangle((0, 0), 1, 1, fc=STAGE[k], ec="black", lw=0.35) for k in range(5)], [f"Stage {k}" for k in range(5)],
         ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=1.2)
fig.subplots_adjust(right=0.80)
save(fig, "Figure3")

# ============================================================== Figure 4: imputation calibration + cohort estimates
cal = pd.read_csv(f"{RES}/calibration_test_charls.csv")
mp = pd.read_csv(f"{RES}/albuminuria_model_performance.csv")
cc = pd.read_csv(f"{RES}/cohort_correction.csv")
fig = plt.figure(figsize=(174 * MM, 74 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 0.18], wspace=0.18, hspace=0.05)
a = fig.add_subplot(gs[0, 0]); ah = fig.add_subplot(gs[1, 0], sharex=a)
spec = [("All", np.ones(len(cal), bool), LAN["blue"], "o", "temporal test"),
        ("Diabetes", cal.t2d.values, LAN["red"], "^", "test: diabetes"),
        ("Non-Hispanic Asian", (cal.race == "NH Asian").values, LAN["green"], "s", "test: NH Asian")]
for lab, mk, col, mkr, key in spec:
    x = cal[mk].copy()
    x["bin"] = pd.qcut(x.p, 10 if lab != "Non-Hispanic Asian" else 5, labels=False, duplicates="drop")
    g = x.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    se = np.sqrt(g.y * (1 - g.y) / g.n)
    r = mp[(mp.version == "charls") & (mp.set == key)].iloc[0]
    a.errorbar(100 * g.p, 100 * g.y, yerr=196 * se, fmt=mkr, color=col, ms=3.8, mew=0, elinewidth=0.6, capsize=1.2,
               label=f"{lab.replace('Non-Hispanic', 'NH')}: AUC {r.auc:.3f}, slope {r.slope:.2f}")
a.plot([0, 70], [0, 70], color="grey", lw=0.7, ls="--")
a.set_xlim(0, 70); a.set_ylim(0, 90); a.set_yticks(range(0, 71, 10)); a.spines["left"].set_bounds(0, 70); a.set_ylabel("Observed UACR ≥30 mg/g (%)")
a.legend(frameon=False, loc="upper left", handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)
plt.setp(a.get_xticklabels(), visible=False)
ah.hist(100 * cal.p, bins=np.arange(0, 71, 1.5), color="#7f7f7f", edgecolor="none")
ah.set_yticks([]); ah.spines["left"].set_visible(False)
ah.set_xlabel("Predicted probability of UACR ≥30 mg/g (%)")
panel(a, "A", x=-0.2)

b = fig.add_subplot(gs[:, 1])
def parse(t):
    v = t.split(" ")[0]; lo, hi = t.split("(")[1].rstrip(")").split("–"); return float(v), float(lo), float(hi)
mk5 = s.t2d & (s.st_free == 2) & s.age.between(50, 79)
pn, sen, nn = C.svy_prop((s.a >= 2).astype(float)[mk5], s.w_mec[mk5], s.strata[mk5], s.psu[mk5])
rows = [("NHANES 2011–2018 adults", "Measured", 100 * pn, 100 * (pn - 1.96 * sen), 100 * (pn + 1.96 * sen), int(nn), LAN["blue"])]
for coh, lab in [("CHARLS 2015", "CHARLS 2015"), ("CHARLS 2011", "CHARLS 2011"), ("HRS 2016", "HRS 2016"), ("SHARE W6", "SHARE wave 6")]:
    r = cc[(cc.cohort == coh) & (cc.population == "Diabetes")].iloc[0]
    v, lo, hi = parse(r.s2_alb)
    rows.append((lab, "Imputed", v, lo, hi, int(r.n), LAN["red"]))
rows[0] = ("NHANES 1999–2018", "Measured") + rows[0][2:]
yy = np.arange(len(rows))[::-1]
b.axvline(rows[0][2], color="grey", lw=0.6, ls="--")
for y_, (lab, kind, v, lo, hi, nn_, col) in zip(yy, rows):
    b.plot([lo, hi], [y_, y_], color=col, lw=0.9)
    b.plot(v, y_, marker="s" if kind == "Measured" else "o", color=col, ms=4.6, mew=0)
    b.text(-25, y_ + 0.12, lab, va="center", fontsize=7.4, ha="left")
    b.text(-25, y_ - 0.28, kind, va="center", fontsize=6.5, ha="left", color="#555555")
    b.text(42, y_, f"{v:.1f} ({lo:.1f}–{hi:.1f})", va="center", fontsize=7.2)
b.text(42, len(rows) - 0.45, "% (95% CI)", fontsize=7.2, fontweight="bold")
b.text(-25, len(rows) - 0.45, "Cohort", fontsize=7.2, fontweight="bold")
b.set_xlim(-25, 40); b.set_ylim(-0.7, len(rows) - 0.1); b.set_yticks([])
b.spines["bottom"].set_bounds(0, 40); b.set_xticks([0, 10, 20, 30, 40])
b.spines["left"].set_visible(False)
b.set_xlabel("UACR ≥30 mg/g among adults aged 50–79 years\nwith diabetes at stage 2 without UACR (%)", x=0.64)
b.set_clip_on(False)
panel(b, "B", x=-0.02)
fig.subplots_adjust(left=0.08, right=0.86)
save(fig, "Figure4")
print("figures written")
