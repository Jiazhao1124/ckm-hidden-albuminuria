"""Graphical abstract in the same style as Figures 1-4 (matplotlib, Liberation Sans, ggsci Lancet + Blues).
Four framed panels with real mini-charts; caption (<30 words) inside the image. 16 x 8.8 in, 200 dpi."""
import json, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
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
plt.rcParams.update({"font.family": FAMILY, "font.size": 11, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.direction": "out", "ytick.direction": "out",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.facecolor": "none"})
LAN = {"blue": "#3C5488", "red": "#E64B35", "black": "#00A087", "grey": "#7E6148"}
STAGE = ["#EEF0F6", "#C5CCE2", "#8491B4", "#3C5488", "#1F2B4A"]
HEAD = "#ffffff"
# panel tints (body, header band, accent frame): muted NPG-derived hues
PANEL = [("#F1F4F9", "#DCE3EF", "#3C5488"),   # slate blue
         ("#F4F2F8", "#E3DEEE", "#6F6396"),   # muted violet
         ("#FBF3F0", "#F3DDD5", "#B4513F"),   # warm coral
         ("#EFF6F3", "#D6EBE3", "#2E8B74")]   # teal

s = pd.read_csv(f"{RES}/nhanes_staged.csv", low_memory=False)
TF = {True: True, False: False, "True": True, "False": False}
for c in ["cvd", "mort_elig", "t2d"]:
    if s[c].dtype == object:
        s[c] = s[c].map(TF)
s["t2d"] = s.t2d.astype(bool)
E = json.load(open(f"{RES}/extra_analyses.json"))
R = json.load(open(f"{RES}/results_nhanes.json"))
cc = pd.read_csv(f"{RES}/cohort_correction.csv")
pe = pd.read_csv(f"{RES}/profile_emulation_nhanes.csv")

W, H = 16, 8.8
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")

# title
bg.text(0.35, 8.42, "Hidden albuminuria and cardiovascular mortality in CKM stage 2 diabetes staged without urine albumin testing",
        fontsize=19, fontweight="bold", va="center")
bg.text(0.35, 8.02, "NHANES 1999–2018 with mortality to 2019, plus CHARLS, HRS, SHARE and CLHLS · staging by the 2026 AHA/ACC/ADA/ASN guideline",
        fontsize=12.5, color="#333333", va="center")
bg.plot([0.35, W - 0.35], [7.74, 7.74], color="black", lw=1.0)

# panel frames
px = [0.3, 4.25, 8.2, 12.15]; pw = 3.6; py0, py1 = 1.15, 7.5
heads = ["1  Data and design", "2  Staging diabetes without UACR", "3  Prognosis and treatment", "4  Cohorts without UACR"]
for (x, h), (body, band, acc) in zip(zip(px, heads), PANEL):
    bg.add_patch(Rectangle((x, py0), pw, py1 - py0, fc=body, ec=acc, lw=1.0, zorder=0))
    bg.add_patch(Rectangle((x, py1 - 0.5), pw, 0.5, fc=band, ec=acc, lw=1.0, zorder=0))
    bg.add_patch(Rectangle((x, py1 - 0.5), 0.07, 0.5, fc=acc, ec="none", zorder=0.5))
    bg.text(x + 0.18, py1 - 0.25, h, fontsize=13.5, fontweight="bold", va="center")
for x in px[1:]:
    bg.add_patch(FancyArrowPatch((x - 0.17, 4.3), (x - 0.03, 4.3), arrowstyle="-|>", mutation_scale=14, color="#4A4A4A", lw=1.0))


def sbox(x, y, w, h, lines, fs=10.5, bold_first=True):
    bg.add_patch(Rectangle((x, y), w, h, fc="white", ec=PANEL[0][2], lw=0.7))
    n = len(lines); lh = 0.235
    y0 = y + h / 2 + (n - 1) * lh / 2
    for i, t in enumerate(lines):
        bg.text(x + w / 2, y0 - i * lh, t, ha="center", va="center", fontsize=fs, fontweight="bold" if (bold_first and i == 0) else "normal")


def varrow(x, y1, y2):
    bg.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>", mutation_scale=11, color="black", lw=0.8))


# ---------------- panel 1: mini flow + measurement matrix
x0 = px[0]; cx = x0 + pw / 2
sbox(x0 + 0.25, 6.05, pw - 0.5, 0.8, ["NHANES 1999–2018", "34,487 adults aged 30–79 years", "6,429 with diabetes"], fs=10)
varrow(cx, 6.05, 5.85)
sbox(x0 + 0.25, 5.15, pw - 0.5, 0.7, ["Staged with vs without UACR", "mortality follow-up to 2019 (median 9.3 y)"], fs=10)
varrow(cx, 5.15, 4.85)
sbox(x0 + 0.25, 4.15, pw - 0.5, 0.7, ["Cohort profiles emulated in NHANES", "UACR imputed in CHARLS, HRS, SHARE"], fs=10)
# matrix
cols = ["BP", "BMI", "Blood", "UACR", "Cardiac"]
rows = [("NHANES", "MMMMp"), ("CHARLS", "MMMNN"), ("HRS", "SNMNM"), ("SHARE", "SSMNN"), ("CLHLS", "SNNNN")]
mx = [x0 + 1.12 + i * 0.52 for i in range(5)]
bg.text(x0 + 0.25, 3.82, "Measured components", fontsize=10.5, fontweight="bold")
for xx, c in zip(mx, cols):
    bg.text(xx, 3.5, c, ha="center", fontsize=8.8)
for k, (nm, prof) in enumerate(rows):
    yy = 3.18 - k * 0.33
    bg.text(x0 + 0.25, yy, nm, va="center", fontsize=10)
    for xx, c in zip(mx, prof):
        if c == "M":
            bg.scatter(xx, yy, s=95, color="black", zorder=3)
        elif c == "p":
            bg.scatter(xx, yy, s=95, color="#9a9a9a", zorder=3)
        elif c == "S":
            bg.scatter(xx, yy, s=95, facecolor="white", edgecolor="black", linewidth=1.1, zorder=3)
            bg.add_patch(matplotlib.patches.Wedge((xx, yy), 0.085, 90, 270, color="black", zorder=4))
        else:
            bg.scatter(xx, yy, s=95, facecolor="white", edgecolor="#9a9a9a", linewidth=1.1, zorder=3)
ly = 1.38
for i, (lab, kind) in enumerate([("measured", "M"), ("self-report", "S"), ("not measured", "N")]):
    xx = x0 + 0.3 + i * 1.1
    if kind == "M":
        bg.scatter(xx, ly, s=60, color="black")
    elif kind == "S":
        bg.scatter(xx, ly, s=60, facecolor="white", edgecolor="black", linewidth=1)
        bg.add_patch(matplotlib.patches.Wedge((xx, ly), 0.068, 90, 270, color="black"))
    else:
        bg.scatter(xx, ly, s=60, facecolor="white", edgecolor="#9a9a9a", linewidth=1)
    bg.text(xx + 0.12, ly, lab, va="center", fontsize=9.2)

# ---------------- panel 2: stage bars + hidden albuminuria by HbA1c
x0 = px[1]
a = fig.add_axes([(x0 + 1.15) / W, 5.25 / H, 2.2 / W, 1.3 / H])
d = s[s.t2d]
bars = []
for lab, col in [("Without UACR", "st_free"), ("With UACR", "st_full")]:
    sh = [100 * np.average(d[col] == k, weights=d.w_mec) for k in range(5)]
    hid = 100 * np.average((d[col] == 2) & (d.a >= 2), weights=d.w_mec)
    bars.append((lab, sh, hid))
for yy, (lab, sh, hid) in zip([1, 0], bars):
    left = 0
    for k in range(2, 5):
        v = sh[k]
        a.barh(yy, v, left=left, height=0.62, color=STAGE[k], edgecolor="black", lw=0.5)
        if k == 2 and hid:
            a.barh(yy, hid, left=left + v - hid, height=0.62, color="none", edgecolor="black", lw=0.5, hatch="////")
        a.text(left + (v - (hid or 0) if k == 2 else v) / 2, yy, f"{v:.0f}", ha="center", va="center", fontsize=9.5,
               color="white")
        left += v
a.set_yticks([1, 0]); a.set_yticklabels([b[0] for b in bars], fontsize=9.5)
a.set_xlim(0, 100); a.set_xticks([0, 50, 100]); a.tick_params(labelsize=9); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
a.set_xlabel("Adults with diabetes (%)", fontsize=9.5, labelpad=1)
bg.text(x0 + 0.2, 6.75, "Stage 2, 3, 4 (light to dark); hatched = UACR ≥30 mg/g", fontsize=9.2, color="#333333")
bg.text(x0 + 0.2, 4.55, f"{100*R['reclass_t2d']['under'][0]+100*R['reclass_t2d']['over'][0]:.1f}%", fontsize=24, fontweight="bold", va="center")
bg.text(x0 + 1.35, 4.55, "change stage when\nUACR is omitted", fontsize=10.5, va="center")
bg.text(x0 + 0.2, 3.85, "20.4%", fontsize=24, fontweight="bold", color=LAN["red"], va="center")
bg.text(x0 + 1.35, 3.85, "of stage 2 have hidden\nUACR ≥30 mg/g", fontsize=10.5, va="center")
# HbA1c gradient
b = fig.add_axes([(x0 + 0.75) / W, 1.55 / H, 2.6 / W, 1.6 / H])
sub = {r[0]: r for r in E["hidden_subgroups"]}
labs = ["HbA1c <7.0%", "HbA1c 7.0–8.9%", "HbA1c ≥9.0%"]
vals = [sub[l][2] for l in labs]; los = [sub[l][3] for l in labs]; his = [sub[l][4] for l in labs]
yy = np.arange(3)[::-1]
b.barh(yy, vals, height=0.6, color=LAN["red"], edgecolor="black", lw=0.5)
b.errorbar(vals, yy, xerr=[np.subtract(vals, los), np.subtract(his, vals)], fmt="none", ecolor="black", elinewidth=0.8, capsize=2.5)
for y_, v, h_ in zip(yy, vals, his):
    b.text(h_ + 1.2, y_, f"{v:.1f}", va="center", fontsize=9.5)
b.set_yticks(yy); b.set_yticklabels(["<7.0", "7.0–8.9", "≥9.0"], fontsize=9.5)
b.set_xlim(0, 52); b.set_xticks([0, 20, 40]); b.tick_params(labelsize=9)
b.set_ylabel("HbA1c (%)", fontsize=9.5); b.set_xlabel("Hidden albuminuria (%)", fontsize=9.5, labelpad=1)
b.text(51, 2.45, "P for trend < 0.001", ha="right", va="center", fontsize=9.5)
bg.text(x0 + 0.2, 3.32, f"95.8% of hidden cases have eGFR ≥60 mL/min/1.73 m²", fontsize=9.6, color="#333333")

# ---------------- panel 3: KM + treatment
x0 = px[2]
k = fig.add_axes([(x0 + 0.72) / W, 3.6 / H, 2.15 / W, 2.85 / H])
m = s[(s.mort_elig == True) & s.death.notna() & s.t2d & (s.cvd == False) & s.st_free.between(2, 3)].copy()
m["t"] = m.fu_months.clip(lower=0.5) / 12
grp = [("Stage 2, UACR <30", (m.st_free == 2) & (m.a == 1), LAN["blue"], "Reference"),
       ("Stage 2, UACR ≥30", (m.st_free == 2) & (m.a >= 2), LAN["red"], "HR 3.41\nP < 0.001"),
       ("Stage 3", m.st_free == 3, LAN["black"], "HR 2.24\nP = 0.002")]
def wcif(x):
    q = pd.DataFrame({"t": x.t.values, "w": x.w_mec.values, "c": x.w_mec.values * x.death_cvd.values,
                      "d": x.w_mec.values * x.death.values}).groupby("t").sum().sort_index()
    ar = q.w[::-1].cumsum()[::-1]; surv, cif, ts, fs = 1.0, 0.0, [0.0], [0.0]
    for tt, r in q.iterrows():
        cif += surv * r.c / ar[tt]; surv *= 1 - r.d / ar[tt]; ts.append(tt); fs.append(100 * cif)
    return np.array(ts), np.array(fs)
for lab, mk, col, hr in grp:
    ts, fs = wcif(m[mk]); keep = ts <= 15
    k.step(ts[keep], fs[keep], where="post", color=col, lw=1.8)
    end = fs[keep][-1]
    k.text(15.5, end + (1.2 if lab.startswith("Stage 2, UACR ≥") else 0), f"{hr}", color=col, fontsize=9.5, va="center", fontweight="bold", linespacing=1.1)
k.set_xlim(0, 15); k.set_ylim(0, 30); k.set_xticks([0, 5, 10, 15]); k.tick_params(labelsize=9)
k.set_xlabel("Years", fontsize=9.5, labelpad=1); k.set_ylabel("Cumulative CVD death (%)", fontsize=9.5)
for i, (lab, _, col, _) in enumerate(grp):
    k.plot([0.6, 2.0], [27.5 - i * 3, 27.5 - i * 3], color=col, lw=1.8)
    k.text(2.3, 27.5 - i * 3, lab, va="center", fontsize=9.2)
bg.text(x0 + 0.2, 6.75, "Diabetes without CVD, staged without UACR", fontsize=9.2, color="#333333")
bg.add_patch(Rectangle((x0 + 0.2, 1.38), pw - 0.4, 1.3, fc="white", ec=PANEL[2][2], lw=0.6))
bg.text(x0 + 0.32, 2.3, "23.3%", fontsize=24, fontweight="bold", color=LAN["red"], va="center")
bg.text(x0 + 1.5, 2.3, "of stage 2–3 diabetes meet an\nSGLT2i or finerenone kidney\ncriterion only with UACR", fontsize=9.8, va="center")
bg.text(x0 + 0.32, 1.65, "SGLT2i for CKD: 28.4% with vs 8.4% without UACR", fontsize=9.4, va="center", color="#333333")

# ---------------- panel 4: cohort forest + questionnaire profile
x0 = px[3]
f = fig.add_axes([(x0 + 1.3) / W, 4.35 / H, 1.6 / W, 2.2 / H])
rows = [("NHANES", "measured", 19.3, 17.0, 21.5, LAN["blue"])]
for coh, lab in [("CHARLS 2015", "CHARLS"), ("HRS 2016", "HRS"), ("SHARE W6", "SHARE")]:
    r = cc[(cc.cohort == coh) & (cc.population == "Diabetes")].iloc[0]
    v = float(r.s2_alb.split(" ")[0]); lo, hi = [float(z) for z in r.s2_alb.split("(")[1].rstrip(")").split("–")]
    rows.append((lab, "imputed", v, lo, hi, LAN["red"]))
yy = np.arange(len(rows))[::-1]
f.axvline(19.3, color="#7f7f7f", lw=0.8, ls="--")
for y_, (lab, kind, v, lo, hi, col) in zip(yy, rows):
    f.plot([lo, hi], [y_, y_], color=col, lw=1.4)
    f.plot(v, y_, "s" if kind == "measured" else "o", color=col, ms=7)
    f.text(-1.5, y_ + 0.12, lab, ha="right", va="center", fontsize=10)
    f.text(-1.5, y_ - 0.25, kind, ha="right", va="center", fontsize=8.6, color="#555555")
    f.text(41, y_, f"{v:.1f}", va="center", fontsize=10)
f.set_xlim(0, 40); f.set_ylim(-0.6, len(rows) - 0.4); f.set_yticks([]); f.spines["left"].set_visible(False)
f.set_xticks([0, 20, 40]); f.tick_params(labelsize=9)
f.set_xlabel("Hidden albuminuria,\nstage 2 diabetes (%)", fontsize=9.5, labelpad=1)
bg.text(x0 + 0.2, 6.75, "Imputation validated: stage 3–4 22.3% vs 22.3%", fontsize=9.2, color="#333333")
bg.text(x0 + 0.2, 3.42, "Within stage 2, per 10 pp predicted albuminuria:", fontsize=9.6)
bg.text(x0 + 0.2, 3.12, "incident CVD OR 1.15 (P = 0.02, CHARLS)", fontsize=9.6)
bg.text(x0 + 0.2, 2.86, "and 1.26 (P = 0.01, HRS)", fontsize=9.6)
bg.add_patch(Rectangle((x0 + 0.2, 1.38), pw - 0.4, 1.3, fc="white", ec=PANEL[3][2], lw=0.6))
agr = pe[pe.population == "All"].set_index("profile")
dis = [100 - float(agr.loc[p, "agree"].split(" ")[0]) for p in ["share", "hrs", "clhls"]]
bg.text(x0 + 0.32, 2.3, f"{min(dis):.0f}–{max(dis):.0f}%", fontsize=24, fontweight="bold", va="center")
bg.text(x0 + 1.75, 2.3, "misstaged with\nquestionnaire-type\nprofiles", fontsize=9.8, va="center")
bg.text(x0 + 0.32, 1.65, "CLHLS stage 2 vs 0: death HR 1.02 (0.89–1.16)", fontsize=9.4, va="center", color="#333333")

# caption (<=30 words) inside the image
cap = ("Staging diabetes without UACR keeps the CKM label but hides albuminuria in one in five at stage 2, "
       "a group with high cardiovascular mortality. Report albuminuria with each CKM stage.")
assert len(cap.split()) <= 30, len(cap.split())
bg.text(W / 2, 0.62, cap, ha="center", va="center", fontsize=13.5, wrap=True)
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(f"{FIG}/Graphical_abstract.svg")
_t = open(f"{FIG}/Graphical_abstract.svg").read().replace("Liberation Sans", "Arial")
open(f"{FIG}/Graphical_abstract.svg", "w").write(_t)
for ext in ("png", "pdf", "tiff"):
    kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
    fig.savefig(f"{FIG}/Graphical_abstract.{ext}", dpi=200, **kw)
print("caption words", len(cap.split()))
