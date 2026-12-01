"""Albuminuria prediction model (NHANES-trained, temporally validated, transported).

Outcome: UACR >= 30 mg/g. Five predictor sets, one per target library, each restricted to
variables that library actually has. Logistic regression fitted by IRLS in numpy.
"""
import json
import os
import numpy as np
import pandas as pd

OUT = "ckm_out"


# ------------------------------------------------------------------ logistic (IRLS)
def fit_logit(X, y, max_iter=50, tol=1e-8):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < tol:
            break
    return b


def predict(b, X):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X)), X]) @ b)))


def auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    s = pd.Series(p)
    ranks = s.rank().to_numpy()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibration(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    b = fit_logit(lp.reshape(-1, 1), y)
    return float(b[1]), float(b[0])          # slope, intercept


def brier(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def prep_nhanes():
    d = pd.read_csv(f"{OUT}/nhanes_derived.csv", low_memory=False)
    w = pd.read_csv("nhanes_out/nhanes_wide_1999_2018_full.csv", low_memory=False,
                    usecols=["SEQN", "UA", "CRP"])
    w = w.rename(columns={"SEQN": "id", "UA": "ua", "CRP": "crp"})
    d = d.merge(w, on="id", how="left")
    d["y"] = (pd.to_numeric(d["uacr"], errors="coerce") >= 30).astype(float)
    d.loc[d["uacr"].isna(), "y"] = np.nan
    d["year"] = pd.to_numeric(d["cycle"].astype(str).str[:4], errors="coerce")
    d["htn"] = d["htn_med"].fillna(d["htn_dx"].fillna(False).astype(bool))
    d["dm"] = d["t2d"]
    return d


# predictor sets per target library (only variables that library actually has)
VERSIONS = {
    "nhanes_full": dict(cols=["age", "female", "smoke", "bmi", "waist", "sbp", "htn", "dm",
                              "hba1c", "fpg", "tc", "hdl", "tg", "egfr_cr", "egfr_cys", "ua", "crp"],
                        train_years=(1999, 2013), test_years=(2015, 2018)),
    "charls": dict(cols=["age", "female", "smoke", "bmi", "waist", "sbp", "htn", "dm",
                         "hba1c", "fpg", "tc", "hdl", "tg", "egfr_cr", "ua", "crp"],
                   train_years=(1999, 2013), test_years=(2015, 2018)),
    "share": dict(cols=["age", "female", "bmi", "dm", "hba1c", "tc", "hdl", "tg",
                        "egfr_cys", "crp"],
                  train_years=(1999, 1999), test_years=(2001, 2001)),
    "hrs": dict(cols=["age", "female", "dm", "hba1c", "fpg", "tc", "hdl", "tg", "egfr_cr", "crp"],
                train_years=(1999, 2013), test_years=(2015, 2018)),
    "clhls": dict(cols=["age", "female", "htn", "dm"],
                  train_years=(1999, 2013), test_years=(2015, 2018)),
}

LIB_TO_VERSION = {"nhanes": "nhanes_full", "charls2011": "charls", "charls2015": "charls",
                  "hrs2016": "hrs", "share6": "share", "clhls2011": "clhls"}


def fit_version(d, name, spec):
    cols = spec["cols"]
    x = d[cols + ["y", "year"]].copy()
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["female"] = x["female"].astype(float)
    for c in ["smoke", "htn", "dm"]:
        if c in x:
            x[c] = x[c].astype(float)
    x = x.dropna()
    tr = x[(x.year >= spec["train_years"][0]) & (x.year <= spec["train_years"][1])]
    te = x[(x.year >= spec["test_years"][0]) & (x.year <= spec["test_years"][1])]
    if len(te) < 50:                       # e.g. cystatin version: split within 1999-2002
        x = x.sort_values("year")
        cut = int(len(x) * 0.7)
        tr, te = x.iloc[:cut], x.iloc[cut:]
    mu = tr[cols].mean()
    sd = tr[cols].std().replace(0, 1)
    Xtr = ((tr[cols] - mu) / sd).to_numpy(float)
    Xte = ((te[cols] - mu) / sd).to_numpy(float)
    b = fit_logit(Xtr, tr.y.to_numpy(float))
    ptr = predict(b, Xtr)
    pte = predict(b, Xte)
    slope, intercept = calibration(te.y.to_numpy(float), pte)
    return {"version": name, "n_train": len(tr), "events_train": int(tr.y.sum()),
            "n_test": len(te), "events_test": int(te.y.sum()),
            "auc_train": round(auc(tr.y.to_numpy(float), ptr), 3),
            "auc_test": round(auc(te.y.to_numpy(float), pte), 3),
            "cal_slope": round(slope, 3), "cal_intercept": round(intercept, 3),
            "brier_test": round(brier(te.y.to_numpy(float), pte), 4),
            "coef": dict(zip(cols, np.round(b[1:], 4))), "intercept": round(float(b[0]), 4),
            "mean": mu.round(4).to_dict(), "sd": sd.round(4).to_dict()}


def apply_version(model, df, cols):
    mu = pd.Series(model["mean"])
    sd = pd.Series(model["sd"])
    x = df[cols].copy()
    for c in cols:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["female"] = x["female"].astype(float)
    for c in ["smoke", "htn", "dm"]:
        if c in x:
            x[c] = x[c].astype(float)
    ok = x.notna().all(axis=1)
    z = (x[ok] - mu) / sd
    b = np.array([model["intercept"]] + [model["coef"][c] for c in cols])
    p = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(z)), z.to_numpy(float)]) @ b)))
    out = pd.Series(np.nan, index=df.index)
    out.loc[ok] = p
    return out



def _attach(lib, df):
    """Attach uric acid / CRP that live in the raw cohort extracts, not the derived files."""
    if lib == "nhanes":
        w = pd.read_csv("nhanes_out/nhanes_wide_1999_2018_full.csv", low_memory=False,
                        usecols=["SEQN", "UA", "CRP"])
        w = w.rename(columns={"SEQN": "id", "UA": "ua", "CRP": "crp"})
        return df.merge(w, on="id", how="left")
    src = {"charls2011": ("cohort_out/charls_c2011.csv", ["ID", "c2011_blua", "c2011_blcrp"]),
           "charls2015": ("cohort_out/charls_c2015.csv", ["ID", "c2015_blua", "c2015_blcrp"]),
           "share6": ("cohort_out/share_share6.csv", ["mergeid", "share6_crpx4"]),
           "hrs2016": ("cohort_out/hrs_hrs2016.csv", ["HHID", "PN", "hrs2016_pcrp"])}.get(lib)
    if not src:
        return df
    f, cols = src
    e = pd.read_csv(f, low_memory=False, usecols=cols)
    if lib.startswith("charls"):
        e = e.rename(columns={"ID": "id", cols[1]: "ua", cols[2]: "crp"})
        return df.merge(e[["id", "ua", "crp"]], on="id", how="left")
    if lib == "share6":
        e = e.rename(columns={"mergeid": "id", cols[1]: "crp"})
        return df.merge(e[["id", "crp"]], on="id", how="left")
    e["id"] = e["HHID"].astype(str) + "-" + e["PN"].astype(str)
    e = e.rename(columns={cols[-1]: "crp"})
    return df.merge(e[["id", "crp"]], on="id", how="left")


def main():
    d = prep_nhanes()
    results, preds = [], {}
    for name, spec in VERSIONS.items():
        m = fit_version(d, name, spec)
        results.append(m)
        print(f"{name:14} train={m['n_train']:6} events={m['events_train']:5} "
              f"AUC={m['auc_test']:.3f} slope={m['cal_slope']:.2f}", flush=True)
        models = {k: v for k, v in m.items() if k not in ("coef", "mean", "sd", "intercept")}
        models.update({"coef": m["coef"], "mean": m["mean"], "sd": m["sd"], "intercept": m["intercept"]})
        preds[name] = models

    # transport to each library
    rows = []
    for lib, ver in LIB_TO_VERSION.items():
        df = pd.read_csv(f"{OUT}/{lib}_derived.csv", low_memory=False)
        cols = VERSIONS[ver]["cols"]
        df = _attach(lib, df.copy())
        df["htn"] = df["htn_med"].fillna(df["htn_dx"].fillna(False).astype(bool))
        df["dm"] = df["t2d"].astype(float)
        p = apply_version(preds[ver], df, cols)
        rows.append({"library": lib, "version": ver, "n_predicted": int(p.notna().sum()),
                     "mean_risk_pct": round(100 * p.mean(), 2),
                     "median_risk_pct": round(100 * p.median(), 2),
                     "p10_pct": round(100 * p.quantile(.10), 2),
                     "p90_pct": round(100 * p.quantile(.90), 2),
                     "ge10pct_share": round(100 * (p >= 0.10).mean(), 1),
                     "ge20pct_share": round(100 * (p >= 0.20).mean(), 1)})
        print("transported", lib, rows[-1]["n_predicted"], flush=True)

    json.dump({"models": preds, "performance": results, "application": rows},
              open(f"{OUT}/albuminuria_model.json", "w"), indent=1)
    pd.DataFrame([{k: v for k, v in r.items() if k != "coef"} for r in results]
                 ).to_csv(f"{OUT}/albuminuria_model_performance.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/albuminuria_model_application.csv", index=False)
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "coef"} for r in results]).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
