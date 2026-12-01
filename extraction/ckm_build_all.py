"""Build the derived datasets for all five CKM libraries and refresh the summary tables."""
import os
import numpy as np
import pandas as pd
import ckm_derive as ck

OUT = "ckm_out"
LIBS = ["nhanes", "charls2011", "charls2015", "hrs2016", "share6", "clhls2011"]
DERIVED = ["t2d", "prediabetes", "hypertension_measured", "hypertension_reported",
           "hypertension_final", "hypertriglyceridemia_150", "hypertriglyceridemia_135",
           "overweight", "overweight_asia", "abdominal_obesity", "abdominal_obesity_asia",
           "mets", "egfr_cr", "egfr_cys", "egfr_cr_cys", "albuminuria", "kdigo_risk",
           "ckm_stage", "tx_sglt2i", "tx_glp1", "tx_finerenone",
           "prevent_10y_cvd", "prevent_10y_ascvd", "prevent_10y_cvd_uacr",
           "prevent_10y_cvd_hba1c"]


def main():
    os.makedirs(OUT, exist_ok=True)
    cov, rows = {}, []
    for lib in LIBS:
        df = ck.build(lib)
        df.to_csv(f"{OUT}/{lib}_derived.csv", index=False, encoding="utf-8-sig")
        cov[lib] = {v: round(100 * df[v].notna().mean(), 1) for v in DERIVED}
        e = pd.to_numeric(df["egfr_cr"], errors="coerce")
        pct = lambda c: round(100 * df[c].mean(), 1) if df[c].notna().any() else None
        rows.append({
            "library": lib, "n": len(df),
            "t2d_pct": pct("t2d"), "htn_pct": pct("hypertension_final"),
            "mets_pct": pct("mets"), "overweight_pct": pct("overweight"),
            "ckd_pct": round(100 * (e < 60).mean(), 1) if e.notna().any() else None,
            "alb_A2A3_pct": (round(100 * df["albuminuria"].isin(["A2", "A3"]).mean(), 1)
                             if df["albuminuria"].notna().any() else None),
            "prevent_mean": (round(float(pd.to_numeric(df["prevent_10y_cvd"], errors="coerce").mean()), 3)
                              if df["prevent_10y_cvd"].notna().any() else None),
            "prevent_ge20_pct": (round(100 * (pd.to_numeric(df["prevent_10y_cvd"], errors="coerce") >= 0.2).mean(), 1)
                                 if df["prevent_10y_cvd"].notna().any() else None),
            "ckm_stage3_4_pct": (round(100 * df["ckm_stage"].isin(["3", "4a", "4b"]).mean(), 1)
                                 if df["ckm_stage"].notna().any() else None)})
        print(f"{lib}: {df.shape}")
    pd.DataFrame(rows).to_csv(f"{OUT}/summary_by_library.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cov).to_csv(f"{OUT}/coverage_derived.csv", encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
