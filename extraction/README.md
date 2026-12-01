# Original extraction scripts

These scripts pulled NHANES 1999–2018 and the CHARLS, HRS, SHARE, and CLHLS waves through the mimicdb.com research data platform, which serves the public releases of these studies. The platform client (`mimicdb_client.py`) is not included, so `extract_nhanes.py` and `extract_cohorts.py` document the variable selection but do not run on their own. The same variables can be taken directly from each study's public release.

| Script | Role | Status |
|---|---|---|
| `extract_nhanes.py`, `merge_nhanes.py`, `harmonize.py` | NHANES variable extraction, merging of the ten cycles, harmonisation of renamed variables | Input to `analysis/01_clean_nhanes.py` |
| `add_mortality_cardiac.py` | Adds the 2019 linked mortality files and 1999–2004 cardiac biomarkers | Follow-up months were read one column early (42–44 and 45–47 instead of 43–45 and 46–48). Corrected in `analysis/00_parse_lmf.py` |
| `extract_cohorts.py` | CHARLS, HRS, SHARE, and CLHLS extraction | Input to `analysis/02_clean_cohorts.py` |
| `ckm_derive.py`, `ckm_build_all.py`, `ckm_weighted.py`, `prevent_model.py`, `albuminuria_model.py`, `paper_tables.py` | Earlier staging and analysis | Superseded by `analysis/`. Known differences: KDIGO G3b-A2 classed as high rather than very high risk, stage 3 defined by eGFR <45 mL/min/1.73 m² or UACR ≥300 mg/g instead of the 2026 guideline criteria, triglyceride threshold 135 instead of 150 mg/dL, no prediabetes or Asian-specific adiposity thresholds at stage 1 |

The results in the manuscript come only from `analysis/`.
