# Hidden albuminuria in CKM staging without urine albumin testing

Analysis code for:

> Jing S, Wen L, Di Y, Song J. Cardiovascular–kidney–metabolic staging without urine albumin testing in adults with diabetes: hidden albuminuria and cardiovascular mortality.

The study stages US adults in NHANES 1999–2018 with and without the urine albumin-to-creatinine ratio (UACR) under the 2026 AHA/ACC/ADA/ASN cardiovascular–kidney–metabolic (CKM) guideline, relates albuminuria hidden at stage 2 to cardiovascular mortality and treatment criteria in diabetes, emulates the measurement profiles of CHARLS, HRS, SHARE, and CLHLS in NHANES, and applies temporally validated UACR imputation models to those cohorts.

## Data access

No participant-level data are included. All five studies distribute de-identified data after registration and acceptance of their data use conditions:

- NHANES 1999–2018 and the 2019 public-use linked mortality files: https://wwwn.cdc.gov/nchs/nhanes/ and https://www.cdc.gov/nchs/data-linkage/mortality-public.htm
- CHARLS 2011, 2015, and 2018: https://charls.pku.edu.cn/en/
- HRS 2016, 2018, and 2020: https://hrs.isr.umich.edu/
- SHARE waves 6–8: https://share-eric.eu/
- CLHLS 2011–2018: https://opendata.pku.edu.cn/

The expected input files are listed in [`data/README.md`](data/README.md).

## Reproducing the results

```bash
pip install -r requirements.txt
bash run_all.sh
```

Figures use Arial or Liberation Sans; set `ARIAL_DIR` to a folder containing the font files.

| Script | Purpose | Main outputs in `results/` | Manuscript |
|---|---|---|---|
| `analysis/ckm_core.py` | eGFR (CKD-EPI 2021), KDIGO risk, PREVENT (base and UACR-enhanced, coefficients in `prevent_exact.json`), CKM staging, measurement-profile emulation, survey-weighted helpers | – | Methods |
| `analysis/00_parse_lmf.py` | Follow-up months from the CDC 2019 linked mortality files at the correct column positions | `data/derived/nhanes_lmf_permth_fixed.csv` | Methods |
| `analysis/01_clean_nhanes.py` | NHANES cleaning: adults ≥20 years, creatinine recalibration, pooled weights, mortality linkage | `data/derived/nhanes_clean.csv` | Figure 1A |
| `analysis/02_clean_cohorts.py` | CHARLS, HRS, SHARE, and CLHLS cleaning into one schema | `data/derived/*_clean.csv` | Figure 1B |
| `analysis/03_nhanes_analysis.py` | Staging with and without UACR, reclassification, hidden albuminuria, mortality, treatment criteria, profile emulation | `table1_nhanes.csv`, `prognosis_nhanes.csv`, `profile_emulation_nhanes.csv` | Tables 1 and 3, Figures 2 and 3 |
| `analysis/04_albuminuria_model.py` | Profile-matched UACR models, temporal validation, NHANES validation of the correction, imputation in the cohorts | `albuminuria_model_performance.csv`, `correction_validation_nhanes.json`, `cohort_correction.csv` | Table 5, Figure 4, Table S1 |
| `analysis/05_cohort_followup.py` | Incident CVD by cohort stage and predicted albuminuria, CLHLS mortality | `cohort_followup.csv` | Table 5 |
| `analysis/06_mortality_reanalysis.py` | Mortality by stage assigned with and without UACR, full adjustment, landmark analysis | `mortality_reanalysis.csv` | Table 4, Table S4 |
| `analysis/07_table2_cohorts.py` | Cohort characteristics | `table2_cohorts.csv` | Table 2 |
| `analysis/09_extra_analyses.py` | Participant flow, characteristics and subgroups of hidden albuminuria | `extra_analyses.json` | Figure 1, Table S3 |
| `analysis/14_pvalues.py` | Design-based p values | `pvalues.json` | Tables 1, 4, 5, S3 |
| `analysis/08_tables_json.py` | Assembles the manuscript tables | `tables.json` | Tables 1–5 |
| `analysis/12_figures_publication.py` | Figures 1–4 | `figures/` | Figures 1–4 |
| `analysis/13_graphical_abstract_pub.py` | Graphical abstract | `figures/` | – |

`results/` holds aggregate outputs from the final run, including `tables.json` with every manuscript table. It contains no participant-level records.

## Original extraction scripts

[`extraction/`](extraction/) holds the scripts that first pulled the five studies. Their staging code is an earlier version that was superseded by `analysis/`. See [`extraction/README.md`](extraction/README.md).

## License

MIT. See [`LICENSE`](LICENSE).
