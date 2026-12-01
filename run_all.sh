#!/usr/bin/env bash
# Reproduce the analysis from the raw extracts. Paths can be overridden by environment variables.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=analysis
RAW_NHANES=${RAW_NHANES:-data/raw/nhanes_wide_1999_2018_full.csv}  # extraction output (see data/README.md)
LMF_DIR=${LMF_DIR:-data/raw/lmf}                                   # CDC 2019 public-use LMF .dat files
RAW_COHORTS=${RAW_COHORTS:-data/raw/cohorts}                       # CHARLS, HRS, SHARE, CLHLS extracts
CLEAN=${CLEAN:-data/derived}
RES=${RES:-results}
FIG=${FIG:-figures}
mkdir -p "$CLEAN" "$RES" "$FIG"

python analysis/00_parse_lmf.py "$LMF_DIR" "$CLEAN/nhanes_lmf_permth_fixed.csv"
python analysis/01_clean_nhanes.py "$RAW_NHANES" "$CLEAN/nhanes_clean.csv" "$CLEAN/nhanes_lmf_permth_fixed.csv"
python analysis/02_clean_cohorts.py "$RAW_COHORTS" "$CLEAN"
python analysis/03_nhanes_analysis.py "$CLEAN/nhanes_clean.csv" "$RES"
python analysis/04_albuminuria_model.py "$CLEAN/nhanes_clean.csv" "$CLEAN" "$RES"
python analysis/05_cohort_followup.py "$CLEAN" "$RES"
python analysis/06_mortality_reanalysis.py "$CLEAN" "$RES"
python analysis/07_table2_cohorts.py "$RES" "$CLEAN"
python analysis/09_extra_analyses.py "$CLEAN" "$RES"
python analysis/14_pvalues.py "$CLEAN" "$RES"
python analysis/08_tables_json.py "$RES" "$RES"
python analysis/12_figures_publication.py "$RES" "$FIG"
python analysis/13_graphical_abstract_pub.py "$RES" "$FIG"
