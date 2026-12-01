# Input data

Nothing in this folder is committed. Place the files below in `data/raw/` before running `run_all.sh`.

| File | Source | Used by |
|---|---|---|
| `nhanes_wide_1999_2018_full.csv` | NHANES 1999–2018 interview, examination, and laboratory files merged by SEQN with a `CYCLE_YEAR` column (built by `extraction/merge_nhanes.py`, `extraction/harmonize.py`, and `extraction/add_mortality_cardiac.py`) | `01_clean_nhanes.py` |
| `lmf/NHANES_<cycle>_MORT_2019_PUBLIC.dat` | CDC 2019 public-use linked mortality files, ten cycles | `00_parse_lmf.py` |
| `cohorts/charls_c2011.csv`, `charls_c2015.csv`, `charls_c2018.csv` | CHARLS | `02_clean_cohorts.py` |
| `cohorts/hrs_hrs2016.csv`, `hrs_hrs2018.csv`, `hrs_hrs2020.csv` | HRS, including the 2016 venous blood study | `02_clean_cohorts.py` |
| `cohorts/share_share6.csv`, `share_share7.csv`, `share_share8.csv` | SHARE, including wave 6 dried blood spot values | `02_clean_cohorts.py` |
| `cohorts/clhls_clhls11.csv` | CLHLS 2011–2018 longitudinal file | `02_clean_cohorts.py` |

Variable names follow the source studies. The cleaning scripts list the variables they read.
