# LIGHTCURE | Data and analysis code

LIGHTCURE (Longitudinal Integrated Guidance for Hepatocellular carcinoma Treatment, Clinical Utility and Risk Estimation) estimates local tumour progression (LTP) after radiofrequency ablation (RFA) or irreversible electroporation (IRE) for hepatocellular carcinoma.

This release contains 20 CSV files and 32 Python scripts. The portable script recalculates selected study results from saved predictions and outcome records. It runs without model weights or network access once the dependencies are installed.

## Reproduce the main results

Place this README alongside the `code/` and `data/` directories. From the directory containing both folders, run the following commands in a Python environment.

```bash
python -m pip install numpy==2.3.5 pandas==3.0.1
python code/reproduce.py
```

Tested with Python 3.12.14 on Windows. The script checks record alignment, subgroup counts and selected results, then prints JSON to the terminal. To save the output, run `python code/reproduce.py > results.json`. An assertion failure indicates a discrepancy with the release checks.

| Selected output | RFA | IRE |
|---|---:|---:|
| Main cohort, patients | 4,607 | 621 |
| Recorded LTP events | 770 | 43 |
| Test AUROC | 0.844 | 0.763 |
| Matched patients | 258 | 258 |
| Observed 24-month LTP in the three-marker-high, own-model-high subgroup (Kaplan–Meier) | 31.4% | 9.5% |

The six-month landmark AUROC is 0.911 in the internal evaluation and 0.874 in the shadow evaluation. Six months identifies the prediction time. The endpoint is subsequent LTP through month 24.

## Data guide

Paths below are relative to `data/`. Several files describe the same patients. Do not sum row counts across files.

| File or directory | Rows or files | Contents |
|---|---:|---|
| `main_analysis.csv` | 5,228 | Main cohort, treatment, analysis variables and outcomes |
| `static_predictions.csv` | 5,228 | Model scores, event labels and dataset partitions. Test AUROCs use only rows with `partition == "test"`. |
| `dynamic_predictions.csv` | 4,087 | Landmark-specific predictions and outcome labels. A patient may contribute at several landmarks. |
| `prospective.csv` | 282 | Shadow cohort records |
| `shadow_predictions.csv` | 282 | Eligibility, labels and calibrated predictions at each landmark |
| `ihc_observed_triad.csv` | 1,150 | Immunohistochemistry data for HSP70, HIF-1α and BCL-2 |
| `reader.csv` | 200 | Case-level reader assessments and interpretation times in two phases |
| `figure5/all_scores.csv` | 5,228 | Calibrated scores under both treatment models |
| `figure5/matched.csv` | 516 | Matched pairs, risk strata, reclassification and time-to-event fields |
| `figure5/three_high.csv` | 120 | Patients at high risk under their received-treatment model with all three markers above arm-specific medians |
| `figure5/composite_profile.csv` | 80 | High RFA score, low IRE score and high composite marker score |
| `sensitivity/` | 9 files | Best/worst scenarios (S1), mean and multiple imputation (S2), complete cases (S3) and time-point analyses (S4) |

### Reading the results

- **Record linkage.** Match `main_analysis.release_row` to `all_scores.row_index` and the three Figure 5 subset files’ `Source_index`. Use `Pair_ID` to identify the two members of a matched pair.
- **Matched analysis.** The JSON array `matched` reports patients, LTP events, patients classified as high risk under the received treatment, and those high-risk patients classified as low risk under the alternative model, in that order.
- **Three-marker subgroup.** The array `three_high` reports subgroup size, number with a lower alternative score, number included in survival analysis and estimated 24-month LTP percentage. Of 99 RFA and 21 IRE recipients, 98 and 21 contributed to the survival estimate, respectively. The estimates use `J_time_months` and `J_event` where `J_survival_included == 1`.
- **Composite subgroup.** The array `composite` reports subgroup size, patients with known 24-month status and events among those patients. The corresponding fractions are 14/36 for RFA and 0/25 for IRE. Missing status is excluded.
- **Shadow evaluation.** Each `shadow_month_*` array gives eligible records, events and AUROC. In `shadow_predictions.csv`, suffixes `T0`, `T1M`, `T1` and `T3` correspond to baseline, 1, 3 and 6 months. The baseline evaluation includes 115 of 282 records.

## Scope and interpretation

The other 31 scripts document feature selection, model development, validation, subgroup analyses, sensitivity analyses and figure generation. Some retain original project paths and require additional packages, source workbooks or model files. The portable check does not retrain models or regenerate every figure and table.

Figure 5 panels c, d, g and h use the historical plotting fields `Plot_months` and `Plot_event`. For some events, plotted follow-up differs from recorded time to LTP (`LTP_time_months`). The `as_plotted_p` outputs reproduce the plotted analyses. Reconcile these time fields before conducting a new event-time analysis. The script also does not validate shadow-cohort enrolment dates.

Treatment groups were observational. Alternative-model scores describe predicted risk. Outcomes were observed only under the treatment received, so the group differences cannot establish the effect of switching treatments.
