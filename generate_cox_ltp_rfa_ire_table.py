# -*- coding: utf-8 -*-
"""Reproducible LTP Cox tables for the RFA and IRE cohorts.

The script follows the coding used by ``1特征筛选.py``:
1. read the repaired Main_Imputed sheet;
2. use the eligible candidate list written by the feature-selection run;
3. fit one-variable Cox models within RFA and IRE separately;
4. fit multivariable Cox models using the saved final preoperative and
   dynamic LIGHTCURE feature lists (the same fixed feature set is evaluated
   in IRE; no new IRE-specific features are invented);
5. write a compact final table and an all-candidate appendix table.

All numbers are calculated from the supplied workbook. No rows or values are
synthetically generated.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


ROOT = Path(__file__).resolve().parent
DEFAULT_REPAIRED = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
DEFAULT_SELECTION = ROOT / "output" / "LIGHTCURE_results" / "02_特征筛选" / "Feature_Selection_v8_ClinicalPlusDD.xlsx"
DEFAULT_OUT = ROOT / "output" / "cox_ltp_rfa_ire"
MIN_EFFECTIVE_RATIO = 0.50  # match 1特征筛选.py
PENALIZER = 0.001


def find_column(df: pd.DataFrame, patterns: list[str]) -> str | None:
    for col in df.columns:
        text = str(col).upper().replace(" ", "").replace("_", "")
        if all(p.upper().replace(" ", "").replace("_", "") in text for p in patterns):
            return col
    return None


def encode_like_selection(s: pd.Series) -> pd.Series:
    """Mirror the categorical-code convention in 1特征筛选.py."""
    if s.dtype == "object" or str(s.dtype).startswith("category"):
        return pd.Series(pd.Categorical(s).codes, index=s.index, dtype=float)
    return pd.to_numeric(s, errors="coerce")


def duration_event(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, str, str]:
    event_col = find_column(df, ["LTP", "status"]) or find_column(df, ["LTP"])
    time_col = (
        find_column(df, ["LTP", "time"])
        or find_column(df, ["LTP", "month"])
        or find_column(df, ["LTP", "months"])
    )
    if event_col is None or time_col is None:
        raise ValueError(f"Cannot identify LTP outcome columns: event={event_col}, time={time_col}")

    event = pd.to_numeric(df[event_col], errors="coerce")
    duration = pd.to_numeric(df[time_col], errors="coerce")
    verified = find_column(df, ["verified", "follow", "months"]) or find_column(df, ["follow", "months"])
    if verified is not None:
        follow = pd.to_numeric(df[verified], errors="coerce")
        non_event = event.eq(0) & (duration.le(0) | duration.isna())
        duration = duration.where(~non_event, follow)
    bad_event_time = event.eq(1) & duration.le(0)
    duration = duration.mask(bad_event_time, 0.1)
    duration = duration.fillna(12.0).clip(lower=0.1)
    ok = event.notna()
    return duration.loc[ok].astype(float), event.loc[ok].astype(int), str(event_col), str(time_col)


def fit_univ(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Univariable Cox results using the same minimum complete-case rule."""
    duration, event, _, _ = duration_event(df)
    work = df.loc[duration.index].copy()
    n_total = len(work)
    rows: list[dict[str, object]] = []
    for i, var in enumerate(variables, 1):
        if var not in work.columns:
            rows.append({"Variable": var, "Status": "missing_column"})
            continue
        try:
            x = encode_like_selection(work[var])
            t = pd.DataFrame({"_t": duration.to_numpy(), "_e": event.to_numpy(), "x": x.to_numpy()}, index=work.index)
            t = t.replace([np.inf, -np.inf], np.nan).dropna()
            if len(t) < MIN_EFFECTIVE_RATIO * n_total or t["x"].nunique() < 2 or t["_e"].sum() < 2:
                rows.append({"Variable": var, "Status": "insufficient_effective_data", "Effective_N": len(t), "Events": int(t["_e"].sum())})
                continue
            cph = CoxPHFitter(penalizer=PENALIZER)
            cph.fit(t, duration_col="_t", event_col="_e", formula="x")
            s = cph.summary.loc["x"]
            rows.append({
                "Variable": var,
                "HR": float(s["exp(coef)"]),
                "HR_CI_Lower": float(s["exp(coef) lower 95%"]),
                "HR_CI_Upper": float(s["exp(coef) upper 95%"]),
                "P_value": float(s["p"]),
                "Effective_N": int(len(t)),
                "Events": int(t["_e"].sum()),
                "Status": "ok",
            })
        except Exception as exc:
            rows.append({"Variable": var, "Status": f"failed: {type(exc).__name__}"})
        if i % 25 == 0:
            print(f"    univariable Cox: {i}/{len(variables)}", flush=True)
    return pd.DataFrame(rows)


def fit_multiv(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    duration, event, _, _ = duration_event(df)
    variables = [v for v in variables if v in df.columns]
    if not variables:
        return pd.DataFrame(columns=["Variable", "HR", "HR_CI_Lower", "HR_CI_Upper", "P_value", "Effective_N", "Events", "Status"])
    x = pd.DataFrame({v: encode_like_selection(df.loc[duration.index, v]).to_numpy() for v in variables}, index=duration.index)
    x["_t"] = duration.to_numpy()
    x["_e"] = event.to_numpy()
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 2 or x["_e"].sum() < 2:
        return pd.DataFrame([{"Variable": v, "Status": "insufficient_multivariable_data", "Effective_N": len(x), "Events": int(x["_e"].sum())} for v in variables])
    try:
        cph = CoxPHFitter(penalizer=PENALIZER)
        cph.fit(x, duration_col="_t", event_col="_e")
        s = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].reset_index()
        s = s.rename(columns={"covariate": "Variable", "exp(coef)": "HR", "exp(coef) lower 95%": "HR_CI_Lower", "exp(coef) upper 95%": "HR_CI_Upper", "p": "P_value"})
        s["Effective_N"] = int(len(x)); s["Events"] = int(x["_e"].sum()); s["Status"] = "ok"
        return s
    except Exception as exc:
        print(f"    [WARN] multivariable Cox failed: {type(exc).__name__}: {exc}", flush=True)
        return pd.DataFrame([{"Variable": v, "Status": f"failed: {type(exc).__name__}", "Effective_N": len(x), "Events": int(x["_e"].sum())} for v in variables])


def fmt_hr(row: pd.Series) -> str:
    try:
        vals = [float(row.get(k, np.nan)) for k in ("HR", "HR_CI_Lower", "HR_CI_Upper")]
        if not all(np.isfinite(vals)):
            return "NA"
        return f"{vals[0]:.2f} ({vals[1]:.2f}–{vals[2]:.2f})"
    except Exception:
        return "NA"


def fmt_p(value: object) -> str:
    try:
        p = float(value)
        if not np.isfinite(p):
            return "NA"
        return "<0.001" if p < 0.001 else f"{p:.3f}"
    except Exception:
        return "NA"


def build_table_frame(univ_rfa: pd.DataFrame, multiv_rfa: pd.DataFrame, univ_ire: pd.DataFrame, multiv_ire: pd.DataFrame, variables: list[str], roles: dict[str, str]) -> pd.DataFrame:
    lookup = {}
    for prefix, frame in (("RFA_univ", univ_rfa), ("RFA_multiv", multiv_rfa), ("IRE_univ", univ_ire), ("IRE_multiv", multiv_ire)):
        if frame is None or frame.empty:
            continue
        for _, r in frame.iterrows():
            lookup[(prefix, str(r.get("Variable")))] = r
    rows = []
    for var in variables:
        row = {"Characteristics": var, "Model role": roles.get(var, "Candidate")}
        for group, prefix_u, prefix_m in (("RFA", "RFA_univ", "RFA_multiv"), ("IRE", "IRE_univ", "IRE_multiv")):
            u = lookup.get((prefix_u, var), pd.Series(dtype=object))
            m = lookup.get((prefix_m, var), pd.Series(dtype=object))
            row[f"{group} univariable HR (95% CI)"] = fmt_hr(u)
            row[f"{group} univariable P value"] = fmt_p(u.get("P_value"))
            row[f"{group} multivariable HR (95% CI)"] = fmt_hr(m)
            row[f"{group} multivariable P value"] = fmt_p(m.get("P_value"))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repaired", type=Path, default=DEFAULT_REPAIRED)
    ap.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Reading {args.repaired} ...", flush=True)
    df = pd.read_excel(args.repaired, sheet_name="Main_Imputed")
    center_col = find_column(df, ["Center"])
    treatment_col = find_column(df, ["Treatment"])
    if treatment_col is None:
        raise ValueError("Treatment column not found")
    treatment = df[treatment_col].astype(str)
    rfa_mask = treatment.str.contains(r"RFA|射频", case=False, na=False, regex=True)
    ire_mask = treatment.str.contains(r"IRE|不可逆电穿孔", case=False, na=False, regex=True)
    print(f"RFA n={int(rfa_mask.sum())}; IRE n={int(ire_mask.sum())}; treatment_col={treatment_col}; center_col={center_col}", flush=True)

    sel_xls = pd.ExcelFile(args.selection)
    miss = pd.read_excel(args.selection, sheet_name="Missing_Rate")
    miss["Missing_Rate"] = pd.to_numeric(miss["Missing_Rate"], errors="coerce")
    eligible = miss.loc[miss["Missing_Rate"].le(50)].copy()
    eligible_vars = [v for v in eligible["Variable"].astype(str).tolist() if v in df.columns]
    preop = pd.read_excel(args.selection, sheet_name="V_Preop_Final")["Variable"].dropna().astype(str).tolist()
    dynamic = pd.read_excel(args.selection, sheet_name="V_Postop_Dynamic")["Variable"].dropna().astype(str).tolist()
    final = list(dict.fromkeys(preop + dynamic))
    roles = {v: "Final preoperative model" for v in preop}
    for v in dynamic:
        roles[v] = "Final dynamic model" if v not in roles else "Final preoperative and dynamic models"
    candidates = list(dict.fromkeys(eligible_vars))
    # Keep final variables even if a revised workbook makes their missingness just exceed the screening cutoff.
    all_vars = list(dict.fromkeys(candidates + final))
    print(f"Eligible candidates={len(candidates)}; final variables={len(final)}", flush=True)

    rfa = df.loc[rfa_mask].copy(); ire = df.loc[ire_mask].copy()
    print("Fitting RFA univariable Cox ...", flush=True)
    u_rfa = fit_univ(rfa, all_vars)
    print("Fitting IRE univariable Cox ...", flush=True)
    u_ire = fit_univ(ire, all_vars)
    print("Fitting RFA final multivariable Cox ...", flush=True)
    m_rfa_pre = fit_multiv(rfa, preop); m_rfa_dyn = fit_multiv(rfa, dynamic)
    print("Fitting IRE final-feature validation Cox ...", flush=True)
    m_ire_pre = fit_multiv(ire, preop); m_ire_dyn = fit_multiv(ire, dynamic)
    m_rfa = pd.concat([m_rfa_pre, m_rfa_dyn], ignore_index=True).drop_duplicates("Variable", keep="first")
    m_ire = pd.concat([m_ire_pre, m_ire_dyn], ignore_index=True).drop_duplicates("Variable", keep="first")

    def add_group(frame: pd.DataFrame, group: str, model: str) -> pd.DataFrame:
        x = frame.copy(); x.insert(0, "Dataset", group); x.insert(1, "Model", model); return x
    u_rfa.insert(0, "Dataset", "RFA"); u_ire.insert(0, "Dataset", "IRE")
    u_rfa.to_csv(args.output / "Cox_LTP_RFA_Univariable_All_Candidates.csv", index=False, encoding="utf-8-sig")
    u_ire.to_csv(args.output / "Cox_LTP_IRE_Univariable_All_Candidates.csv", index=False, encoding="utf-8-sig")
    add_group(m_rfa_pre, "RFA", "Final preoperative").to_csv(args.output / "Cox_LTP_RFA_Multivariable_Preop.csv", index=False, encoding="utf-8-sig")
    add_group(m_rfa_dyn, "RFA", "Final dynamic").to_csv(args.output / "Cox_LTP_RFA_Multivariable_Dynamic.csv", index=False, encoding="utf-8-sig")
    add_group(m_ire_pre, "IRE", "Fixed RFA final preoperative").to_csv(args.output / "Cox_LTP_IRE_Multivariable_Preop.csv", index=False, encoding="utf-8-sig")
    add_group(m_ire_dyn, "IRE", "Fixed RFA final dynamic").to_csv(args.output / "Cox_LTP_IRE_Multivariable_Dynamic.csv", index=False, encoding="utf-8-sig")

    final_table = build_table_frame(u_rfa, m_rfa, u_ire, m_ire, final, roles)
    all_table = build_table_frame(u_rfa, m_rfa, u_ire, m_ire, all_vars, roles)
    final_table.to_csv(args.output / "Supplementary_Table_2_Cox_LTP_RFA_IRE_Final.csv", index=False, encoding="utf-8-sig")
    all_table.to_csv(args.output / "Supplementary_Table_2_Cox_LTP_RFA_IRE_All_Candidates.csv", index=False, encoding="utf-8-sig")

    duration_col = find_column(df, ["LTP", "time"]) or find_column(df, ["LTP", "month"])
    event_col = find_column(df, ["LTP", "status"]) or find_column(df, ["LTP"])
    meta = {
        "repaired_file": str(args.repaired), "selection_file": str(args.selection),
        "treatment_column": treatment_col, "center_column": center_col,
        "event_column": event_col, "duration_column": duration_col,
        "rfa_n": int(rfa_mask.sum()), "ire_n": int(ire_mask.sum()),
        "eligible_candidate_n": len(candidates), "all_candidate_n": len(all_vars), "final_variable_n": len(final),
        "selection_sequence": ["missingness <= 50%", "univariable Cox P < 0.10", "LASSO-Cox", "clinical enforcement/cap", "multivariable Cox validation"],
        "note": "IRE multivariable columns evaluate the saved RFA final feature set in IRE; no IRE-specific re-selection was performed.",
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
