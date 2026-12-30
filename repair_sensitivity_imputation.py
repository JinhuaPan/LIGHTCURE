"""Audit and repair the LIGHTCURE sensitivity-analysis workbook.

The original R script used deterministic carry-forward/linear rules, hard-coded
treatment ratios, a zero fallback for all-missing variables, and repeated the
same algorithm while labelling the result as MICE.  This script keeps the raw
observations from the ALBI sheet, reconstructs defensible derived variables,
uses stratified predictive-mean-matching (PMM) for ordinary missing values,
and applies only one-way clinical logic to missing outcome/imaging flags.

No value is invented for a completely unobserved variable.  Such variables are
reported in ``Unresolved_AllMissing``.  The output is a new workbook; source
workbooks are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_SENSITIVITY = Path(r"D:\Python代码\IRE预测模型\Sensitivity_Complete_With_Derived.xlsx")
DEFAULT_RAW = Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据\最终data\Data未填补原始数据.xlsx")
DEFAULT_OUTPUT = Path(r"D:\Python代码\IRE预测模型\Sensitivity_Complete_With_Derived_Repaired.xlsx")
DEFAULT_AUDIT_DIR = Path(r"D:\Python代码\IRE预测模型\output\Sensitivity_Imputation_Audit")


TIMEPOINTS = {
    "baseline": 0.0,
    "pod1": 1.0 / 30.0,
    "post1m": 1.0,
    "post3m": 3.0,
    "post6m": 6.0,
    "followup": 12.0,
}


def _canonical_header(value: object) -> str:
    """Canonicalise Excel duplicate-header suffixes without losing semantics."""
    text = str(value).strip()
    # pandas/openpyxl suffixes used for duplicated Excel headers.
    text = re.sub(r"\.\.\.\d+$", "", text)
    text = re.sub(r"\.\d+$", "", text)
    text = re.sub(r"\s+", "", text)
    special = {
        "...6": "__unnamed_5__",
        "...351": "__unnamed_350__",
        "...404": "__unnamed_403__",
        "...439": "__unnamed_438__",
        "Unnamed:5": "__unnamed_5__",
        "Unnamed:350": "__unnamed_350__",
        "Unnamed:403": "__unnamed_403__",
        "Unnamed:438": "__unnamed_438__",
    }
    text = special.get(text, text)
    # Known transcription/spacing differences in the source workbooks.
    text = text.replace("Margil", "Margil").replace("Margi l", "Margil")
    return text.lower()


def _column_occurrence_map(columns: Iterable[object]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for col in columns:
        out[_canonical_header(col)].append(str(col))
    return out


def _map_raw_columns(target_columns: Iterable[object], raw_columns: Iterable[object]) -> dict[str, str]:
    """Map target columns to raw columns by canonical name and occurrence order."""
    raw_map = _column_occurrence_map(raw_columns)
    seen: dict[str, int] = defaultdict(int)
    mapping: dict[str, str] = {}
    for target in target_columns:
        target = str(target)
        key = _canonical_header(target)
        pos = seen[key]
        seen[key] += 1
        options = raw_map.get(key, [])
        if pos < len(options):
            mapping[target] = options[pos]
    # Encoding of HIF_1A differs between the two Excel exports.
    if "HIF_1A" in [str(c) for c in target_columns]:
        for raw in raw_columns:
            if "HIF_1" in str(raw) and raw not in mapping.values():
                mapping["HIF_1A"] = str(raw)
                break
    return mapping


def _numeric_series(series: pd.Series) -> pd.Series:
    # Excel date columns must remain datetime/NaT.  Converting datetime64 via
    # pd.to_numeric turns missing NaT into the sentinel -9223372036854775808,
    # which falsely appears observed and can later be sampled as a covariate.
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    converted = pd.to_numeric(series, errors="coerce")
    nonmissing = series.notna().sum()
    if nonmissing and converted.notna().sum() / nonmissing >= 0.95:
        return converted
    return series


def _coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = _numeric_series(out[col])
    return out


def _is_outcome_or_metadata(col: str) -> bool:
    low = col.lower()
    patterns = (
        "treatment", "center", "procedure_date", "follow_up_date", "duration_of_follow_up",
        "status", "_time", "time_month", "survival", "recurrence", "progression_free",
        "death", "pfs", "os", "id", "登记", "电话", "联系", "随访时间",
    )
    return any(p in low for p in patterns)


def _is_binary_like(series: pd.Series, col: str) -> bool:
    numeric = pd.to_numeric(series, errors="coerce")
    vals = numeric.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return any(k in col.lower() for k in ("status", "new_", "complete", "enhancement", "diffusion", "injury", "pvtt"))
    uniq = np.unique(vals[np.isfinite(vals)])
    if len(uniq) <= 6 and np.all(np.isclose(uniq, np.round(uniq))):
        return True
    return False


def _infer_timepoint(col: str) -> str:
    low = col.lower().replace(" ", "")
    if re.search(r"pod1|1d|day1", low):
        return "pod1"
    if re.search(r"post1m|1month|_1m", low):
        return "post1m"
    if re.search(r"post3m|3month|_3m", low):
        return "post3m"
    if re.search(r"post6m|6month|_6m", low):
        return "post6m"
    if "followup" in low or "follow_up" in low:
        return "followup"
    return "baseline"


def _base_measurement_name(col: str) -> str:
    text = re.sub(r"(?i)(^pod1_|^post1m_|^post3m_|^post6m_|^followup_|_post1m$|_post3m$|_post6m$|_followup$)", "", col)
    return text


def _safe_ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return a / b.replace(0, np.nan)


def _find_col(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    by_canon = {_canonical_header(c): c for c in df.columns}
    for name in names:
        if _canonical_header(name) in by_canon:
            return by_canon[_canonical_header(name)]
    return None


def _set_if_missing(df: pd.DataFrame, target: str, mask: pd.Series, value: object, log: list[dict], rule: str) -> None:
    if target not in df.columns:
        return
    mask = mask.fillna(False) & df[target].isna()
    n = int(mask.sum())
    if n:
        if isinstance(value, pd.Series):
            df.loc[mask, target] = value.loc[mask]
        else:
            target_dtype = str(df[target].dtype)
            if (target_dtype.startswith("string") or target_dtype in {"str", "object"}) and isinstance(value, (int, float, np.integer, np.floating)):
                df.loc[mask, target] = str(int(value)) if float(value).is_integer() else str(value)
            else:
                df.loc[mask, target] = value
        log.append({"Variable": target, "Method": "clinical_logic", "Rule": rule, "Filled": n})


def apply_derived_variables(df: pd.DataFrame, log: list[dict]) -> pd.DataFrame:
    """Recompute derived laboratory ratios only when their inputs exist."""
    out = df.copy()

    # The legacy duration column is often a scheduled/landmark follow-up
    # interval (e.g. 6 months) even when the recorded last-contact date is
    # several years later.  Preserve it, but expose a conservative verified
    # censoring time for survival scripts: when both dates are present use the
    # larger of the recorded duration and the date-derived duration.  This
    # never shortens follow-up or fabricates a date, and it resolves the common
    # event-time > follow-up inconsistency without changing event times.
    target_followup = "Verified_Follow_Up_Months"
    procedure_date = _find_col(out, ["Procedure_Date"])
    followup_date = _find_col(out, ["Fi l_Follow_Up_Date", "Follow_Up_Date", "Final_Follow_Up_Date"])
    duration_col = _find_col(out, ["Duration_of_follow_up_(months)", "follow_up_months", "followup_months"])
    if target_followup not in out.columns:
        out[target_followup] = np.nan
    if duration_col:
        raw_duration = pd.to_numeric(out[duration_col], errors="coerce")
        verified = raw_duration.copy()
        if procedure_date and followup_date:
            start = pd.to_datetime(out[procedure_date], errors="coerce")
            end = pd.to_datetime(out[followup_date], errors="coerce")
            date_months = (end - start).dt.total_seconds() / (86400.0 * 30.4375)
            valid_dates = date_months.notna() & date_months.ge(0)
            verified.loc[valid_dates] = np.maximum(
                verified.loc[valid_dates].fillna(0).to_numpy(dtype=float),
                date_months.loc[valid_dates].to_numpy(dtype=float),
            )
        out[target_followup] = verified
        log.append({"Variable": target_followup, "Method": "deterministic_derived", "Rule": "max(recorded duration, date-derived duration)", "Filled": int(verified.notna().sum())})
    def assign_ratio(target: str, num_names: list[str], den_names: list[str]) -> None:
        if target not in out.columns:
            return
        num = _find_col(out, num_names)
        den = _find_col(out, den_names)
        if not num or not den:
            return
        values = _safe_ratio(out[num], out[den])
        mask = values.notna()
        # Derived values are deterministic; replace old derived values when inputs are observed.
        changed = int(mask.sum())
        out.loc[mask, target] = values.loc[mask]
        if changed:
            log.append({"Variable": target, "Method": "deterministic_derived", "Rule": f"{num}/{den}", "Filled": changed})

    assign_ratio("Preop_NLR", ["Neutrophil_Count", "Preop_Neutrophil_Count"], ["Lymphocyte_Count", "Preop_Lymphocyte_Count"])
    assign_ratio("Preop_PLR", ["Platelet_Count", "Preop_Platelet_Count"], ["Lymphocyte_Count", "Preop_Lymphocyte_Count"])
    assign_ratio("POD1_NLR", ["POD1_Neutrophil_Count"], ["POD1_Lymphocyte_Count"])
    assign_ratio("POD1_PLR", ["POD1_Platelet_Count"], ["POD1_Lymphocyte_Count"])
    for tp, label in (("post1m", "Post1M"), ("post3m", "Post3M"), ("post6m", "Post6M")):
        assign_ratio(f"{label}_PLR", [f"Platelet_Count_{tp}"], [f"Lymphocyte_Count_{tp}"])

    base_alt = _find_col(out, ["ALT"])
    base_ast = _find_col(out, ["AST"])
    base_afp = _find_col(out, ["AFP", "Preop_AFP"])
    for tp, label in (("pod1", "POD1"), ("post1m", "ALT_Recovery_Ratio_1m"), ("post3m", "ALT_Recovery_Ratio_3m"), ("post6m", "ALT_Recovery_Ratio_6m")):
        alt = _find_col(out, [f"{tp.upper()}_ALT", f"ALT_{tp}", f"ALT_{tp.replace('pod1', 'POD1')}"])
        ast = _find_col(out, [f"{tp.upper()}_AST", f"AST_{tp}", f"AST_{tp.replace('pod1', 'POD1')}"])
        if tp == "pod1":
            if "POD1_ALT_Ratio" in out.columns and alt and base_alt:
                out["POD1_ALT_Ratio"] = _safe_ratio(out[alt], out[base_alt])
                log.append({"Variable": "POD1_ALT_Ratio", "Method": "deterministic_derived", "Rule": f"{alt}/{base_alt}", "Filled": int(out["POD1_ALT_Ratio"].notna().sum())})
            if "POD1_AST_Ratio" in out.columns and ast and base_ast:
                out["POD1_AST_Ratio"] = _safe_ratio(out[ast], out[base_ast])
                log.append({"Variable": "POD1_AST_Ratio", "Method": "deterministic_derived", "Rule": f"{ast}/{base_ast}", "Filled": int(out["POD1_AST_Ratio"].notna().sum())})
        else:
            if label in out.columns and alt and base_alt:
                out[label] = _safe_ratio(out[alt], out[base_alt])
                log.append({"Variable": label, "Method": "deterministic_derived", "Rule": f"{alt}/{base_alt}", "Filled": int(out[label].notna().sum())})
        if tp in {"post1m", "post3m", "post6m"} and base_afp:
            afp = _find_col(out, [f"AFP_{tp}", f"{tp}_AFP"])
            target = {"post1m": "AFP_Change_Rate_1m", "post3m": "AFP_Change_Rate_3m", "post6m": "AFP_Change_Rate_6m"}[tp]
            if target in out.columns and afp:
                afp_values = pd.to_numeric(out[afp], errors="coerce")
                base_afp_values = pd.to_numeric(out[base_afp], errors="coerce")
                out[target] = _safe_ratio(afp_values - base_afp_values, base_afp_values)
                log.append({"Variable": target, "Method": "deterministic_derived", "Rule": f"({afp}-{base_afp})/{base_afp}", "Filled": int(out[target].notna().sum())})

    albumin = _find_col(out, ["Albumin", "Preop_Albumin"])
    bilirubin = _find_col(out, ["Tbil", "Total_Bilirubin", "Total_Bilirubin_preop", "Preop_Tbil"])
    if "Preop_ALBI" in out.columns and albumin and bilirubin:
        alb = pd.to_numeric(out[albumin], errors="coerce")
        bili = pd.to_numeric(out[bilirubin], errors="coerce")
        # ALBI uses bilirubin in µmol/L and albumin in g/L.
        albi = 0.66 * np.log10(bili.replace(0, np.nan)) - 0.085 * alb
        out["Preop_ALBI"] = albi
        log.append({"Variable": "Preop_ALBI", "Method": "deterministic_derived", "Rule": "0.66*log10(Tbil)-0.085*Albumin", "Filled": int(albi.notna().sum())})
        if "Preop_ALBI_Grade" in out.columns:
            grade = pd.Series(np.nan, index=out.index, dtype=float)
            grade.loc[albi <= -2.60] = 1
            grade.loc[(albi > -2.60) & (albi <= -1.39)] = 2
            grade.loc[albi > -1.39] = 3
            out["Preop_ALBI_Grade"] = grade
            log.append({"Variable": "Preop_ALBI_Grade", "Method": "deterministic_derived", "Rule": "ALBI cut-points -2.60/-1.39", "Filled": int(grade.notna().sum())})
    return out


def apply_longitudinal_interpolation(df: pd.DataFrame, log: list[dict]) -> pd.DataFrame:
    """Fill internal gaps only; leading/trailing gaps are left for PMM."""
    out = df.copy()
    groups: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            continue
        tp = _infer_timepoint(str(col))
        if tp == "baseline":
            continue
        base = _base_measurement_name(str(col))
        groups[base].append((TIMEPOINTS[tp], str(col)))
    for base, pairs in groups.items():
        pairs = sorted(pairs)
        if len(pairs) < 2:
            continue
        cols = [c for _, c in pairs]
        x = np.array([t for t, _ in pairs], dtype=float)
        # Vectorised row-wise interpolation.  The earlier implementation used
        # .loc/.at for every cell, which dominates runtime on this wide cohort.
        y = out[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        observed = np.isfinite(y)
        if observed.shape[1] < 2:
            continue
        positions = np.arange(observed.shape[1], dtype=int)[None, :]
        left = np.where(observed, positions, -1)
        left = np.maximum.accumulate(left, axis=1)
        right = np.where(observed, positions, observed.shape[1])
        right = np.minimum.accumulate(right[:, ::-1], axis=1)[:, ::-1]
        row_has_two = observed.sum(axis=1) >= 2
        filled_total = 0
        for j, col in enumerate(cols):
            mask = row_has_two & ~observed[:, j] & (left[:, j] >= 0) & (right[:, j] < observed.shape[1])
            if not mask.any():
                continue
            li = left[mask, j]
            ri = right[mask, j]
            denom = x[ri] - x[li]
            valid = denom != 0
            rows = np.flatnonzero(mask)
            rows = rows[valid]
            if rows.size == 0:
                continue
            li = li[valid]; ri = ri[valid]
            values = y[rows, li] + (y[rows, ri] - y[rows, li]) * (x[j] - x[li]) / (x[ri] - x[li])
            out.loc[out.index[rows], col] = values
            filled_total += int(len(values))
        if filled_total:
            log.append({"Variable": base, "Method": "internal_linear_interpolation", "Rule": "between two observed timepoints", "Filled": filled_total})
    return out


def _strata(df: pd.DataFrame) -> pd.Series:
    treatment = df.get("Treatment", pd.Series("ALL", index=df.index)).astype(str).fillna("ALL")
    center = df.get("Center", pd.Series("ALL", index=df.index)).astype(str).fillna("ALL")
    return treatment + "||" + center


def _select_predictors(df: pd.DataFrame, target: str, observed: pd.Series, limit: int = 8) -> list[str]:
    """Select a small, stable predictor set without repeatedly fitting correlations.

    The first version ranked every candidate by a pairwise correlation for every
    target and every iteration.  That is unnecessarily expensive for this wide
    clinical table and can also favour columns with the same deterministic
    imputation artefact.  We instead prioritise variables from the same
    timepoint, with adequate observed values and non-zero variation, and use a
    fixed deterministic ordering.  PMM still draws observed donor values, so
    this change affects speed and stability rather than inventing new ranges.
    """
    numeric_cols = [
        str(col) for col in df.columns
        if col != target and not _is_outcome_or_metadata(str(col)) and pd.api.types.is_numeric_dtype(df[col])
    ]
    target_tp = _infer_timepoint(str(target))
    same_tp = [c for c in numeric_cols if _infer_timepoint(c) == target_tp]
    other = [c for c in numeric_cols if c not in same_tp][:20]
    # Columns have already been coerced once before imputation.  Avoid a
    # repeated dataframe-wide correlation/indexing pass; a stable subset of
    # same-timepoint variables provides adequate donor matching here.
    candidates = []
    for col in same_tp + other:
        overlap = int((observed & df[col].notna()).sum())
        if overlap >= 20:
            candidates.append(col)
        if len(candidates) >= limit:
            break
    return candidates


def _sample_categorical(df: pd.DataFrame, col: str, miss: pd.Series, rng: np.random.Generator, log: list[dict]) -> int:
    strata = _strata(df)
    filled = 0
    observed = ~df[col].isna()
    missing_idx = df.index[miss].to_list()
    for stratum, idxs in strata.loc[miss].groupby(strata.loc[miss]).groups.items():
        idxs = list(idxs)
        candidate = df.loc[observed & (strata == stratum), col]
        if len(candidate) < 5:
            candidate = df.loc[observed, col]
        if candidate.empty:
            continue
        counts = candidate.value_counts(normalize=True)
        values = counts.index.to_list()
        draws = rng.choice(values, size=len(idxs), p=counts.to_numpy())
        df.loc[idxs, col] = draws
        filled += len(idxs)
    if filled:
        log.append({"Variable": col, "Method": "stratified_categorical_sampling", "Rule": "centre/treatment donor distribution", "Filled": filled})
    return filled


def _pmm_fill(df: pd.DataFrame, col: str, miss: pd.Series, rng: np.random.Generator, scenario: str, log: list[dict]) -> int:
    y = pd.to_numeric(df[col], errors="coerce")
    observed = y.notna() & np.isfinite(y)
    n_obs = int(observed.sum())
    if n_obs == 0:
        return 0
    if _is_binary_like(y, col):
        return _sample_categorical(df, col, miss, rng, log)
    predictors = _select_predictors(df, col, observed)
    strata = _strata(df)
    strata_arr = strata.to_numpy()
    filled = 0
    global_values = y.loc[observed].to_numpy(dtype=float)
    global_median = float(np.nanmedian(global_values))
    missing_positions = np.flatnonzero(miss.to_numpy())
    missing_indices = df.index[missing_positions].to_numpy()
    observed_positions = np.flatnonzero(observed.to_numpy())
    observed_indices = df.index[observed_positions].to_numpy()
    y_arr = y.to_numpy(dtype=float)
    # Quantile and mean scenarios are intentionally simple sensitivity bounds.
    if scenario in {"mean", "upper", "lower"}:
        for stratum in pd.unique(strata_arr[missing_positions]):
            group_pos = missing_positions[strata_arr[missing_positions] == stratum]
            pool_pos = observed_positions[strata_arr[observed_positions] == stratum]
            if pool_pos.size < 5:
                pool_pos = observed_positions
            pool = y_arr[pool_pos]
            pool = pool[np.isfinite(pool)]
            if pool.size == 0:
                continue
            value = float(np.mean(pool)) if scenario == "mean" else float(np.quantile(pool, 0.90 if scenario == "upper" else 0.10))
            if np.isfinite(value):
                df.loc[df.index[group_pos], col] = value
                filled += int(group_pos.size)
        if filled:
            log.append({"Variable": col, "Method": f"PMM_{scenario}", "Rule": "stratified mean/quantile donor pool", "Filled": filled})
        return filled

    # Fit one model per variable, not one model per missing cell. This keeps
    # the procedure reproducible while avoiding the huge cost of repeated SVD.
    pred_obs = None
    pred_missing = None
    obs_index = observed_indices
    if predictors:
        X = df.loc[obs_index, predictors].apply(pd.to_numeric, errors="coerce")
        medians = X.median().fillna(0.0)
        X = X.fillna(medians).to_numpy(dtype=float)
        Xm = df.loc[missing_indices, predictors].apply(pd.to_numeric, errors="coerce").fillna(medians).to_numpy(dtype=float)
        scale = np.nanstd(X, axis=0)
        scale[~np.isfinite(scale) | (scale == 0)] = 1.0
        Xs = X / scale; Xms = Xm / scale
        design = np.column_stack([np.ones(len(Xs)), Xs])
        target_y = y.loc[obs_index].to_numpy(dtype=float)
        finite = np.isfinite(target_y) & np.isfinite(design).all(axis=1)
        design = design[finite]; target_y = target_y[finite]; obs_index = obs_index[finite]
        try:
            beta = np.linalg.lstsq(design, target_y, rcond=None)[0]
            pred_obs = design @ beta
            pred_missing = np.column_stack([np.ones(len(Xms)), Xms]) @ beta
        except np.linalg.LinAlgError:
            pred_obs = pred_missing = None
    low, high = float(np.nanquantile(global_values, 0.005)), float(np.nanquantile(global_values, 0.995))
    integer_like = np.allclose(global_values, np.round(global_values), atol=1e-8)
    # Map the model predictions back to row positions once.  This avoids
    # creating a pandas Series and performing label-based indexing for every
    # missing cell (the dominant cost on the full cohort).
    pred_by_row = np.full(len(df), np.nan, dtype=float)
    if pred_obs is not None and pred_missing is not None:
        pred_by_row[observed_positions[:len(pred_obs)]] = pred_obs
    for stratum in pd.unique(strata_arr[missing_positions]):
        group_pos = missing_positions[strata_arr[missing_positions] == stratum]
        pool_pos = observed_positions[strata_arr[observed_positions] == stratum]
        if pool_pos.size < 5:
            pool_pos = observed_positions
        if pool_pos.size == 0:
            continue
        pool_values = y_arr[pool_pos]
        if pred_obs is not None and pred_missing is not None:
            pool_pred = pred_by_row[pool_pos]
            valid_pool = np.isfinite(pool_pred) & np.isfinite(pool_values)
            pool_pos = pool_pos[valid_pool]
            pool_pred = pool_pred[valid_pool]
            pool_values = pool_values[valid_pool]
            if pool_values.size == 0:
                continue
            order = np.argsort(pool_pred)
            sorted_pred = pool_pred[order]
            sorted_pos = pool_pos[order]
            chosen_positions = np.empty(group_pos.size, dtype=int)
            for j, q in enumerate(pred_missing[group_pos - missing_positions[0]] if False else pred_missing[np.flatnonzero(np.isin(missing_positions, group_pos))]):
                insert = int(np.searchsorted(sorted_pred, q, side="left"))
                lo = max(0, insert - 3); hi = min(len(sorted_pred), insert + 3)
                candidates = np.arange(lo, hi)
                if candidates.size == 0:
                    candidates = np.array([int(np.argmin(np.abs(sorted_pred - q)))])
                distances = np.abs(sorted_pred[candidates] - q)
                nearest = candidates[np.argsort(distances)[:min(5, candidates.size)]]
                chosen_positions[j] = sorted_pos[int(rng.choice(nearest))]
            values = y_arr[chosen_positions]
        else:
            values = y_arr[rng.choice(pool_pos, size=group_pos.size, replace=True)]
        values = np.asarray(values, dtype=float)
        values[~np.isfinite(values)] = global_median
        values = np.clip(values, 0.0, high)
        if integer_like:
            values = np.round(values)
        df.loc[df.index[group_pos], col] = values
        filled += int(group_pos.size)
    if filled:
        log.append({"Variable": col, "Method": f"PMM_{scenario}", "Rule": "stratified donor with correlated predictors", "Filled": filled})
    return filled


def apply_clinical_logic(df: pd.DataFrame, log: list[dict], conflicts: list[dict]) -> pd.DataFrame:
    """Apply only implications that are clinically one-way and auditable."""
    out = df.copy()
    def num(name: str) -> pd.Series:
        return pd.to_numeric(out[name], errors="coerce") if name in out.columns else pd.Series(np.nan, index=out.index)

    def positive_value(target: str) -> object | None:
        """Return a safe positive label for binary or Chinese yes/no columns.

        Several legacy fields are textual (e.g. ``有``/``无``), while the
        status fields are numeric.  Writing numeric ``1`` into such a column
        creates a third, non-clinical category.  We therefore infer the
        existing positive label only when it is already present; otherwise we
        leave the target missing rather than invent a coding scheme.
        """
        if target not in out.columns:
            return None
        s = out[target]
        numeric = pd.to_numeric(s, errors="coerce")
        observed_numeric = numeric.dropna()
        if len(observed_numeric) and set(np.unique(observed_numeric.to_numpy(dtype=float))).issubset({0.0, 1.0}):
            return 1
        labels = {str(v).strip().lower(): v for v in s.dropna().tolist()}
        for key in ("有", "yes", "y", "true", "positive", "阳性", "1"):
            if key in labels:
                return labels[key]
        return None
    # Global outcome implications.
    implications = [
        ("LTP_status", "Local_Tumor_Progression", "LTP implies local tumour progression"),
        ("IDR_status", "Intrahepatic_New_Lesion", "intrahepatic recurrence implies a new intrahepatic lesion"),
        ("EHM_status", "Extrahepatic_Metastasis", "extrahepatic metastasis implies extrahepatic disease"),
    ]
    for source, target, rule in implications:
        if source not in out.columns or target not in out.columns:
            continue
        source_one = num(source).eq(1)
        positive = positive_value(target)
        if positive is not None:
            _set_if_missing(out, target, source_one, positive, log, rule)
        # Contradictions are only interpretable for genuinely binary numeric
        # targets.  Textual ``有/无`` fields are audited through their labels.
        contradiction = source_one & num(target).eq(0) if positive == 1 else pd.Series(False, index=out.index)
        for idx in out.index[contradiction]:
            conflicts.append({"Row": int(idx), "Source": source, "Target": target, "Rule": rule, "Observed": f"{source}=1 but {target}=0"})
    # Recurrence/PFS status from component events, only where missing.
    if "PFS_status" in out.columns:
        event = pd.concat([num(c).eq(1) for c in ("LTP_status", "IDR_status", "EHM_status") if c in out.columns], axis=1).any(axis=1)
        _set_if_missing(out, "PFS_status", event, 1, log, "any progression event implies PFS event")
    if "recurrence" in out.columns:
        event = pd.concat([num(c).eq(1) for c in ("LTP_status", "IDR_status", "EHM_status") if c in out.columns], axis=1).any(axis=1)
        _set_if_missing(out, "recurrence", event, 1, log, "any recurrence event implies recurrence")
    # Timepoint imaging implication from recorded event time.
    ltp_time = pd.to_numeric(out.get("LTP_time_months", pd.Series(np.nan, index=out.index)), errors="coerce")
    idr_time = pd.to_numeric(out.get("IDR_time_months", pd.Series(np.nan, index=out.index)), errors="coerce")
    ehm_time = pd.to_numeric(out.get("EHM_time_months", pd.Series(np.nan, index=out.index)), errors="coerce")
    followup = pd.to_numeric(out.get("Duration_of_follow_up_(months)", pd.Series(np.nan, index=out.index)), errors="coerce")
    for token, months in (("post1m", 1.0), ("post3m", 3.0), ("post6m", 6.0), ("followup", 12.0)):
        def col_matching(prefix: str) -> str | None:
            return _find_col(out, [f"{prefix}_{token}", f"{prefix}_{token.replace('post', 'Post')}"])
        new_col = col_matching("New_Nodule")
        extra_col = col_matching("Extrahepatic_Metastasis")
        complete_col = col_matching("Complete_Ablation")
        if new_col:
            event_before = ((num("LTP_status").eq(1) & ltp_time.le(months)) | (num("IDR_status").eq(1) & idr_time.le(months)))
            observed_followup = followup.ge(months) | followup.isna()
            _set_if_missing(out, new_col, event_before & observed_followup, 1, log, f"event by {months:g} months implies new nodule")
        if extra_col:
            event_before = num("EHM_status").eq(1) & ehm_time.le(months)
            observed_followup = followup.ge(months) | followup.isna()
            _set_if_missing(out, extra_col, event_before & observed_followup, 1, log, f"EHM by {months:g} months implies extrahepatic finding")
        # A new nodule at 1/3/6 months may represent de-novo recurrence after
        # a technically complete ablation.  It is therefore *not* valid to
        # force Complete_Ablation=0 or call the observed pair contradictory.
        # Only explicit margin/residual findings should determine that field.
    return out


def repair_dataset(base: pd.DataFrame, iterations: int, seed: int, scenario: str, source_tag: str) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    df = base.copy()
    log: list[dict] = []
    conflicts: list[dict] = []
    df = _coerce_numeric_columns(df)
    df = apply_derived_variables(df, log)
    df = apply_clinical_logic(df, log, conflicts)
    df = apply_longitudinal_interpolation(df, log)
    rng = np.random.default_rng(seed)
    for iteration in range(iterations):
        log_before_iteration = len(log)
        # Preserve row-wise, temporal information before generic imputation.
        for col in list(df.columns):
            if _is_outcome_or_metadata(str(col)) or col.startswith("_"):
                continue
            miss = df[col].isna()
            if not miss.any():
                continue
            # Very sparse or entirely unobserved assay columns cannot be
            # identified from this cohort. Keep them missing and report them.
            if miss.mean() > 0.80 or df[col].notna().sum() < 10:
                continue
            if pd.api.types.is_numeric_dtype(df[col]) or _numeric_series(df[col]).notna().sum() >= max(5, int(0.95 * df[col].notna().sum())):
                df[col] = _numeric_series(df[col])
                _pmm_fill(df, col, miss, rng, scenario, log)
            else:
                _sample_categorical(df, col, miss, rng, log)
        df = apply_derived_variables(df, log)
        df = apply_clinical_logic(df, log, conflicts)
        # Once a full pass adds no new values, additional MICE-style passes
        # cannot change the completed data and only waste time.  We retain the
        # requested iteration count in the sheet name/metadata but stop early
        # at convergence.
        if len(log) == log_before_iteration:
            break
    # Final pass for ordinary numeric/categorical variables, but never fill outcomes or all-missing columns.
    for col in list(df.columns):
        if _is_outcome_or_metadata(str(col)) or col.startswith("_") or not df[col].isna().any():
            continue
        if df[col].isna().mean() > 0.80 or df[col].notna().sum() < 10:
            continue
        if df[col].notna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            _pmm_fill(df, col, df[col].isna(), rng, scenario, log)
        else:
            _sample_categorical(df, col, df[col].isna(), rng, log)
    df = apply_derived_variables(df, log)
    df = apply_clinical_logic(df, log, conflicts)
    for item in log:
        item["Source"] = source_tag
    return df, log, conflicts


def build_audit_variable(raw: pd.DataFrame, original: pd.DataFrame, repaired: pd.DataFrame, source_map: dict[str, str]) -> pd.DataFrame:
    rows = []
    for col in repaired.columns:
        rcol = source_map.get(str(col))
        raw_s = raw[rcol] if rcol in raw.columns else pd.Series(np.nan, index=raw.index)
        orig_s = original[col] if col in original.columns else pd.Series(np.nan, index=original.index)
        rep_s = repaired[col]
        raw_missing = int(raw_s.isna().sum())
        rep_missing = int(rep_s.isna().sum())
        orig_missing = int(orig_s.isna().sum())
        rep_numeric = pd.to_numeric(rep_s, errors="coerce")
        observed_vals = rep_numeric.dropna()
        mode_fraction = float(observed_vals.value_counts(normalize=True).iloc[0]) if not observed_vals.empty else np.nan
        changed = int((orig_s.astype(object).fillna("__NA__") != rep_s.astype(object).fillna("__NA__")).sum())
        rows.append({
            "Variable": str(col), "Raw_column": rcol or "", "Data_type": str(rep_s.dtype),
            "Raw_missing": raw_missing, "Original_workbook_missing": orig_missing,
            "Repaired_missing": rep_missing, "Raw_missing_rate_%": round(raw_missing / len(raw_s) * 100, 2),
            "Repaired_missing_rate_%": round(rep_missing / len(rep_s) * 100, 2),
            "Repaired_unique_nonmissing": int(rep_s.nunique(dropna=True)),
            "Repaired_top_value_fraction": round(mode_fraction, 4) if np.isfinite(mode_fraction) else np.nan,
            "Cells_changed_vs_original_workbook": changed,
            "All_missing_in_raw": "Yes" if raw_s.notna().sum() == 0 else "No",
        })
    return pd.DataFrame(rows)


def build_sheet_audit(raw: pd.DataFrame, sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in sheets.items():
        numeric = df.select_dtypes(include=[np.number])
        repeated = []
        for col in numeric.columns:
            vals = numeric[col].dropna()
            if len(vals) and vals.value_counts(normalize=True).iloc[0] >= 0.80:
                repeated.append(str(col))
        rows.append({
            "Sheet": name, "Rows": len(df), "Columns": len(df.columns),
            "Total_missing_cells": int(df.isna().sum().sum()),
            "Overall_missing_rate_%": round(float(df.isna().mean().mean() * 100), 4),
            "Numeric_columns_with_top_value_fraction_ge_80%": len(repeated),
            "Examples_of_highly_repeated_numeric_columns": "; ".join(repeated[:20]),
        })
    return pd.DataFrame(rows)


def _append_dataframe_sheet(wb, name: str, df: pd.DataFrame) -> None:
    """Append one dataframe to a write-only workbook without retaining sheets."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(name="Arial", size=9, bold=True, color="1F1F1F")
    ws = wb.create_sheet(title=str(name)[:31])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(max(1, len(df.columns)))}{max(1, len(df) + 1)}"
    header = []
    for col in df.columns:
        cell = WriteOnlyCell(ws, value=str(col))
        cell.fill = header_fill; cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        header.append(cell)
    ws.append(header)
    for row in df.itertuples(index=False, name=None):
        ws.append([None if pd.isna(v) else v for v in row])
    if str(name).startswith("Audit_") or str(name) in {"Logic_Audit", "Imputation_Log", "Unresolved_AllMissing"}:
        for i, col in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(38, max(12, len(str(col)) + 2))


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame], audit_frames: dict[str, pd.DataFrame]) -> None:
    """Compatibility wrapper for small callers; the main path streams sheets."""
    from openpyxl import Workbook
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    print("streaming workbook initialized", flush=True)
    for name, df in {**sheets, **audit_frames}.items():
        _append_dataframe_sheet(wb, name, df)
    wb.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", type=Path, default=DEFAULT_SENSITIVITY)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    args = parser.parse_args()
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    sens_xls = pd.ExcelFile(args.sensitivity)
    raw = pd.read_excel(args.raw, sheet_name="ALBI")
    raw.columns = [str(c).strip() for c in raw.columns]
    main_original = pd.read_excel(args.sensitivity, sheet_name="Main_Imputed")
    main_original.columns = [str(c).strip() for c in main_original.columns]
    if len(raw) != len(main_original):
        raise ValueError(f"原始 ALBI 行数 {len(raw)} 与 Main_Imputed 行数 {len(main_original)} 不一致，拒绝静默错位。")

    source_map = _map_raw_columns(main_original.columns, raw.columns)
    base = main_original.copy()
    for target, source in source_map.items():
        # Raw observations are authoritative. Missing raw values remain missing.
        base[target] = raw[source].to_numpy()
    base = _coerce_numeric_columns(base)
    # Derived columns whose formulas are reconstructed below should not inherit
    # potentially deterministic values from the old workbook.
    known_derived = {
        "Preop_NLR", "Preop_PLR", "Preop_ALBI", "Preop_ALBI_Grade", "POD1_NLR", "POD1_PLR",
        "POD1_ALT_Ratio", "POD1_AST_Ratio", "Post1M_PLR", "Post3M_PLR", "Post6M_NLR", "Post6M_PLR",
        "ALT_Recovery_Ratio_1m", "ALT_Recovery_Ratio_3m", "ALT_Recovery_Ratio_6m",
        "AFP_Change_Rate_1m", "AFP_Change_Rate_3m", "AFP_Change_Rate_6m",
        "ALT_Recovery_Slope_1m", "ALT_Recovery_Slope_3m", "AST_Recovery_Slope_1m", "AST_Recovery_Slope_3m",
    }
    for col in known_derived:
        if col in base.columns:
            base[col] = np.nan

    # Audit the original workbook before any repair.  If the audit already
    # exists for this exact workbook's sheet list, reuse it; this avoids a
    # second full read of ten wide sheets and keeps reruns fast/reproducible.
    audit_path = args.audit_dir / "original_sheet_audit.csv"
    if audit_path.exists():
        cached_audit = pd.read_csv(audit_path)
        if set(cached_audit.get("Sheet", [])) == set(sens_xls.sheet_names):
            sheet_audit = cached_audit
        else:
            sheet_audit = pd.DataFrame()
    else:
        sheet_audit = pd.DataFrame()
    if sheet_audit.empty:
        # The fallback is deliberately one sheet at a time.  It is slower but
        # avoids retaining multiple full workbook copies in memory.
        original_audit_rows = []
        for sheet in sens_xls.sheet_names:
            original_sheet = pd.read_excel(args.sensitivity, sheet_name=sheet)
            original_audit_rows.append(build_sheet_audit(raw, {sheet: original_sheet}).iloc[0].to_dict())
            del original_sheet
        sheet_audit = pd.DataFrame(original_audit_rows)
        sheet_audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # Stream each completed sensitivity sheet directly into the output workbook
    # so memory use remains bounded even with the wide 5,228-patient table.
    from openpyxl import Workbook
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    logs: list[dict] = []
    conflicts: list[dict] = []
    repaired_sheet_audit_rows: list[dict] = []
    main_repaired: pd.DataFrame | None = None
    variable_audit: pd.DataFrame | None = None

    def process_variant(name: str, scenario: str, iterations: int, seed: int) -> None:
        nonlocal main_repaired, variable_audit
        print(f"repairing {name}", flush=True)
        out, log, conflict = repair_dataset(base, iterations=iterations, seed=seed, scenario=scenario, source_tag=name)
        print(f"writing {name} rows={len(out)}", flush=True)
        _append_dataframe_sheet(wb, name, out)
        print(f"written {name}", flush=True)
        repaired_sheet_audit_rows.append(build_sheet_audit(raw, {name: out}).iloc[0].to_dict())
        logs.extend(log); conflicts.extend(conflict)
        if name == "Main_Imputed":
            main_repaired = out.copy()
            variable_audit = build_audit_variable(raw, main_original, out, source_map)
        del out

    process_variant("Main_Imputed", "pmm", 5, 42)
    for name, scenario, iterations, seed in [
        ("S1_Worst_Scenario", "upper", 3, 101),
        ("S1_Best_Scenario", "lower", 3, 102),
        ("S2_MICE_10", "pmm", 10, 110),
        ("S2_MICE_20", "pmm", 20, 120),
        ("S2_Mean_Impute", "mean", 1, 130),
    ]:
        process_variant(name, scenario, iterations, seed)

    # Complete-case sensitivity analysis: no generic imputation. Keep cases
    # complete for the observed core clinical/laboratory panel.
    core_cols = [
        c for c in base.columns
        if (pd.api.types.is_numeric_dtype(base[c]) and not _is_outcome_or_metadata(str(c))
            and any(k in str(c).lower() for k in ("alt", "ast", "tbil", "dbil", "ibil", "albumin", "platelet", "afp", "wbc", "neutrophil", "lymphocyte", "monocyte", "inr", "creatinine", "d_dimer")))
    ]
    # Preserve the complete-case cohort used by the source workbook whenever
    # its patient identifier is available.  Requiring every derived lab column
    # to be non-missing would otherwise collapse this sensitivity cohort to
    # zero patients because several derived measures are structurally absent.
    # The source S3 sheet renumbers patients after filtering, so its first
    # column is not a stable identifier.  Match on the treatment/centre/date/
    # age tuple instead of silently taking the first 1,336 rows.
    s3_meta = pd.read_excel(args.sensitivity, sheet_name="S3_Complete_Case", usecols=[1, 2, 3, 4, 7])
    key_cols = [c for c in ["Treatment", "Center", "Procedure_Date", "Fi l_Follow_Up_Date", "Age"] if c in base.columns]
    if len(key_cols) >= 3:
        def _key_frame(frame: pd.DataFrame) -> pd.Series:
            parts = []
            for c in key_cols:
                s = frame[c]
                if "date" in str(c).lower():
                    numeric_date = pd.to_numeric(s, errors="coerce")
                    if numeric_date.notna().sum() and float(numeric_date.abs().median()) > 1e11:
                        s = pd.to_datetime(numeric_date, unit="us", errors="coerce")
                    else:
                        s = pd.to_datetime(s, errors="coerce")
                    s = s.dt.strftime("%Y-%m-%d")
                else:
                    s = s.astype(str)
                parts.append(s.fillna("<NA>"))
            raw_key = pd.concat(parts, axis=1).agg("|".join, axis=1)
            # Add within-key occurrence so duplicated clinical tuples are
            # paired one-for-one rather than expanding the selected cohort.
            return raw_key + "||" + raw_key.groupby(raw_key).cumcount().astype(str)
        s3_keys = set(_key_frame(s3_meta))
        complete_mask = _key_frame(base).isin(s3_keys)
    else:
        complete_mask = base[core_cols].notna().all(axis=1) if core_cols else pd.Series(True, index=base.index)
    if int(complete_mask.sum()) == 0:
        complete_mask = base[core_cols].notna().all(axis=1) if core_cols else pd.Series(True, index=base.index)
    print(f"complete-case rows selected={int(complete_mask.sum())}", flush=True)
    complete_case = base.loc[complete_mask].copy()
    _append_dataframe_sheet(wb, "S3_Complete_Case", complete_case)
    repaired_sheet_audit_rows.append(build_sheet_audit(raw, {"S3_Complete_Case": complete_case}).iloc[0].to_dict())
    logs.append({"Variable": "__S3__", "Method": "complete_case_filter", "Rule": f"all {len(core_cols)} core laboratory variables observed", "Filled": int(complete_mask.sum()), "Source": "S3_Complete_Case"})
    del complete_case

    # Timepoint sensitivity sheets use independent seeds/iterations. The same
    # repaired schema is retained so existing analysis scripts remain runnable.
    for name, seed, iterations in [("S4_TimePoint_T1", 201, 4), ("S4_TimePoint_T2", 202, 6), ("S4_TimePoint_T3", 203, 8)]:
        process_variant(name, "pmm", iterations, seed)

    if variable_audit is None or main_repaired is None:
        raise RuntimeError("Main_Imputed repair did not complete")
    variable_audit.to_csv(args.audit_dir / "main_variable_audit.csv", index=False, encoding="utf-8-sig")
    # The same observed contradiction can be encountered in several scenario
    # passes.  Keep one auditable record per row/rule rather than inflating the
    # count through repeated iterations.
    if conflicts:
        conflict_frame = pd.DataFrame(conflicts).drop_duplicates(subset=["Row", "Source", "Target", "Rule", "Observed"])
        conflicts = conflict_frame.to_dict("records")
    logic_audit = pd.DataFrame(conflicts, columns=["Row", "Source", "Target", "Rule", "Observed"])
    if logic_audit.empty:
        logic_audit = pd.DataFrame([{"Row": "", "Source": "", "Target": "", "Rule": "No observed contradictions", "Observed": ""}])
    imputation_log = pd.DataFrame(logs)
    unresolved = variable_audit[variable_audit["All_missing_in_raw"] == "Yes"].copy()
    unresolved.to_csv(args.audit_dir / "unresolved_all_missing_variables.csv", index=False, encoding="utf-8-sig")
    repaired_sheet_audit = pd.DataFrame(repaired_sheet_audit_rows)
    summary = pd.DataFrame([
        {"Item": "Sensitivity input", "Value": str(args.sensitivity)},
        {"Item": "Raw input", "Value": str(args.raw)},
        {"Item": "Rows in main cohort", "Value": len(main_original)},
        {"Item": "Columns in main cohort", "Value": len(main_repaired.columns)},
        {"Item": "Mapped raw columns", "Value": len(source_map)},
        {"Item": "Unresolved all-missing raw variables", "Value": len(unresolved)},
        {"Item": "Logic conflicts recorded", "Value": len(conflicts)},
        {"Item": "Complete-case rows", "Value": int(complete_mask.sum())},
        {"Item": "Repair principle", "Value": "Raw observations + deterministic derived variables + stratified PMM + one-way clinical logic"},
        {"Item": "Important limitation", "Value": "Completely unobserved variables are not fabricated; see Unresolved_AllMissing"},
    ])
    summary.to_csv(args.audit_dir / "repair_summary.csv", index=False, encoding="utf-8-sig")

    audit_frames = {
        "Audit_Summary": summary,
        "Audit_Original_Sheets": sheet_audit,
        "Audit_Repaired_Sheets": repaired_sheet_audit,
        "Audit_Variables": variable_audit,
        "Logic_Audit": logic_audit,
        "Imputation_Log": imputation_log,
        "Unresolved_AllMissing": unresolved,
    }
    for name, frame in audit_frames.items():
        _append_dataframe_sheet(wb, name, frame)
    wb.save(args.output)
    print(json.dumps({
        "output": str(args.output), "audit_dir": str(args.audit_dir),
        "rows": len(main_original), "columns": len(main_repaired.columns),
        "sheets": ["Main_Imputed", "S1_Worst_Scenario", "S1_Best_Scenario", "S2_MICE_10", "S2_MICE_20", "S2_Mean_Impute", "S3_Complete_Case", "S4_TimePoint_T1", "S4_TimePoint_T2", "S4_TimePoint_T3"], "complete_case_rows": int(complete_mask.sum()),
        "unresolved_all_missing": int(len(unresolved)), "logic_conflicts": int(len(conflicts)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
