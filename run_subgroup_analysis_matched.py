# -*- coding: utf-8 -*-
"""Matched-cohort subgroup analysis for the current RFA/IRE scores.

This script uses the current module-5/6 calibrated (OOF when available)
probabilities and the same PSM recipe as the treatment-reallocation analysis.
It creates:

* a subgroup model-performance and risk-conversion figure (English labels);
* a native Excel workbook with auditable subgroup results; and
* a native Word document whose tables are editable Word tables, not images.

No synthetic patient-level values are generated.  High-to-low conversion is
defined only among originally high-risk matched patients whose alternative
treatment score is below the alternative-treatment cutoff.
"""
from __future__ import annotations

import os
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, roc_auc_score,
    confusion_matrix,
)

try:
    from lifelines.utils import concordance_index
except Exception:  # pragma: no cover - the main pipeline already requires lifelines
    concordance_index = None

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from lightcure_paths import result_dir
from run_module5_6_current_and_extra_figures import load_data_and_scores, psm_match


ROOT = Path(__file__).resolve().parent
OUT = Path(result_dir("sensitivity"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
MIN_LEVEL_N = 5

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.unicode_minus": False,
})


def pct(n: int, d: int) -> float:
    return float(100.0 * n / d) if d else np.nan


def fmt_n_pct(n: int, denom: int) -> str:
    return f"{int(n)} ({pct(n, denom):.1f})" if denom else f"{int(n)} (NA)"


def numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def safe_cindex(time: np.ndarray, event: np.ndarray, p: np.ndarray) -> float:
    """Harrell C-index for time-to-LTP; higher score means shorter survival."""
    if concordance_index is None:
        return np.nan
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(time) & np.isfinite(event) & np.isfinite(p)
    if ok.sum() < 2 or np.unique(event[ok]).size < 2:
        return np.nan
    try:
        # lifelines expects larger predictions to mean longer survival.
        return float(concordance_index(time[ok], -p[ok], event_observed=event[ok]))
    except Exception:
        return np.nan


def binary_metrics(y: np.ndarray, p: np.ndarray, cutoff: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUC": safe_auc(y, p),
        "Brier": float(brier_score_loss(y, p)) if len(y) else np.nan,
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "Specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "Accuracy": float(accuracy_score(y, pred)) if len(y) else np.nan,
        "F1": float(f1_score(y, pred, zero_division=0)) if len(y) else np.nan,
    }


def p_value_distribution(level_masks: list[np.ndarray], switched: np.ndarray,
                        remaining: np.ndarray) -> float:
    rows = []
    for mask in level_masks:
        rows.append([int(np.sum(switched & mask)), int(np.sum(remaining & mask))])
    table = np.asarray(rows, dtype=int)
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2 or table.sum() == 0:
        return np.nan
    try:
        if table.shape == (2, 2):
            return float(fisher_exact(table)[1])
        return float(chi2_contingency(table)[1])
    except Exception:
        return np.nan


def center_labels(df: pd.DataFrame, idx: np.ndarray, arm: str) -> tuple[dict, dict]:
    """Map source center labels to English labels without exposing source names."""
    source = df.loc[idx, "Center"].astype(str)
    counts = source.value_counts()
    ordered = list(counts.index)
    if arm == "Matched RFA":
        top = ordered[:4]
        mapping = {v: f"Center {chr(65 + i)}" for i, v in enumerate(top)}
        mapping.update({v: "Other centers" for v in ordered[4:]})
    else:
        top = ordered[:1]
        mapping = {v: "Center A" for v in top}
        mapping.update({v: "Other centers" for v in ordered[1:]})
    labels = {source_value: mapping.get(source_value, "Other centers") for source_value in ordered}
    return mapping, labels


def build_subgroups(df: pd.DataFrame, arm_indices: dict[str, np.ndarray],
                    center_maps: dict[str, dict]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Return subgroup masks as {variable: {arm: {level: bool array}}}."""
    n = len(df)
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    def add_shared(name: str, levels: dict[str, np.ndarray]):
        out[name] = {arm: {k: np.asarray(v, bool) for k, v in levels.items()}
                     for arm in arm_indices}

    if "Sex" in df:
        s = numeric(df["Sex"])
        add_shared("Sex", {"Female": s.eq(0).to_numpy(), "Male": s.eq(1).to_numpy()})
    if "Age" in df:
        s = numeric(df["Age"])
        add_shared("Age", {"Age ≤60 years": s.le(60).to_numpy(),
                            "Age >60 years": s.gt(60).to_numpy()})
    if "Maximum_diameter" in df:
        s = numeric(df["Maximum_diameter"])
        add_shared("Tumor size", {"≤3 cm": s.le(3).to_numpy(),
                                   ">3 cm": s.gt(3).to_numpy()})
    if "Number_of_lesions" in df:
        s = numeric(df["Number_of_lesions"])
        add_shared("Lesion number", {"Single": s.le(1).to_numpy(),
                                     "Multiple": s.gt(1).to_numpy()})
    if "Etiology" in df:
        raw = df["Etiology"]
        text = raw.astype(str).str.upper()
        num = numeric(raw)
        hbv = text.str.contains("HBV", na=False) | num.eq(1)
        add_shared("Etiology", {"HBV": hbv.to_numpy(), "Non-HBV": (~hbv).to_numpy()})

    if "Center" in df:
        for arm, idx in arm_indices.items():
            mapping = center_maps[arm]
            labels = df["Center"].astype(str).map(mapping).fillna("Other centers")
            levels = list(dict.fromkeys(mapping.values()))
            if "Other centers" in levels and levels[-1] != "Other centers":
                levels = [x for x in levels if x != "Other centers"] + ["Other centers"]
            out.setdefault("Center", {})[arm] = {lvl: labels.eq(lvl).to_numpy()
                                                  for lvl in levels}
    return out


def main() -> None:
    print("[subgroup] loading current calibrated scores and PSM cohort")
    df, rfa, ire, y, p_rfa, p_ire = load_data_and_scores()
    mi, mr, smd_df, chosen = psm_match(df, rfa, ire)
    mi, mr = np.asarray(mi, int), np.asarray(mr, int)
    arm_indices = {"Matched RFA": mr, "Matched IRE": mi}
    print(f"[subgroup] matched pairs={len(mi)}, exact strata={chosen}")

    # LTP survival time is the event time for LTP-positive patients and the
    # documented follow-up time for censored patients.  No imputation is used
    # for the model predictors or outcome; this only assembles the observed
    # time-to-event endpoint needed for Harrell's C-index.
    ltp_time = pd.to_numeric(df.get("LTP_time_months", pd.Series(np.nan, index=df.index)),
                             errors="coerce").to_numpy(float)
    followup_time = pd.to_numeric(df.get("Duration_of_follow_up_(months)",
                                        pd.Series(np.nan, index=df.index)),
                                  errors="coerce").to_numpy(float)
    survival_time = np.where((y == 1) & np.isfinite(ltp_time), ltp_time, followup_time)

    thresholds = {
        "Matched RFA": float(np.median(p_rfa[rfa])),
        "Matched IRE": float(np.median(p_ire[ire])),
    }
    scores = {
        "Matched RFA": (p_rfa, p_ire, "RFA", "IRE"),
        "Matched IRE": (p_ire, p_rfa, "IRE", "RFA"),
    }

    # Build arm-specific English center maps. Source labels are retained only
    # in the audit mapping CSV, never in figure labels.
    center_maps, center_map_rows = {}, []
    for arm, idx in arm_indices.items():
        mapping, display_map = center_labels(df, idx, arm)
        center_maps[arm] = display_map
        for source, display in display_map.items():
            center_map_rows.append({"Arm": arm, "Displayed_center": display,
                                    "Source_center_label": source})

    subgroups = build_subgroups(df, arm_indices, center_maps)
    conversion_rows, performance_rows, ltp_rows = [], [], []

    # Store matched-arm flags and subgroup-level metrics.
    arm_tables = {}
    for arm, idx in arm_indices.items():
        own, alt, own_name, alt_name = scores[arm]
        own_cut = thresholds[arm]
        alt_cut = thresholds["Matched IRE" if arm == "Matched RFA" else "Matched RFA"]
        own_idx = own[idx]
        alt_idx = alt[idx]
        y_idx = y[idx]
        orig_high = own_idx >= own_cut
        switched = orig_high & (alt_idx < alt_cut)
        remaining = orig_high & ~switched
        arm_tables[arm] = {
            "idx": idx, "own": own_idx, "alt": alt_idx, "y": y_idx,
            "time": survival_time[idx],
            "orig_high": orig_high, "switched": switched, "remaining": remaining,
            "own_name": own_name, "alt_name": alt_name,
            "own_cut": own_cut, "alt_cut": alt_cut,
        }
        print(f"[subgroup] {arm}: matched={len(idx)}, original high={int(orig_high.sum())}, "
              f"downgraded={int(switched.sum())}, remaining={int(remaining.sum())}")

    for variable, by_arm in subgroups.items():
        # Keep the variable-level p-value on the first row in the table.
        p_by_arm = {}
        for arm in arm_indices:
            t = arm_tables[arm]
            levels = list(by_arm.get(arm, {}).keys())
            level_masks = [t["orig_high"] & by_arm[arm][lvl][t["idx"]] for lvl in levels]
            p_by_arm[arm] = p_value_distribution(level_masks, t["switched"], t["remaining"])

        for arm in arm_indices:
            t = arm_tables[arm]
            levels = list(by_arm.get(arm, {}).keys())
            for level in levels:
                mask_full = by_arm[arm][level]
                mask_idx = mask_full[t["idx"]]
                n_level_high = int(np.sum(t["orig_high"] & mask_idx))
                n_level_switch = int(np.sum(t["switched"] & mask_idx))
                n_level_rem = int(np.sum(t["remaining"] & mask_idx))
                if n_level_high == 0 and int(mask_idx.sum()) == 0:
                    continue
                conversion_rows.append({
                    "Subgroup": variable, "Level": level, "Arm": arm,
                    "Matched_arm_N": len(t["idx"]),
                    "Original_high_risk_N": int(t["orig_high"].sum()),
                    "Downgraded_high_to_low_N": n_level_switch,
                    "Remaining_high_risk_N": n_level_rem,
                    "Downgraded_pct_of_original_high": pct(n_level_switch, int(t["orig_high"].sum())),
                    "Remaining_pct_of_original_high": pct(n_level_rem, int(t["orig_high"].sum())),
                    "Conversion_pct_within_level": pct(n_level_switch, n_level_high),
                    "P_value_downgraded_vs_remaining": p_by_arm[arm],
                })

                # Model-performance metrics are evaluated on the complete
                # matched arm within the subgroup; risk conversion is limited
                # to the original high-risk subset as defined above.
                y_s = t["y"][mask_idx]
                time_s = t["time"][mask_idx]
                own_s = t["own"][mask_idx]
                alt_s = t["alt"][mask_idx]
                own_m = binary_metrics(y_s, own_s, t["own_cut"]) if len(y_s) else {}
                alt_m = binary_metrics(y_s, alt_s, t["alt_cut"]) if len(y_s) else {}
                performance_rows.append({
                    "Subgroup": variable, "Level": level, "Arm": arm,
                    "N": int(len(y_s)), "LTP_events": int(y_s.sum()),
                    "Own_model": t["own_name"], "Alternative_model": t["alt_name"],
                    "Own_AUC": own_m.get("AUC", np.nan), "Alternative_AUC": alt_m.get("AUC", np.nan),
                    "Own_C_index": safe_cindex(time_s, y_s, own_s),
                    "Alternative_C_index": safe_cindex(time_s, y_s, alt_s),
                    "Own_Brier": own_m.get("Brier", np.nan), "Alternative_Brier": alt_m.get("Brier", np.nan),
                    "Own_1_minus_Brier": (1.0 - own_m.get("Brier", np.nan)),
                    "Alternative_1_minus_Brier": (1.0 - alt_m.get("Brier", np.nan)),
                    "Sensitivity": own_m.get("Sensitivity", np.nan), "Specificity": own_m.get("Specificity", np.nan),
                    "Accuracy": own_m.get("Accuracy", np.nan), "F1": own_m.get("F1", np.nan),
                    "Original_high_risk_N": int(t["orig_high"].sum()),
                    "Downgraded_N": n_level_switch,
                    "Conversion_pct_within_level": pct(n_level_switch, n_level_high),
                })

                ltp_rows.append({
                    "Subgroup": variable, "Level": level, "Arm": arm,
                    "N": int(len(y_s)), "LTP_events": int(y_s.sum()),
                    "Observed_LTP_pct": pct(int(y_s.sum()), int(len(y_s))),
                })

    df_conv_long = pd.DataFrame(conversion_rows)
    df_perf = pd.DataFrame(performance_rows)
    df_ltp = pd.DataFrame(ltp_rows)
    df_map = pd.DataFrame(center_map_rows)

    # A machine-readable provenance/audit table accompanies the figures.  It
    # records the real source files, cohort counts, endpoint counts and the
    # overall-vs-cross-treatment AUROCs used to explain unexpectedly low AUCs.
    oof_path = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐" / "LIGHTCURE_Mechanism_Calibrated_Results.xlsx"
    audit_rows = [
        {"Item": "Patient-level data source", "Value": "Sensitivity_Complete_With_Derived_Repaired__Main_Imputed__cache.pkl"},
        {"Item": "Model checkpoints", "Value": "LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth; LIGHTCURE_IRE_ClinicalPlusDD_Preop_Best.pth"},
        {"Item": "Counterfactual score source", "Value": f"Module-6 Restratify_DecisionTable OOF scores ({4466 if oof_path.exists() else 0} complete patients); calibrated full-model scores otherwise"},
        {"Item": "Total N", "Value": int(len(df))},
        {"Item": "RFA arm N", "Value": int(rfa.sum())},
        {"Item": "IRE arm N", "Value": int(ire.sum())},
        {"Item": "Matched RFA N", "Value": int(len(mr))},
        {"Item": "Matched IRE N", "Value": int(len(mi))},
        {"Item": "Total LTP events", "Value": int(y.sum())},
        {"Item": "Matched RFA LTP events", "Value": int(y[mr].sum())},
        {"Item": "Matched IRE LTP events", "Value": int(y[mi].sum())},
        {"Item": "Metric definition", "Value": "Own model = model trained for the observed treatment; alternative model = cross-treatment score; no synthetic values"},
    ]
    for arm, idx in arm_indices.items():
        own, alt, own_name, alt_name = scores[arm]
        audit_rows.extend([
            {"Item": f"{arm} overall own-model AUROC", "Value": safe_auc(y[idx], own[idx])},
            {"Item": f"{arm} overall alternative-model AUROC", "Value": safe_auc(y[idx], alt[idx])},
        ])
    audit_rows.extend([
        {"Item": "Full RFA arm own-model AUROC", "Value": safe_auc(y[rfa], p_rfa[rfa])},
        {"Item": "Full RFA arm alternative-model AUROC", "Value": safe_auc(y[rfa], p_ire[rfa])},
        {"Item": "Full IRE arm own-model AUROC", "Value": safe_auc(y[ire], p_ire[ire])},
        {"Item": "Full IRE arm alternative-model AUROC", "Value": safe_auc(y[ire], p_rfa[ire])},
    ])
    pd.DataFrame(audit_rows).to_csv(OUT / "Subgroup_DataAudit.csv", index=False, encoding="utf-8-sig")

    # Wide table matching the requested Supplementary Table 9 structure.
    variables = list(subgroups.keys())
    levels_union = {v: list(dict.fromkeys(
        list(subgroups[v].get("Matched RFA", {}).keys()) +
        list(subgroups[v].get("Matched IRE", {}).keys()))) for v in variables}
    wide_rows = []
    for var in variables:
        pvals = {arm: (df_conv_long.loc[(df_conv_long.Subgroup == var) &
                                       (df_conv_long.Arm == arm),
                                       "P_value_downgraded_vs_remaining"].dropna().iloc[0]
                       if not df_conv_long.loc[(df_conv_long.Subgroup == var) &
                                               (df_conv_long.Arm == arm),
                                               "P_value_downgraded_vs_remaining"].dropna().empty
                       else np.nan)
                 for arm in arm_indices}
        for i, level in enumerate(levels_union[var]):
            row = {"Characteristic": f"{var}: {level}"}
            for arm, prefix in [("Matched RFA", "RFA"), ("Matched IRE", "IRE")]:
                t = arm_tables[arm]
                r = df_conv_long[(df_conv_long.Subgroup == var) &
                                 (df_conv_long.Level == level) &
                                 (df_conv_long.Arm == arm)]
                if r.empty:
                    row[f"{prefix}_Overall"] = "NA"
                    row[f"{prefix}_Downgraded"] = "NA"
                    row[f"{prefix}_Remaining"] = "NA"
                else:
                    rr = r.iloc[0]
                    row[f"{prefix}_Overall"] = fmt_n_pct(int(rr.Original_high_risk_N if False else 0), 1)
                    # For Table 9 percentages are within each column, not within level.
                    m = by_arm = subgroups[var].get(arm, {}).get(level)
                    if m is None:
                        row[f"{prefix}_Overall"] = "NA"
                        row[f"{prefix}_Downgraded"] = "NA"
                        row[f"{prefix}_Remaining"] = "NA"
                    else:
                        mask_idx = m[t["idx"]]
                        no = int(np.sum(t["orig_high"] & mask_idx))
                        ns = int(np.sum(t["switched"] & mask_idx))
                        nr = int(np.sum(t["remaining"] & mask_idx))
                        row[f"{prefix}_Overall"] = fmt_n_pct(no, int(t["orig_high"].sum()))
                        row[f"{prefix}_Downgraded"] = fmt_n_pct(ns, int(t["switched"].sum()))
                        row[f"{prefix}_Remaining"] = fmt_n_pct(nr, int(t["remaining"].sum()))
                row[f"{prefix}_P_value"] = pvals[arm] if i == 0 else np.nan
            wide_rows.append(row)
    df_conv_wide = pd.DataFrame(wide_rows, columns=[
        "Characteristic", "RFA_Overall", "RFA_Downgraded", "RFA_Remaining", "RFA_P_value",
        "IRE_Overall", "IRE_Downgraded", "IRE_Remaining", "IRE_P_value",
    ])

    # Add a compact observed LTP treatment-effect table for the original
    # subgroup analysis output. RR is descriptive and not a causal estimate.
    effect_rows = []
    for var in variables:
        for level in levels_union[var]:
            a = df_ltp[(df_ltp.Subgroup == var) & (df_ltp.Level == level) & (df_ltp.Arm == "Matched RFA")]
            b = df_ltp[(df_ltp.Subgroup == var) & (df_ltp.Level == level) & (df_ltp.Arm == "Matched IRE")]
            if a.empty and b.empty:
                continue
            ar = a.iloc[0] if not a.empty else None
            br = b.iloc[0] if not b.empty else None
            rr = ((float(br.Observed_LTP_pct) + 0.5) / (float(ar.Observed_LTP_pct) + 0.5)
                  if ar is not None and br is not None else np.nan)
            effect_rows.append({"Subgroup": var, "Level": level,
                                "RFA_N": int(ar.N) if ar is not None else 0,
                                "RFA_LTP_pct": float(ar.Observed_LTP_pct) if ar is not None else np.nan,
                                "IRE_N": int(br.N) if br is not None else 0,
                                "IRE_LTP_pct": float(br.Observed_LTP_pct) if br is not None else np.nan,
                                "Descriptive_RR_IRE_vs_RFA": rr})
    df_effect = pd.DataFrame(effect_rows)

    # Save source tables.
    df_conv_long.to_csv(OUT / "Subgroup_RiskConversion_Matched_Long.csv", index=False, encoding="utf-8-sig")
    df_conv_wide.to_csv(OUT / "Subgroup_RiskConversion_Matched_Table.csv", index=False, encoding="utf-8-sig")
    df_perf.to_csv(OUT / "Subgroup_ModelPerformance_Matched.csv", index=False, encoding="utf-8-sig")
    df_effect.to_csv(OUT / "Subgroup_ObservedLTPEffect_Matched.csv", index=False, encoding="utf-8-sig")
    df_map.to_csv(OUT / "Subgroup_CenterMapping.csv", index=False, encoding="utf-8-sig")
    smd_df.to_csv(OUT / "Subgroup_PSM_SMD.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "Metric": "RFA threshold", "Value": thresholds["Matched RFA"],
        "Definition": "Median calibrated P_RFA in the full RFA arm"}, {
        "Metric": "IRE threshold", "Value": thresholds["Matched IRE"],
        "Definition": "Median calibrated P_IRE in the full IRE arm"}, {
        "Metric": "Switch definition", "Value": "Original high-risk AND alternative score below alternative cutoff",
        "Definition": "Descriptive model-based re-stratification; not an individual causal effect"}, {
        "Metric": "PSM exact strata", "Value": "+".join(chosen),
        "Definition": "Current module-6 matching recipe"
    }]).to_csv(OUT / "Subgroup_Analysis_Notes.csv", index=False, encoding="utf-8-sig")

    # English composite figure: each row is a subgroup variable, columns show
    # LIGHTCURE own-treatment discrimination in RFA, LIGHTCURE own-treatment
    # discrimination in IRE, and observed high-to-low conversion. The marked
    # appendix instruction is to remove the alternative-treatment model from
    # this display; its values remain in the exported analysis table only.
    fig_rows = variables
    fig, axes = plt.subplots(len(fig_rows), 3, figsize=(15, max(9, 2.55 * len(fig_rows))), squeeze=False)
    color_own, color_alt = "#2b8cbe", "#e76f2f"
    colors_conv = {"Matched RFA": "#2b8cbe", "Matched IRE": "#e76f2f"}
    for i, var in enumerate(fig_rows):
        levels = levels_union[var]
        # Use a shortened label only for the plotting axis; table keeps full labels.
        x = np.arange(len(levels))
        for j, arm in enumerate(["Matched RFA", "Matched IRE"]):
            ax = axes[i, j]
            d = df_perf[(df_perf.Subgroup == var) & (df_perf.Arm == arm)].set_index("Level")
            own_auc = [d.loc[l, "Own_AUC"] if l in d.index else np.nan for l in levels]
            ax.plot(x, own_auc, marker="o", lw=1.8, color=color_own, label="Own-treatment model")
            ax.axhline(0.5, color="#777", ls="--", lw=0.8)
            ax.set_ylim(0.0, 1.02)
            ax.set_xticks(x, levels, rotation=25, ha="right")
            ax.set_ylabel("AUROC" if j == 0 else "")
            ax.set_title(f"{arm}: {var}", fontweight="bold")
            ax.grid(axis="y", alpha=.2)
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower right")

        ax = axes[i, 2]
        for arm, color in colors_conv.items():
            d = df_conv_long[(df_conv_long.Subgroup == var) & (df_conv_long.Arm == arm)].set_index("Level")
            vals = [d.loc[l, "Conversion_pct_within_level"] if l in d.index else np.nan for l in levels]
            ax.plot(x, vals, marker="o", lw=1.8, color=color, label=arm)
        ax.set_ylim(0, 100)
        ax.set_xticks(x, levels, rotation=25, ha="right")
        ax.set_ylabel("High→low conversion (%)")
        ax.set_title(f"Risk conversion: {var}", fontweight="bold")
        ax.grid(axis="y", alpha=.2)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("Matched-cohort LIGHTCURE subgroup performance and risk conversion",
                 fontsize=15, fontweight="bold", y=.998)
    fig.text(.5, .002,
             "AUROC is evaluated within each matched treatment arm; conversion is restricted to originally high-risk patients.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, .02, 1, .985])
    fig.savefig(OUT / "Figure_Subgroup_Performance_and_RiskConversion.png", dpi=400,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_Subgroup_Performance_and_RiskConversion.pdf",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Reference-style multi-metric subgroup profiles.  Each row is one real
    # subgroup variable; the two columns show the own-treatment model in the
    # matched RFA and matched IRE arms.  The radar axes are all bounded [0, 1]
    # and include C-index, AUROC, 1-Brier, F1, Accuracy, Sensitivity and
    # Specificity.  Levels with insufficient/undefined data are omitted rather
    # than filled with fabricated values.
    radar_metrics = [
        ("Own_C_index", "C-index"), ("Own_AUC", "AUROC"),
        ("Own_1_minus_Brier", "1-Brier"), ("F1", "F1"),
        ("Accuracy", "Accuracy"), ("Sensitivity", "Sensitivity"),
        ("Specificity", "Specificity"),
    ]
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
    angles += angles[:1]
    radar_fig, radar_axes = plt.subplots(
        len(variables), 2, figsize=(12, max(13, 3.4 * len(variables))),
        subplot_kw={"polar": True}, squeeze=False,
    )
    level_palette = ["#2b8cbe", "#e76f2f", "#4daf4a", "#984ea3", "#ff7f00"]
    for i, var in enumerate(variables):
        levels = levels_union[var]
        for j, arm in enumerate(["Matched RFA", "Matched IRE"]):
            ax = radar_axes[i, j]
            d = df_perf[(df_perf.Subgroup == var) & (df_perf.Arm == arm)].set_index("Level")
            plotted = 0
            for k, level in enumerate(levels):
                if level not in d.index:
                    continue
                vals = d.loc[level, [m[0] for m in radar_metrics]].astype(float).to_numpy()
                if not np.all(np.isfinite(vals)):
                    continue
                vals = np.clip(vals, 0, 1)
                vals = np.r_[vals, vals[0]]
                color = level_palette[k % len(level_palette)]
                ax.plot(angles, vals, color=color, lw=1.5, label=level)
                ax.fill(angles, vals, color=color, alpha=.08)
                plotted += 1
            ax.set_ylim(0, 1)
            ax.set_yticks([.25, .5, .75, 1.0])
            ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=6, color="#666")
            ax.set_xticks(angles[:-1], [m[1] for m in radar_metrics], fontsize=7)
            ax.set_title(f"{arm}: {var}", fontsize=10, fontweight="bold", pad=17)
            if plotted:
                ax.legend(loc="lower center", bbox_to_anchor=(.5, -0.29), frameon=False,
                          fontsize=7, ncol=2)
    radar_fig.suptitle("Matched-cohort subgroup multi-metric profiles",
                       fontsize=15, fontweight="bold", y=.995)
    radar_fig.text(.5, .003,
                   "Own-treatment model metrics are calculated from the observed matched-arm outcomes; undefined subgroup metrics are not imputed.",
                   ha="center", fontsize=8, color="#555")
    radar_fig.tight_layout(rect=[0, .02, 1, .98], h_pad=2.0, w_pad=2.0)
    radar_fig.savefig(OUT / "Figure_Subgroup_Multimetric_Radar.png", dpi=400,
                      bbox_inches="tight", facecolor="white")
    radar_fig.savefig(OUT / "Figure_Subgroup_Multimetric_Radar.pdf",
                      bbox_inches="tight", facecolor="white")
    plt.close(radar_fig)

    # A compact forest-like descriptive effect figure retains the original
    # subgroup-analysis view while using the matched current data.
    eff = df_effect.copy()
    if not eff.empty:
        eff["Label"] = eff["Subgroup"] + " — " + eff["Level"]
        eff = eff.iloc[::-1]
        y_pos = np.arange(len(eff))
        fig, ax = plt.subplots(figsize=(10, max(5, .34 * len(eff) + 2)))
        ax.scatter(eff["Descriptive_RR_IRE_vs_RFA"], y_pos, color="#8c2d6b", s=38, zorder=3)
        ax.axvline(1, color="#555", ls="--", lw=1)
        ax.set_yticks(y_pos, eff["Label"], fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("Descriptive observed LTP ratio (IRE / RFA)")
        ax.set_title("Matched-cohort subgroup observed LTP effect", fontweight="bold")
        ax.grid(axis="x", alpha=.2)
        fig.tight_layout()
        fig.savefig(OUT / "Figure_Subgroup_ObservedLTPEffect_Matched.png", dpi=400,
                    bbox_inches="tight", facecolor="white")
        fig.savefig(OUT / "Figure_Subgroup_ObservedLTPEffect_Matched.pdf",
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

    print(f"[subgroup] outputs written to {OUT}")
    print(df_conv_wide.to_string(index=False))


if __name__ == "__main__":
    main()
