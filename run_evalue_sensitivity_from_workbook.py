"""E-value sensitivity analysis for LIGHTCURE model construction and conversion.

This analysis uses the locked sensitivity results generated from
Sensitivity_Complete_With_Derived_Repaired.xlsx.  E-values are calculated only
for ratio-scale associations that can be reconstructed from observed counts:
model-defined high-risk versus low-risk LTP risk in the matched arms, and the
observed LTP risk ratio between switch-only (downgraded) and remaining
high-risk patients under the counterfactual delta-risk thresholds.  AUROC,
Brier, calibration, IDI/NRI and model-predicted delta-risk are not assigned
E-values because they are not exposure-outcome ratio estimates.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT_XLSX = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
SENS_DIR = ROOT / "output" / "LIGHTCURE_results" / "04_消融与敏感性分析"
OUT_DIR = SENS_DIR / "EValue_Sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCHEME_ORDER = [
    "Main_Imputed", "S1_Worst_Scenario", "S1_Best_Scenario",
    "S2_MICE_10", "S2_MICE_20", "S2_Mean_Impute",
    "S4_TimePoint_T1", "S4_TimePoint_T2", "S4_TimePoint_T3",
]
SCHEME_LABELS = {
    "Main_Imputed": "Main",
    "S1_Worst_Scenario": "S1 worst",
    "S1_Best_Scenario": "S1 best",
    "S2_MICE_10": "MICE-10",
    "S2_MICE_20": "MICE-20",
    "S2_Mean_Impute": "Mean/mode",
    "S4_TimePoint_T1": "T1",
    "S4_TimePoint_T2": "T2",
    "S4_TimePoint_T3": "T3",
}


def evalue_ratio(point: float, ci_low: float | None, ci_high: float | None) -> tuple[float, float]:
    """E-value for a ratio estimate and the CI bound nearest the null."""
    if not np.isfinite(point) or point <= 0:
        return np.nan, np.nan
    if point >= 1:
        transformed = point
        ci_limit = ci_low if ci_low is not None else np.nan
    else:
        transformed = 1.0 / point
        ci_limit = (1.0 / ci_high) if ci_high is not None and ci_high > 0 else np.nan

    def ev(x: float) -> float:
        return float(x + math.sqrt(x * (x - 1))) if np.isfinite(x) and x > 1 else 1.0

    return ev(transformed), ev(float(ci_limit)) if np.isfinite(ci_limit) else np.nan


def rr_ci(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Risk ratio and Wald 95% CI from a 2x2 table.

    Rows are exposed/reference groups and columns are event/non-event. A
    0.5 correction is used only when a cell is zero, and the correction is
    recorded in the output so small-cell results are not over-interpreted.
    """
    corrected = any(v == 0 for v in (a, b, c, d))
    vals = [float(v) + (0.5 if corrected else 0.0) for v in (a, b, c, d)]
    a, b, c, d = vals
    r1, r0 = a / (a + b), c / (c + d)
    rr = r1 / r0 if r0 > 0 else np.nan
    se = math.sqrt(max(0.0, 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)))
    if not np.isfinite(rr) or rr <= 0:
        return np.nan, np.nan, np.nan
    log_rr = math.log(rr)
    return rr, math.exp(log_rr - 1.96 * se), math.exp(log_rr + 1.96 * se)


def model_rows() -> pd.DataFrame:
    perf_path = SENS_DIR / "MissingValue_ModelPerformance.csv"
    conv_path = SENS_DIR / "MissingValue_RiskConversion.csv"
    perf = pd.read_csv(perf_path)
    conv = pd.read_csv(conv_path)
    perf = perf[(perf["Evaluation"] == "Matched cohort") & perf["Scheme"].isin(SCHEME_ORDER)].copy()
    conv = conv[conv["Scheme"].isin(SCHEME_ORDER)].copy()
    rows = []
    for scheme in SCHEME_ORDER:
        for arm in ("RFA", "IRE"):
            p = perf[(perf["Scheme"] == scheme) & (perf["Arm"] == arm)]
            c = conv[(conv["Scheme"] == scheme) & (conv["Arm"] == arm)]
            if p.empty or c.empty:
                continue
            p = p.iloc[0]
            c = c.iloc[0]
            n = int(round(float(p["N"])))
            events = int(round(float(p["LTP_events"])))
            high_n = int(round(float(c["Original_high_risk_N"])))
            low_n = n - high_n
            tp = int(round(float(p["Own_Sensitivity"]) * events))
            fp = high_n - tp
            fn = events - tp
            tn = (n - events) - fp
            if min(high_n, low_n, tp, fp, fn, tn) < 0:
                continue
            rr, lo, hi = rr_ci(tp, fp, fn, tn)
            ev, ev_ci = evalue_ratio(rr, lo, hi)
            rows.append({
                "Component": "Model construction",
                "Scenario": scheme,
                "Scenario_label": SCHEME_LABELS[scheme],
                "Arm": arm,
                "Contrast": "LIGHTCURE high-risk versus low-risk",
                "Estimate_type": "RR",
                "Estimate": rr,
                "CI_low": lo,
                "CI_high": hi,
                "E_value_point": ev,
                "E_value_CI_limit": ev_ci,
                "Exposed_N": high_n,
                "Reference_N": low_n,
                "Exposed_events": tp,
                "Reference_events": fn,
                "Continuity_correction": any(v == 0 for v in (tp, fp, fn, tn)),
                "Source": f"{INPUT_XLSX.name}; MissingValue_ModelPerformance.csv; MissingValue_RiskConversion.csv",
            })
    return pd.DataFrame(rows)


def conversion_rows() -> pd.DataFrame:
    path = SENS_DIR / "DeltaPSensitivity_MatchedRiskConversion.csv"
    d = pd.read_csv(path)
    rows = []
    for _, r in d.iterrows():
        switched_n = int(r["Downgraded_high_to_low_N"])
        remaining_n = int(r["Remaining_high_risk_N"])
        evts_sw = int(round(float(r["LTP_downgraded_pct"]) / 100 * switched_n))
        evts_rem = int(round(float(r["LTP_remaining_high_pct"]) / 100 * remaining_n))
        rr, lo, hi = rr_ci(evts_sw, switched_n - evts_sw, evts_rem, remaining_n - evts_rem)
        ev, ev_ci = evalue_ratio(rr, lo, hi)
        rows.append({
            "Component": "Treatment conversion",
            "Scenario": str(r["Threshold_scenario"]),
            "Scenario_label": str(r["Threshold_scenario"]).replace("ΔP > ", "ΔP > "),
            "Arm": "RFA" if "RFA" in str(r["Group"]) else "IRE",
            "Contrast": "Switch-only downgraded versus remaining high-risk",
            "Estimate_type": "RR",
            "Estimate": rr,
            "CI_low": lo,
            "CI_high": hi,
            "E_value_point": ev,
            "E_value_CI_limit": ev_ci,
            "Exposed_N": switched_n,
            "Reference_N": remaining_n,
            "Exposed_events": evts_sw,
            "Reference_events": evts_rem,
            "Continuity_correction": any(v == 0 for v in (evts_sw, switched_n - evts_sw, evts_rem, remaining_n - evts_rem)),
            "Source": f"{INPUT_XLSX.name}; DeltaPSensitivity_MatchedRiskConversion.csv",
        })
    return pd.DataFrame(rows)


def plot_model(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    x = np.arange(len(SCHEME_ORDER))
    colors = {"RFA": "#2b83ba", "IRE": "#f28e2b"}
    for arm in ("RFA", "IRE"):
        q = df[df["Arm"] == arm].set_index("Scenario").reindex(SCHEME_ORDER)
        axes[0].plot(x, q["E_value_point"], marker="o", lw=2.2, ms=6, color=colors[arm], label=arm)
        axes[1].errorbar(x, q["Estimate"], yerr=[q["Estimate"] - q["CI_low"], q["CI_high"] - q["Estimate"]],
                         marker="o", lw=1.8, capsize=3, color=colors[arm], label=arm)
    axes[0].axhline(1, color="#666", ls="--", lw=1)
    axes[0].set_ylabel("E-value for risk-stratification RR")
    axes[0].set_title("A  E-value point estimates", loc="left", weight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    axes[0].grid(axis="y", alpha=.22)
    axes[0].set_ylim(bottom=1)
    axes[1].axhline(1, color="#666", ls="--", lw=1)
    axes[1].set_ylabel("Observed RR (high-risk vs low-risk)")
    axes[1].set_title("B  Observed risk-stratification association (95% CI)", loc="left", weight="bold")
    axes[1].grid(axis="y", alpha=.22)
    axes[1].set_xticks(x, [SCHEME_LABELS[s] for s in SCHEME_ORDER], rotation=28, ha="right")
    axes[1].set_xlabel("Sensitivity scenario")
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("LIGHTCURE model-construction E-value sensitivity", fontsize=15, weight="bold", y=.99)
    fig.text(.5, .006, "E-values quantify the unmeasured-confounding strength needed to move an observed risk ratio to the null; they do not apply to AUROC or calibration.", ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, .03, 1, .95])
    fig.savefig(OUT_DIR / "Figure_EValue_ModelConstruction.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Figure_EValue_ModelConstruction.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_conversion(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    colors = {"RFA": "#2b83ba", "IRE": "#f28e2b"}
    labels = ["RFA ΔP>0.00", "RFA ΔP>0.05", "RFA ΔP>0.10", "IRE ΔP>0.00", "IRE ΔP>0.05", "IRE ΔP>0.10"]
    x = np.arange(len(df))
    for arm in ("RFA", "IRE"):
        idx = df["Arm"].eq(arm).to_numpy()
        q = df[idx]
        xx = x[idx]
        axes[0].plot(xx, q["E_value_point"], marker="o", lw=2.2, ms=6, color=colors[arm], label=arm)
        axes[1].errorbar(xx, q["Estimate"], yerr=[q["Estimate"] - q["CI_low"], q["CI_high"] - q["Estimate"]],
                         marker="o", lw=1.8, capsize=3, color=colors[arm], label=arm)
    axes[0].axhline(1, color="#666", ls="--", lw=1)
    axes[0].set_ylabel("E-value for conversion RR")
    axes[0].set_title("A  E-value point estimates", loc="left", weight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    axes[0].grid(axis="y", alpha=.22)
    axes[1].axhline(1, color="#666", ls="--", lw=1)
    axes[1].set_ylabel("Observed RR (downgraded vs remaining)")
    axes[1].set_title("B  Observed LTP association (95% CI)", loc="left", weight="bold")
    axes[1].grid(axis="y", alpha=.22)
    axes[1].set_xticks(x, labels, rotation=28, ha="right")
    axes[1].set_xlabel("Counterfactual threshold scenario")
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle("LIGHTCURE treatment-conversion E-value sensitivity", fontsize=15, weight="bold", y=.99)
    fig.text(.5, .006, "The contrast is observational LTP risk among switch-only downgraded versus remaining high-risk patients; it is not a causal treatment effect.", ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, .03, 1, .95])
    fig.savefig(OUT_DIR / "Figure_EValue_TreatmentConversion.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "Figure_EValue_TreatmentConversion.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    if not INPUT_XLSX.exists():
        raise FileNotFoundError(INPUT_XLSX)
    model = model_rows()
    conv = conversion_rows()
    model.to_csv(OUT_DIR / "EValue_ModelConstruction.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    conv.to_csv(OUT_DIR / "EValue_TreatmentConversion.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    all_rows = pd.concat([model, conv], ignore_index=True)
    all_rows.to_csv(OUT_DIR / "EValue_Sensitivity_Summary.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    pd.DataFrame([
        {"Item": "Input workbook", "Value": str(INPUT_XLSX)},
        {"Item": "Model-construction estimand", "Value": "Observed LTP risk ratio: LIGHTCURE high-risk versus low-risk within each matched treatment arm and sensitivity worksheet"},
        {"Item": "Treatment-conversion estimand", "Value": "Observed LTP risk ratio: switch-only downgraded versus remaining high-risk under delta-risk thresholds"},
        {"Item": "E-value scope", "Value": "Ratio-scale observed associations only; AUROC, calibration, IDI/NRI and model delta-risk are not assigned E-values"},
        {"Item": "Small-cell handling", "Value": "0.5 continuity correction only when a 2x2 cell is zero; corrected rows are flagged"},
    ]).to_csv(OUT_DIR / "EValue_Analysis_Notes.csv", index=False, encoding="utf-8-sig")
    plot_model(model)
    plot_conversion(conv)
    print(model[["Scenario", "Arm", "Estimate", "E_value_point"]].to_string(index=False))
    print(conv[["Scenario", "Arm", "Estimate", "E_value_point"]].to_string(index=False))
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
