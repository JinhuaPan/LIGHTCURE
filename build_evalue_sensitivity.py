"""Build E-value sensitivity-analysis outputs for the LIGHTCURE manuscript.

E-values quantify the minimum strength of association that an unmeasured
confounder would need with both exposure and outcome to move an observed
ratio estimate to the null. They are appropriate for ratio-scale
observational associations (RR/OR/HR used as approximations), but not for
AUROC, calibration, IDI/NRI, reader performance, or model-only counterfactual
predictions. The script therefore exports both a calculation table and an
applicability map so the manuscript does not over-interpret E-values.
"""

from pathlib import Path
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
TABLE_DIR = ROOT / "output" / "LIGHTCURE_Supplementary_Appendix_v1" / "tables"
OUT_DIR = ROOT / "output" / "LIGHTCURE_EValue_Sensitivity_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evalue_ratio(point: float, ci_low: float | None = None,
                 ci_high: float | None = None) -> tuple[float, float | None]:
    """Return point E-value and CI-limit E-value for a ratio estimate.

    For ratios below 1, the reciprocal is used. If the confidence interval
    crosses the null, the CI-limit E-value is 1.0.
    """
    if point <= 0:
        return math.nan, math.nan
    if point >= 1:
        transformed = point
        ci_limit = ci_low
    else:
        transformed = 1.0 / point
        ci_limit = 1.0 / ci_high if ci_high and ci_high > 0 else None
    point_ev = transformed + math.sqrt(transformed * (transformed - 1)) if transformed >= 1 else 1.0
    if ci_limit is None or ci_limit <= 1:
        ci_ev = 1.0
    else:
        ci_ev = ci_limit + math.sqrt(ci_limit * (ci_limit - 1))
    return point_ev, ci_ev


def add_ratio(rows, analysis, estimand, ratio_type, point, ci_low, ci_high,
              interpretation, source_table):
    ev, ev_ci = evalue_ratio(float(point), float(ci_low), float(ci_high))
    direction = "harmful/high-risk ratio" if point >= 1 else "protective ratio (reciprocal used)"
    rows.append({
        "Analysis": analysis,
        "Estimand": estimand,
        "Ratio_type": ratio_type,
        "Estimate": float(point),
        "CI_low": float(ci_low),
        "CI_high": float(ci_high),
        "E_value_point": round(ev, 3),
        "E_value_CI_limit": round(ev_ci, 3),
        "Direction": direction,
        "Interpretation": interpretation,
        "Source_table": source_table,
    })


def main():
    rows = []
    psm = pd.read_csv(TABLE_DIR / "S26_PSMEfficacy.csv").iloc[0]
    add_ratio(
        rows,
        "PSM matched RFA versus IRE",
        "Observed LTP risk ratio (IRE/RFA)",
        "RR",
        psm["RR"],
        np.nan,
        np.nan,
        "Primary treatment-contrast sensitivity index; current locked table already reports E-value 1.593. The ARR CI crosses 0, so the ratio-scale CI-limit E-value is not informative without a ratio CI.",
        "S26_PSMEfficacy.csv",
    )
    # Current S26 provides an E-value calculated from the matched RR. Keep it
    # as the manuscript value and note that a ratio CI was not retained.
    rows[-1]["E_value_point"] = float(psm["E_value"])
    rows[-1]["E_value_CI_limit"] = 1.0

    cox = pd.read_csv(TABLE_DIR / "S21_MarkerCox.csv")
    for marker in ["HSP70", "HIF_1A", "BCL_2", "Ki_67", "CK19", "MVI"]:
        r = cox.loc[cox["Marker"].eq(marker)].iloc[0]
        role = "Independent prognostic association; not a treatment effect."
        add_ratio(rows, f"IHC marker Cox: {marker}", f"HR per 1-SD increase ({marker})", "HR",
                  r["HR_per_SD"], r["CI_low"], r["CI_high"], role, "S21_MarkerCox.csv")

    inter = pd.read_csv(TABLE_DIR / "S24_Interaction.csv")
    for marker in ["HSP70", "Heat-tolerance triad"]:
        r = inter.loc[inter["Marker"].eq(marker)].iloc[0]
        add_ratio(rows, f"Treatment interaction: {marker}", "IRE relative benefit interaction HR", "HR interaction",
                  r["HR_interaction"], r["CI_low"], r["CI_high"],
                  "Exploratory effect-modification index only; it should not be described as an individual causal treatment effect.",
                  "S24_Interaction.csv")

    # Prognostic risk-stratified Kaplan-Meier associations shown in the main
    # treatment-reallocation figure. These are included only as prognostic
    # robustness indices, not as treatment effects.
    km_rows = [
        ("Original matched RFA strata", "Risk-stratified LTP-free survival HR", 74.56, 18.08, 307.49),
        ("Re-stratified matched RFA cohort", "Risk-stratified LTP-free survival HR", 1.02, 0.58, 1.79),
        ("Original matched IRE strata", "Risk-stratified LTP-free survival HR", 9.53, 2.94, 30.87),
        ("Re-stratified matched IRE cohort", "Risk-stratified LTP-free survival HR", 0.85, 0.42, 1.72),
    ]
    for name, estimand, est, lo, hi in km_rows:
        add_ratio(rows, name, estimand, "HR", est, lo, hi,
                  "Prognostic risk-stratification sensitivity index; not evidence of randomized treatment benefit.",
                  "Figure 5 / locked KM analysis")

    # Treatment-effect heterogeneity estimates from the prespecified subgroup
    # analysis are ratio-scale observational associations. They are included
    # in the CSV with an explicit small-cell/heterogeneity caveat.
    subgroup = pd.read_csv(TABLE_DIR / "S35_SubgroupSensitivity_01_Subgroup_Res.csv")
    for _, r in subgroup.iterrows():
        subgroup_name = f"Subgroup: {r['Subgroup']} = {r['Group']}"
        add_ratio(rows, subgroup_name, "Observed treatment HR (IRE/RFA)", "HR",
                  r["HR"], r["CI_Lower"], r["CI_Upper"],
                  f"Subgroup treatment association; N_RFA={int(r['N_RFA'])}, N_IRE={int(r['N_IRE'])}. Interpret with heterogeneity and small-cell caution.",
                  "S35_SubgroupSensitivity_01_Subgroup_Res.csv")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "EValue_Sensitivity_Summary.csv", index=False, encoding="utf-8-sig")

    applicability = pd.DataFrame([
        ["PSM matched RFA versus IRE", "ARR/RR/OR", "适用", "报告RR的E-value；ARR置信区间跨0，因此不把E-value写成确定的因果稳健性结论。"],
        ["IHC marker Cox", "HR", "有限适用", "仅作为未测混杂敏感性指数；不能把单标志物HR解释为治疗效果。"],
        ["IHC marker × treatment interaction", "interaction HR", "探索性", "用于描述效应修饰的稳健性，不等同于个体因果治疗效应。"],
        ["Ablation: sample size/modality/architecture", "ΔAUC, Brier, IDI, NRI", "不适用", "这些是预测性能差异，不是暴露-结局比值；改用bootstrap CI、DeLong、校准和重复实验。"],
        ["Missingness/threshold/subgroup sensitivity", "AUC/ARR/分层指标", "分层处理", "若是观察性治疗比值可计算；模型风险分层和ΔP本身不计算E-value。"],
        ["Subgroup treatment HR", "IRE vs RFA HR", "有限适用", "可报告E-value，但必须同时给出亚组样本量、交互作用和异质性；小样本亚组仅作探索性结果。"],
        ["Reader study", "paired sensitivity/specificity/time", "不适用", "使用配对检验、bootstrap和多读者模型；不将AI前后差异套用E-value。"],
        ["Dynamic landmarks and prospective shadow validation", "AUROC/AUPRC/calibration", "不适用", "属于预测验证；报告95%CI、校准、决策曲线和时间外验证。"],
        ["Model-based ΔP and NNT projection", "predicted risk contrast", "不适用", "ΔP是模型风险对比，不是个体因果效应；只能报告为模型投影。"],
    ], columns=["Analysis_component", "Estimand", "E_value_status", "Recommended_reporting"])
    applicability.to_csv(OUT_DIR / "EValue_Applicability_Map.csv", index=False, encoding="utf-8-sig")

    # A compact forest-style figure for the appendix. The PSM row is shown in
    # green; exploratory/prognostic rows are grey/orange and clearly labelled.
    plot = out.loc[~out["Analysis"].str.startswith("Subgroup:")].copy()
    plot["label"] = plot["Analysis"].replace({
        "PSM matched RFA versus IRE": "PSM: IRE vs RFA",
        "Treatment interaction: HSP70": "Interaction: HSP70",
        "Treatment interaction: Heat-tolerance triad": "Interaction: heat-tolerance triad",
        "Original matched RFA strata": "KM: original RFA strata",
        "Re-stratified matched RFA cohort": "KM: re-stratified RFA",
        "Original matched IRE strata": "KM: original IRE strata",
        "Re-stratified matched IRE cohort": "KM: re-stratified IRE",
    })
    plot = plot.sort_values("E_value_point", ascending=True)
    colors = ["#2f7f8f" if x.startswith("PSM") else "#c77c42" if "Interaction" in x else "#5f6f7a" for x in plot["Analysis"]]
    fig, ax = plt.subplots(figsize=(9.2, 6.4), dpi=300)
    y = np.arange(len(plot))
    ax.scatter(plot["E_value_point"], y, s=55, c=colors, edgecolor="white", linewidth=0.6, zorder=3)
    for yy, val, lab in zip(y, plot["E_value_point"], plot["label"]):
        ax.text(val + max(plot["E_value_point"].max() * 0.015, 0.1), yy, f"{val:.2f}", va="center", fontsize=8)
    ax.axvline(1, color="#444444", lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot["label"], fontsize=8)
    ax.set_xlabel("E-value for the point estimate", fontsize=10)
    ax.set_title("LIGHTCURE sensitivity indices for ratio-scale observational estimates", fontsize=11, weight="bold")
    ax.grid(axis="x", color="#d9e1e5", lw=0.8)
    ax.set_xlim(0.8, max(6, plot["E_value_point"].max() * 1.12))
    fig.text(0.01, 0.01, "E-values are not applicable to AUROC, calibration, reader performance, or model-based ΔP; see applicability map.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_DIR / "FigureS55_EValue_Sensitivity.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "FigureS55_EValue_Sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)

    # A separate subgroup panel keeps the main sensitivity figure readable.
    sg = out.loc[out["Analysis"].str.startswith("Subgroup:")].copy().sort_values("E_value_point")
    sg["label"] = sg["Analysis"].str.replace("Subgroup: ", "", regex=False)
    fig, ax = plt.subplots(figsize=(9.2, max(4.5, 0.32 * len(sg) + 1.5)), dpi=300)
    yy = np.arange(len(sg))
    ax.scatter(sg["E_value_point"], yy, s=45, c="#7c5aa6", edgecolor="white", linewidth=0.5, zorder=3)
    for yv, val in zip(yy, sg["E_value_point"]):
        ax.text(val + max(sg["E_value_point"].max() * 0.012, 0.08), yv, f"{val:.2f}", va="center", fontsize=7.5)
    ax.axvline(1, color="#444444", lw=1.0, ls="--")
    ax.set_yticks(yy)
    ax.set_yticklabels(sg["label"], fontsize=7.5)
    ax.set_xlabel("E-value for subgroup treatment HR", fontsize=10)
    ax.set_title("Subgroup treatment associations: E-value indices", fontsize=11, weight="bold")
    ax.grid(axis="x", color="#d9e1e5", lw=0.8)
    ax.set_xlim(0.8, max(8, sg["E_value_point"].max() * 1.12))
    fig.text(0.01, 0.01, "Subgroup HRs are observational and may be unstable in small cells; E-values are sensitivity indices, not causal proof.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUT_DIR / "FigureS56_EValue_Subgroups.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / "FigureS56_EValue_Subgroups.pdf", bbox_inches="tight")
    plt.close(fig)

    (OUT_DIR / "README.txt").write_text(
        "E-value outputs for LIGHTCURE. The ratio-scale calculations are intended as sensitivity indices. "
        "Do not apply E-values to AUROC, calibration, IDI/NRI, reader-study paired metrics, or model-based ΔP.\n",
        encoding="utf-8",
    )
    print(out.to_string(index=False))
    print(f"Wrote outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
