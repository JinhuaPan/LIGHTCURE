from __future__ import annotations

"""Recompute all IHC-related appendix outputs on the locked 1,150-patient
complete-triad cohort.

The source cohort is defined by observed HSP70, HIF-1A and BCL-2 values. No
biomarker values are imputed. Additional markers are analysed only on the
patients with an observed value for that marker. The script also regenerates
the arm-specific survival panels requested for HSP70, HIF-1A, BCL-2 and the
heat-tolerance triad.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from scipy.stats import spearmanr, fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test


ROOT = Path(r"D:\Python代码\IRE预测模型")
RAW_XLSX = Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据\Sensitivity_Complete_With_Derived.xlsx")
RISK_CSV = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐" / "IHC_Model_Risk_Export" / "IHC_Model_Predictions_RawComplete.csv"
OUT = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐" / "IHC_Model_Risk_Export"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261028
RNG = np.random.RandomState(SEED)

MARKERS = [
    "HSP70", "HIF_1A", "BCL_2", "Ki_67", "GPC_3", "CK7", "CK19",
    "E_cadherin", "MMP_9", "VEGF", "CD34", "MVI", "MTM",
    "Reticulin_stain", "CD8", "PD_1",
]
CORE = ["HSP70", "HIF_1A", "BCL_2"]
DISPLAY = {
    "HSP70": "HSP70", "HIF_1A": "HIF-1A", "BCL_2": "BCL-2",
    "Ki_67": "Ki-67", "GPC_3": "GPC-3", "CK7": "CK7", "CK19": "CK19",
    "E_cadherin": "E-cadherin", "MMP_9": "MMP-9", "VEGF": "VEGF",
    "CD34": "CD34", "MVI": "MVI", "MTM": "MTM",
    "Reticulin_stain": "Reticulin stain", "CD8": "CD8", "PD_1": "PD-1",
    "heat_tolerance": "Heat-tolerance triad",
}
DIRECTION = {
    "HSP70": 1, "HIF_1A": 1, "BCL_2": 1, "Ki_67": 1, "GPC_3": 1,
    "CK7": 1, "CK19": 1, "E_cadherin": -1, "MMP_9": 1, "VEGF": 1,
    "CD34": 1, "MVI": 1, "MTM": 1, "Reticulin_stain": -1,
    "CD8": -1, "PD_1": 1,
}
CLINICAL = [
    "Age", "Sex", "Etiology", "Recurrence_or_Primary", "Portal_Hypertension",
    "Preop_ALBI", "Preop_Platelet_Count", "Preop_AFP", "Number_of_lesions",
    "Maximum_diameter",
]
IMAGING_FOR_HEATMAP = [
    "Age", "Sex", "Etiology", "Recurrence_or_Primary", "Portal_Hypertension",
    "Preop_ALBI", "Preop_Platelet_Count", "Preop_AFP", "Number_of_lesions",
    "Maximum_diameter", "us_well_defined_margin_preop", "us_enlarged_lymph_nodes_preop",
    "DWI_High_preop", "Restricted_Diffusion_preop", "Arterial_Enhancement_preop",
    "location", "Margin_Ill_Defined_preop", "Working_years", "DWI_High_signal",
]


def numeric(s):
    return pd.to_numeric(s, errors="coerce")


def safe_name(x):
    return str(x).replace("/", "_").replace(" ", "_")


def bootstrap_auc(y, score, n_boot=2000):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    auc = float(roc_auc_score(y, score))
    vals = []
    for _ in range(n_boot):
        ix = RNG.randint(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2:
            continue
        vals.append(roc_auc_score(y[ix], score[ix]))
    if len(vals) < 50:
        return auc, np.nan, np.nan
    return auc, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def observed_high(v, direction):
    v = numeric(v).to_numpy(dtype=float)
    ok = np.isfinite(v)
    out = np.full(len(v), False, dtype=bool)
    if ok.sum() == 0:
        return out
    u = np.unique(v[ok])
    if len(u) <= 2:
        cut = u.max() if direction > 0 else u.min()
        out[ok] = v[ok] >= cut if direction > 0 else v[ok] <= cut
    else:
        med = np.median(v[ok])
        out[ok] = v[ok] > med if direction > 0 else v[ok] <= med
    return out


def zscore_observed(v):
    v = numeric(v).to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    if ok.sum():
        sd = np.std(v[ok], ddof=0)
        out[ok] = (v[ok] - np.mean(v[ok])) / (sd if sd else 1.0)
    return out


def cox_univ(time, event, score):
    d = pd.DataFrame({"time": time, "event": event, "score": score}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 20 or d.event.sum() < 3 or d.score.nunique() < 2:
        return np.nan, np.nan, np.nan, np.nan, len(d), int(d.event.sum())
    d["score"] = (d.score - d.score.mean()) / (d.score.std(ddof=0) or 1.0)
    try:
        cph = CoxPHFitter().fit(d, duration_col="time", event_col="event")
        r = cph.summary.loc["score"]
        return float(np.exp(r["coef"])), float(np.exp(r["coef lower 95%"])), float(np.exp(r["coef upper 95%"])), float(r["p"]), len(d), int(d.event.sum())
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, len(d), int(d.event.sum())


def bh_q(values):
    p = np.asarray(values, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    order = np.argsort(p[ok])
    ranked = p[ok][order]
    q = ranked * len(ranked) / (np.arange(len(ranked)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    tmp = np.empty(len(ranked)); tmp[order] = np.clip(q, 0, 1)
    out[ok] = tmp
    return out


def load_cohort():
    header = pd.read_excel(RAW_XLSX, sheet_name="Main_Imputed", nrows=0)
    id_col = header.columns[0]
    needed = [id_col, "Treatment", "Center", "LTP_status", "Duration_of_follow_up_(months)"]
    needed += MARKERS + CLINICAL + [c for c in IMAGING_FOR_HEATMAP if c not in CLINICAL]
    needed = list(dict.fromkeys([c for c in needed if c in header.columns]))
    raw = pd.read_excel(RAW_XLSX, sheet_name="Main_Imputed", usecols=needed)
    raw["_id_key"] = numeric(raw[id_col])
    raw = raw[raw[CORE].notna().all(axis=1)].copy()
    raw["LTP_status"] = numeric(raw["LTP_status"]).astype(int)
    raw["Duration_of_follow_up_(months)"] = numeric(raw["Duration_of_follow_up_(months)"]).clip(lower=0.1)

    risk = pd.read_csv(RISK_CSV)
    id_risk = risk.columns[0]
    risk["_id_key"] = numeric(risk[id_risk])
    keep = ["_id_key", "P_RFA_calibrated", "P_IRE_calibrated", "own_risk", "risk_threshold", "model_risk_group", "heat_tolerance_group"]
    keep = [c for c in keep if c in risk.columns]
    risk = risk[keep].drop_duplicates("_id_key")
    out = raw.merge(risk, on="_id_key", how="left", validate="one_to_one")
    if len(out) != 1150 or out["own_risk"].isna().any():
        raise RuntimeError(f"Risk join failed: n={len(out)}, missing predictions={int(out['own_risk'].isna().sum())}")
    out["arm"] = out["Treatment"].astype(str).str.contains("IRE", case=False, na=False).map({True: "IRE", False: "RFA"})
    out["time"] = out["Duration_of_follow_up_(months)"]
    out["event"] = out["LTP_status"]
    out["model_high"] = out["model_risk_group"].astype(str).eq("High")
    for m in MARKERS:
        out[m + "_high"] = observed_high(out[m], DIRECTION[m])
        out[m + "_z"] = zscore_observed(out[m])
    z = out[[m + "_z" for m in CORE]].mean(axis=1, skipna=False)
    out["heat_tolerance"] = z
    out["heat_high"] = z > z.median()
    return out, id_col


def make_km_panel(d):
    strata = [("HSP70", "HSP70_high"), ("HIF-1A", "HIF_1A_high"), ("BCL-2", "BCL_2_high"), ("Heat-tolerance triad", "heat_high")]
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), sharey=True)
    for r, arm in enumerate(["RFA", "IRE"]):
        sub = d[d.arm == arm]
        for c, (label, col) in enumerate(strata):
            ax = axes[r, c]
            high = sub[col].astype(bool)
            for group, color in [(False, "#2C7FB8"), (True, "#D95F0E")]:
                ix = high.eq(group)
                if ix.sum() < 2:
                    continue
                km = KaplanMeierFitter()
                km.fit(sub.loc[ix, "time"], sub.loc[ix, "event"], label=f"{'High' if group else 'Low'} (n={int(ix.sum())})")
                km.plot_survival_function(ax=ax, ci_show=True, color=color, lw=1.8)
            if high.sum() and (~high).sum():
                lr = logrank_test(sub.loc[high, "time"], sub.loc[~high, "time"], event_observed_A=sub.loc[high, "event"], event_observed_B=sub.loc[~high, "event"])
                p = float(lr.p_value)
            else:
                p = np.nan
            rows.append({"Arm": arm, "Stratum": label, "Low_n": int((~high).sum()), "High_n": int(high.sum()), "Low_events": int(sub.loc[~high, "event"].sum()), "High_events": int(sub.loc[high, "event"].sum()), "Low_LTP_pct": float(sub.loc[~high, "event"].mean() * 100), "High_LTP_pct": float(sub.loc[high, "event"].mean() * 100), "Logrank_P": p})
            ax.text(.98, .95, f"log-rank P={p:.3g}" if np.isfinite(p) else "log-rank P=NA", transform=ax.transAxes, ha="right", va="top", fontsize=8, fontweight="bold", bbox=dict(boxstyle="round,pad=.22", facecolor="white", edgecolor="gray"))
            ax.set_title(f"{arm}: {label}", loc="left", fontsize=10, fontweight="bold")
            ax.set_xlabel("Follow-up (months)")
            ax.set_ylabel("LTP-free probability" if c == 0 else "")
            ax.set_ylim(0, 1.03); ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle("LTP-free survival by observed IHC phenotype in the complete-triad cohort", fontsize=15, fontweight="bold")
    fig.text(.5, .01, "n=1,150 with observed HSP70, HIF-1A and BCL-2; no biomarker values were imputed. Group thresholds are cohort-wide observed medians. Curves describe prognosis within treatment arm.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(OUT / "Figure_IHC_RawComplete_KM_CoreMarkers_ArmSpecific.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_KM_CoreMarkers_ArmSpecific.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # Separate arm-specific panels are used in the supplementary document so
    # that the four marker curves remain legible at journal column width.
    for arm, suffix in [("RFA", "RFA"), ("IRE", "IRE")]:
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), sharey=True)
        axes = axes.ravel()
        sub = d[d.arm.eq(arm)].copy()
        for ax, (name, col) in zip(axes, strata):
            low = ~sub[col].astype(bool)
            high = sub[col].astype(bool)
            for lab, mk, color in [("Low", low, "#2C7FB8"), ("High", high, "#D95F02")]:
                km = KaplanMeierFitter()
                km.fit(sub.loc[mk, "time"], sub.loc[mk, "event"], label=f"{lab} (n={int(mk.sum())})")
                km.plot_survival_function(ax=ax, ci_show=True, color=color, lw=2.0, alpha=0.95)
            try:
                p = float(logrank_test(sub.loc[low, "time"], sub.loc[high, "time"],
                                       event_observed_A=sub.loc[low, "event"],
                                       event_observed_B=sub.loc[high, "event"]).p_value)
            except Exception:
                p = np.nan
            ax.text(.98, .95, f"log-rank P={p:.3g}" if np.isfinite(p) else "log-rank P=NA",
                    transform=ax.transAxes, ha="right", va="top", fontsize=9,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=.22", facecolor="white", edgecolor="gray"))
            ax.set_title(f"{arm}: {name}", loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("Follow-up (months)"); ax.set_ylabel("LTP-free probability")
            ax.set_ylim(0, 1.03); ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=8, loc="lower left")
        fig.suptitle(f"{arm} arm: LTP-free survival by observed IHC phenotype", fontsize=15, fontweight="bold")
        fig.text(.5, .01, f"n={len(sub)}; observed HSP70, HIF-1A and BCL-2; no biomarker values were imputed. Curves describe prognosis within the {arm} arm.", ha="center", fontsize=9, color="#555")
        fig.tight_layout(rect=[0, .035, 1, .95])
        fig.savefig(OUT / f"Figure_IHC_RawComplete_KM_{suffix}.png", dpi=500, bbox_inches="tight", facecolor="white")
        fig.savefig(OUT / f"Figure_IHC_RawComplete_KM_{suffix}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "IHC_RawComplete_KM_CoreMarkers_Summary.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(rows)


def make_distribution_figures(d):
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False})
    # S29: core-triad distributions by arm and model risk.
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharey=False)
    for r, arm in enumerate(["RFA", "IRE"]):
        sub = d[d.arm == arm]
        for c, m in enumerate(CORE):
            ax = axes[r, c]
            for group, color in [(False, "#2C7FB8"), (True, "#D95F0E")]:
                vals = sub.loc[sub.model_high.eq(group), m].dropna()
                if len(vals):
                    sns.kdeplot(vals, ax=ax, color=color, lw=2, label="Model high" if group else "Model low", fill=False)
            ax.axvline(sub[m].median(), color="black", ls="--", lw=1, label="Observed median" if r == 0 and c == 0 else None)
            ax.set_title(f"{arm}: {DISPLAY[m]}", loc="left", fontweight="bold")
            ax.set_xlabel("Observed marker value"); ax.set_ylabel("Density")
            ax.grid(alpha=.18); ax.legend(frameon=False, fontsize=7) if (r == 0 and c == 0) else None
    fig.suptitle("Complete-triad IHC distributions by treatment arm and LIGHTCURE risk group", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Observed HSP70, HIF-1A and BCL-2 values in all 1,150 patients; no IHC values were imputed.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(OUT / "Figure_IHC_RawComplete_Core_Distributions.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_Core_Distributions.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # S30: additional markers, pairwise observed values only.
    extras = [m for m in MARKERS if m not in CORE]
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    for ax, m in zip(axes.ravel(), extras):
        vals = d[m].dropna()
        if len(vals):
            sns.histplot(vals, bins=min(12, max(3, vals.nunique())), ax=ax, color="#6A51A3", edgecolor="white")
            ax.axvline(vals.median(), color="black", ls="--", lw=1)
            ax.set_title(f"{DISPLAY[m]} (n={len(vals)})", loc="left", fontsize=9, fontweight="bold")
            ax.set_xlabel("Observed value"); ax.set_ylabel("Count")
        else:
            ax.axis("off")
    for ax in axes.ravel()[len(extras):]: ax.axis("off")
    fig.suptitle("Additional IHC marker distributions in the complete-triad cohort", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Each marker uses its observed subset within the 1,150-patient complete-triad cohort; no marker value was imputed.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(OUT / "Figure_IHC_RawComplete_Additional_Distributions.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_Additional_Distributions.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def marker_tables_and_figures(d):
    auc_rows, hr_rows, prog_rows = [], [], []
    for arm in ["RFA", "IRE", "Overall"]:
        sub = d if arm == "Overall" else d[d.arm == arm]
        for m in MARKERS + ["heat_tolerance"]:
            if m == "heat_tolerance":
                score = sub[m].to_numpy(dtype=float); label = "Heat-tolerance triad"
            else:
                score = numeric(sub[m]).to_numpy(dtype=float); label = DISPLAY[m]
            ok = np.isfinite(score) & np.isfinite(sub.event.to_numpy(dtype=float))
            if ok.sum() < 10 or len(np.unique(sub.event.to_numpy(dtype=int)[ok])) < 2:
                continue
            yy = sub.event.to_numpy(dtype=int)[ok]
            ss = score[ok] * DIRECTION.get(m, 1)
            auc, lo, hi = bootstrap_auc(yy, ss)
            auc_rows.append({"Arm": arm, "Marker": label, "Marker_key": m, "N": int(ok.sum()), "Events": int(yy.sum()), "AUROC": auc, "CI_low": lo, "CI_high": hi})
            hr, hlo, hhi, p, n, ev = cox_univ(sub.time.to_numpy(dtype=float)[ok], yy, score[ok])
            hr_rows.append({"Arm": arm, "Marker": label, "Marker_key": m, "N": n, "Events": ev, "HR_per_SD": hr, "CI_low": hlo, "CI_high": hhi, "P": p})
            if m != "heat_tolerance":
                high = sub[m + "_high"].to_numpy(dtype=bool)[ok]
                if high.sum() and (~high).sum():
                    cont = pd.crosstab(high, yy).reindex(index=[False, True], columns=[0, 1], fill_value=0)
                    _, fp = fisher_exact(cont.to_numpy())
                    r_hi = yy[high].mean(); r_lo = yy[~high].mean()
                    prog_rows.append({"Arm": arm, "Marker": label, "Marker_key": m, "N_high": int(high.sum()), "N_low": int((~high).sum()), "LTP_high_pct": float(r_hi * 100), "LTP_low_pct": float(r_lo * 100), "Rate_ratio": float(r_hi / r_lo) if r_lo > 0 else np.nan, "P_Fisher": float(fp)})
    auc_df = pd.DataFrame(auc_rows); hr_df = pd.DataFrame(hr_rows); prog_df = pd.DataFrame(prog_rows)
    if len(prog_df): prog_df["Q_FDR"] = prog_df.groupby("Arm")["P_Fisher"].transform(lambda s: bh_q(s.values))
    if len(hr_df): hr_df["Q_FDR"] = hr_df.groupby("Arm")["P"].transform(lambda s: bh_q(s.values))
    if len(auc_df): auc_df.to_csv(OUT / "IHC_RawComplete_Marker_AUROC_AllObserved.csv", index=False, encoding="utf-8-sig")
    hr_df.to_csv(OUT / "IHC_RawComplete_Marker_HR_AllObserved.csv", index=False, encoding="utf-8-sig")
    prog_df.to_csv(OUT / "IHC_RawComplete_Marker_Prognosis_AllObserved.csv", index=False, encoding="utf-8-sig")

    # S41 AUROC forest (all markers with observed values, arm-specific).
    plot = auc_df[auc_df.Arm.isin(["RFA", "IRE"])].copy()
    order = [m for m in MARKERS + ["heat_tolerance"] if m in plot.Marker_key.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 8.2), sharex=True)
    for ax, arm, color in zip(axes, ["RFA", "IRE"], ["#1878B8", "#E97624"]):
        s = plot[plot.Arm == arm].set_index("Marker_key").reindex(order).dropna(subset=["AUROC"]).reset_index()
        y = np.arange(len(s))
        ax.errorbar(s.AUROC, y, xerr=[s.AUROC - s.CI_low, s.CI_high - s.AUROC], fmt="o", color=color, ecolor="#777", elinewidth=1.7, capsize=3, ms=5)
        ax.axvline(.5, color="black", ls="--", lw=1)
        ax.set_yticks(y, [DISPLAY.get(m, m) for m in s.Marker_key]); ax.invert_yaxis(); ax.set_xlim(.30, .95); ax.set_xlabel("AUROC for LTP"); ax.set_title(f"{arm} arm", loc="left", fontweight="bold"); ax.grid(axis="x", alpha=.2)
        if len(s): ax.text(.99, .98, f"n={int(s.N.iloc[0])}; events={int(s.Events.iloc[0])}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#555")
    fig.suptitle("Arm-specific marker discrimination in the complete-triad IHC cohort", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Observed marker values; marker-specific missing values were excluded. Error bars show bootstrap 95% CIs.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_AUROC_ArmSpecific.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_AUROC_ArmSpecific.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # S43 HR forest.
    plot = hr_df[hr_df.Arm.isin(["RFA", "IRE"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 8.2), sharex=True)
    for ax, arm, color in zip(axes, ["RFA", "IRE"], ["#1878B8", "#E97624"]):
        s = plot[plot.Arm == arm].set_index("Marker_key").reindex(order).dropna(subset=["HR_per_SD"]).reset_index()
        y = np.arange(len(s))
        ax.errorbar(s.HR_per_SD, y, xerr=[s.HR_per_SD - s.CI_low, s.CI_high - s.HR_per_SD], fmt="o", color=color, ecolor="#777", elinewidth=1.7, capsize=3, ms=5)
        ax.axvline(1, color="black", ls="--", lw=1); ax.set_yticks(y, [DISPLAY.get(m, m) for m in s.Marker_key]); ax.invert_yaxis(); ax.set_xlim(.35, 4.5); ax.set_xlabel("Hazard ratio per 1-SD increase"); ax.set_title(f"{arm} arm", loc="left", fontweight="bold"); ax.grid(axis="x", alpha=.2)
    fig.suptitle("Arm-specific marker prognostic associations in the complete-triad IHC cohort", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Observed marker values standardized within arm; marker-specific missing values were excluded. Error bars show 95% CIs.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_HR_ArmSpecific.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_HR_ArmSpecific.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return auc_df, hr_df, prog_df


def correlations_and_modules(d):
    # S42 pairwise marker correlation.
    corr_rows = []
    for i, m1 in enumerate(MARKERS):
        for m2 in MARKERS[i + 1:]:
            ok = d[[m1, m2]].notna().all(axis=1)
            if ok.sum() < 10: continue
            r, p = spearmanr(numeric(d.loc[ok, m1]), numeric(d.loc[ok, m2]))
            corr_rows.append({"Marker_1": DISPLAY[m1], "Marker_2": DISPLAY[m2], "Marker_1_key": m1, "Marker_2_key": m2, "N_pairwise": int(ok.sum()), "rho": float(r), "P": float(p)})
    corr = pd.DataFrame(corr_rows); corr["Q_FDR"] = bh_q(corr.P.values) if len(corr) else []
    corr.to_csv(OUT / "IHC_RawComplete_Marker_Correlation.csv", index=False, encoding="utf-8-sig")
    mat = pd.DataFrame(index=[DISPLAY[m] for m in MARKERS], columns=[DISPLAY[m] for m in MARKERS], dtype=float)
    np.fill_diagonal(mat.values, 1.0)
    for _, row in corr.iterrows(): mat.loc[row.Marker_1, row.Marker_2] = row.rho; mat.loc[row.Marker_2, row.Marker_1] = row.rho
    fig, ax = plt.subplots(figsize=(11, 9)); sns.heatmap(mat, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6}, cbar_kws={"label": "Spearman rho"}, ax=ax); ax.set_title("Observed pairwise correlations among IHC markers", loc="left", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_Correlation.png", dpi=500, bbox_inches="tight", facecolor="white"); fig.savefig(OUT / "Figure_IHC_RawComplete_Marker_Correlation.pdf", bbox_inches="tight", facecolor="white"); plt.close(fig)

    # Module tertile survival, calculated only when all module members are observed.
    modules = {
        "Heat tolerance": CORE,
        "Invasiveness & stemness": ["CK19", "CK7", "GPC_3", "MMP_9", "VEGF", "E_cadherin"],
        "Proliferation": ["Ki_67"],
        "Immune microenvironment": ["CD8", "PD_1"],
        "Differentiation & architecture": ["MVI", "MTM", "CD34", "Reticulin_stain"],
    }
    module_scores = {}
    for name, members in modules.items():
        members = [m for m in members if m in d.columns]
        ok = d[members].notna().all(axis=1)
        if ok.sum() < 20: continue
        z = d.loc[ok, [m + "_z" for m in members]].mean(axis=1)
        z = (z - z.mean()) / (z.std(ddof=0) or 1.0)
        module_scores[name] = (ok, z)
    module_rows = []

    def draw_arm(arm, filename):
        # Do not leave an apparently empty panel when a module has too few
        # complete observations to form two interpretable tertiles.  The
        # previous fixed 2x3 layout displayed the non-estimable invasiveness
        # module as a blank plot, which could be mistaken for a failed export.
        valid = []
        for name, (ok, score) in module_scores.items():
            ix_arm = d.arm.eq(arm) & ok
            sub = d.loc[ix_arm].copy(); ss = score.loc[ix_arm]
            if len(sub) < 10 or ss.nunique() < 3:
                continue
            q1, q2 = ss.quantile([1/3, 2/3]); g = np.digitize(ss, [q1, q2])
            if sum(int((g == gi).sum() >= 5) for gi in (0, 1, 2)) >= 2:
                valid.append((name, sub, ss, g))
        ncol = 2
        nrow = max(1, int(np.ceil(len(valid) / ncol)))
        fig, axes = plt.subplots(nrow, ncol, figsize=(13.0, 4.5 * nrow), sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for k, (name, sub, ss, g) in enumerate(valid):
            ax = axes[k]
            for gi, col in zip([0, 1, 2], ["#2C7FB8", "#E6AB02", "#D95F0E"]):
                mk = g == gi
                if mk.sum() < 5: continue
                km = KaplanMeierFitter(); km.fit(sub.loc[mk, "time"], sub.loc[mk, "event"], label=f"T{gi+1} (n={int(mk.sum())})")
                km.plot_survival_function(ax=ax, ci_show=False, color=col, lw=1.8)
                module_rows.append({"Arm": arm, "Module": name, "Tertile": f"T{gi+1}", "N": int(mk.sum()), "Events": int(sub.loc[mk, "event"].sum()), "LTP_pct": float(sub.loc[mk, "event"].mean()*100)})
            try:
                p = float(multivariate_logrank_test(sub.time, g, event_observed=sub.event).p_value)
            except Exception: p = np.nan
            ax.text(.98, .95, f"log-rank P={p:.3g}" if np.isfinite(p) else "log-rank P=NA", transform=ax.transAxes, ha="right", va="top", fontsize=8, fontweight="bold", bbox=dict(boxstyle="round,pad=.22", facecolor="white", edgecolor="gray")); ax.set_title(f"{arm}: {name}", loc="left", fontsize=10, fontweight="bold"); ax.set_xlabel("Follow-up (months)"); ax.set_ylabel("LTP-free probability" if k % ncol == 0 else ""); ax.set_ylim(0,1.03); ax.grid(alpha=.2); ax.legend(frameon=False, fontsize=7, loc="lower left")
        for ax in axes[len(valid):]: ax.axis("off")
        fig.suptitle(f"{arm} arm: LTP-free survival by observed IHC pathway-module tertiles", fontsize=14, fontweight="bold")
        fig.text(.5,.01,"Module scores used only observed values; patients missing any member of a module were excluded from that module. Modules with insufficient complete observations were omitted.",ha="center",fontsize=9,color="#555")
        fig.tight_layout(rect=[0,.035,1,.95]); fig.savefig(OUT/(filename+".png"),dpi=500,bbox_inches="tight",facecolor="white"); fig.savefig(OUT/(filename+".pdf"),bbox_inches="tight",facecolor="white"); plt.close(fig)

    draw_arm("RFA", "Figure_IHC_RawComplete_Module_Tertile_KM_RFA")
    draw_arm("IRE", "Figure_IHC_RawComplete_Module_Tertile_KM_IRE")
    pd.DataFrame(module_rows).to_csv(OUT / "IHC_RawComplete_Module_Tertile_Summary.csv", index=False, encoding="utf-8-sig")
    return corr, module_rows, module_scores


def imaging_correlations_and_incremental(d):
    rows = []
    use_imaging = [c for c in IMAGING_FOR_HEATMAP if c in d.columns]
    for iv in use_imaging:
        x = numeric(d[iv])
        for m in MARKERS:
            ok = x.notna() & d[m].notna()
            if ok.sum() < 20 or x[ok].nunique() < 2 or d.loc[ok, m].nunique() < 2: continue
            r, p = spearmanr(x[ok], numeric(d.loc[ok, m])); rows.append({"Imaging": iv, "Marker": DISPLAY[m], "Marker_key": m, "N_pairwise": int(ok.sum()), "Corr": float(r), "P": float(p)})
    corr = pd.DataFrame(rows); corr["Q_FDR"] = bh_q(corr.P.values) if len(corr) else []
    corr.to_csv(OUT / "IHC_RawComplete_Imaging_Biology_Correlation.csv", index=False, encoding="utf-8-sig")
    if len(corr):
        piv = corr.pivot_table(index="Imaging", columns="Marker", values="Corr")
        fig, ax = plt.subplots(figsize=(14, 8)); sns.heatmap(piv, annot=True, fmt=".2f", cmap="RdBu_r", center=0, cbar_kws={"label":"Spearman rho"}, ax=ax); ax.set_title("Observed imaging-to-IHC associations in the complete-triad cohort", loc="left", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "Figure_IHC_RawComplete_Imaging_Biology_Heatmap.png",dpi=500,bbox_inches="tight",facecolor="white"); fig.savefig(OUT / "Figure_IHC_RawComplete_Imaging_Biology_Heatmap.pdf",bbox_inches="tight",facecolor="white"); plt.close(fig)

    # Clinical-only versus complete-triad incremental value (all three markers and clinical core observed).
    Xc = pd.DataFrame({c: numeric(d[c]) for c in CLINICAL if c in d.columns})
    Xc = pd.get_dummies(Xc, columns=[c for c in ["Sex", "Etiology", "Recurrence_or_Primary", "Portal_Hypertension"] if c in Xc.columns], drop_first=False)
    Xc = Xc.apply(pd.to_numeric, errors="coerce")
    triad = d[[m + "_z" for m in CORE]].copy()
    ok = Xc.notna().all(axis=1) & triad.notna().all(axis=1) & d.event.notna()
    Xc = Xc.loc[ok].to_numpy(dtype=float); Xt = np.column_stack([Xc, triad.loc[ok].to_numpy(dtype=float)]); y = d.loc[ok, "event"].to_numpy(dtype=int)
    p_old = np.zeros(len(y)); p_new = np.zeros(len(y)); skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in skf.split(Xt, y):
        sc = StandardScaler().fit(Xt[tr]); old = LogisticRegression(max_iter=4000, C=1.0, class_weight="balanced", random_state=SEED); new = LogisticRegression(max_iter=4000, C=.3, class_weight="balanced", random_state=SEED); old.fit(sc.transform(Xt[tr])[:, :Xc.shape[1]], y[tr]); new.fit(sc.transform(Xt[tr]), y[tr]); p_old[te] = old.predict_proba(sc.transform(Xt[te])[:, :Xc.shape[1]])[:, 1]; p_new[te] = new.predict_proba(sc.transform(Xt[te]))[:, 1]
    a_old, lo_old, hi_old = bootstrap_auc(y, p_old); a_new, lo_new, hi_new = bootstrap_auc(y, p_new)
    incr = pd.DataFrame([{"Model_old":"Clinical core", "Model_new":"Clinical core + complete IHC triad", "N":int(len(y)), "Events":int(y.sum()), "AUROC_old":a_old, "AUROC_new":a_new, "AUROC_old_CI_low":lo_old, "AUROC_old_CI_high":hi_old, "AUROC_new_CI_low":lo_new, "AUROC_new_CI_high":hi_new, "Delta_AUROC":a_new-a_old}])
    incr.to_csv(OUT / "IHC_RawComplete_Incremental_Value.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7.5, 5.2)); vals=[a_old,a_new]; labels=["Clinical core","Clinical core +\ncomplete IHC triad"]; bars=ax.bar(labels,vals,color=["#7F8C8D","#1878B8"],edgecolor="black",width=.55); ax.set_ylim(.4,1.0); ax.set_ylabel("Cross-validated AUROC for LTP"); ax.set_title("Incremental value of the complete IHC triad",loc="left",fontweight="bold"); ax.axhline(.5,color="black",ls="--",lw=1); [ax.text(b.get_x()+b.get_width()/2,v+.015,f"{v:.3f}",ha="center",fontweight="bold") for b,v in zip(bars,vals)]; ax.grid(alpha=.18,axis="y"); fig.tight_layout(); fig.savefig(OUT / "Figure_IHC_RawComplete_Incremental_Value.png",dpi=500,bbox_inches="tight",facecolor="white"); fig.savefig(OUT / "Figure_IHC_RawComplete_Incremental_Value.pdf",bbox_inches="tight",facecolor="white"); plt.close(fig)
    return corr, incr


def interaction_and_subgroups(d):
    # Core treatment interactions in the complete-triad cohort.
    # Keep the prespecified adjustment set used in the manuscript's
    # interaction analysis; this is intentionally narrower than the full
    # clinical extraction panel.
    covars = [c for c in ["Age", "Maximum_diameter", "Number_of_lesions",
                          "Preop_AFP", "Etiology", "Portal_Hypertension",
                          "subcapsular"] if c in d.columns]
    base = pd.DataFrame({"time":d.time, "event":d.event, "Treatment":d.arm.eq("IRE").astype(int), "HSP70":d.HSP70_z, "Heat":d.heat_tolerance})
    for c in covars: base[c] = numeric(d[c])
    inter_rows=[]
    for name, col in [("HSP70", "HSP70"), ("Heat-tolerance triad", "Heat")]:
        x=base[["time","event","Treatment",col]+covars].replace([np.inf,-np.inf],np.nan).dropna().copy(); x["Interaction"]=(x[col] > x[col].median()).astype(int)*x.Treatment
        formula=f"{col} + Treatment + Interaction" + "".join([f" + {c}" for c in covars]); formula0=f"{col} + Treatment" + "".join([f" + {c}" for c in covars])
        try:
            c1=CoxPHFitter(penalizer=.01).fit(x,"time","event",formula=formula); c0=CoxPHFitter(penalizer=.01).fit(x,"time","event",formula=formula0); r=c1.summary.loc["Interaction"]; lr=2*(c1.log_likelihood_-c0.log_likelihood_); inter_rows.append({"Marker":name,"HR_interaction":float(np.exp(r["coef"])),"CI_low":float(np.exp(r["coef lower 95%"])),"CI_high":float(np.exp(r["coef upper 95%"])),"LR_stat":float(lr),"P_interaction":float(1-stats.chi2.cdf(max(lr,0),1)),"N":len(x),"Events":int(x.event.sum()),"Adjusted":", ".join(covars)})
        except Exception as e:
            inter_rows.append({"Marker":name,"HR_interaction":np.nan,"CI_low":np.nan,"CI_high":np.nan,"LR_stat":np.nan,"P_interaction":np.nan,"N":len(x),"Events":int(x.event.sum()),"Adjusted":", ".join(covars),"Error":str(e)[:120]})
    inter=pd.DataFrame(inter_rows); inter.to_csv(OUT / "IHC_RawComplete_Treatment_Marker_Interaction.csv",index=False,encoding="utf-8-sig")
    # Descriptive subgroup treatment risk contrasts.
    subs={"HSP70 High":d.HSP70_high,"Heat triad High":d.heat_high,"Model-B High risk":d.model_high}
    for m in ["HIF_1A","BCL_2","CK19","MVI","MTM","CD34","E_cadherin"]:
        subs[f"{DISPLAY[m]} High"] = d[m+"_high"]
    rows=[]
    for name, mask in subs.items():
        mask=mask.astype(bool)
        r=d[(d.arm=="RFA")&mask]; i=d[(d.arm=="IRE")&mask]
        if len(r)<5 or len(i)<5: continue
        rr=(i.event.mean()/r.event.mean()) if r.event.mean()>0 else np.nan
        ev=rr if np.isfinite(rr) else np.nan
        evalue=ev+math.sqrt(ev*(ev-1)) if np.isfinite(ev) and ev>1 else (1.0 if np.isfinite(ev) else np.nan)
        rows.append({"Subgroup":name,"N_RFA":len(r),"N_IRE":len(i),"Events_RFA":int(r.event.sum()),"Events_IRE":int(i.event.sum()),"LTP_RFA":float(r.event.mean()),"LTP_IRE":float(i.event.mean()),"RiskRatio_IRE_vs_RFA":rr,"E_value":evalue})
    subdf=pd.DataFrame(rows); subdf.to_csv(OUT / "IHC_RawComplete_Subgroup_Treatment_Contrast.csv",index=False,encoding="utf-8-sig")
    return inter, subdf


def complete_triad_adjusted_cox(d):
    """Arm-specific Cox estimates for the three observed core markers.

    This replaces the prior 16-marker complete-case plot.  A joint 16-marker
    analysis would be based on an effectively empty complete-case set and is
    therefore not a valid representation of the 1,150-patient cohort.
    """
    rows = []
    for arm in ["RFA", "IRE"]:
        sub = d[d.arm.eq(arm)].copy()
        cols = ["time", "event"] + [m + "_z" for m in CORE]
        x = sub[cols].replace([np.inf, -np.inf], np.nan).dropna()
        if len(x) < 30 or x.event.sum() < 3:
            continue
        try:
            cph = CoxPHFitter(penalizer=.05).fit(x, "time", "event")
            for m in CORE:
                r = cph.summary.loc[m + "_z"]
                rows.append({"Arm": arm, "Marker": DISPLAY[m], "N": len(x), "Events": int(x.event.sum()),
                             "Adjusted_HR_per_SD": float(np.exp(r["coef"])),
                             "CI_low": float(np.exp(r["coef lower 95%"])),
                             "CI_high": float(np.exp(r["coef upper 95%"])), "P": float(r["p"])})
        except Exception as e:
            for m in CORE:
                rows.append({"Arm": arm, "Marker": DISPLAY[m], "N": len(x), "Events": int(x.event.sum()), "Adjusted_HR_per_SD": np.nan, "CI_low": np.nan, "CI_high": np.nan, "P": np.nan, "Error": str(e)[:120]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "IHC_RawComplete_CoreTriad_AdjustedCox.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True)
    for ax, arm in zip(axes, ["RFA", "IRE"]):
        z = df[df.Arm.eq(arm)].copy()
        if z.empty:
            ax.axis("off"); continue
        y = np.arange(len(z))[::-1]
        ax.axvline(1, color="black", ls="--", lw=1)
        for yy, (_, r) in zip(y, z.iterrows()):
            if np.isfinite(r.Adjusted_HR_per_SD):
                ax.plot([r.CI_low, r.CI_high], [yy, yy], color="#888", lw=2)
                ax.scatter(r.Adjusted_HR_per_SD, yy, color="#C23B32", s=38, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(z.Marker); ax.set_xlim(.4, 2.0)
        ax.set_title(f"{arm} arm", loc="left", fontweight="bold"); ax.set_xlabel("Adjusted hazard ratio per observed marker SD")
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("Mutually adjusted core-triad marker associations", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "HSP70, HIF-1A and BCL-2 were jointly modelled using observed values; no biomarker values were imputed.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, .04, 1, .94])
    fig.savefig(OUT / "Figure_IHC_RawComplete_CoreTriad_AdjustedCox.png", dpi=500, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure_IHC_RawComplete_CoreTriad_AdjustedCox.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return df


def write_manifest(d, id_col, files):
    meta={"source_workbook":str(RAW_XLSX),"source_sheet":"Main_Imputed","cohort_definition":"Observed HSP70, HIF-1A and BCL-2 all present","n":int(len(d)),"by_arm":d.arm.value_counts().to_dict(),"events":int(d.event.sum()),"no_biomarker_imputation":True,"id_column":str(id_col),"outputs":files}
    (OUT / "IHC_RawComplete_Appendix_Metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    d, id_col = load_cohort()
    print(f"Complete-triad IHC cohort: n={len(d)}; arms={d.arm.value_counts().to_dict()}; events={int(d.event.sum())}")
    make_km_panel(d)
    make_distribution_figures(d)
    marker_tables_and_figures(d)
    correlations_and_modules(d)
    imaging_correlations_and_incremental(d)
    interaction_and_subgroups(d)
    complete_triad_adjusted_cox(d)
    write_manifest(d, id_col, [p.name for p in OUT.glob("IHC_RawComplete_*")])
    print("done")
