# -*- coding: utf-8 -*-
"""Additional real-data outputs for the LIGHTCURE prospective shadow validation.

The script reads the predictions and metrics written by ``9LIGHTCURE 前瞻性验证脚本.py``.
It never simulates outcomes or refits the model.  All denominators are restricted to
the landmark-specific eligible set used by the primary validation script.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics import roc_auc_score, average_precision_score

from lightcure_paths import result_dir


TP_ORDER = ["T0", "T1M", "T1", "T3"]
# Use a publication-facing sequential landmark notation.  The internal
# analysis keys remain T0/T1M/T1/T3 so no model or outcome calculation changes.
TP_LABEL = {"T0": "T0\nBaseline", "T1M": "T1\n1 month",
            "T1": "T2\n3 months", "T3": "T3\n6 months"}
TP_SHORT = {"T0": "T0", "T1M": "T1", "T1": "T2", "T3": "T3"}
GROUP_ORDER = ["Low", "Intermediate", "High"]
GROUP_COLORS = {"Low": "#4C78A8", "Intermediate": "#F2CF5B", "High": "#E45756"}
TP_COLORS = {"T0": "#00468B", "T1M": "#4DBBD5", "T1": "#00A087", "T3": "#ED0000"}


def _wilson(successes, total, z=1.959963984540054):
    if total <= 0:
        return np.nan, np.nan
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _bootstrap_ci(y, p, metric, seed, n_boot=2000):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(y) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], p[idx]
        if metric in ("AUC", "AUPRC") and len(np.unique(yy)) < 2:
            continue
        try:
            if metric == "AUC":
                values.append(roc_auc_score(yy, pp))
            elif metric == "AUPRC":
                values.append(average_precision_score(yy, pp))
            elif metric == "Brier":
                values.append(float(np.mean((yy - pp) ** 2)))
        except Exception:
            continue
    if len(values) < 100:
        return np.nan, np.nan
    return tuple(np.quantile(values, [0.025, 0.975]))


def _format_axes(ax):
    ax.grid(alpha=0.18, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, out_dir, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _landmark_tables(pred, metrics):
    rows = []
    calibration = []
    completeness = []
    for i, tp in enumerate(TP_ORDER):
        if tp not in metrics or metrics[tp] is None:
            continue
        m = metrics[tp]
        eligible = pred[f"Eligible_{tp}"].astype(bool)
        y = pred.loc[eligible, f"Label_{tp}"].astype(int).to_numpy()
        p = pred.loc[eligible, f"P_LTP_{tp}_cal"].astype(float).to_numpy()
        auc_lo, auc_hi = _bootstrap_ci(y, p, "AUC", 8800 + i)
        ap_lo, ap_hi = _bootstrap_ci(y, p, "AUPRC", 9900 + i)
        br_lo, br_hi = _bootstrap_ci(y, p, "Brier", 11000 + i)
        observed = float(y.mean()) if len(y) else np.nan
        predicted = float(p.mean()) if len(p) else np.nan
        obs_lo, obs_hi = _wilson(int(y.sum()), len(y))
        rows.append({
            "Timepoint": tp, "Label": TP_LABEL[tp].replace("\n", " "),
            "N": int(len(y)), "Events": int(y.sum()),
            "Event_rate": observed, "Mean_predicted_risk": predicted,
            "AUC": m["AUC"], "AUC_95CI_Lower": auc_lo, "AUC_95CI_Upper": auc_hi,
            "AUPRC": m["AUPRC"], "AUPRC_95CI_Lower": ap_lo, "AUPRC_95CI_Upper": ap_hi,
            "Brier": m["Brier"], "Brier_95CI_Lower": br_lo, "Brier_95CI_Upper": br_hi,
            "Calibration_slope": m["Calib_Slope"],
            "Calibration_intercept": m["Calib_Intercept"],
            "Observed_expected_ratio": m["Obs_Exp"],
            "Threshold": m["Threshold"], "Threshold_source": m["Threshold_Source"],
        })
        calibration.append({
            "Timepoint": tp, "Label": TP_LABEL[tp].replace("\n", " "),
            "N": int(len(y)), "Events": int(y.sum()),
            "Observed_event_rate": observed, "Observed_rate_95CI_Lower": obs_lo,
            "Observed_rate_95CI_Upper": obs_hi, "Mean_predicted_risk": predicted,
            "Calibration_slope": m["Calib_Slope"],
            "Calibration_intercept": m["Calib_Intercept"],
            "Observed_expected_ratio": m["Obs_Exp"], "Brier_score": m["Brier"],
        })
        completeness.append({
            "Timepoint": tp, "Label": TP_LABEL[tp].replace("\n", " "),
            "Predicted_N": int(pred[f"P_LTP_{tp}_cal"].notna().sum()),
            "Eligible_N": int(eligible.sum()),
            "Median_completeness_percent": float(pred.loc[eligible, f"Completeness_{tp}"].median()),
            "Q1_completeness_percent": float(pred.loc[eligible, f"Completeness_{tp}"].quantile(0.25)),
            "Q3_completeness_percent": float(pred.loc[eligible, f"Completeness_{tp}"].quantile(0.75)),
            "Complete_case_N": int((pred.loc[eligible, f"Completeness_{tp}"] >= 100 - 1e-9).sum()),
        })
    return pd.DataFrame(rows), pd.DataFrame(calibration), pd.DataFrame(completeness)


def _risk_tables(pred):
    strata = []
    for tp in TP_ORDER:
        eligible = pred[f"Eligible_{tp}"].astype(bool)
        d = pred.loc[eligible, [f"Label_{tp}", f"P_LTP_{tp}_cal", f"Risk_Group_{tp}"]].copy()
        d.columns = ["Outcome", "Predicted_risk", "Risk_group"]
        for group in GROUP_ORDER:
            g = d[d["Risk_group"] == group]
            strata.append({
                "Timepoint": tp, "Label": TP_LABEL[tp].replace("\n", " "),
                "Risk_group": group, "N": int(len(g)),
                "Events": int(g["Outcome"].sum()) if len(g) else 0,
                "Observed_event_rate": float(g["Outcome"].mean()) if len(g) else np.nan,
                "Mean_predicted_risk": float(g["Predicted_risk"].mean()) if len(g) else np.nan,
            })

    transitions = []
    for a, b in zip(TP_ORDER[:-1], TP_ORDER[1:]):
        mask = (pred[f"Eligible_{a}"].astype(bool) & pred[f"Eligible_{b}"].astype(bool) &
                pred[f"Risk_Group_{a}"].notna() & pred[f"Risk_Group_{b}"].notna())
        d = pred.loc[mask, [f"Risk_Group_{a}", f"Risk_Group_{b}"]]
        total = len(d)
        for fr in GROUP_ORDER:
            denom = int((d.iloc[:, 0] == fr).sum())
            for to in GROUP_ORDER:
                n = int(((d.iloc[:, 0] == fr) & (d.iloc[:, 1] == to)).sum())
                transitions.append({
                    "From_timepoint": a, "To_timepoint": b,
                    "From_group": fr, "To_group": to, "N": n,
                    "Percent_of_from_group": (100 * n / denom) if denom else np.nan,
                    "Percent_of_transition_set": (100 * n / total) if total else np.nan,
                })
    return pd.DataFrame(strata), pd.DataFrame(transitions)


def _plot_landmark_overview(pred, metrics, out_dir, landmark_df, calibration_df, completeness_df):
    available = landmark_df["Timepoint"].tolist()
    x = np.arange(len(available))
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(x, landmark_df["AUC"], marker="o", lw=2.2, color="#00468B", label="AUROC")
    ax.plot(x, landmark_df["AUPRC"], marker="s", lw=2.0, color="#ED0000", label="AUPRC")
    for i, v in enumerate(landmark_df["AUC"]):
        ax.text(i, v + 0.035, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Discrimination"); ax.set_title("A  Landmark discrimination", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=8); _format_axes(ax)

    ax = axes[0, 1]
    ax.plot(x, landmark_df["Brier"], marker="o", lw=2, color="#00A087", label="Brier score")
    ax2 = ax.twinx()
    ax2.plot(x, landmark_df["Calibration_slope"], marker="D", lw=1.8, color="#E69F00", label="Calibration slope")
    ax2.axhline(1, color="#777777", ls="--", lw=0.9)
    ax.set_ylim(0, max(0.2, float(landmark_df["Brier"].max()) * 1.35)); ax2.set_ylim(0, max(1.6, float(landmark_df["Calibration_slope"].max()) * 1.25))
    ax.set_ylabel("Brier score"); ax2.set_ylabel("Calibration slope"); ax.set_title("B  Calibration over time", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); _format_axes(ax); ax2.spines["top"].set_visible(False)
    handles, labels = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(handles + h2, labels + l2, frameon=False, fontsize=7, loc="upper left")

    ax = axes[0, 2]
    ax.plot(x, calibration_df["Observed_event_rate"], marker="o", lw=2, color="#ED0000", label="Observed event rate")
    ax.plot(x, calibration_df["Mean_predicted_risk"], marker="s", lw=2, color="#00468B", label="Mean predicted risk")
    for i, row in calibration_df.iterrows():
        ax.vlines(i, row["Observed_rate_95CI_Lower"], row["Observed_rate_95CI_Upper"], color="#ED0000", lw=2)
    ax.set_ylim(0, max(0.25, float(max(calibration_df["Observed_rate_95CI_Upper"].max(), calibration_df["Mean_predicted_risk"].max())) * 1.35))
    ax.set_ylabel("Risk"); ax.set_title("C  Observed versus predicted risk", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)

    ax = axes[1, 0]
    for metric, color, marker in [("Recall", "#00A087", "^"), ("Specificity", "#00468B", "s"), ("Precision", "#ED0000", "o"), ("NPV", "#E69F00", "D")]:
        vals = [metrics[t][metric] for t in available]
        ax.plot(x, vals, marker=marker, lw=1.8, color=color, label=metric if metric != "Recall" else "Sensitivity")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Estimate"); ax.set_title("D  Operating characteristics", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7, ncol=2); _format_axes(ax)

    ax = axes[1, 1]
    nvals = landmark_df["N"].to_numpy(); events = landmark_df["Events"].to_numpy()
    ax.bar(x - 0.18, nvals, 0.36, color="#6E6E6E", label="Eligible patients")
    ax.bar(x + 0.18, events, 0.36, color="#ED0000", label="Events")
    for i, (n, e) in enumerate(zip(nvals, events)):
        ax.text(i - 0.18, n + 2, str(int(n)), ha="center", fontsize=8)
        ax.text(i + 0.18, e + 2, str(int(e)), ha="center", fontsize=8)
    ax.set_ylabel("Count"); ax.set_title("E  Landmark sample size", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)

    ax = axes[1, 2]
    for i, tp in enumerate(available):
        vals = pred.loc[pred[f"Eligible_{tp}"].astype(bool), f"Completeness_{tp}"].dropna().to_numpy()
        ax.boxplot(vals, positions=[i], widths=0.48, patch_artist=True,
                   boxprops={"facecolor": TP_COLORS.get(tp, "#777777"), "alpha": 0.60},
                   medianprops={"color": "black", "lw": 1.5}, whiskerprops={"color": "#555555"},
                   capprops={"color": "#555555"}, flierprops={"marker": ".", "alpha": 0.25})
    ax.set_ylim(0, 105); ax.set_ylabel("Observed feature completeness (%)")
    ax.set_title("F  Data completeness by landmark", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); _format_axes(ax)
    fig.suptitle("LIGHTCURE prospective shadow validation: landmark overview", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "Figure_Prospective_Landmark_Overview")


def _plot_risk_dynamics(pred, out_dir, strata_df, transitions_df):
    available = [t for t in TP_ORDER if f"P_LTP_{t}_cal" in pred.columns]
    x = np.arange(len(available))
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    for _, row in pred.iterrows():
        vals = [row.get(f"P_LTP_{tp}_cal", np.nan) if bool(row.get(f"Eligible_{tp}", False)) else np.nan for tp in available]
        if np.isfinite(vals).sum() >= 2:
            ax.plot(x, vals, color="#9ECAE1", alpha=0.10, lw=0.7)
    med, q1, q3 = [], [], []
    for tp in available:
        vals = pred.loc[pred[f"Eligible_{tp}"].astype(bool), f"P_LTP_{tp}_cal"].dropna().to_numpy()
        med.append(np.median(vals)); q1.append(np.quantile(vals, 0.25)); q3.append(np.quantile(vals, 0.75))
    ax.fill_between(x, q1, q3, color="#2A9D8F", alpha=0.20, label="IQR")
    ax.plot(x, med, color="#00796B", marker="o", lw=2.2, label="Median predicted risk")
    all_risk_max = max(float(q3[-1]), *[
        float(pred.loc[pred[f"Eligible_{tp}"].astype(bool), f"P_LTP_{tp}_cal"].max())
        for tp in available
    ])
    ax.set_ylim(0, min(1.0, max(0.3, all_risk_max * 1.12))); ax.set_ylabel("Calibrated predicted risk")
    ax.set_title("A  Individual risk trajectories", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)

    ax = axes[0, 1]
    bottom = np.zeros(len(available))
    for group in GROUP_ORDER:
        vals = [strata_df.query("Timepoint == @tp and Risk_group == @group")["N"].iloc[0] if len(strata_df.query("Timepoint == @tp and Risk_group == @group")) else 0 for tp in available]
        ax.bar(x, vals, bottom=bottom, color=GROUP_COLORS[group], label=group)
        bottom += np.asarray(vals)
    ax.set_ylabel("Eligible patients"); ax.set_title("B  Risk-group distribution", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)

    ax = axes[0, 2]
    for group in GROUP_ORDER:
        sub = strata_df[strata_df["Risk_group"] == group]
        vals = [sub.loc[sub["Timepoint"] == tp, "Observed_event_rate"].iloc[0] if len(sub[sub["Timepoint"] == tp]) else np.nan for tp in available]
        ax.plot(x, vals, marker="o", lw=1.8, color=GROUP_COLORS[group], label=group)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Observed event rate"); ax.set_title("C  Outcome rate by risk group", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)

    ax = axes[1, 0]
    for j, (a, b) in enumerate(zip(available[:-1], available[1:])):
        sub = transitions_df[(transitions_df["From_timepoint"] == a) & (transitions_df["To_timepoint"] == b)]
        mat = np.zeros((3, 3))
        for i, fr in enumerate(GROUP_ORDER):
            for k, to in enumerate(GROUP_ORDER):
                z = sub[(sub["From_group"] == fr) & (sub["To_group"] == to)]
                mat[i, k] = z["Percent_of_from_group"].iloc[0] if len(z) else np.nan
        im = ax.imshow(mat, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        for i in range(3):
            for k in range(3):
                if np.isfinite(mat[i, k]):
                    ax.text(k, i, f"{mat[i,k]:.0f}%", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(3), GROUP_ORDER, rotation=25); ax.set_yticks(range(3), GROUP_ORDER)
        ax.set_xlabel(f"To {TP_SHORT.get(b, b)}"); ax.set_ylabel(f"From {TP_SHORT.get(a, a)}")
        ax.set_title("D  Adjacent landmark transitions", loc="left", fontweight="bold")
        break
    else:
        ax.text(0.5, 0.5, "No paired transitions", ha="center", va="center", transform=ax.transAxes); ax.axis("off")

    ax = axes[1, 1]
    # Show the full T0-to-last transition when available; otherwise the last adjacent interval.
    if len(available) >= 2:
        a, b = available[0], available[-1]
        sub = transitions_df[(transitions_df["From_timepoint"] == a) & (transitions_df["To_timepoint"] == b)]
        if len(sub) == 0:
            a, b = available[-2], available[-1]
            sub = transitions_df[(transitions_df["From_timepoint"] == a) & (transitions_df["To_timepoint"] == b)]
        mat = np.zeros((3, 3))
        for i, fr in enumerate(GROUP_ORDER):
            for k, to in enumerate(GROUP_ORDER):
                z = sub[(sub["From_group"] == fr) & (sub["To_group"] == to)]
                mat[i, k] = z["N"].iloc[0] if len(z) else 0
        ax.imshow(mat, vmin=0, cmap="Purples", aspect="auto")
        for i in range(3):
            for k in range(3):
                ax.text(k, i, f"{int(mat[i,k])}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(3), GROUP_ORDER, rotation=25); ax.set_yticks(range(3), GROUP_ORDER)
        ax.set_xlabel(f"To {TP_SHORT.get(b, b)}"); ax.set_ylabel(f"From {TP_SHORT.get(a, a)}")
        ax.set_title("E  Patient counts across landmarks", loc="left", fontweight="bold")
    else:
        ax.axis("off")

    ax = axes[1, 2]
    n_pred = [int(pred[f"P_LTP_{tp}_cal"].notna().sum()) for tp in available]
    n_eligible = [int(pred[f"Eligible_{tp}"].astype(bool).sum()) for tp in available]
    ax.bar(x - 0.18, n_pred, 0.36, color="#9ECAE1", label="Predicted")
    ax.bar(x + 0.18, n_eligible, 0.36, color="#2A9D8F", label="Outcome-eligible")
    ax.set_ylabel("Patients"); ax.set_title("F  Prediction availability", loc="left", fontweight="bold")
    ax.set_xticks(x, [TP_SHORT[t] for t in available]); ax.legend(frameon=False, fontsize=7); _format_axes(ax)
    fig.suptitle("LIGHTCURE prospective shadow validation: risk dynamics", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "Figure_Prospective_Risk_Dynamics")


def _plot_decision_curve(pred, metrics, out_dir):
    available = [tp for tp in TP_ORDER if tp in metrics and metrics[tp] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), constrained_layout=True)
    colors = {"T0": "#00468B", "T1M": "#4DBBD5", "T1": "#00A087", "T3": "#ED0000"}
    for tp in available:
        mask = pred[f"Eligible_{tp}"].astype(bool)
        y = pred.loc[mask, f"Label_{tp}"].astype(int).to_numpy()
        p = pred.loc[mask, f"P_LTP_{tp}_cal"].astype(float).to_numpy()
        pts = np.linspace(0.01, 0.40, 100)
        prevalence = float(y.mean())
        nb = []
        for pt in pts:
            z = p >= pt
            tp_n = np.sum(z & (y == 1)); fp_n = np.sum(z & (y == 0))
            nb.append(tp_n / len(y) - fp_n / len(y) * pt / (1 - pt))
        axes[0].plot(pts, nb, color=colors[tp], lw=2, label=TP_SHORT.get(tp, tp))
        axes[1].plot(pts, [metrics[tp]["Recall"] if pt <= metrics[tp]["Threshold"] else np.nan for pt in pts], color=colors[tp], alpha=0.35)
    # Add a clearly labelled treat-all reference for each landmark only once using the T3 prevalence.
    t3 = available[-1]
    mask = pred[f"Eligible_{t3}"].astype(bool)
    y = pred.loc[mask, f"Label_{t3}"].astype(int).to_numpy()
    prev = float(y.mean())
    pts = np.linspace(0.01, 0.40, 100)
    axes[0].plot(pts, prev - (1 - prev) * pts / (1 - pts), color="#777777", ls="--", label=f"Treat all ({TP_SHORT.get(t3, t3)})")
    axes[0].axhline(0, color="black", lw=1, label="Treat none")
    axes[0].set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0, 0.40))
    axes[0].set_title("A  Decision curves across landmarks", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8); _format_axes(axes[0])
    for tp in available:
        mask = pred[f"Eligible_{tp}"].astype(bool)
        y = pred.loc[mask, f"Label_{tp}"].astype(int).to_numpy()
        p = pred.loc[mask, f"P_LTP_{tp}_cal"].astype(float).to_numpy()
        thresholds = np.linspace(0.01, 0.40, 100)
        sens, spec = [], []
        for pt in thresholds:
            z = p >= pt
            tp_n, fp_n = np.sum(z & (y == 1)), np.sum(z & (y == 0))
            fn_n, tn_n = np.sum(~z & (y == 1)), np.sum(~z & (y == 0))
            sens.append(tp_n / max(tp_n + fn_n, 1)); spec.append(tn_n / max(tn_n + fp_n, 1))
        display_tp = TP_SHORT.get(tp, tp)
        axes[1].plot(thresholds, sens, color=colors[tp], lw=1.8, label=f"{display_tp} sensitivity")
        axes[1].plot(thresholds, spec, color=colors[tp], lw=1.2, ls="--", label=f"{display_tp} specificity")
    axes[1].set(xlabel="Risk threshold", ylabel="Estimate", ylim=(0, 1), xlim=(0, 0.40))
    axes[1].set_title("B  Threshold operating curves", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=6, ncol=2); _format_axes(axes[1])
    fig.suptitle("LIGHTCURE prospective shadow validation: clinical utility", fontsize=14, fontweight="bold")
    _save(fig, out_dir, "Figure_Prospective_Clinical_Utility")


def _write_workbook(out_dir, pred, metrics, landmark_df, calibration_df, completeness_df, strata_df, transitions_df):
    out_xlsx = out_dir / "Prospective_Shadow_Analysis.xlsx"
    readme = pd.DataFrame({"Item": [
        "Data source", "Analysis type", "Landmarks", "Outcome handling", "Risk group thresholds",
        "Predictions", "Confidence intervals"], "Description": [
        "Prospective_Validation.xlsx and model predictions generated by the locked LIGHTCURE validation script.",
        "Prospective shadow validation; predictions do not alter treatment.",
        "T0 baseline, T1 1 month, T2 3 months, T3 6 months.",
        "Landmark-specific labels and eligibility flags are used; no synthetic outcomes are generated.",
        "Low <0.20; Intermediate 0.20–<0.50; High ≥0.50.",
        "Calibrated probabilities from the training-stage isotonic calibrators when available.",
        "Bootstrap 95% CIs for AUROC/AUPRC/Brier; Wilson 95% CIs for observed event rates.",
    ]})
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        readme.to_excel(writer, sheet_name="README", index=False)
        landmark_df.to_excel(writer, sheet_name="Landmark_Metrics", index=False)
        calibration_df.to_excel(writer, sheet_name="Calibration", index=False)
        completeness_df.to_excel(writer, sheet_name="Completeness", index=False)
        strata_df.to_excel(writer, sheet_name="Risk_Strata", index=False)
        transitions_df.to_excel(writer, sheet_name="Risk_Transitions", index=False)
        # Keep the exact patient-level prediction table in the same workbook for auditing.
        pred.to_excel(writer, sheet_name="Predictions", index=False)
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        wb = load_workbook(out_xlsx)
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)
        thin = Side(style="thin", color="D9E2F3")
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = header_fill; cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = Border(bottom=thin)
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
            for col in ws.columns:
                letter = col[0].column_letter
                max_len = min(42, max(len(str(c.value)) if c.value is not None else 0 for c in col) + 2)
                ws.column_dimensions[letter].width = max(11, max_len)
        wb.save(out_xlsx)
    except Exception as exc:
        print(f"  Warning: workbook styling skipped: {exc}")
    return out_xlsx


def run_extras(output_dir=None):
    out_dir = Path(output_dir or result_dir("prospective"))
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "Validation_Predictions.xlsx"
    metrics_path = out_dir / "Validation_Metrics.xlsx"
    if not pred_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run 9LIGHTCURE 前瞻性验证脚本.py before generating the extra outputs.")
    pred = pd.read_excel(pred_path)
    metrics_df = pd.read_excel(metrics_path)
    metrics = {str(r.Timepoint): r.to_dict() for _, r in metrics_df.iterrows()}
    landmark_df, calibration_df, completeness_df = _landmark_tables(pred, metrics)
    strata_df, transitions_df = _risk_tables(pred)
    _plot_landmark_overview(pred, metrics, out_dir, landmark_df, calibration_df, completeness_df)
    _plot_risk_dynamics(pred, out_dir, strata_df, transitions_df)
    _plot_decision_curve(pred, metrics, out_dir)
    out_xlsx = _write_workbook(out_dir, pred, metrics, landmark_df, calibration_df, completeness_df, strata_df, transitions_df)
    print(f"  Saved extra prospective figures and workbook: {out_dir}")
    print(f"  Extra workbook: {out_xlsx}")
    return out_xlsx


if __name__ == "__main__":
    run_extras()
