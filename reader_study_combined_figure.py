# -*- coding: utf-8 -*-
"""Generate the reference-style combined reader-study figure.

All values are calculated directly from Reader_study.xlsx. The figure contains
one model ROC panel before and after reader assistance, reader performance
points, accuracy/sensitivity/specificity comparisons, reading time, and
diagnostic confidence.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score, roc_curve

from lightcure_paths import result_dir


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Reader_study.xlsx"
OUT = Path(os.getenv("LIGHTCURE_READER_OUTPUT_DIR", str(result_dir("reader_study"))))
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

df = pd.read_excel(DATA)
y_all = pd.to_numeric(df["LTP_status"], errors="coerce")

readers = [
    ("Resident_A", "Resident", "R1"),
    ("Resident_B", "Resident", "R2"),
    ("General_A", "General Radiologist", "G1"),
    ("General_B", "General Radiologist", "G2"),
    ("Expert_A", "Abdominal Imaging Expert", "E1"),
    ("Expert_B", "Abdominal Imaging Expert", "E2"),
]
reader_names = [r[0] for r in readers]
short = {r[0]: r[2] for r in readers}
reader_colors = {
    "Resident_A": "#4472C4", "Resident_B": "#70AD47",
    "General_A": "#ED7D31", "General_B": "#A5A5A5",
    "Expert_A": "#8064A2", "Expert_B": "#C00000",
}


def metric_values(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    return {
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "Accuracy": (tp + tn) / len(y) if len(y) else np.nan,
    }


def paired_bootstrap_pvalue(y, p1, p2, metric, n_boot=2000, seed=20261021):
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy()
    p1 = pd.to_numeric(pd.Series(p1), errors="coerce").to_numpy()
    p2 = pd.to_numeric(pd.Series(p2), errors="coerce").to_numpy()
    valid = np.isfinite(y) & np.isfinite(p1) & np.isfinite(p2)
    y, p1, p2 = y[valid].astype(int), p1[valid].astype(int), p2[valid].astype(int)
    if len(y) < 10:
        return np.nan

    def f(yy, pp):
        return metric_values(yy, pp)[metric]

    observed = f(y, p2) - f(y, p1)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        v1, v2 = f(y[idx], p1[idx]), f(y[idx], p2[idx])
        if np.isfinite(v1) and np.isfinite(v2):
            diffs.append(v2 - v1)
    if not diffs or not np.isfinite(observed):
        return np.nan
    diffs = np.asarray(diffs)
    return float(np.clip(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)), 0, 1))


def ptext(p):
    if not np.isfinite(p):
        return "p=NA"
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


# Continuous model score for the model ROC.
model_score_col = "Risk_Score" if "Risk_Score" in df.columns else "Composite_Risk_Score"
valid_model = y_all.notna() & pd.to_numeric(df[model_score_col], errors="coerce").notna()
y_model = y_all[valid_model].astype(int).to_numpy()
s_model = pd.to_numeric(df.loc[valid_model, model_score_col], errors="coerce").to_numpy(float)
model_auc = float(roc_auc_score(y_model, s_model))
model_fpr, model_tpr, model_thresholds = roc_curve(y_model, s_model)
best_idx = int(np.nanargmax(model_tpr - model_fpr))
model_sens = float(model_tpr[best_idx])
model_spec = float(1 - model_fpr[best_idx])
model_binary = (s_model >= model_thresholds[best_idx]).astype(int)
model_acc = float(metric_values(y_model, model_binary)["Accuracy"])

# Reader performance and paired p-values.
reader_rows = []
pvals = {}
for name, level, label in readers:
    c1 = f"{name}_Phase1_LTP判断"
    c2 = f"{name}_Phase2_LTP判断"
    p1 = pd.to_numeric(df[c1], errors="coerce")
    p2 = pd.to_numeric(df[c2], errors="coerce")
    valid = y_all.notna() & p1.notna() & p2.notna()
    y = y_all[valid].astype(int).to_numpy()
    pp1 = p1[valid].astype(int).to_numpy()
    pp2 = p2[valid].astype(int).to_numpy()
    m1, m2 = metric_values(y, pp1), metric_values(y, pp2)
    reader_rows += [
        {"Reader": name, "Level": level, "Label": label, "Phase": "Without LIGHTCURE", **m1},
        {"Reader": name, "Level": level, "Label": label, "Phase": "With LIGHTCURE", **m2},
    ]
    pvals[name] = {
        metric: paired_bootstrap_pvalue(y, pp1, pp2, metric)
        for metric in ("Sensitivity", "Specificity", "Accuracy")
    }


def reader_value(name, phase, metric):
    row = next(r for r in reader_rows if r["Reader"] == name and r["Phase"] == phase)
    return float(row[metric])


# Preserve the source data in an editable workbook sheet.
combined_stats = [{
    "Type": "Model", "Reader": "LIGHTCURE model", "Level": "Model",
    "Phase": "ROC threshold", "AUC": model_auc,
    "Sensitivity": model_sens, "Specificity": model_spec,
    "Accuracy": model_acc, "Score_column": model_score_col,
}]
for row in reader_rows:
    combined_stats.append({
        "Type": "Reader", "Reader": row["Reader"], "Level": row["Level"],
        "Phase": row["Phase"], "AUC": np.nan,
        "Sensitivity": row["Sensitivity"], "Specificity": row["Specificity"],
        "Accuracy": row["Accuracy"], "Score_column": "",
        "p_Sensitivity": pvals[row["Reader"]]["Sensitivity"],
        "p_Specificity": pvals[row["Reader"]]["Specificity"],
        "p_Accuracy": pvals[row["Reader"]]["Accuracy"],
    })
existing = sorted(OUT.glob("Reader_Study_Results_*.xlsx"), key=lambda p: p.stat().st_mtime)
if existing:
    with pd.ExcelWriter(existing[-1], engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        pd.DataFrame(combined_stats).to_excel(writer, sheet_name="Combined_Figure_Statistics", index=False)


fig = plt.figure(figsize=(17.5, 12.0))
gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.25],
              hspace=0.38, wspace=0.30, left=0.04, right=0.98,
              top=0.94, bottom=0.07)


def draw_roc_panel(ax, phase, letter):
    ax.plot([1, 0], [0, 1], color="#B5B5B5", lw=1.0, ls="--")
    ax.plot(1 - model_fpr, model_tpr, color="#168A72", lw=2.2,
            label=f"LIGHTCURE model (AUC={model_auc:.3f})")
    for name in reader_names:
        spec = reader_value(name, phase, "Specificity")
        sens = reader_value(name, phase, "Sensitivity")
        ax.scatter(spec, sens, s=45, color=reader_colors[name],
                   edgecolor="white", linewidth=0.8, zorder=5,
                   label=short[name])
        ax.annotate(short[name], (spec, sens), xytext=(3, 3),
                    textcoords="offset points", fontsize=7, color=reader_colors[name])
    ax.set_xlim(1.02, -0.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"{letter}  Model ROC and reader performance ({phase})",
                 loc="left", fontweight="bold", fontsize=10.5)
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(frameon=False, fontsize=7.2, loc="lower left", ncol=2,
              handlelength=1.8, columnspacing=0.8)


draw_roc_panel(fig.add_subplot(gs[0, 0]), "Without LIGHTCURE", "a")
draw_roc_panel(fig.add_subplot(gs[0, 1]), "With LIGHTCURE", "b")

# Accuracy panel.
ax = fig.add_subplot(gs[0, 2])
xx = np.arange(len(reader_names))
acc1 = [reader_value(n, "Without LIGHTCURE", "Accuracy") for n in reader_names]
acc2 = [reader_value(n, "With LIGHTCURE", "Accuracy") for n in reader_names]
ax.bar(xx - 0.18, acc1, 0.36, color="#3F7FB5", label="Without LIGHTCURE")
ax.bar(xx + 0.18, acc2, 0.36, color="#E36F3D", label="With LIGHTCURE")
for i, name in enumerate(reader_names):
    ax.text(i, max(acc1[i], acc2[i]) + 0.025,
            ptext(pvals[name]["Accuracy"]), ha="center", fontsize=7)
ax.set_xticks(xx, [short[n] for n in reader_names])
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Accuracy")
ax.set_xlabel("Reader")
ax.set_title("c  Accuracy before and after model assistance", loc="left",
             fontweight="bold", fontsize=10.5)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(axis="y", alpha=0.22, lw=0.6)


def reader_bar_panel(ax, metric, letter):
    model_value = {"Sensitivity": model_sens, "Specificity": model_spec}[metric]
    ax.bar(0, model_value, width=0.58, color="#6E6E6E", label="LIGHTCURE model")
    vals1 = [reader_value(n, "Without LIGHTCURE", metric) for n in reader_names]
    vals2 = [reader_value(n, "With LIGHTCURE", metric) for n in reader_names]
    reader_x = np.arange(1, len(reader_names) + 1)
    ax.bar(reader_x - 0.18, vals1, 0.36, color="#3F7FB5", label="Without LIGHTCURE")
    ax.bar(reader_x + 0.18, vals2, 0.36, color="#E36F3D", label="With LIGHTCURE")
    for i, name in enumerate(reader_names, start=1):
        ax.text(i, max(vals1[i - 1], vals2[i - 1]) + 0.03,
                ptext(pvals[name][metric]), ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(reader_names) + 1), ["Model"] + [short[n] for n in reader_names])
    ax.set_ylim(0.45, 1.08)
    ax.set_ylabel(metric)
    ax.set_title(f"{letter}  {metric} before and after model assistance",
                 loc="left", fontweight="bold", fontsize=10.5)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")


reader_bar_panel(fig.add_subplot(gs[1, 0]), "Specificity", "d")
reader_bar_panel(fig.add_subplot(gs[1, 1]), "Sensitivity", "e")

# Panel f: sensitivity, specificity, reading time, and diagnostic confidence.
outer = fig.add_subplot(gs[1, 2])
outer.axis("off")
outer.text(0.0, 1.04, "f  Reader performance and experience metrics",
           transform=outer.transAxes, ha="left", va="bottom",
           fontweight="bold", fontsize=10.5)
subgs = gs[1, 2].subgridspec(2, 2, wspace=0.42, hspace=0.62)
f_specs = [
    ("Sensitivity", "Sensitivity", (0.45, 1.02)),
    ("Specificity", "Specificity", (0.45, 1.02)),
    ("Reading time", "Reading time (s)", None),
    ("Confidence", "Diagnostic confidence", (1.0, 5.2)),
]
for j, (metric, ylabel, ylim) in enumerate(f_specs):
    ax = fig.add_subplot(subgs[j])
    if metric in ("Sensitivity", "Specificity"):
        v1 = [reader_value(n, "Without LIGHTCURE", metric) for n in reader_names]
        v2 = [reader_value(n, "With LIGHTCURE", metric) for n in reader_names]
        pvs = [pvals[n][metric] for n in reader_names]
    else:
        suffix = "阅读时间" if metric == "Reading time" else "信心评分"
        v1, v2, pvs = [], [], []
        for name in reader_names:
            c1 = pd.to_numeric(df[f"{name}_Phase1_{suffix}"], errors="coerce")
            c2 = pd.to_numeric(df[f"{name}_Phase2_{suffix}"], errors="coerce")
            v1.append(float(c1.mean()))
            v2.append(float(c2.mean()))
            pvs.append(float(ttest_rel(c1, c2, nan_policy="omit").pvalue))
    bx = np.arange(len(reader_names))
    ax.bar(bx - 0.17, v1, 0.34, color="#3F7FB5", label="Without LIGHTCURE")
    ax.bar(bx + 0.17, v2, 0.34, color="#E36F3D", label="With LIGHTCURE")
    if metric in ("Sensitivity", "Specificity"):
        for i, pv in enumerate(pvs):
            ax.text(i, max(v1[i], v2[i]) + 0.025, ptext(pv), ha="center", fontsize=6.0)
    ax.set_xticks(bx, [short[n] for n in reader_names], fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(ylabel, fontsize=8.5, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.20, lw=0.5)
    if j == 0:
        ax.legend(frameon=False, fontsize=6.5, loc="lower right")

fig.text(0.50, 0.018,
         "R1/R2: Residents; G1/G2: General radiologists; E1/E2: Abdominal imaging experts.",
         ha="center", va="bottom", fontsize=8, color="#555555")

for ext in ("png", "pdf"):
    path = OUT / f"Figure_11_ReaderStudy_Combined.{ext}"
    fig.savefig(path, dpi=600 if ext == "png" else None,
                bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved combined reader-study figure: {OUT / 'Figure_11_ReaderStudy_Combined.png'}")
print(f"Model score column: {model_score_col}; model AUC: {model_auc:.4f}")
