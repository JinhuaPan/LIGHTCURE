# -*- coding: utf-8 -*-
"""Rerun modules 5/6 and create the current-dataset supplementary figures.

The script is intentionally self contained.  It uses the same 20-variable
preoperative feature list, scaler, model checkpoints and PSM recipe as the
main LIGHTCURE scripts.  Run without arguments to rerun modules 5 and 6 first;
use ``--skip-modules`` when only the derived figures are needed.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import pickle
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lightcure_feature_config import get_preop_features
from lightcure_paths import result_dir

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
except Exception as exc:  # pragma: no cover
    raise RuntimeError("lifelines is required for the survival panels") from exc


ROOT = Path(__file__).resolve().parent
OUT = Path(result_dir("counterfactual"))
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIRS = [
    ROOT / "output" / "LIGHTCURE_results要" / "03_模型构建与迁移",
    ROOT / "output" / "LIGHTCURE_results" / "03_模型构建与迁移",
    ROOT,
]
DATA_CACHE = ROOT / "Sensitivity_Complete_With_Derived_Repaired__Main_Imputed__cache.pkl"
DATA_XLSX = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
# IHC analyses must use the pre-imputation workbook.  The repaired workbook is
# appropriate for the clinical prediction model, but not for biomarker
# prevalence/prognosis because missing IHC values would become synthetic values.
RAW_DATA_XLSX = ROOT / "Sensitivity_Complete_With_Derived.xlsx"

SEED = 42
rng = np.random.RandomState(SEED)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 11, "axes.labelsize": 9,
    "axes.unicode_minus": False,
})

PREOP = get_preop_features()
IHC = ["HSP70", "HIF_1A", "BCL_2", "Ki_67", "GPC_3", "CK7", "CK19",
       "E_cadherin", "MMP_9", "VEGF", "CD34", "MVI", "MTM",
       "Reticulin_stain", "CD8", "PD_1"]
BALANCE = ["Age", "Sex", "Maximum_diameter", "Number_of_lesions",
           "subcapsular", "Portal_Hypertension", "Etiology", "Preop_AFP"]
EXACT_CANDIDATES = [["subcapsular"], ["subcapsular", "Etiology"],
                    ["subcapsular", "Etiology", "Sex"]]


def find_file(name: str) -> Path | None:
    for d in MODEL_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


def numeric_series(s: pd.Series) -> pd.Series:
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().sum() == s.notna().sum():
        return n.astype(float)
    cats = sorted(s.dropna().astype(str).unique().tolist())
    mapping = {v: i for i, v in enumerate(cats)}
    return s.astype(object).map(lambda v: mapping.get(str(v), np.nan)
                                if pd.notna(v) else np.nan).astype(float)


def numeric_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns:
        return np.zeros((len(df), 0), dtype=float)
    return np.column_stack([numeric_series(df[c]).to_numpy() for c in columns]).astype(float)


class MissingAdaptiveEncoder(__import__("torch").nn.Module):
    def __init__(self, input_dim, preop_dim, hidden_dims=(192, 96, 48), dropout=0.45):
        import torch.nn as nn
        super().__init__()
        self.preop_dim = preop_dim
        self.postop_dim = input_dim - preop_dim
        if self.postop_dim > 0:
            self.missing_embeddings = nn.Parameter(__import__("torch").randn(self.postop_dim, 1) * 0.01)
        else:
            self.register_parameter("missing_embeddings", None)
        self.bn_input = nn.BatchNorm1d(input_dim)
        self.dropout_input = nn.Dropout(0.25)
        layers, prev = [], input_dim
        for i, h in enumerate(hidden_dims):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(min(0.55, 0.25 + i * 0.1))]
            prev = h
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(prev, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask):
        import torch
        x_pre, x_post = x[:, :self.preop_dim], x[:, self.preop_dim:]
        if self.postop_dim > 0:
            emb = self.missing_embeddings.squeeze().unsqueeze(0).expand(x.size(0), -1)
            x_post = x_post * mask + (1 - mask) * emb
            x = torch.cat([x_pre, x_post], 1)
        else:
            x = x_pre
        return self.sigmoid(self.output(self.hidden(self.dropout_input(self.bn_input(x))))).squeeze(-1)


class LIGHTCURE_Model(__import__("torch").nn.Module):
    def __init__(self, input_dim, preop_dim):
        super().__init__()
        self.encoder = MissingAdaptiveEncoder(input_dim, preop_dim)

    def forward(self, x, mask):
        return self.encoder(x, mask)


def load_model(path: Path, dim: int):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if hasattr(sd, "state_dict"):
        sd = sd.state_dict()
    model = LIGHTCURE_Model(dim, dim)
    model.load_state_dict(sd)
    model.eval()
    return model


def predict(model, X):
    import torch
    with torch.no_grad():
        p = model(torch.tensor(X, dtype=torch.float32), torch.ones((len(X), 0))).numpy()
    return np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)


def fit_platt(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6, max_iter=2000)
    lr.fit(np.log(p / (1 - p)).reshape(-1, 1), np.asarray(y, int))
    def f(q):
        q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
        return lr.predict_proba(np.log(q / (1 - q)).reshape(-1, 1))[:, 1]
    return f


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s1, s0 = np.nanstd(a, ddof=1), np.nanstd(b, ddof=1)
    den = np.sqrt((s1 * s1 + s0 * s0) / 2)
    return 0.0 if not np.isfinite(den) or den == 0 else float((np.nanmean(a) - np.nanmean(b)) / den)


def run_main_modules():
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    for script in ["5模块一与模块三交叉模型预测与反事实推理.py",
                   "6模块三延续_治疗推荐与交互作用.py"]:
        print(f"\n[run] {script}")
        subprocess.run([sys.executable, script], cwd=ROOT, env=env, check=True)


def load_data_and_scores():
    if DATA_CACHE.exists():
        df = pd.read_pickle(DATA_CACHE)
    else:
        df = pd.read_excel(DATA_XLSX, sheet_name="Main_Imputed")
    X = numeric_matrix(df, PREOP)
    X = SimpleImputer(strategy="median").fit_transform(X)
    scaler_path = find_file("scaler_rfa_clinical_plus_dd_preop.pkl")
    rfa_path = find_file("LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth")
    ire_path = find_file("LIGHTCURE_IRE_ClinicalPlusDD_Preop_Best.pth")
    if not (scaler_path and rfa_path and ire_path):
        raise FileNotFoundError("20-variable scaler and both RFA/IRE checkpoints are required")
    with scaler_path.open("rb") as f:
        scaler = pickle.load(f)
    Xs = scaler.transform(X)
    rfa_model, ire_model = load_model(rfa_path, len(PREOP)), load_model(ire_path, len(PREOP))
    p_rfa_raw, p_ire_raw = predict(rfa_model, Xs), predict(ire_model, Xs)
    tx = df["Treatment"].astype(str)
    rfa = tx.str.contains("RFA|射频", case=False, na=False).to_numpy()
    ire = tx.str.contains("IRE|不可逆电穿孔", case=False, na=False).to_numpy()
    y = pd.to_numeric(df["LTP_status"], errors="coerce").fillna(0).astype(int).to_numpy()
    # Model-6 convention: each model is calibrated on its own treatment arm.
    cal_rfa = fit_platt(p_rfa_raw[rfa], y[rfa])
    cal_ire = fit_platt(p_ire_raw[ire], y[ire])
    p_rfa, p_ire = cal_rfa(p_rfa_raw), cal_ire(p_ire_raw)
    # Module 6 additionally exports cross-fitted (OOF) counterfactual scores
    # for the complete preoperative/IHC cohort.  Prefer those scores whenever
    # available so re-stratification is not evaluated on in-sample predictions.
    decision_xlsx = OUT / "LIGHTCURE_Mechanism_Calibrated_Results.xlsx"
    if decision_xlsx.exists():
        try:
            d = pd.read_excel(decision_xlsx, sheet_name="Restratify_DecisionTable")
            complete_idx = np.flatnonzero(df[PREOP].notna().all(axis=1).to_numpy())
            pos = d["idx_in_main"].astype(int).to_numpy()
            pos = pos[(pos >= 0) & (pos < len(complete_idx))]
            p_rfa[complete_idx[pos]] = d.loc[:len(pos)-1, "P_RFA_counterfactual"].to_numpy(float)
            p_ire[complete_idx[pos]] = d.loc[:len(pos)-1, "P_IRE_counterfactual"].to_numpy(float)
            print(f"[extra] using module-6 OOF scores for {len(pos)} complete patients")
        except Exception as exc:
            print(f"[extra] OOF score table unavailable; using calibrated full-model scores ({exc})")
    return df, rfa, ire, y, p_rfa, p_ire


def load_raw_ihc_values(df_len):
    """Read raw IHC columns without loading the 468-column workbook into pandas.

    The repaired ``Main_Imputed`` sheet contains median/MICE values for the
    clinical model.  For IHC plots we instead parse the original workbook's
    ``Main_Imputed`` sheet and retain its row-wise missingness.  This keeps the
    marker analysis on the pre-specified complete IHC cohort.
    """
    import re
    import zipfile
    import xml.etree.ElementTree as ET

    if not RAW_DATA_XLSX.exists():
        print(f"[extra] raw IHC workbook not found: {RAW_DATA_XLSX}")
        return None
    targets = list(IHC)
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

    def colnum(ref):
        letters = re.match(r"([A-Z]+)", ref).group(1)
        n = 0
        for ch in letters:
            n = n * 26 + ord(ch) - 64
        return n

    try:
        with zipfile.ZipFile(RAW_DATA_XLSX) as z:
            shared = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", ns):
                    shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
            values = {m: [] for m in targets}
            target_cols = {}
            # Main_Imputed is the first worksheet in this workbook.
            for _, row in ET.iterparse(z.open("xl/worksheets/sheet1.xml"), events=("end",)):
                if not row.tag.endswith("row"):
                    continue
                cells = {}
                for cell in row.findall("m:c", ns):
                    ci = colnum(cell.attrib.get("r", ""))
                    node = cell.find("m:v", ns)
                    val = node.text if node is not None else None
                    if val is None:
                        inline = cell.find("m:is", ns)
                        val = ("".join(t.text or "" for t in inline.findall(".//m:t", ns))
                               if inline is not None else None)
                    if val is not None and cell.attrib.get("t") == "s":
                        val = shared[int(val)]
                    if val is not None:
                        cells[ci] = val
                if not target_cols:
                    for ci, val in cells.items():
                        if val in values:
                            target_cols[val] = ci
                else:
                    for marker, ci in target_cols.items():
                        values[marker].append(cells.get(ci))
                row.clear()
        raw = pd.DataFrame({m: pd.to_numeric(pd.Series(v[:df_len]), errors="coerce")
                            for m, v in values.items()})
        if len(raw) < df_len:
            raw = raw.reindex(range(df_len))
        print("[extra] raw IHC availability: " + ", ".join(
            f"{m}={int(raw[m].notna().sum())}" for m in targets))
        return raw
    except Exception as exc:
        print(f"[extra] raw IHC parsing failed; IHC plot will be skipped: {exc}")
        return None


def psm_match(df, rfa, ire):
    vars_ = [v for v in ["Age", "Sex", "Maximum_diameter", "Number_of_lesions",
                         "subcapsular", "Portal_Hypertension", "Etiology", "Preop_AFP"]
             if v in df.columns]
    mat = np.column_stack([numeric_series(df[v]).fillna(numeric_series(df[v]).median()) for v in vars_])
    mat = (mat - mat.mean(0)) / (mat.std(0) + 1e-8)
    arm = rfa | ire
    ps = np.full(len(df), np.nan)
    lr = LogisticRegression(max_iter=2000, C=0.1, random_state=SEED)
    lr.fit(mat[arm], ire[arm])
    ps[arm] = lr.predict_proba(mat[arm])[:, 1]
    caliper = 0.2 * np.std(ps[arm])
    def strata(cols):
        s = pd.Series([""] * len(df), index=df.index, dtype=object)
        for c in cols:
            s = s + df[c].astype(str)
        return s
    def match(st):
        mi, mr = [], []
        for sv in pd.unique(st[arm]):
            ii = np.where(ire & (st == sv).to_numpy())[0]
            rr = np.where(rfa & (st == sv).to_numpy())[0]
            avail = list(rr)
            for k in rng.permutation(len(ii)):
                if not avail: break
                d = np.abs(ps[avail] - ps[ii[k]])
                j = int(np.argmin(d))
                if d[j] <= caliper:
                    mi.append(ii[k]); mr.append(avail.pop(j))
        return np.asarray(mi, int), np.asarray(mr, int)
    def worst(mi, mr):
        return max(abs(smd(numeric_series(df[v]).fillna(0).to_numpy()[mi],
                              numeric_series(df[v]).fillna(0).to_numpy()[mr])) for v in BALANCE if v in df)
    best = None
    for cols in EXACT_CANDIDATES:
        mi, mr = match(strata(cols))
        if len(mi) < 30: continue
        w = worst(mi, mr)
        ok = w < 0.1
        cand = (ok, len(mi), cols, mi, mr, w)
        if best is None or (ok and not best[0]) or (ok == best[0] and len(mi) > best[1]): best = cand
    if best is None:
        best = (False, 0, EXACT_CANDIDATES[0], *match(strata(EXACT_CANDIDATES[0])), np.nan)
    _, _, chosen, mi, mr, _ = best
    rows = []
    for v in BALANCE:
        if v not in df: continue
        z = numeric_series(df[v]).fillna(0).to_numpy()
        rows.append({"Variable": v, "SMD_before": smd(z[ire], z[rfa]),
                     "SMD_after": smd(z[mi], z[mr])})
    return mi, mr, pd.DataFrame(rows), chosen


def savefig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_smd(smd_df):
    d = smd_df.copy().iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    y = np.arange(len(d))
    for i, row in d.iterrows():
        ax.plot([row.SMD_before, row.SMD_after], [i, i], color="#9e9e9e", lw=1.3)
    ax.scatter(d.SMD_before, y, s=55, color="#d95f02", label="Before PSM", zorder=3)
    ax.scatter(d.SMD_after, y, s=55, color="#1b9e77", label="After PSM", zorder=3)
    ax.axvline(0, color="#333", lw=.8)
    ax.axvline(-.1, color="#555", ls="--", lw=1)
    ax.axvline(.1, color="#555", ls="--", lw=1)
    ax.set_yticks(y, d.Variable)
    ax.set_xlabel("Standardized mean difference (IRE − RFA)")
    ax.set_title("PSM covariate balance: RFA vs IRE")
    ax.grid(axis="x", alpha=.2)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    savefig(fig, "Figure_PSM_SMD_RFA_IRE")
    smd_df.to_csv(OUT / "PSM_SMD_RFA_IRE.csv", index=False, encoding="utf-8-sig")


def marker_positive(s):
    n = pd.to_numeric(s, errors="coerce")
    if n.dropna().nunique() <= 2:
        return (n > 0).astype(float)
    return (n > n.median()).astype(float)


def plot_ihc(df, rfa, ire, y, p_rfa, p_ire, raw_ihc=None):
    # IHC plots must use the original workbook.  The repaired/imputed workbook
    # is intentionally never used to define biomarker positivity or prevalence.
    if raw_ihc is not None:
        source = raw_ihc
        core = [m for m in ["HSP70", "HIF_1A", "BCL_2"] if m in source.columns]
        ihc_complete = (source[core].notna().all(axis=1).to_numpy()
                        if len(core) == 3 else np.zeros(len(df), dtype=bool))
    else:
        source = df
        core = [m for m in ["HSP70", "HIF_1A", "BCL_2"] if m in source.columns]
        ihc_complete = (source[core].notna().all(axis=1).to_numpy()
                        if len(core) == 3 else np.zeros(len(df), dtype=bool))
    markers = [m for m in IHC if m in source.columns or m in df.columns]
    if ihc_complete.sum() < 30:
        print("[extra] fewer than 30 raw-complete HSP70/HIF-1A/BCL-2 cases; skipping IHC figure")
        return

    rows = [("RFA", np.asarray(rfa, dtype=bool), np.asarray(p_rfa, dtype=float)),
            ("IRE", np.asarray(ire, dtype=bool), np.asarray(p_ire, dtype=float))]
    # Use the locked, treatment-specific development threshold for each model.
    # Do not recompute a median inside the raw-complete IHC subset: that would
    # force every panel to contain ~50% low and ~50% high-risk patients and is
    # exactly why the previous figure showed identical N values.
    model_thresholds = {
        label: (float(np.nanmedian(score[arm])) if np.any(arm) else np.nan)
        for label, arm, score in rows
    }

    def display_name(marker):
        return {"HSP70": "HSP70", "HIF_1A": "HIF-1A", "BCL_2": "BCL-2"}.get(
            marker, marker.replace("_", " "))

    def _plot_distribution(marker_list, stem, title, footer):
        if not marker_list:
            return []
        ncol = len(marker_list)
        figsize = (11.0, 5.4) if ncol == 3 else (max(8.5, 2.05 * ncol), 6.2)
        fig, axes = plt.subplots(2, ncol, figsize=figsize, sharey=True,
                                 squeeze=False)
        result_rows = []
        for ri, (label, arm, score) in enumerate(rows):
            arm_ihc = arm & ihc_complete
            thr = model_thresholds[label]
            high = arm_ihc & (score >= thr)
            low = arm_ihc & (score < thr)
            for j, m in enumerate(marker_list):
                s = (pd.to_numeric(source[m], errors="coerce")
                     if m in source else pd.to_numeric(df[m], errors="coerce"))
                valid = s.notna().to_numpy() & arm_ihc
                uniq = s[valid].nunique()
                cut = float(np.nanmedian(s[valid])) if valid.any() else np.nan
                pos = ((s > 0) if uniq <= 2 else (s > cut)).fillna(False).to_numpy().astype(int)
                lo = low & valid
                hi = high & valid
                vals = [100 * pos[lo].mean() if lo.sum() else np.nan,
                        100 * pos[hi].mean() if hi.sum() else np.nan]
                ct = np.array([[pos[lo].sum(), lo.sum() - pos[lo].sum()],
                               [pos[hi].sum(), hi.sum() - pos[hi].sum()]])
                try:
                    pv = float(fisher_exact(ct)[1])
                except Exception:
                    pv = np.nan
                ax = axes[ri, j]
                ax.bar([0, 1], vals, color=["#2b8cbe", "#e76f2f"], width=.66)
                ax.set_title(display_name(m), fontsize=10, fontweight="bold")
                ax.set_ylim(0, 100)
                ax.set_xticks([0, 1], [f"Low\nN={low.sum()}", f"High\nN={high.sum()}"])
                ax.grid(axis="y", alpha=.2)
                for k, v in enumerate(vals):
                    if np.isfinite(v):
                        ax.text(k, min(98, v + 3), f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
                ax.text(.5, 91, f"P={pv:.3g}" if np.isfinite(pv) else "P=NA",
                        ha="center", fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{label}\nPositive (%)")
                for g, n_group, pct in [("Low", int(lo.sum()), vals[0]),
                                        ("High", int(hi.sum()), vals[1])]:
                    result_rows.append({"Treatment": label, "Marker": m,
                                        "Risk_group": g, "N": n_group,
                                        "Positive_pct": pct, "P_value": pv,
                                        "Raw_IHC_complete_cohort_N": int(ihc_complete.sum()),
                                        "IHC_values_imputed": False,
                                        "Risk_threshold": thr})
        fig.suptitle(title, y=1.01, fontsize=13, fontweight="bold")
        fig.text(.5, -.015, footer, ha="center", fontsize=8, color="#555")
        fig.tight_layout()
        savefig(fig, stem)
        plt.close(fig)
        return result_rows

    primary_markers = [m for m in ["HSP70", "HIF_1A", "BCL_2"] if m in markers]
    appendix_markers = [m for m in markers if m not in primary_markers]
    cohort_note = (f"No IHC values were imputed; only patients complete for HSP70, "
                   f"HIF-1A and BCL-2 were included (n={int(ihc_complete.sum())}). "
                   f"Risk cutoffs: RFA={model_thresholds['RFA']:.4f}, "
                   f"IRE={model_thresholds['IRE']:.4f}.")
    primary_rows = _plot_distribution(
        primary_markers, "Figure_IHC_RiskDistribution_RFA_IRE",
        "IHC heat-tolerance marker distribution by model risk group",
        cohort_note)
    pd.DataFrame(primary_rows).to_csv(OUT / "IHC_RiskDistribution_RFA_IRE.csv",
                                      index=False, encoding="utf-8-sig")
    if appendix_markers:
        appendix_rows = _plot_distribution(
            appendix_markers, "Figure_IHC_RiskDistribution_RFA_IRE_Appendix",
            "Appendix: additional IHC marker distribution by model risk group",
            cohort_note)
        pd.DataFrame(appendix_rows).to_csv(
            OUT / "IHC_RiskDistribution_RFA_IRE_Appendix.csv",
            index=False, encoding="utf-8-sig")
    # A complementary, pre-specified prognostic summary uses the same raw
    # complete IHC cohort and LTP outcome.  This is the analysis that answers
    # whether the heat-tolerance markers themselves are associated with LTP;
    # it is distinct from asking whether they are evenly distributed across
    # model-derived risk groups.
    prog_rows = []
    avail_rows = []
    for m in markers:
        s = pd.to_numeric(source[m], errors="coerce")
        valid = ihc_complete & s.notna().to_numpy()
        n_valid = int(valid.sum())
        n_all = int(s.notna().sum())
        avail_rows.append({"Marker": m, "N_total": int(len(df)),
                           "N_raw_available_all": n_all,
                           "Raw_missing_pct_all": 100 * (1 - n_all / max(1, len(df))),
                           "N_raw_available_primary_cohort": n_valid,
                           "N_primary_complete_IHC": int(ihc_complete.sum())})
        if n_valid < 30:
            continue
        cut = float(np.nanmedian(s[valid]))
        high = valid & (s.to_numpy() > cut)
        low = valid & ~high
        ct = np.array([[int(y[low].sum()), int(low.sum() - y[low].sum())],
                       [int(y[high].sum()), int(high.sum() - y[high].sum())]])
        if high.sum() >= 3 and low.sum() >= 3:
            try:
                p_fisher = float(fisher_exact(ct)[1])
            except Exception:
                p_fisher = np.nan
            try:
                p_mw = float(mannwhitneyu(y[high], y[low], alternative="two-sided").pvalue)
            except Exception:
                p_mw = np.nan
        else:
            p_fisher = p_mw = np.nan
        r_hi = float(y[high].mean()) if high.any() else np.nan
        r_lo = float(y[low].mean()) if low.any() else np.nan
        prog_rows.append({"Marker": m, "N_high_expression": int(high.sum()),
                          "N_low_expression": int(low.sum()),
                          "LTP_rate_high_expression": r_hi,
                          "LTP_rate_low_expression": r_lo,
                          "Rate_ratio_high_vs_low": ((r_hi + 1e-3) / (r_lo + 1e-3)
                                                      if np.isfinite(r_hi) and np.isfinite(r_lo) else np.nan),
                          "P_Fisher": p_fisher, "P_Mann_Whitney": p_mw,
                          "Cohort": "raw complete HSP70/HIF-1A/BCL-2 cohort"})
    pd.DataFrame(prog_rows).sort_values("P_Mann_Whitney").to_csv(
        OUT / "IHC_MarkerPrognosis_RawComplete.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(avail_rows).to_csv(OUT / "IHC_RawAvailability.csv",
                                    index=False, encoding="utf-8-sig")


def _encode_heat(df, cols):
    arr, labels = [], []
    for c in cols:
        s = numeric_series(df[c])
        vals = s.fillna(s.median() if s.notna().any() else 0).to_numpy()
        if np.nanmax(vals) > np.nanmin(vals): vals = (vals - np.nanmin(vals)) / (np.nanmax(vals) - np.nanmin(vals))
        else: vals = np.zeros(len(vals))
        arr.append(vals); labels.append(c.replace("_", " "))
    return np.asarray(arr), labels


def plot_restrat_heatmaps(df, mi, mr, p_rfa, p_ire, rfa, ire):
    clinical = [c for c in ["Sex", "Age", "Etiology", "Portal_Hypertension", "location",
                            "Number_of_lesions", "Maximum_diameter", "DWI_High_preop",
                            "Restricted_Diffusion_preop", "Arterial_Enhancement_preop",
                            "us_well_defined_margin_preop", "us_enlarged_lymph_nodes_preop",
                            "subcapsular", "paravascular", "Preop_ALBI", "Preop_AFP",
                            "Preop_Platelet_Count"] if c in df.columns]
    # Reserve a dedicated right-hand strip for the colour bar.  In the older
    # export the colour bar was drawn on top of the second heatmap, obscuring
    # the legend and the high-to-low switch annotation.
    fig, axes = plt.subplots(2, 1, figsize=(14, 9),
                             gridspec_kw={"height_ratios": [1, 1], "hspace": 0.22})
    summary_rows = []
    for ax, idx, own, alt, own_arm, alt_arm, title in [
            (axes[0], mr, p_rfa, p_ire, "RFA", "IRE", "a  Matched RFA group"),
            (axes[1], mi, p_ire, p_rfa, "IRE", "RFA", "b  Matched IRE group")]:
        idx = np.asarray(idx, int)
        own_thr = np.nanmedian(own[rfa if own_arm == "RFA" else ire])
        alt_thr = np.nanmedian(alt[ire if alt_arm == "IRE" else rfa])
        orig_hi = own[idx] >= own_thr
        switch = orig_hi & (alt[idx] < alt_thr)
        # Reallocation is switch-only: original low-risk patients and original
        # high-risk patients who are not switch candidates retain their original
        # state.  The alternative score is used only for switch candidates.
        new_hi = orig_hi & ~switch
        own_score = own[idx].copy()
        new_score = own_score.copy()
        new_score[switch] = alt[idx][switch]
        order = np.lexsort((new_score, switch, orig_hi))
        idx = idx[order]
        orig_hi, new_hi, switch = orig_hi[order], new_hi[order], switch[order]
        own_score, new_score = own_score[order], new_score[order]
        mat, labels = _encode_heat(df.iloc[idx], clinical)
        top = np.vstack([orig_hi.astype(float), new_hi.astype(float),
                         (own_score - np.nanmin(own_score)) / (np.nanmax(own_score) - np.nanmin(own_score) + 1e-9),
                         (new_score - np.nanmin(new_score)) / (np.nanmax(new_score) - np.nanmin(new_score) + 1e-9)])
        full = np.vstack([top, mat])
        im = ax.imshow(full, aspect="auto", interpolation="nearest", cmap="Spectral_r", vmin=0, vmax=1)
        ax.set_title(f"{title}  (n={len(idx)} in each arm; total matched={2*len(idx)}; "
                     "black box = high→low re-stratification)", loc="left", fontweight="bold")
        if own_arm == "RFA":
            top_labels = ["Original risk (RFA model)", "New risk after RFA→IRE switch",
                          "Original score (RFA model)", "New score after switch rule"]
        else:
            top_labels = ["Original risk (IRE model)", "New risk after IRE→RFA switch",
                          "Original score (IRE model)", "New score after switch rule"]
        ax.set_yticks(np.arange(len(labels) + 4), top_labels + labels, fontsize=7)
        ax.set_xticks([])
        sw = np.where(switch)[0]
        if len(sw):
            ax.add_patch(Rectangle((sw.min() - .5, -.5), sw.max() - sw.min() + 1, 4.0,
                                   fill=False, edgecolor="black", linestyle="--", linewidth=1.5))
        ax.text(.995, -.12, f"switch-only high→low: {len(sw)} ({100*len(sw)/max(1,int(orig_hi.sum())):.1f}% of original high-risk)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        summary_rows.append({
            "Panel": "Matched RFA" if own_arm == "RFA" else "Matched IRE",
            "N_each_arm": int(len(idx)), "N_total_matched": int(2 * len(idx)),
            "Original_model": own_arm, "Alternative_model": alt_arm,
            "Original_low_n": int((~orig_hi).sum()), "Original_high_n": int(orig_hi.sum()),
            "Restratified_low_n": int((~new_hi).sum()), "Restratified_high_n": int(new_hi.sum()),
            "High_to_low_n": int(len(sw)),
            "Original_threshold": float(own_thr), "Alternative_threshold": float(alt_thr)
        })
    fig.subplots_adjust(left=0.13, right=0.88, top=0.91, bottom=0.07)
    cbar_ax = fig.add_axes([0.905, 0.22, 0.018, 0.56])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Normalized continuous / encoded categorical value", labelpad=8)
    fig.suptitle("Individual clinical variables and risk scores in matched RFA and IRE groups", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, .98, .96])
    savefig(fig, "Figure_Matched_RFA_IRE_Restratification_Heatmap")
    pd.DataFrame(summary_rows).to_csv(
        OUT / "Figure_Matched_RFA_IRE_Restratification_Heatmap_Summary.csv",
        index=False, encoding="utf-8-sig")


def sankey_panel(ax, orig_hi, new_hi, title, switch_n):
    n = len(orig_hi); counts = [int((~orig_hi).sum()), int(orig_hi.sum())]
    new_counts = [int((~new_hi).sum()), int(new_hi.sum())]
    colors = {0: "#4c91c9", 1: "#e77c3c"}
    x1, x2, w = .08, .78, .12
    def blocks(x, arr):
        heights = np.asarray(arr, float) / max(1, n)
        y0 = 0
        out = []
        for k, h in enumerate(heights):
            ax.add_patch(Rectangle((x, y0), w, h, facecolor=colors[k], alpha=.9, ec="white", lw=.7))
            ax.text(x + w/2, y0 + h/2, f"{'High' if k else 'Low'}\n{arr[k]}\n({100*arr[k]/max(1,n):.1f}%)", ha="center", va="center", fontsize=7)
            out.append((y0, y0+h)); y0 += h
        return out
    left, right = blocks(x1, counts), blocks(x2, new_counts)
    # flow ribbons; high->low is the treatment-switch stream
    for a in [0, 1]:
        for b in [0, 1]:
            c = int(np.sum((orig_hi == bool(a)) & (new_hi == bool(b))))
            if c == 0: continue
            h = c / max(1, n)
            sy = left[a][0] + sum(int(np.sum((orig_hi == bool(a)) & (new_hi == bool(bb)))) / max(1,n) for bb in range(b))
            ty = right[b][0] + sum(int(np.sum((orig_hi == bool(aa)) & (new_hi == bool(b)))) / max(1,n) for aa in range(a))
            verts = [(x1+w, sy), (x2, ty), (x2, ty+h), (x1+w, sy+h)]
            ax.add_patch(Polygon(verts, closed=True, facecolor=colors[b], alpha=.25, edgecolor="none"))
    ax.text(x1+w/2, 1.035, "Original risk", ha="center", fontsize=8, fontweight="bold")
    ax.text(x2+w/2, 1.035, "After switch-only reallocation", ha="center", fontsize=8, fontweight="bold")
    ax.text(.5, 1.13, title, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=11, fontweight="bold", clip_on=False)
    ax.text(.5, -.10, f"High→Low: {switch_n} ({100*switch_n/max(1,orig_hi.sum()):.1f}% of original high-risk)", ha="center", fontsize=8, color="#b23a48")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def km_panel(ax, time, event, group, title):
    colors = {0: "#2b8cbe", 1: "#e76f2f"}
    for k in [0, 1]:
        m = group == k
        if m.sum() < 3: continue
        km = KaplanMeierFitter(label="High risk" if k else "Low risk")
        km.fit(time[m], event[m])
        km.plot(ax=ax, ci_show=True, color=colors[k], linewidth=1.7)
    p = np.nan
    if np.sum(group == 0) >= 3 and np.sum(group == 1) >= 3:
        p = logrank_test(time[group == 0], time[group == 1], event_observed_A=event[group == 0], event_observed_B=event[group == 1]).p_value
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Follow-up (months)"); ax.set_ylabel("LTP-free survival")
    ax.set_ylim(0, 1.05); ax.grid(alpha=.18)
    ax.text(.04, .07, f"log-rank P={p:.3g}" if np.isfinite(p) else "log-rank P=NA", transform=ax.transAxes, fontsize=8)


def plot_recommendation(df, mi, mr, y, p_rfa, p_ire, rfa, ire):
    fu_col = "Verified_Follow_Up_Months" if "Verified_Follow_Up_Months" in df else "Duration_of_follow_up_(months)"
    times = pd.to_numeric(df[fu_col], errors="coerce").fillna(12).clip(lower=.01).to_numpy()
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), gridspec_kw={"width_ratios": [1.0, 1.1, 1.45, 1.45]})
    records = []
    for ri, (label, idx, own, alt, own_name, alt_name) in enumerate([
        ("RFA arm", mr, p_rfa, p_ire, "RFA score", "IRE score"),
        ("IRE arm", mi, p_ire, p_rfa, "IRE score", "RFA score")]):
        idx = np.asarray(idx, int)
        own_thr = np.nanmedian(own[rfa if label == "RFA arm" else ire])
        alt_thr = np.nanmedian(alt[ire if label == "RFA arm" else rfa])
        orig = (own[idx] >= own_thr).astype(int); cross = (alt[idx] >= alt_thr).astype(int)
        switch = (orig == 1) & (cross == 0)
        new = np.where(switch, 0, orig)
        sankey_panel(axes[ri, 0], orig.astype(bool), new.astype(bool),
                     ("a  RFA arm" if ri == 0 else "b  IRE arm"), int(switch.sum()))
        # score distribution: own scores in all original high-risk and alternate scores in switch candidates
        ax = axes[ri, 1]
        vals = [own[idx][orig == 1], alt[idx][switch]]
        parts = ax.violinplot(vals, positions=[1, 2], showmeans=True, showextrema=False)
        for pc, c in zip(parts["bodies"], ["#e77c3c", "#4c91c9"]): pc.set_facecolor(c); pc.set_alpha(.75)
        ax.boxplot(vals, positions=[1, 2], widths=.16, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "alpha": .8})
        ax.set_xticks([1, 2], [f"Orig high\nN={len(vals[0])}", f"Switch subset\nN={len(vals[1])}"])
        ax.set_ylabel("Calibrated risk score"); ax.set_title(f"{label}: score distributions", fontsize=10, fontweight="bold"); ax.grid(axis="y", alpha=.2)
        # original and reallocated survival panels
        sub_time, sub_event = times[idx], y[idx]
        km_panel(axes[ri, 2], sub_time, sub_event, orig, f"{label}: original matched group")
        km_panel(axes[ri, 3], sub_time, sub_event, new, f"{label}: after reallocation")
        records.append({"Arm": label, "N": len(idx), "Original_low": int((orig == 0).sum()),
                        "Original_high": int((orig == 1).sum()), "Switch_high_to_low": int(switch.sum()),
                        "New_low": int((new == 0).sum()), "New_high": int((new == 1).sum()),
                        "Original_high_threshold": own_thr, "Cross_high_threshold": alt_thr})
    fig.suptitle("Treatment recommendation and switch-only risk reallocation in PSM-matched RFA/IRE arms", fontsize=14, fontweight="bold")
    fig.text(.12, .925, "Original risk → risk after changing treatment for high→low switch candidates only", fontsize=9, color="#555")
    fig.tight_layout(rect=[0, 0, 1, .96])
    savefig(fig, "Figure_PSM_TreatmentRecommendation_RFA_IRE")
    pd.DataFrame(records).to_csv(OUT / "PSM_TreatmentRecommendation_Summary.csv", index=False, encoding="utf-8-sig")


def _km_2y_ltp(time, event, horizon=24.0):
    """Return KM-estimated cumulative LTP incidence by ``horizon`` months."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    ok = np.isfinite(time) & np.isfinite(event) & (time > 0)
    time, event = time[ok], event[ok]
    if len(time) == 0:
        return dict(km=None, n=0, events=0, ltp=np.nan, lo=np.nan, hi=np.nan)
    km = KaplanMeierFitter()
    km.fit(time, event)
    sf24 = float(km.predict(horizon))
    sf = km.survival_function_.iloc[:, 0]
    ci = km.confidence_interval_survival_function_
    # The last event/censoring time at or before the horizon is the KM step
    # that applies at the horizon.  If no step has occurred, use time zero.
    timeline = sf.index.to_numpy(dtype=float)
    j = int(np.searchsorted(timeline, horizon, side="right") - 1)
    j = max(0, min(j, len(sf) - 1))
    sf24 = float(sf.iloc[j])
    lo_s, hi_s = float(ci.iloc[j, 0]), float(ci.iloc[j, 1])
    return dict(km=km, n=len(time), events=int(event.sum()),
                ltp=1.0 - sf24, lo=1.0 - hi_s, hi=1.0 - lo_s)


def plot_figure17_switch_candidates(df, mi, mr, y, p_rfa, p_ire, rfa, ire):
    """Figure 17-style score comparison plus observed 2-year LTP.

    The upper row compares each original high-risk switch candidate's score
    under the actually received treatment with the score under the alternate
    treatment model.  The lower row shows observed LTP-free survival under
    the treatment the patient actually received.  A post-switch outcome is a
    counterfactual and therefore is not presented as an observed LTP rate.
    """
    fu_col = ("Verified_Follow_Up_Months" if "Verified_Follow_Up_Months" in df
              else "Duration_of_follow_up_(months)")
    follow = pd.to_numeric(df[fu_col], errors="coerce").fillna(24.0).clip(lower=.01).to_numpy(float)
    ltp_time = pd.to_numeric(df.get("LTP_time_months", pd.Series(np.nan, index=df.index)),
                             errors="coerce").to_numpy(float)
    event = np.asarray(y, dtype=int)
    event_time = np.where((event == 1) & np.isfinite(ltp_time) & (ltp_time > 0), ltp_time, follow)
    horizon = 24.0
    colors = {"original": "#e77c3c", "alternate": "#4c91c9"}
    specs = [
        ("RFA", np.asarray(mr, int), p_rfa, p_ire, rfa, ire, "IRE",
         "RFA high-risk patients recommended to switch to IRE"),
        ("IRE", np.asarray(mi, int), p_ire, p_rfa, ire, rfa, "RFA",
         "IRE high-risk patients recommended to switch to RFA"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6),
                             gridspec_kw={"height_ratios": [1.0, 1.12]})
    detail, summary = [], []

    for col, (arm, idx, own, alt, own_mask, alt_mask, alt_name, title) in enumerate(specs):
        own_thr = float(np.nanmedian(own[own_mask]))
        alt_thr = float(np.nanmedian(alt[alt_mask]))
        orig_hi = own[idx] >= own_thr
        new_hi = alt[idx] >= alt_thr
        switch = orig_hi & ~new_hi
        cand = idx[switch]
        orig_score = own[cand].astype(float)
        alt_score = alt[cand].astype(float)
        n = len(cand)

        # --- Upper panel: score distributions (the visual language of Fig. 17a/b)
        ax = axes[0, col]
        vals = [orig_score, alt_score]
        if n:
            vp = ax.violinplot(vals, positions=[1, 2], widths=.78,
                               showmeans=False, showextrema=False, showmedians=False)
            for body, key in zip(vp["bodies"], ["original", "alternate"]):
                body.set_facecolor(colors[key]); body.set_edgecolor("none"); body.set_alpha(.72)
            ax.boxplot(vals, positions=[1, 2], widths=.20, patch_artist=True,
                       showfliers=True,
                       boxprops={"facecolor": "white", "edgecolor": "#333", "linewidth": .9},
                       medianprops={"color": "#111", "linewidth": 1.4},
                       whiskerprops={"color": "#333", "linewidth": .8},
                       capprops={"color": "#333", "linewidth": .8},
                       flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#333",
                                   "markeredgecolor": "none", "alpha": .7})
            try:
                pval = float(mannwhitneyu(orig_score, alt_score, alternative="two-sided").pvalue)
            except Exception:
                pval = np.nan
            lo = float(np.nanmin(vals)); hi = float(np.nanmax(vals))
            span = max(hi - lo, .5)
            bracket = hi + .18 * span
            ax.plot([1, 1, 2, 2], [bracket - .04*span, bracket, bracket, bracket - .04*span],
                    color="#555", lw=1.0)
            ax.text(1.5, bracket + .03*span, f"p = {pval:.3g}" if np.isfinite(pval) else "p = NA",
                    ha="center", va="bottom", fontsize=10, style="italic")
            ax.set_ylim(lo - .16*span, bracket + .18*span)
        else:
            pval = np.nan
            ax.text(.5, .5, "No high→low switch candidates", transform=ax.transAxes,
                    ha="center", va="center", color="#666")
        ax.set_xticks([1, 2], [f"{arm}–origHighRisk\nn={n}", f"{arm}→{alt_name}–newLowRisk\nn={n}"])
        ax.set_ylabel("Calibrated risk score")
        ax.set_title(("a  " if col == 0 else "b  ") + title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)

        # --- Lower panel: observed LTP-free survival and 2-year LTP estimate
        ax = axes[1, col]
        obs_time, obs_event = event_time[cand], event[cand]
        kmr = _km_2y_ltp(obs_time, obs_event, horizon=horizon)
        km = kmr["km"]
        if km is not None:
            km.plot_survival_function(ax=ax, ci_show=True, color=colors["original"],
                                      linewidth=2.0, legend=False)
            sf24 = 1.0 - kmr["ltp"]
            ax.axvline(horizon, color="#666", ls="--", lw=1.0)
            ax.scatter([horizon], [sf24], s=28, color=colors["original"], zorder=5)
            txt = (f"2-year LTP = {100*kmr['ltp']:.1f}% "
                   f"(95% CI {100*kmr['lo']:.1f}–{100*kmr['hi']:.1f}%)\n"
                   f"n={kmr['n']}; events={kmr['events']}\n"
                   f"Observed treatment: {arm}")
            ax.text(.04, .06, txt, transform=ax.transAxes, fontsize=8.5,
                    va="bottom", ha="left", color="#333")
        else:
            ax.text(.5, .5, "No switch candidates", transform=ax.transAxes,
                    ha="center", va="center", color="#666")
            kmr = dict(km=None, n=0, events=0, ltp=np.nan, lo=np.nan, hi=np.nan)
        ax.set_xlim(0, max(36, min(72, float(np.nanmax(obs_time)) * 1.05) if len(obs_time) else 36))
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Follow-up (months)")
        ax.set_ylabel("LTP-free survival")
        ax.set_title(("c  " if col == 0 else "d  ") +
                     f"{arm}→{alt_name} switch candidates: observed 2-year LTP",
                     loc="left", fontweight="bold")
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)

        complete = ((event[cand] == 1) & (event_time[cand] <= horizon)) | (follow[cand] >= horizon)
        observed_2y = (event[cand] == 1) & (event_time[cand] <= horizon)
        for row_i, orig_s, alt_s in zip(cand, orig_score, alt_score):
            detail.append({
                "Arm": arm, "row_index": int(row_i), "Original_score": float(orig_s),
                "Alternate_score": float(alt_s), "Original_high": 1,
                "Re_stratified_low": 1, "LTP_status": int(event[row_i]),
                "Follow_up_months": float(follow[row_i]), "Event_time_months": float(event_time[row_i]),
                "LTP_by_24_months": int((event[row_i] == 1) and (event_time[row_i] <= horizon)),
                "Eligible_for_2y_complete_case": int(bool(complete[list(cand).index(row_i)]))
            })
        summary.append({
            "Arm": arm, "Recommended_alternate_treatment": alt_name,
            "N_switch_candidates": int(n), "Original_high_threshold": own_thr,
            "Alternate_high_threshold": alt_thr, "Mann_Whitney_p": pval,
            "Observed_events_by_24m": int(observed_2y.sum()),
            "Complete_case_2y_n": int(complete.sum()),
            "Complete_case_2y_LTP_pct": (100 * float(observed_2y[complete].mean())
                                          if complete.sum() else np.nan),
            "KM_2y_LTP_pct": 100 * kmr["ltp"],
            "KM_2y_LTP_CI_low_pct": 100 * kmr["lo"],
            "KM_2y_LTP_CI_high_pct": 100 * kmr["hi"],
            "Note": "Observed LTP under received treatment; post-switch counterfactual LTP is not observed"
        })

    fig.suptitle("Risk-score reduction and observed 2-year LTP in treatment-switch candidates",
                 fontsize=14, fontweight="bold", y=.99)
    fig.text(.5, .012,
             "Upper panels: calibrated original vs alternate-treatment model scores. "
             "Lower panels: observed LTP-free survival under the treatment actually received; "
             "a counterfactual post-switch LTP outcome cannot be observed.",
             ha="center", fontsize=8.5, color="#555")
    fig.tight_layout(rect=[0, .04, 1, .96])
    savefig(fig, "Figure17_SwitchCandidates_2Y_LTP")
    pd.DataFrame(detail).to_csv(OUT / "Figure17_SwitchCandidates_2Y_LTP.csv",
                                index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT / "Figure17_SwitchCandidates_2Y_LTP_Summary.csv",
                                 index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-modules", action="store_true", help="use existing module-5/6 outputs and only create extra figures")
    args = ap.parse_args()
    if not args.skip_modules:
        run_main_modules()
    print("[extra] loading current cohort, models and calibrated scores")
    df, rfa, ire, y, p_rfa, p_ire = load_data_and_scores()
    raw_ihc = load_raw_ihc_values(len(df))
    mi, mr, smd_df, chosen = psm_match(df, rfa, ire)
    print(f"[extra] PSM matched pairs={len(mi)}, exact strata={chosen}")
    plot_smd(smd_df)
    plot_ihc(df, rfa, ire, y, p_rfa, p_ire, raw_ihc=raw_ihc)
    plot_restrat_heatmaps(df, mi, mr, p_rfa, p_ire, rfa, ire)
    plot_recommendation(df, mi, mr, y, p_rfa, p_ire, rfa, ire)
    plot_figure17_switch_candidates(df, mi, mr, y, p_rfa, p_ire, rfa, ire)
    # Save a compact score table for reproducibility and downstream tables.
    out = pd.DataFrame({"row_index": np.arange(len(df)), "Treatment": df["Treatment"].astype(str),
                        "P_RFA_calibrated": p_rfa, "P_IRE_calibrated": p_ire,
                        "LTP_status": y})
    out.to_csv(OUT / "RFA_IRE_Calibrated_Scores_Current.csv", index=False, encoding="utf-8-sig")
    print(f"[done] supplementary figures and source tables saved under: {OUT}")


if __name__ == "__main__":
    main()
