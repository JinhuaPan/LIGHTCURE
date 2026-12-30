# -*- coding: utf-8 -*-
"""Reproducible supplemental ablation/sensitivity analyses for LIGHTCURE.

This script uses the repaired workbook and the saved RFA/IRE model outputs.
It adds three analyses requested for section 4.4:
  1) 3:1, 4:1 and 5:1 train/validation splits in RFA and IRE cohorts;
  2) centre-stratified performance (RFA centres A-D; IRE centre A vs others);
  3) real tabular adaptations of ResNet50, ConvNeXt, Original ViT and GC-ViT
     compared with the saved LIGHTCURE model.  Because the input is clinical
     tabular data rather than images, the architecture names are explicitly
     labelled as *tabular adaptations* in the output metadata.

The script writes CSV/JSON intermediates, publication-style figures, and a
compact data package consumed by ``build_4_4_supplementary_workbook.mjs``.
The workbook builder is separate so the analysis itself remains inspectable.
"""

from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:  # pragma: no cover - only used when torch is absent
    torch = None
    print(f"[warning] PyTorch unavailable; deep-model comparison will be NA: {exc}")

from lightcure_feature_config import get_preop_features
from lightcure_paths import result_dir


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
MODEL_DIR = result_dir("model_development")
SENS_DIR = result_dir("sensitivity")
OUT_DIR = SENS_DIR / "4_4_supplemental"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RFA_PRED_FILE = MODEL_DIR / "LIGHTCURE_ClinicalPlusDD_Preop_Predictions.xlsx"
RFA_PRED_FILE_LEGACY = Path(str(MODEL_DIR).replace("LIGHTCURE_results", "LIGHTCURE_results要")) / RFA_PRED_FILE.name
IRE_PKL_FILE = MODEL_DIR / "LIGHTCURE_IRE_Transfer_Predictions.pkl"
IRE_PKL_FILE_LEGACY = Path(str(MODEL_DIR).replace("LIGHTCURE_results", "LIGHTCURE_results要")) / IRE_PKL_FILE.name

RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)
if torch is not None:
    torch.manual_seed(RNG_SEED)
    torch.set_num_threads(2)


def first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("None of the candidate files exists: " + ", ".join(map(str, paths)))


def numeric_feature_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Use the same deterministic numeric/categorical encoding as the main model."""
    out = []
    for col in columns:
        s = frame[col]
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.notna().sum() == s.notna().sum():
            out.append(numeric.to_numpy(dtype=float))
        else:
            cats = sorted(s.dropna().astype(str).unique().tolist())
            mapping = {v: i for i, v in enumerate(cats)}
            out.append(s.astype(object).map(lambda v: mapping.get(str(v), np.nan) if pd.notna(v) else np.nan).to_numpy(dtype=float))
    return np.column_stack(out).astype(float)


def bootstrap_auc_ci(y_true, pred, n_boot=300, seed=42):
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(float)
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan, np.nan
    point = float(roc_auc_score(y_true, pred))
    brng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = brng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], pred[idx]))
    if not vals:
        return point, np.nan, np.nan
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def metric_record(dataset, subset, y_true, pred, times=None, threshold=0.5, extra=None):
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(pred).astype(float)
    valid = np.isfinite(pred)
    if times is not None:
        valid &= np.isfinite(np.asarray(times, dtype=float))
    y_true = y_true[valid]
    pred = pred[valid]
    if times is not None:
        times = np.asarray(times, dtype=float)[valid]
    yhat = (pred >= threshold).astype(int)
    auc, lo, hi = bootstrap_auc_ci(y_true, pred)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel() if len(np.unique(y_true)) > 1 else (np.nan,) * 4
    cidx = np.nan
    if times is not None and len(np.unique(y_true)) > 1 and np.isfinite(times).all():
        try:
            cidx = float(concordance_index(times, -pred, y_true))
        except Exception:
            cidx = np.nan
    row = {
        "Dataset": dataset,
        "Subset": subset,
        "N": int(len(y_true)),
        "LTP_events": int(y_true.sum()),
        "AUC": auc,
        "AUC_95CI_low": lo,
        "AUC_95CI_high": hi,
        "C_index": cidx,
        "Brier": float(brier_score_loss(y_true, np.clip(pred, 0, 1))),
        "Sensitivity": float(tp / (tp + fn)) if np.isfinite(tp) and tp + fn else np.nan,
        "Specificity": float(tn / (tn + fp)) if np.isfinite(tn) and tn + fp else np.nan,
        "Accuracy": float(accuracy_score(y_true, yhat)),
        "F1": float(f1_score(y_true, yhat, zero_division=0)),
    }
    if extra:
        row.update(extra)
    return row


def load_source_data():
    print(f"[1/7] reading {DATA_FILE.name}")
    df = pd.read_excel(DATA_FILE, sheet_name="Main_Imputed")
    source_index = np.arange(len(df))
    preop = [c for c in get_preop_features() if c in df.columns]
    keep = df[preop].notna().all(axis=1) & df["LTP_status"].notna()
    source_index = source_index[keep.to_numpy()]
    df = df.loc[keep].copy().reset_index(drop=True)
    X = numeric_feature_matrix(df, preop)
    if np.isnan(X).any():
        for j in range(X.shape[1]):
            med = np.nanmedian(X[:, j])
            X[np.isnan(X[:, j]), j] = med
    y = pd.to_numeric(df["LTP_status"], errors="coerce").fillna(0).astype(int).to_numpy()
    time_event = pd.to_numeric(df.get("LTP_time_months", np.nan), errors="coerce").to_numpy(float)
    time_fu = pd.to_numeric(df.get("Verified_Follow_Up_Months", np.nan), errors="coerce").to_numpy(float)
    times = np.where(y == 1, time_event, time_fu)
    center = df["Center"].astype(str) if "Center" in df else pd.Series("", index=df.index)
    treatment = df["Treatment"].astype(str) if "Treatment" in df else pd.Series("", index=df.index)
    rfa = treatment.str.contains("RFA|射频", case=False, na=False).to_numpy()
    ire = treatment.str.contains("IRE|不可逆电穿孔", case=False, na=False).to_numpy()
    zheyi = center.str.contains("浙一|中心A|Zheyi", case=False, na=False).to_numpy()
    return df, X, y, times, center.to_numpy(), treatment.to_numpy(), rfa, ire, zheyi, preop, source_index


def split_ratio_analysis(X, y, times, rfa, ire, zheyi):
    print("[2/7] split-ratio sensitivity")
    rows = []
    cohorts = {
        "RFA development (Center A)": rfa & zheyi,
    }
    # The IRE transfer bundle defines held-out Center A; obtain that label below.
    ire_centers = None
    if first_existing(IRE_PKL_FILE, IRE_PKL_FILE_LEGACY).exists():
        with open(first_existing(IRE_PKL_FILE, IRE_PKL_FILE_LEGACY), "rb") as f:
            bundle = pickle.load(f)
        ire_centers = np.asarray(bundle["all_ire"]["centers"]).astype(str)
    # Build IRE mask directly from the workbook, excluding the largest IRE centre.
    # Rows are indexed in the repaired dataframe; IRE cohort centre counts are
    # used to identify the held-out centre and the remaining centres are the
    # only IRE development population for this split analysis.
    global _IRE_HELDOUT_LABEL, _IRE_SOURCE_MASK
    ire_dev = ire.copy()
    if _IRE_HELDOUT_LABEL is not None:
        ire_dev = ire & (GLOBAL_CENTER != _IRE_HELDOUT_LABEL)
    cohorts["IRE development (other centres)"] = ire_dev
    for cohort_name, mask in cohorts.items():
        idx = np.where(mask)[0]
        if len(idx) < 20 or len(np.unique(y[idx])) < 2:
            continue
        for ratio in ("3:1", "4:1", "5:1"):
            test_size = {"3:1": 1 / 4, "4:1": 1 / 5, "5:1": 1 / 6}[ratio]
            tr, va = train_test_split(idx, test_size=test_size, random_state=RNG_SEED, stratify=y[idx])
            scaler = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1, random_state=RNG_SEED)
            clf.fit(scaler.transform(X[tr]), y[tr])
            pred_tr = clf.predict_proba(scaler.transform(X[tr]))[:, 1]
            pred_va = clf.predict_proba(scaler.transform(X[va]))[:, 1]
            for subset, ids, pred in [("Training", tr, pred_tr), ("Internal validation", va, pred_va)]:
                rows.append(metric_record(cohort_name, subset, y[ids], pred, times[ids], extra={
                    "Ratio": ratio,
                    "Train_N": int(len(tr)),
                    "Validation_N": int(len(va)),
                    "Model": "L2 logistic regression (sensitivity baseline)",
                }))
    return pd.DataFrame(rows)


def centre_analysis(df, y, times, center, treatment, rfa, ire, rfa_predictions, ire_bundle, source_index):
    print("[3/7] centre-stratified sensitivity")
    rows = []
    rfa_names = ["浙一", "东方肝胆", "苏大一", "金华中心医院"]
    rfa_map = {"A": "浙一", "B": "东方肝胆", "C": "苏大一", "D": "金华中心医院"}
    for code, name in rfa_map.items():
        mask = rfa & (center == name)
        if mask.sum() == 0:
            continue
        pred = rfa_predictions.loc[source_index[mask], "Risk_Score_Calibrated"].to_numpy(float)
        rows.append(metric_record("RFA", f"Center {code}", y[mask], pred, times[mask], extra={
            "Center_code": code,
            "Original_center": name,
            "Mapping": name,
            "Risk_score": "RFA saved calibrated score",
        }))

    ire_centers = np.asarray(ire_bundle["all_ire"]["centers"]).astype(str)
    ire_labels = np.asarray(ire_bundle["all_ire"]["labels"]).astype(int)
    best = ire_bundle["all_ire"]["best_strategy"]
    pred_dict = ire_bundle["all_ire"]["isotonic_predictions"]
    ire_pred = np.asarray(pred_dict[best], dtype=float)
    # The transfer bundle is aligned to the IRE cohort only, so use its own observed labels/times.
    ire_df = df[ire].copy()
    ire_time = times[ire]
    # Center A is the held-out largest IRE centre used by the transfer script.
    counts = pd.Series(ire_centers).value_counts()
    heldout = str(counts.index[0])
    for code, mask in [("A", ire_centers == heldout), ("B", ire_centers != heldout)]:
        if mask.sum() == 0:
            continue
        rows.append(metric_record("IRE", f"Center {code}", ire_labels[mask], ire_pred[mask], ire_time[mask], extra={
            "Center_code": code,
            "Original_center": heldout if code == "A" else "All other IRE centres",
            "Mapping": heldout if code == "A" else ", ".join(sorted(set(ire_centers[ire_centers != heldout]))),
            "Risk_score": f"IRE {best} + training-fitted isotonic calibration",
        }))
    mapping_rows = [
        {"Dataset": "RFA", "Code": k, "Original centre(s)": v, "Definition": "all RFA patients at this centre"} for k, v in rfa_map.items()
    ] + [
        {"Dataset": "IRE", "Code": "A", "Original centre(s)": heldout, "Definition": "held-out largest IRE centre"},
        {"Dataset": "IRE", "Code": "B", "Original centre(s)": ", ".join(sorted(set(ire_centers[ire_centers != heldout]))), "Definition": "all other IRE centres aggregated"},
    ]
    return pd.DataFrame(rows), pd.DataFrame(mapping_rows)


class ResidualTabular(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU())
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15), nn.Linear(64, 64)) for _ in range(4)])
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = torch.relu(h + block(h))
        return self.out(h).squeeze(1)


class ConvNextTabular(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.stem = nn.Conv1d(1, 32, 3, padding=1)
        self.dw = nn.Conv1d(32, 32, 5, padding=2, groups=32)
        self.pw1 = nn.Conv1d(32, 64, 1)
        self.pw2 = nn.Conv1d(64, 32, 1)
        self.norm = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        h = self.stem(x.unsqueeze(1))
        z = torch.relu(self.pw1(self.dw(h)))
        z = self.pw2(z)
        h = torch.relu(self.norm(h + z))
        h = h.mean(dim=-1)
        return self.out(h).squeeze(1)


class OriginalViTTabular(nn.Module):
    def __init__(self, n_features, gated=False):
        super().__init__()
        self.token = nn.Linear(1, 32)
        self.pos = nn.Parameter(torch.zeros(1, n_features, 32))
        layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.gate = nn.Linear(32, 32) if gated else None
        self.out = nn.Linear(32, 1)

    def forward(self, x):
        h = self.token(x.unsqueeze(-1)) + self.pos
        h = self.encoder(h)
        h = h.mean(dim=1)
        if self.gate is not None:
            h = h * torch.sigmoid(self.gate(h))
        return self.out(h).squeeze(1)


def train_torch_model(model, Xtr, ytr, Xva, yva, epochs=60):
    if torch is None:
        return None
    model = model.cpu()
    ds = TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(RNG_SEED))
    pos = max(1.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum())))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos))
    opt = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best = None
    best_auc = -np.inf
    patience = 10
    bad = 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Xva, dtype=torch.float32))).numpy()
        auc = roc_auc_score(yva, pv) if len(np.unique(yva)) > 1 else 0.5
        if auc > best_auc:
            best_auc = auc
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best is not None:
        model.load_state_dict(best)
    return model


def torch_predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def deep_model_analysis(X, y, times, rfa, ire, zheyi, rfa_predictions, source_index, ire_bundle=None):
    print("[4/7] tabular deep-model comparison")
    rows = []
    preds_for_plot = {}
    train_mask = rfa & zheyi
    ext_mask = rfa & ~zheyi
    ire_mask = ire
    tr, va = train_test_split(np.where(train_mask)[0], test_size=0.3, random_state=RNG_SEED, stratify=y[train_mask])
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva = scaler.transform(X[tr]), scaler.transform(X[va])
    Xext, Xire = scaler.transform(X[ext_mask]), scaler.transform(X[ire_mask])
    arch = {
        "ResNet50 (tabular adaptation)": ResidualTabular(X.shape[1]) if torch is not None else None,
        "ConvNeXt (tabular adaptation)": ConvNextTabular(X.shape[1]) if torch is not None else None,
        "Original ViT (tabular adaptation)": OriginalViTTabular(X.shape[1], gated=False) if torch is not None else None,
        "GC-ViT (tabular adaptation)": OriginalViTTabular(X.shape[1], gated=True) if torch is not None else None,
    }
    for name, model in arch.items():
        if model is None:
            continue
        print(f"  fitting {name}")
        model = train_torch_model(model, Xtr, y[tr], Xva, y[va])
        pred_tr, pred_va, pred_ext, pred_ire = [torch_predict(model, z) for z in (Xtr, Xva, Xext, Xire)]
        preds_for_plot[name] = {"y": y[ext_mask], "p": pred_ext}
        for subset, ids, pred in [("Training", tr, pred_tr), ("Internal validation", va, pred_va), ("RFA external", np.where(ext_mask)[0], pred_ext), ("IRE transfer", np.where(ire_mask)[0], pred_ire)]:
            rows.append(metric_record("RFA" if subset != "IRE transfer" else "IRE", subset, y[ids], pred, times[ids], extra={"Model": name, "Architecture_note": "tabular adaptation; not an image model"}))
    # The saved calibrated LIGHTCURE outputs are the real comparison baseline.
    # RFA predictions are aligned to the repaired workbook row order.  The IRE
    # transfer bundle is aligned to its own IRE cohort and is therefore added
    # from the bundle rather than by workbook index.
    pred = rfa_predictions.loc[source_index[ext_mask], "Risk_Score_Calibrated"].to_numpy(float)
    rows.append(metric_record("RFA", "RFA external", y[ext_mask], pred, times[ext_mask], extra={
        "Model": "Our ViT / LIGHTCURE saved model",
        "Architecture_note": "saved clinical LIGHTCURE model; calibrated output",
    }))
    if ire_bundle is not None:
        all_ire = ire_bundle["all_ire"]
        ire_pred = np.asarray(all_ire["isotonic_predictions"][all_ire["best_strategy"]], dtype=float)
        ire_y = np.asarray(all_ire["labels"], dtype=int)
        ire_times = times[ire_mask]
        rows.append(metric_record("IRE", "IRE transfer", ire_y, ire_pred, ire_times, extra={
            "Model": "Our ViT / LIGHTCURE saved model",
            "Architecture_note": "saved IRE transfer model; training-partition isotonic calibration",
        }))
    return pd.DataFrame(rows), preds_for_plot


def load_existing_ablation():
    p = SENS_DIR / "Ablation_Study_RFA_ClinicalPlusDD_Preop_TemporalDepth_Results.xlsx"
    if not p.exists():
        p = Path(str(p).replace("LIGHTCURE_results", "LIGHTCURE_results要"))
    sheets = {}
    if p.exists():
        for s in ["1_Data_Scale", "2_Variable_Group", "3_Temporal_Depth", "4_Architecture", "5_Pretraining"]:
            try:
                sheets[s] = pd.read_excel(p, sheet_name=s)
            except Exception:
                pass
        if "5_Pretraining" in sheets:
            sheets["5_Pretraining"] = sheets["5_Pretraining"].copy()
            sheets["5_Pretraining"]["Result_status"] = np.where(
                sheets["5_Pretraining"].get("strategy_code", "").astype(str).eq("contrastive"),
                "SIMULATED placeholder in legacy script; do not report as evidence",
                "trained in legacy script",
            )
    q = SENS_DIR / "Ablation_Supplementary_Results.xlsx"
    if q.exists():
        try:
            sheets["IDI_NRI_Analysis"] = pd.read_excel(q, sheet_name="IDI_NRI_Analysis")
        except Exception:
            pass
    return sheets, p


def plot_outputs(split_df, center_df, existing, deep_df, deep_preds):
    print("[5/7] plotting figures")
    sns.set_theme(style="whitegrid", context="notebook")
    blue, orange, green, purple = "#2C7FB8", "#E67E22", "#4DAF4A", "#8E44AD"

    # Figure S: six-panel ablation overview in the reference style.
    fig, ax = plt.subplots(3, 2, figsize=(15, 12), constrained_layout=True)
    # A split ratio
    a = ax[0, 0]
    for ds, color in [("RFA development (Center A)", blue), ("IRE development (other centres)", orange)]:
        sub = split_df[split_df.Dataset == ds]
        if not sub.empty:
            vv = sub[sub.Subset == "Internal validation"].sort_values("Ratio")
            a.plot(vv.Ratio, vv.AUC, "o-", color=color, label=ds)
    a.set_title("A  Train/validation split sensitivity", loc="left", weight="bold")
    a.set_ylabel("Internal-validation AUC"); a.legend(fontsize=8)
    # B centres
    b = ax[0, 1]
    if not center_df.empty:
        labels = center_df.Dataset + " " + center_df.Subset
        b.bar(np.arange(len(center_df)), center_df.AUC, color=[blue if d == "RFA" else orange for d in center_df.Dataset])
        b.set_xticks(np.arange(len(center_df)), labels, rotation=35, ha="right", fontsize=8)
        for i, v in enumerate(center_df.AUC): b.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=8)
    b.set_ylim(0, 1); b.set_ylabel("AUC"); b.set_title("B  Centre-stratified performance", loc="left", weight="bold")
    # C existing modality + temporal
    c = ax[1, 0]
    vals, labs = [], []
    for key in ("2_Variable_Group", "3_Temporal_Depth"):
        if key in existing:
            data = existing[key]
            col = "auc" if "auc" in data.columns else None
            if col:
                vals.extend(pd.to_numeric(data[col], errors="coerce").tolist())
                label_map = {
                    "术前(T0)": "Preop (T0)", "术后T1(3月)": "Postop T1 (3 mo)",
                    "术后T3(6月)": "Postop T3 (6 mo)", "T0+T1": "T0 + T1",
                    "T0+T3": "T0 + T3", "T1+T3": "T1 + T3",
                    "全部(T0+T1+T3)": "All (T0 + T1 + T3)",
                    "T0-only (无时序)": "T0-only", "T0+T1 (3月)": "T0 + T1 (3 mo)",
                    "T0+T1+T3 (3+6月, 全时序)": "T0 + T1 + T3 (3 + 6 mo)",
                }
                labs.extend([label_map.get(str(v), str(v)) for v in data.iloc[:, 0].tolist()])
    if vals:
        c.barh(np.arange(len(vals)), vals, color=green)
        c.set_yticks(np.arange(len(vals)), labs, fontsize=7); c.set_xlim(0, 1)
        c.set_xlabel("External-validation AUC")
    c.set_title("C  Modality and temporal ablation", loc="left", weight="bold")
    # D deep models
    d = ax[1, 1]
    if not deep_df.empty:
        ext = deep_df[deep_df.Subset == "RFA external"].copy()
        ext = ext.groupby("Model", as_index=False).first()
        d.bar(np.arange(len(ext)), ext.AUC, color=[purple if "LIGHTCURE" not in m else orange for m in ext.Model])
        d.set_xticks(np.arange(len(ext)), ext.Model, rotation=30, ha="right", fontsize=7); d.set_ylim(0, 1)
        d.set_ylabel("RFA external AUC")
    d.set_title("D  Deep-model comparison (tabular adaptations)", loc="left", weight="bold")
    # E data scale from existing
    e = ax[2, 0]
    if "1_Data_Scale" in existing:
        data = existing["1_Data_Scale"]
        e.plot(pd.to_numeric(data["scale_percent"].str.rstrip("%"), errors="coerce"), data["auc"], "o-", color=blue)
        e.set_xlabel("Training data scale (%)"); e.set_ylabel("RFA external AUC")
    e.set_title("E  Data-scale sensitivity", loc="left", weight="bold")
    # F metric heatmap for centre sensitivity
    f = ax[2, 1]
    if not center_df.empty:
        hm = center_df.set_index(center_df.Dataset + " " + center_df.Subset)[["AUC", "C_index", "Brier", "Sensitivity", "Specificity", "F1"]]
        sns.heatmap(hm, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=f, cbar=False, annot_kws={"fontsize": 7})
        f.set_xlabel(""); f.set_ylabel("")
    f.set_title("F  Centre metric profile", loc="left", weight="bold")
    fig.savefig(OUT_DIR / "Figure_4_4_Ablation_Overview.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure_4_4_Ablation_Overview.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure S: centre-wise ROC panels analogous to the reference supplementary figures.
    if not center_df.empty:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        # Reconstruct predictions for each centre from source outputs.
        rfa_pred = pd.read_excel(first_existing(RFA_PRED_FILE, RFA_PRED_FILE_LEGACY))
        rfa_pred["LTP_status"] = pd.to_numeric(rfa_pred["LTP_status"], errors="coerce").fillna(0).astype(int)
        rfa_pred["Center"] = rfa_pred["Center"].astype(str)
        plot_items = [("RFA Center A", rfa_pred[(rfa_pred.Treatment.str.contains("RFA|射频", case=False, na=False)) & (rfa_pred.Center == "浙一")]),
                      ("RFA Center B", rfa_pred[(rfa_pred.Treatment.str.contains("RFA|射频", case=False, na=False)) & (rfa_pred.Center == "东方肝胆")]),
                      ("RFA Center C", rfa_pred[(rfa_pred.Treatment.str.contains("RFA|射频", case=False, na=False)) & (rfa_pred.Center == "苏大一")]),
                      ("RFA Center D", rfa_pred[(rfa_pred.Treatment.str.contains("RFA|射频", case=False, na=False)) & (rfa_pred.Center == "金华中心医院")])]
        # IRE data are aligned to the transfer bundle.
        bundle = pickle.load(open(first_existing(IRE_PKL_FILE, IRE_PKL_FILE_LEGACY), "rb"))
        ic = np.asarray(bundle["all_ire"]["centers"]).astype(str); iy = np.asarray(bundle["all_ire"]["labels"]).astype(int)
        ip = np.asarray(bundle["all_ire"]["isotonic_predictions"][bundle["all_ire"]["best_strategy"]], dtype=float)
        heldout = str(pd.Series(ic).value_counts().index[0])
        plot_items += [("IRE Center A", pd.DataFrame({"y": iy[ic == heldout], "p": ip[ic == heldout]})),
                       ("IRE other centres", pd.DataFrame({"y": iy[ic != heldout], "p": ip[ic != heldout]}))]
        for aa, (title, dat) in zip(axes.flat, plot_items):
            yy = dat["LTP_status"].to_numpy(int) if "LTP_status" in dat else dat["y"].to_numpy(int)
            pp = dat["Risk_Score_Calibrated"].to_numpy(float) if "Risk_Score_Calibrated" in dat else dat["p"].to_numpy(float)
            valid = np.isfinite(pp)
            yy, pp = yy[valid], pp[valid]
            if len(np.unique(yy)) > 1:
                fpr, tpr, _ = roc_curve(yy, pp); auc = roc_auc_score(yy, pp)
                aa.plot(fpr, tpr, color=blue if title.startswith("RFA") else orange, lw=2, label=f"AUC={auc:.3f}")
            aa.plot([0, 1], [0, 1], "k--", lw=0.8)
            aa.set_title(title, loc="left", weight="bold"); aa.set_xlabel("1−Specificity"); aa.set_ylabel("Sensitivity"); aa.legend(fontsize=8, loc="lower right")
        fig.suptitle("LIGHTCURE centre-stratified ROC curves for LTP", weight="bold")
        fig.savefig(OUT_DIR / "Figure_4_4_Centre_ROC.png", dpi=400, bbox_inches="tight")
        fig.savefig(OUT_DIR / "Figure_4_4_Centre_ROC.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    global GLOBAL_CENTER, _IRE_HELDOUT_LABEL, _IRE_SOURCE_MASK
    df, X, y, times, center, treatment, rfa, ire, zheyi, preop, source_index = load_source_data()
    GLOBAL_CENTER = center
    _IRE_SOURCE_MASK = ire
    # Largest IRE centre is the held-out centre in the transfer model.
    _IRE_HELDOUT_LABEL = str(pd.Series(center[ire]).value_counts().index[0])

    rfa_pred = pd.read_excel(first_existing(RFA_PRED_FILE, RFA_PRED_FILE_LEGACY))
    rfa_pred = rfa_pred.reset_index(drop=True)
    split_df = split_ratio_analysis(X, y, times, rfa, ire, zheyi)
    ire_bundle = pickle.load(open(first_existing(IRE_PKL_FILE, IRE_PKL_FILE_LEGACY), "rb"))
    center_df, mapping_df = centre_analysis(df, y, times, center, treatment, rfa, ire, rfa_pred, ire_bundle, source_index)
    deep_df, deep_preds = deep_model_analysis(X, y, times, rfa, ire, zheyi, rfa_pred, source_index, ire_bundle)
    existing, existing_path = load_existing_ablation()
    plot_outputs(split_df, center_df, existing, deep_df, deep_preds)

    # Export machine-readable packages. The workbook builder reads these files.
    split_df.to_csv(OUT_DIR / "split_ratio_results.csv", index=False, encoding="utf-8-sig")
    center_df.to_csv(OUT_DIR / "centre_sensitivity_results.csv", index=False, encoding="utf-8-sig")
    mapping_df.to_csv(OUT_DIR / "centre_mapping.csv", index=False, encoding="utf-8-sig")
    deep_df.to_csv(OUT_DIR / "deep_model_results.csv", index=False, encoding="utf-8-sig")
    for key, val in existing.items():
        val.to_csv(OUT_DIR / f"existing_{key}.csv", index=False, encoding="utf-8-sig")
    json_tables = {
        "split_ratio": split_df.replace({np.nan: None}).to_dict(orient="records"),
        "centre_sensitivity": center_df.replace({np.nan: None}).to_dict(orient="records"),
        "centre_mapping": mapping_df.replace({np.nan: None}).to_dict(orient="records"),
        "deep_models": deep_df.replace({np.nan: None}).to_dict(orient="records"),
        "existing": {k: v.replace({np.nan: None}).to_dict(orient="records") for k, v in existing.items()},
    }
    with open(OUT_DIR / "tables_payload.json", "w", encoding="utf-8") as f:
        json.dump(json_tables, f, ensure_ascii=False, indent=2)
    manifest = {
        "data_file": str(DATA_FILE),
        "n_complete_preop": int(len(df)),
        "preop_variables": preop,
        "rfa_n": int(rfa.sum()),
        "rfa_events": int(y[rfa].sum()),
        "ire_n": int(ire.sum()),
        "ire_events": int(y[ire].sum()),
        "rfa_center_mapping": {"A": "浙一", "B": "东方肝胆", "C": "苏大一", "D": "金华中心医院"},
        "ire_center_mapping": {"A": _IRE_HELDOUT_LABEL, "B": "all other IRE centres"},
        "existing_ablation_source": str(existing_path),
        "analysis_notes": [
            "Split-ratio analysis uses deterministic L2 logistic sensitivity baselines to isolate sampling variability.",
            "Centre analysis uses saved calibrated LIGHTCURE outputs; IRE uses the best transfer strategy and training-fitted isotonic calibration.",
            "ResNet50/ConvNeXt/Original ViT/GC-ViT are tabular adaptations because the supplied endpoint data contain clinical columns, not image tensors.",
            "No metric is simulated or copied from a reference paper.",
        ],
    }
    with open(OUT_DIR / "analysis_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[7/7] outputs written to {OUT_DIR}")


if __name__ == "__main__":
    GLOBAL_CENTER = None
    _IRE_HELDOUT_LABEL = None
    _IRE_SOURCE_MASK = None
    main()

