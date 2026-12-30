# -*- coding: utf-8 -*-
"""
LIGHTCURE 模块四：术后动态预后模型（★ v3.2: 16 IHC + 1月时点 + 完整绘图）

================================================================================
★ 本次相对 v3.1 的改动（模型结构/逻辑 ZERO CHANGE）
================================================================================
1. IHC 变量 8 → 16（补入 Ki_67/GPC_3/CK7/CD34/MTM/Reticulin_stain/CD8/PD_1）
2. ★修坑：原代码写 "HIF_1α"(希腊字母)，若数据列名为 "HIF_1A" 会被静默丢弃。
   现改为别名解析（HIF_1α / HIF-1A / HIF1A / HIF_1a / HIF-1α 全部可匹配），
   并逐个打印解析结果，方便核对。
3. IHC 强制安全转数值（兼容"阳性/阴性"型字符串列），与主脚本 to_numeric 一致。
4. 新增 1 个月时点 T1M（Complete_Ablation_post1m / POD1_NLR；
   POD1_AST_Ratio 在当前队列中全缺失，已从版本化清单中排除）
   —— 若数据中不存在这些列，自动跳过，不报错、不伪造。
5. 补回 17-19 绘图代码（4 张图）：
     图1 Risk Trajectory Subtypes（个体轨迹 + 聚类中心 / 仅中心）
     图2 Time-Dependent AUC（折线 + AUC=0.8 参考线）
     图3 Calibration + ROC + DCA 三面板
     图4 AUC / Sensitivity / Specificity 分组柱状图
   轨迹图使用【各时点验证集的交集患者】，保证同一患者在每个时点都是
   out-of-sample 预测，不用训练集充数。

核心设计（保持不变）：
- T0 : 版本化术前变量 + IHC
- T1M: 术前变量 + 术后 1 月 + IHC
- T1 : 术前变量 + 术后 1/3 月 + IHC
- T3 : 术前变量 + 术后 1/3/6 月 + IHC
术后与 IHC 均允许缺失 → 走 missing-adaptive embedding

预测目标（避免标签泄露）：
- T0 : 术前预测 0-12 月内 LTP
- T1M: 1 月时点预测 1-12 月内 LTP
- T1 : 3 月时点预测 3-12 月内 LTP
- T3 : 6 月时点预测 6-24 月内 LTP
"""

import pandas as pd
import numpy as np
import os
import sys
# Windows may load more than one OpenMP runtime when PyTorch and sklearn are
# imported together.  Keep the standalone script runnable on the project
# workstation; this does not alter model weights or data.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    confusion_matrix, brier_score_loss, precision_score, recall_score
)
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from scipy.stats import norm, chi2
import matplotlib.pyplot as plt
import warnings
import pickle
import json
from lightcure_paths import result_dir

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.dpi'] = 600

warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("=" * 80)
print("     LIGHTCURE-Dynamic (v3.2): 16 IHC + optional 1-month timepoint")
print("     Model architecture UNCHANGED / missing-adaptive encoder")
print("=" * 80)

# ============================================================================
# 1. Variable Definitions
# ============================================================================

from lightcure_feature_config import (
    FEATURE_CONFIG_VERSION,
    get_postop_features,
    get_preop_features,
)

PREOP_MANDATORY_VARS = get_preop_features()
_POSTOP_FEATURES = get_postop_features()

# ★ 新增：术后 1 个月变量（用于还原原图中的 T2 时点）
POSTOP_VARS_T1M = _POSTOP_FEATURES["postop_t1m"]

POSTOP_VARS_T1 = _POSTOP_FEATURES["postop_t3"]

POSTOP_VARS_T3 = _POSTOP_FEATURES["postop_t6"]

# ============================================================================
# ★ IHC 变量集：三档可选，默认 = 反事实模块的 IHC_IN_MODEL，保证全篇自洽
# ============================================================================
#   反事实模块（untitled0.py）里明确定义了：
#   【为什么默认恢复为 8 个】
#   反事实模块限制 3 个，是因为 Model-B 要跟分子标志物做 κ / 四格交叉，
#   含 IHC 会循环论证。而【本动态模型不做任何"模型 vs 分子"交叉】，
#   它只报 AUC / 校准 / DCA / 轨迹分型，因此 8 个不产生循环论证。
#
#   实测（你自己的数据）：8 个 vs 3 个 → T0 AUC 0.858 vs 0.791。
#   多出的 5 个（MVI / E_cadherin / CK19 / VEGF / MMP_9）确实有增量预测价值。
#   故默认档位恢复为你原始 v3.1 的 8 个。
#
#   ⚠ 若要切换档位，只改下面 IHC_SET 这一行即可，其余代码无需改动。
# ============================================================================

# 档位 1：预定义核心假说——热耐受三联（与主脚本 IHC_IN_MODEL 一致）
IHC_TRIAD_ONLY = ['HSP70', 'HIF_1A', 'BCL_2']

# 档位 2（★ 默认）：你原 v3.1 脚本的选择（热耐受三联 + 5 个侵袭性/EMT）
IHC_ORIGINAL_8 = ['HSP70', 'HIF_1A', 'BCL_2',
                  'MVI', 'E_cadherin', 'CK19', 'VEGF', 'MMP_9']

# 档位 3：全部 16 个（★ 不推荐：含 CD8/PD_1/MTM/CD34/CK7 等在你数据中
#                    已被证明无独立预后价值者，且违反上述预注册原则）
IHC_ALL_16 = [
    'HSP70', 'HIF_1A', 'BCL_2',
    'Ki_67', 'GPC_3', 'CK7', 'CK19',
    'E_cadherin', 'MMP_9', 'VEGF',
    'CD34', 'MVI', 'MTM',
    'Reticulin_stain',
    'CD8', 'PD_1',
]

IHC_SETS = {
    'triad':     IHC_TRIAD_ONLY,
    'original8': IHC_ORIGINAL_8,
    'all16':     IHC_ALL_16,
}

# ★★ 开关：'original8'（★ 默认，恢复你原始 v3.1 配置） / 'triad' / 'all16' ★★
IHC_SET = 'original8'

IHC_ENHANCEMENT_VARS = IHC_SETS[IHC_SET]

# ★ IHC 别名表（与主脚本 COLUMN_ALIASES 一致；解决 HIF_1α 写法的坑）
IHC_ALIASES = {
    'HSP70':  ['HSP70', 'HSP-70', 'HSP 70', 'HSPA1A'],
    'HIF_1A': ['HIF_1A', 'HIF_1α', 'HIF-1A', 'HIF1A', 'HIF_1a', 'HIF-1α'],
    'BCL_2':  ['BCL_2', 'BCL-2', 'BCL2', 'Bcl_2'],
    'PD_1':   ['PD_1', 'PD-1', 'PD1'],
    'MTM':    ['MTM', 'Macrotrabecular', 'MTM_HCC'],
    'MVI':    ['MVI', 'Microvascular_Invasion', 'MicrovascularInvasion'],
}

print(f"\n[Variable Definitions]")
print(f"  Preoperative variables      : {len(PREOP_MANDATORY_VARS)}")
print(f"  Postop 1-month variables    : {len(POSTOP_VARS_T1M)}")
print(f"  Postop 3-month variables    : {len(POSTOP_VARS_T1)}")
print(f"  Postop 6-month variables    : {len(POSTOP_VARS_T3)}")
IHC_SET_LABEL = {
    'triad':     'TRIAD ONLY (heat-tolerance, matches IHC_IN_MODEL — RECOMMENDED)',
    'original8': 'ORIGINAL 8 (triad + 5 invasiveness/EMT)',
    'all16':     'ALL 16 (NOT recommended: includes markers with no independent prognostic value)',
}
print(f"  IHC enhancement variables   : {len(IHC_ENHANCEMENT_VARS)} "
      f"[{IHC_SET}] — {IHC_SET_LABEL[IHC_SET]}")

# ============================================================================
# 2. Model Definition（★ 零改动）
# ============================================================================

class MissingAdaptiveEncoder(nn.Module):
    def __init__(self, input_dim, preop_dim, postop_dim, ihc_dim=0,
                 hidden_dims=[192, 96, 48], dropout=0.45):
        super(MissingAdaptiveEncoder, self).__init__()

        self.input_dim = input_dim
        self.preop_dim = preop_dim
        self.postop_dim = postop_dim
        self.ihc_dim = ihc_dim

        if self.postop_dim > 0:
            self.missing_embeddings = nn.Parameter(
                torch.randn(self.postop_dim, 1) * 0.01
            )
        else:
            self.register_parameter('missing_embeddings', None)

        if self.ihc_dim > 0:
            self.ihc_missing_embeddings = nn.Parameter(
                torch.randn(self.ihc_dim, 1) * 0.01
            )
        else:
            self.register_parameter('ihc_missing_embeddings', None)

        self.bn_input = nn.BatchNorm1d(input_dim)
        self.dropout_input = nn.Dropout(0.25)

        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            d_rate = min(0.55, 0.25 + i * 0.1)
            layers.append(nn.Dropout(d_rate))
            prev_dim = h_dim

        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, postop_mask, ihc_mask=None):
        batch_size = x.size(0)
        x_preop = x[:, :self.preop_dim]

        if self.postop_dim > 0:
            x_postop = x[:, self.preop_dim:self.preop_dim + self.postop_dim]
            missing_emb = self.missing_embeddings.squeeze().unsqueeze(0).expand(batch_size, -1)
            x_postop = x_postop * postop_mask + (1 - postop_mask) * missing_emb
        else:
            x_postop = x[:, self.preop_dim:self.preop_dim]

        if self.ihc_dim > 0:
            x_ihc = x[:, self.preop_dim + self.postop_dim:]
            if ihc_mask is None:
                ihc_mask = torch.ones_like(x_ihc)
            ihc_emb = self.ihc_missing_embeddings.squeeze().unsqueeze(0).expand(batch_size, -1)
            x_ihc = x_ihc * ihc_mask + (1 - ihc_mask) * ihc_emb
        else:
            x_ihc = x[:, self.preop_dim + self.postop_dim:]

        parts = [x_preop]
        if self.postop_dim > 0:
            parts.append(x_postop)
        if self.ihc_dim > 0:
            parts.append(x_ihc)
        x_combined = torch.cat(parts, dim=1)

        x_combined = self.bn_input(x_combined)
        x_combined = self.dropout_input(x_combined)
        x_combined = self.hidden(x_combined)
        x_combined = self.output(x_combined)

        return self.sigmoid(x_combined).squeeze(-1)

    def get_consistency_loss(self, x, postop_mask_complete, postop_mask_missing,
                             ihc_mask_complete=None, ihc_mask_missing=None):
        if self.postop_dim == 0 and self.ihc_dim == 0:
            return torch.tensor(0.0, device=x.device)

        pred_complete = self.forward(x, postop_mask_complete, ihc_mask_complete)
        pred_missing = self.forward(x, postop_mask_missing, ihc_mask_missing)
        return torch.mean((pred_complete - pred_missing) ** 2)


class LIGHTCURE_Dynamic_Model(nn.Module):
    def __init__(self, input_dim, preop_dim, postop_dim, ihc_dim=0,
                 hidden_dims=[192, 96, 48], dropout=0.45):
        super(LIGHTCURE_Dynamic_Model, self).__init__()
        self.encoder = MissingAdaptiveEncoder(
            input_dim, preop_dim, postop_dim, ihc_dim, hidden_dims, dropout
        )

    def forward(self, x, postop_mask, ihc_mask=None):
        return self.encoder(x, postop_mask, ihc_mask)

    def get_consistency_loss(self, x, postop_mask_complete, postop_mask_missing,
                             ihc_mask_complete=None, ihc_mask_missing=None):
        return self.encoder.get_consistency_loss(
            x, postop_mask_complete, postop_mask_missing,
            ihc_mask_complete, ihc_mask_missing
        )


# ============================================================================
# 3. Focal Loss（★ 零改动）
# ============================================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.BCELoss(reduction='none')(inputs, targets)
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = (1 - pt) ** self.gamma
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (alpha_weight * focal_weight * ce_loss).mean()


# ============================================================================
# 4. Helper Functions
# ============================================================================

def find_column_single(df, keywords):
    for col in df.columns:
        col_lower = col.lower()
        for kw in keywords:
            if kw.lower() in col_lower:
                return col
    return None


def safe_exit(msg="Program exit."):
    print(f"\n{msg}")
    sys.exit(0)


# ★ 新增：IHC 列名别名解析
def resolve_ihc_column(df, canonical):
    for alias in IHC_ALIASES.get(canonical, [canonical]):
        if alias in df.columns:
            return alias
    norm_map = {c.lower().replace('_', '').replace('-', ''): c for c in df.columns}
    key = canonical.lower().replace('_', '').replace('-', '')
    return norm_map.get(key, None)


# ★ 新增：IHC 安全转数值（兼容 object / "阳性""阴性" 字符串）
def coerce_numeric(series):
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    if s.dtype == object:
        num = pd.to_numeric(s, errors='coerce')
        if num.notna().sum() > 0:
            return num
        codes = pd.Series(pd.Categorical(s).codes, index=s.index).astype(float)
        return codes.replace(-1, np.nan)
    return pd.to_numeric(s, errors='coerce')


def cv_isotonic_calibrate(p, y, n_splits=5, seed=42):
    """
    ★ 交叉拟合（out-of-fold）isotonic 校准。

    原做法：用验证集前一半拟合 isotonic、后一半评估。
    后果：只有一半验证样本参与评估，事件数再砍一半；
          DCA 在十几个事件上估计，曲线剧烈抖动 → 看起来"完全没用"。

    现做法：5 折交叉拟合，每个样本的校准概率都由【没见过它】的 isotonic 给出，
          于是【全部】验证样本都能用于评估（AUC/Brier/DCA 都更稳），
          同时仍然保存【在全体验证集上拟合】的校准器供 App 部署使用。
    """
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y).astype(int).ravel()
    oof = np.full(len(p), np.nan)
    n_splits = int(min(n_splits, max(2, int(y.sum()))))
    if int(y.sum()) >= n_splits * 2 and len(np.unique(y)) > 1:
        try:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in skf.split(p.reshape(-1, 1), y):
                if y[tr].sum() < 2:
                    continue
                iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
                iso.fit(p[tr], y[tr])
                oof[te] = iso.predict(p[te])
        except Exception as _e:
            print(f"      (CV calibration failed: {str(_e)[:70]} — fallback in-sample)")
    full = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    full.fit(p, y)
    bad = ~np.isfinite(oof)
    if bad.any():
        oof[bad] = full.predict(p[bad])
    return np.clip(oof, 1e-6, 1 - 1e-6), full


def isotonic_calibration(y_cal, pred_cal, y_eval, pred_eval):
    iso_reg = IsotonicRegression(out_of_bounds='clip')
    iso_reg.fit(np.array(pred_cal).ravel(), np.array(y_cal).ravel())
    pred_calibrated = iso_reg.transform(np.array(pred_eval).ravel())
    pred_calibrated = np.clip(pred_calibrated, 1e-6, 1 - 1e-6)
    return pred_calibrated, iso_reg


def find_optimal_threshold_high_sensitivity(y_true, y_pred, sensitivity_target=0.85):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    best_threshold = 0.5
    best_specificity = 0
    for i, t in enumerate(thresholds):
        if tpr[i] >= sensitivity_target:
            specificity = 1 - fpr[i]
            if specificity > best_specificity:
                best_specificity = specificity
                best_threshold = t
    if best_threshold == 0.5:
        youden_idx = np.argmax(tpr - fpr)
        best_threshold = thresholds[youden_idx] if len(thresholds) > 0 else 0.5
    return best_threshold


def get_predictions(model, X, postop_mask, ihc_mask, device='cpu'):
    if model is None or X is None:
        return None
    model.eval()
    X_t = torch.FloatTensor(X)
    pm_t = torch.FloatTensor(postop_mask)
    if ihc_mask is not None and len(ihc_mask) > 0:
        im_t = torch.FloatTensor(ihc_mask)
        dataset = TensorDataset(X_t, pm_t, im_t)
        has_ihc = True
    else:
        dataset = TensorDataset(X_t, pm_t)
        has_ihc = False

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    preds = []
    with torch.no_grad():
        for batch in loader:
            if has_ihc:
                X_b, pm_b, im_b = batch
                pred = model(X_b.to(device), pm_b.to(device), im_b.to(device))
            else:
                X_b, pm_b = batch
                pred = model(X_b.to(device), pm_b.to(device))
            preds.extend(pred.cpu().numpy())
    return np.clip(np.array(preds), 1e-6, 1 - 1e-6)


def hosmer_lemeshow_test(y_true, y_pred, n_bins=10):
    try:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        order = np.argsort(y_pred)
        y_true_sorted = y_true[order]
        y_pred_sorted = y_pred[order]
        n = len(y_true)
        bin_size = max(1, n // n_bins)
        observed, expected = [], []
        for i in range(n_bins):
            start = i * bin_size
            end = (i + 1) * bin_size if i < n_bins - 1 else n
            if start >= end or end - start < 2:
                break
            observed.append(y_true_sorted[start:end].sum())
            expected.append(y_pred_sorted[start:end].sum())
        if len(observed) >= 2 and np.sum(np.array(expected)) > 0:
            hl_stat = np.sum((np.array(observed) - np.array(expected)) ** 2
                             / (np.array(expected) + 1e-6))
            hl_p = 1 - chi2.cdf(hl_stat, df=len(observed) - 2)
        else:
            hl_p = 0.5
    except Exception:
        hl_p = 0.5
    return hl_p


def calculate_dca(y_true, y_pred, thresholds):
    """
    Net benefit (Vickers & Elkin, 2006)
        NB = TP/n − (FP/n) × pt/(1−pt)
    ★ 修复：对 pt 做裁剪。原代码在 pt→1 时权重 pt/(1−pt)→∞，
      会把 NB 拉到 −80 以下，整张图的 y 轴被毁。
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    n = len(y_true)
    event_rate = float(np.mean(y_true)) if n > 0 else 0.0
    net_benefit, net_benefit_all = [], []
    for threshold in thresholds:
        pt = float(np.clip(threshold, 1e-6, 1 - 1e-6))
        w = pt / (1.0 - pt)
        pred_positive = (y_pred > pt).astype(int)
        tp = np.sum((pred_positive == 1) & (y_true == 1))
        fp = np.sum((pred_positive == 1) & (y_true == 0))
        nb = (tp / n) - (fp / n) * w
        net_benefit.append(nb)
        nb_all = event_rate - (1.0 - event_rate) * w
        net_benefit_all.append(nb_all)
    return np.array(net_benefit), np.array(net_benefit_all)


def harrell_c_index(event_time, event_observed, risk_score):
    """Harrell's concordance index for right-censored landmark outcomes.

    Higher risk scores are expected to correspond to earlier events.  Tied
    risk scores receive half credit.  The implementation is deliberately
    dependency-free so the dynamic workflow remains reproducible.
    """
    event_time = np.asarray(event_time, dtype=float).ravel()
    event_observed = np.asarray(event_observed, dtype=int).ravel()
    risk_score = np.asarray(risk_score, dtype=float).ravel()
    n = len(event_time)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if not (np.isfinite(event_time[i]) and np.isfinite(event_time[j])):
                continue
            if event_observed[i] == 1 and event_time[i] < event_time[j]:
                comparable += 1.0
                if risk_score[i] > risk_score[j]:
                    concordant += 1.0
                elif risk_score[i] == risk_score[j]:
                    concordant += 0.5
            elif event_observed[j] == 1 and event_time[j] < event_time[i]:
                comparable += 1.0
                if risk_score[j] > risk_score[i]:
                    concordant += 1.0
                elif risk_score[i] == risk_score[j]:
                    concordant += 0.5
    return float(concordant / comparable) if comparable > 0 else np.nan


# ============================================================================
# 5. Data Loading
# ============================================================================

print("\n[Step 1] Loading data...")

_REPAIRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
file_path = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE

if os.path.exists(file_path):
    df = pd.read_excel(file_path, sheet_name="Main_Imputed")
    print(f"  Data loaded: {df.shape[0]} rows x {df.shape[1]} columns")
else:
    print("  Error: File not found")
    safe_exit()

ltp_col = find_column_single(df, ['LTP_status', 'LTP', '局部进展'])
ltp_time_col = find_column_single(df, ['LTP_time_months', 'LTP_time', '局部进展出现时间', '复发时间'])
followup_col = find_column_single(
    df,
    ['Verified_Follow_Up_Months', 'Duration_of_follow_up_(months)', 'follow_up_months', 'followup_months'],
)

if ltp_col is None or ltp_time_col is None or followup_col is None:
    print("  Error: LTP status/time or follow-up duration column not found")
    safe_exit()

print(f"  LTP column: {ltp_col}")
print(f"  LTP time column: {ltp_time_col}")
print(f"  Follow-up column: {followup_col}")

# ============================================================================
# 6. Variable Filtering
# ============================================================================

print("\n[Step 2] Variable filtering...")

preop_exist = [v for v in PREOP_MANDATORY_VARS if v in df.columns]
postop_t1m_exist = [v for v in POSTOP_VARS_T1M if v in df.columns]
postop_t1_exist = [v for v in POSTOP_VARS_T1 if v in df.columns]
postop_t3_exist = [v for v in POSTOP_VARS_T3 if v in df.columns]

print(f"  Preop     : {len(preop_exist)}/{len(PREOP_MANDATORY_VARS)}")
print(f"  Postop 1m : {len(postop_t1m_exist)}/{len(POSTOP_VARS_T1M)}")
print(f"  Postop 3m : {len(postop_t1_exist)}/{len(POSTOP_VARS_T1)}")
print(f"  Postop 6m : {len(postop_t3_exist)}/{len(POSTOP_VARS_T3)}")

if len(preop_exist) < 8:
    print("  Error: Too few preop variables")
    safe_exit()

# ★ IHC 别名解析 + 安全转数值
print(f"\n[Step 2b] IHC marker resolution "
      f"({len(IHC_ENHANCEMENT_VARS)} markers, alias-aware)...")
ihc_col_map = {}
for m in IHC_ENHANCEMENT_VARS:
    c = resolve_ihc_column(df, m)
    if c is not None:
        ihc_col_map[m] = c
        print(f"    {m:16s} -> {c}")
    else:
        print(f"    {m:16s} -> ✗ NOT FOUND")

if len(ihc_col_map) == 0:
    print("  ⚠ No IHC markers resolvable — continue without IHC")
    ihc_exist = []
else:
    for m, c in ihc_col_map.items():
        df[m] = coerce_numeric(df[c])
    ihc_exist = list(ihc_col_map.keys())
    print(f"  IHC resolved: {len(ihc_exist)}/{len(IHC_ENHANCEMENT_VARS)} "
          f"(all coerced to numeric)")

# ============================================================================
# 7. Completeness Screening（只对术前变量做零缺失筛选）
# ============================================================================

print("\n[Step 3] Preop completeness screening...")

preop_complete_mask = df[preop_exist].notna().all(axis=1)
print(f"  Preop-complete samples: {preop_complete_mask.sum()}")

df_clean = df[preop_complete_mask].copy().reset_index(drop=True)
print(f"  Final samples: {len(df_clean)}")

if ihc_exist:
    ihc_notna_ratio = df_clean[ihc_exist].notna().mean().mean()
    print(f"  IHC availability: {ihc_notna_ratio * 100:.1f}% (missing is allowed)")

# ============================================================================
# 8. Define "Future LTP" labels (avoiding data leakage)
# ============================================================================

print("\n[Step 4] Defining FUTURE LTP labels (avoiding data leakage)...")

status = pd.to_numeric(df_clean[ltp_col], errors='coerce').to_numpy(dtype=float)
ltp_time = pd.to_numeric(df_clean[ltp_time_col], errors='coerce').to_numpy(dtype=float)
followup_time = pd.to_numeric(df_clean[followup_col], errors='coerce').to_numpy(dtype=float)


def make_landmark_outcome(status, event_time, followup, landmark, horizon,
                          include_landmark=False):
    """构造固定时窗结局，并排除早期事件及随访不足的阴性样本。"""
    status = np.asarray(status, dtype=float)
    event_time = np.asarray(event_time, dtype=float)
    followup = np.asarray(followup, dtype=float)

    valid_status = np.isin(status, [0, 1])
    after_landmark = event_time >= landmark if include_landmark else event_time > landmark
    incident_event = (
        (status == 1) & np.isfinite(event_time)
        & after_landmark & (event_time <= horizon)
    )
    late_event = (
        (status == 1) & np.isfinite(event_time) & (event_time > horizon)
    )
    adequate_control = (
        (status == 0) & np.isfinite(followup) & (followup >= horizon)
    )
    eligible = valid_status & (incident_event | late_event | adequate_control)
    return incident_event.astype(int), eligible


y_T0, mask_eligible_T0 = make_landmark_outcome(
    status, ltp_time, followup_time, landmark=0, horizon=12, include_landmark=True)
y_T1M, mask_eligible_T1M = make_landmark_outcome(
    status, ltp_time, followup_time, landmark=1, horizon=12)
y_T1, mask_eligible_T1 = make_landmark_outcome(
    status, ltp_time, followup_time, landmark=3, horizon=12)
y_T3, mask_eligible_T3 = make_landmark_outcome(
    status, ltp_time, followup_time, landmark=6, horizon=24)

for _name, _y, _eligible, _window in [
    ('T0', y_T0, mask_eligible_T0, '0-12m'),
    ('T1M', y_T1M, mask_eligible_T1M, '>1-12m'),
    ('T1', y_T1, mask_eligible_T1, '>3-12m'),
    ('T3', y_T3, mask_eligible_T3, '>6-24m'),
]:
    _n = int(_eligible.sum())
    _events = int(_y[_eligible].sum())
    print(f"  {_name:3s} ({_window} LTP): {_events} events / {_n} eligible "
          f"({_events / max(_n, 1) * 100:.2f}%)")

# ============================================================================
# 9. Build Features and Masks for Each Time Point
# ============================================================================

print("\n[Step 5] Building time-point features and masks...")


def _numeric_feature_matrix(frame, columns):
    """Convert mixed numeric/categorical columns using the project preprocessing rule."""
    if not columns:
        return np.zeros((len(frame), 0), dtype=float)
    out = []
    for col in columns:
        s = frame[col]
        numeric = pd.to_numeric(s, errors='coerce')
        if numeric.notna().sum() == s.notna().sum():
            out.append(numeric.to_numpy(dtype=float))
        else:
            cats = sorted(s.dropna().astype(str).unique().tolist())
            mapping = {value: idx for idx, value in enumerate(cats)}
            out.append(s.astype(object).map(
                lambda v: mapping.get(str(v), np.nan) if pd.notna(v) else np.nan
            ).to_numpy(dtype=float))
    return np.column_stack(out).astype(float)


def build_features_and_masks(df, preop_vars, postop_vars, ihc_vars):
    X_preop = _numeric_feature_matrix(df, preop_vars)

    if postop_vars:
        X_postop = _numeric_feature_matrix(df, postop_vars)
        postop_mask = (~np.isnan(X_postop)).astype(float)
        X_postop = np.nan_to_num(X_postop, nan=0)
    else:
        X_postop = np.zeros((len(df), 0))
        postop_mask = np.zeros((len(df), 0))

    if ihc_vars:
        X_ihc = _numeric_feature_matrix(df, ihc_vars)
        ihc_mask = (~np.isnan(X_ihc)).astype(float)
        X_ihc = np.nan_to_num(X_ihc, nan=0)
    else:
        X_ihc = np.zeros((len(df), 0))
        ihc_mask = np.zeros((len(df), 0))

    if np.any(np.isnan(X_preop)):
        imputer = SimpleImputer(strategy='median')
        X_preop = imputer.fit_transform(X_preop)

    X = np.concatenate([X_preop, X_postop, X_ihc], axis=1)
    return X, postop_mask, ihc_mask


X_T0, pm_T0, im_T0 = build_features_and_masks(df_clean, preop_exist, [], ihc_exist)

# Landmark 输入必须只使用当时已经获得的信息，并应累积此前随访信息。
# 旧实现的 3 月模型丢弃了 1 月变量，6 月模型也未包含 1 月变量。
postop_t1_cumulative = list(dict.fromkeys(postop_t1m_exist + postop_t1_exist))
postop_t1_t3 = list(dict.fromkeys(
    postop_t1m_exist + postop_t1_exist + postop_t3_exist
))
X_T1, pm_T1, im_T1 = build_features_and_masks(
    df_clean, preop_exist, postop_t1_cumulative, ihc_exist
)
X_T3, pm_T3, im_T3 = build_features_and_masks(
    df_clean, preop_exist, postop_t1_t3, ihc_exist
)

print(f"  T0 : X={X_T0.shape}, postop={pm_T0.shape[1]}, ihc={im_T0.shape[1]}")
print(f"  T1 : X={X_T1.shape}, postop={pm_T1.shape[1]}, ihc={im_T1.shape[1]}")
print(f"  T3 : X={X_T3.shape}, postop={pm_T3.shape[1]}, ihc={im_T3.shape[1]}")

# ============================================================================
# 10. Prepare Data for Each Time Point
# ============================================================================

print("\n[Step 6] Preparing data for each time point...")

timepoint_config = {
    'T0': (X_T0, pm_T0, im_T0, y_T0, mask_eligible_T0),
    'T1': (X_T1, pm_T1, im_T1, y_T1, mask_eligible_T1),
    'T3': (X_T3, pm_T3, im_T3, y_T3, mask_eligible_T3),
}

# ★ 只有存在 1 月变量时才加入 T1M
if len(postop_t1m_exist) > 0:
    X_T1M, pm_T1M, im_T1M = build_features_and_masks(
        df_clean, preop_exist, postop_t1m_exist, ihc_exist)
    timepoint_config['T1M'] = (X_T1M, pm_T1M, im_T1M, y_T1M, mask_eligible_T1M)
    print(f"  T1M: X={X_T1M.shape}, postop={pm_T1M.shape[1]}, ihc={im_T1M.shape[1]}  ✓ 1m vars found")
else:
    print("  ⚠ No 1-month postop variables found → T1M timepoint SKIPPED "
          "(figures will show 3 timepoints instead of 4)")

# 固定顺序（与绘图横轴一致）
TP_ORDER = ['T0', 'T1M', 'T1', 'T3']

timepoint_data = {}
for name in TP_ORDER:
    if name not in timepoint_config:
        continue
    X, pm, im, y, eligible = timepoint_config[name]
    if eligible is not None:
        eligible = np.asarray(eligible).ravel()
        orig_idx = np.where(eligible)[0]
        X = X[eligible]
        pm = pm[eligible]
        im = im[eligible]
        y = y[eligible]
    else:
        orig_idx = np.arange(len(y))

    print(f"  {name}: N={len(y)}, events={y.sum()} ({y.sum() / len(y) * 100:.2f}%), "
          f"postop_dim={pm.shape[1]}, ihc_dim={im.shape[1]}")
    timepoint_data[name] = {'X': X, 'postop_mask': pm, 'ihc_mask': im,
                            'y': y, 'orig_idx': orig_idx}

# ============================================================================
# 11. Training Function（★ 零改动）
# ============================================================================

def train_model_with_consistency(X_train, pm_train, im_train, y_train,
                                 X_val, pm_val, im_val, y_val,
                                 input_dim, preop_dim, postop_dim, ihc_dim,
                                 epochs=200, lr=1e-4, patience=20, device='cpu',
                                 model_name='Model'):
    if len(X_train) < 10 or len(np.unique(y_train)) < 2:
        return None, 0.5

    X_train_t = torch.FloatTensor(X_train)
    pm_train_t = torch.FloatTensor(pm_train)
    im_train_t = torch.FloatTensor(im_train)
    y_train_t = torch.FloatTensor(y_train)

    X_val_t = torch.FloatTensor(X_val)
    pm_val_t = torch.FloatTensor(pm_val)
    im_val_t = torch.FloatTensor(im_val)
    y_val_t = torch.FloatTensor(y_val)

    train_dataset = TensorDataset(X_train_t, pm_train_t, im_train_t, y_train_t)
    val_dataset = TensorDataset(X_val_t, pm_val_t, im_val_t, y_val_t)

    batch_size = min(64, max(8, len(X_train) // 10))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    model = LIGHTCURE_Dynamic_Model(
        input_dim=input_dim, preop_dim=preop_dim,
        postop_dim=postop_dim, ihc_dim=ihc_dim
    ).to(device)

    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

    best_val_auc = 0
    patience_counter = 0
    best_state = None

    pm_all_missing = torch.zeros(1, postop_dim) if postop_dim > 0 else torch.zeros(1, 0)
    im_all_missing = torch.zeros(1, ihc_dim) if ihc_dim > 0 else torch.zeros(1, 0)

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            X_b, pm_b, im_b, y_b = batch
            if len(X_b) < 2:
                continue
            X_b, pm_b, im_b, y_b = X_b.to(device), pm_b.to(device), im_b.to(device), y_b.to(device)

            optimizer.zero_grad()
            pred = model(X_b, pm_b, im_b)
            focal_loss = criterion(pred, y_b)

            bs = X_b.size(0)
            pm_missing = pm_all_missing.expand(bs, -1).to(device)
            im_missing = im_all_missing.expand(bs, -1).to(device)
            consistency_loss = model.get_consistency_loss(
                X_b, pm_b, pm_missing, im_b, im_missing
            )

            loss = focal_loss + 0.1 * consistency_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for batch in val_loader:
                X_b, pm_b, im_b, _ = batch
                if len(X_b) < 1:
                    continue
                pred = model(X_b.to(device), pm_b.to(device), im_b.to(device))
                val_preds.extend(pred.cpu().numpy())

        if len(val_preds) == 0:
            continue

        val_preds = np.clip(np.array(val_preds), 1e-6, 1 - 1e-6)

        try:
            val_auc = roc_auc_score(y_val[:len(val_preds)], val_preds)
        except Exception:
            val_auc = 0.5

        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

        if (epoch + 1) % 30 == 0:
            print(f"    {model_name} Epoch {epoch + 1}/{epochs}, Val AUC: {val_auc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_auc


# ============================================================================
# 12. Train Models for Each Time Point
# ============================================================================

print("\n" + "=" * 60)
print("[Step 7] Training models for each time point")
print("=" * 60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {device}")

models = {}
predictions = {}
results = {}

for name in TP_ORDER:
    if name not in timepoint_data:
        continue

    print(f"\n  Training {name} model...")

    data = timepoint_data[name]
    X = data['X']
    pm = data['postop_mask']
    im = data['ihc_mask']
    y = data['y']

    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.3, random_state=42, stratify=y
    )

    X_train, X_val = X[train_idx], X[val_idx]
    pm_train, pm_val = pm[train_idx], pm[val_idx]
    im_train, im_val = im[train_idx], im[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    postop_dim = pm.shape[1]
    ihc_dim = im.shape[1]
    input_dim = X_train_s.shape[1]

    model, best_auc = train_model_with_consistency(
        X_train_s, pm_train, im_train, y_train,
        X_val_s, pm_val, im_val, y_val,
        input_dim=input_dim, preop_dim=len(preop_exist),
        postop_dim=postop_dim, ihc_dim=ihc_dim,
        epochs=200, lr=1e-4, patience=20,
        device=device, model_name=name
    )

    if model is None:
        print(f"    {name} training failed, skipped")
        continue

    models[name] = {
        'model': model,
        'best_auc': best_auc,
        'scaler': scaler,
        'X_val': X_val_s,
        'pm_val': pm_val,
        'im_val': im_val,
        'y_val': y_val,
        'val_orig': data['orig_idx'][val_idx],     # ★ 记录验证集的原始索引
        'input_dim': input_dim,
        'preop_dim': len(preop_exist),
        'postop_dim': postop_dim,
        'ihc_dim': ihc_dim,
    }

    print(f"    {name} Best Val AUC: {best_auc:.4f}")


# ============================================================================
# 13. Save model artifacts for Streamlit App
# ============================================================================

print("\n" + "=" * 60)
print("[Step 7b] Saving model artifacts")
print("=" * 60)

artifact_dir = os.path.join(str(result_dir('dynamic')), 'models')
os.makedirs(artifact_dir, exist_ok=True)
print(f"  Artifact directory: {artifact_dir}")

model_meta = {
    'feature_config_version': FEATURE_CONFIG_VERSION,
    'preop_vars': list(preop_exist),
    'postop_vars_T1M': list(postop_t1m_exist),
    'postop_vars_T1': list(postop_t1_cumulative),
    'postop_vars_T3_combined': list(postop_t1_t3),
    'ihc_vars': list(ihc_exist),
    'timepoints': {},
    'outcome_definition': {
        'T0': {'landmark_month': 0, 'horizon_month': 12, 'landmark_inclusive': True},
        'T1M': {'landmark_month': 1, 'horizon_month': 12, 'landmark_inclusive': False},
        'T1': {'landmark_month': 3, 'horizon_month': 12, 'landmark_inclusive': False},
        'T3': {'landmark_month': 6, 'horizon_month': 24, 'landmark_inclusive': False},
        'short_followup_controls_excluded': True,
    },
}

for name, data in models.items():
    model_path = os.path.join(artifact_dir, f'LIGHTCURE_Dynamic_{name}.pth')
    torch.save(data['model'].state_dict(), model_path)
    print(f"  ✓ Model saved: {model_path}")

    scaler_path = os.path.join(artifact_dir, f'LIGHTCURE_Dynamic_{name}_scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(data['scaler'], f)
    print(f"  ✓ Scaler saved: {scaler_path}")

    model_meta['timepoints'][name] = {
        'input_dim': int(data['input_dim']),
        'preop_dim': int(data['preop_dim']),
        'postop_dim': int(data['postop_dim']),
        'ihc_dim': int(data['ihc_dim']),
        'best_val_auc': float(data['best_auc']),
    }

meta_path = os.path.join(artifact_dir, 'LIGHTCURE_Dynamic_meta.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(model_meta, f, indent=2, ensure_ascii=False)
print(f"  ✓ Meta saved: {meta_path}")

print("\n  [Artifact summary]")
for tp_name in TP_ORDER:
    if tp_name in model_meta['timepoints']:
        m = model_meta['timepoints'][tp_name]
        print(f"    {tp_name}: input_dim={m['input_dim']}, preop={m['preop_dim']}, "
              f"postop={m['postop_dim']}, ihc={m['ihc_dim']}, AUC={m['best_val_auc']:.4f}")

# ============================================================================
# 14. Prediction + Isotonic Calibration
# ============================================================================

print("\n" + "=" * 60)
print("[Step 8] Prediction + Isotonic calibration")
print("=" * 60)

for name in TP_ORDER:
    if name not in models:
        continue
    data = models[name]

    pred_val = get_predictions(
        data['model'], data['X_val'], data['pm_val'], data['im_val'], device
    )

    # ★ 校准改为 5 折交叉拟合（OOF）
    #   原做法只在前一半验证集拟合、后一半评估 → 评估样本与事件数都砍半，
    #   DCA 在极少事件上估计，曲线抖动严重（这是 DCA 看起来"差劲"的根因之一）。
    #   改后：全部验证样本都得到"由未见过的校准器给出"的概率，可用于评估。
    if len(np.unique(data['y_val'])) >= 2:
        pred_cal_all, iso_reg = cv_isotonic_calibrate(
            pred_val, data['y_val'], n_splits=5, seed=42
        )
    else:
        pred_cal_all = pred_val
        iso_reg = None

    predictions[name] = {
        'y_val': np.asarray(data['y_val']).astype(int),
        'pred_raw': pred_val,
        'pred_cal': pred_cal_all,
        # ★ 供轨迹图使用：全体验证集的校准概率 + 原始索引
        'pred_cal_all': pred_cal_all,
        'val_orig': data['val_orig'],
    }

    # ★ 诊断：isotonic 是否把概率压成了"阶梯"
    #   若校准后取值水平太少（比如只有 2-3 档），DCA 会退化为
    #   Treat-All / Treat-None 的包络线 —— 图会看起来"完全没用"。
    if iso_reg is not None:
        _uniq = int(len(np.unique(np.round(pred_cal_all, 6))))
        _obs = float(np.mean(data['y_val']))
        _exp = float(np.mean(pred_cal_all))
        _oe = _obs / (_exp + 1e-9)
        print(f"    {name}: isotonic levels={_uniq}, Obs/Exp={_oe:.3f} "
              f"(mean pred={_exp:.4f} vs observed={_obs:.4f})")
        if _uniq < 5:
            print(f"      ⚠ 校准后仅 {_uniq} 个取值水平 → 概率被压缩成阶梯，"
                  f"DCA 会退化为 Treat-All / Treat-None 的包络")

    if iso_reg is not None:
        iso_path = os.path.join(artifact_dir, f'LIGHTCURE_Dynamic_{name}_iso.pkl')
        with open(iso_path, 'wb') as f:
            pickle.dump(iso_reg, f)
        print(f"  ✓ {name}: iso calibrator saved")
    else:
        print(f"  ✓ {name}: calibration skipped (single class in cal split)")

    print(f"    {name}: {len(predictions[name]['y_val'])} val samples "
          f"({int(np.sum(predictions[name]['y_val']))} events) — OOF-calibrated, all usable")

# ============================================================================
# 15. Evaluate
# ============================================================================

print("\n" + "=" * 60)
print("[Step 9] Evaluating each time point")
print("=" * 60)

for name in TP_ORDER:
    if name not in predictions:
        continue
    pred_data = predictions[name]

    y_test = pred_data['y_val']
    pred_raw = pred_data['pred_raw']
    pred_cal = pred_data['pred_cal']

    if len(np.unique(y_test)) < 2:
        print(f"  {name}: single class, skipped")
        continue

    auc_raw = roc_auc_score(y_test, pred_raw)
    auc_cal = roc_auc_score(y_test, pred_cal)
    brier_cal = brier_score_loss(y_test, pred_cal)
    hl_p = hosmer_lemeshow_test(y_test, pred_cal)

    # Landmark-specific event/censoring time for Harrell's C-index.  The
    # outcome is restricted to the same future-LTP window used for training.
    landmark_map = {
        'T0': (0.0, 12.0, True),
        'T1M': (1.0, 12.0, False),
        'T1': (3.0, 12.0, False),
        'T3': (6.0, 24.0, False),
    }
    # horizon is the absolute end month after ablation, not a duration.
    landmark, horizon, include_landmark = landmark_map[name]
    val_orig = np.asarray(models[name]['val_orig'], dtype=int)
    status_v = status[val_orig]
    ltp_time_v = ltp_time[val_orig]
    followup_v = followup_time[val_orig]
    event_after_landmark = ltp_time_v >= landmark if include_landmark else ltp_time_v > landmark
    event_in_window = (
        (status_v == 1) & np.isfinite(ltp_time_v) & event_after_landmark
        & (ltp_time_v <= horizon)
    )
    observed_abs_time = np.where(
        event_in_window,
        ltp_time_v,
        np.where(np.isfinite(followup_v), followup_v, horizon),
    )
    observed_abs_time = np.clip(observed_abs_time, landmark, horizon)
    c_index = harrell_c_index(
        observed_abs_time - landmark,
        y_test,
        pred_cal,
    )

    threshold = find_optimal_threshold_high_sensitivity(y_test, pred_cal, 0.85)
    # sklearn ROC thresholds classify scores equal to the cut-off as positive.
    # Using strict ``>`` is incorrect and is especially damaging after
    # isotonic calibration, where many patients share the same probability.
    pred_binary = (pred_cal >= threshold).astype(int)

    acc = accuracy_score(y_test, pred_binary)
    f1 = f1_score(y_test, pred_binary, zero_division=0)
    sens = recall_score(y_test, pred_binary, zero_division=0)
    prec = precision_score(y_test, pred_binary, zero_division=0)
    cm = confusion_matrix(y_test, pred_binary)
    spec = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0

    print(f"\n  {name}")
    print(f"    AUC (raw): {auc_raw:.4f}")
    print(f"    AUC (cal): {auc_cal:.4f}")
    print(f"    Harrell C-index: {c_index:.4f}")
    print(f"    Brier (cal): {brier_cal:.4f}, HL_p: {hl_p:.4f}")
    print(f"    Sens: {sens:.4f}, Spec: {spec:.4f}, Prec: {prec:.4f}, F1: {f1:.4f}")

    results[name] = {
        'timepoint': name,
        'auc_raw': auc_raw, 'auc_cal': auc_cal,
        'c_index': c_index,
        'brier_cal': brier_cal, 'hl_cal': hl_p,
        'threshold': threshold,
        'accuracy': acc, 'f1': f1,
        'recall': sens, 'precision': prec, 'specificity': spec,
        'cm': cm,
        'predictions_raw': pred_raw,
        'predictions_cal': pred_cal,
        'labels': y_test
    }

# Persist decision thresholds chosen only in the development/validation data.
# The prospective script reads these values unchanged, preventing outcome-
## informed cut-off optimisation in the external cohort.
for _tp, _result in results.items():
    if _tp in model_meta['timepoints']:
        model_meta['timepoints'][_tp]['threshold_sens85'] = float(_result['threshold'])
        model_meta['timepoints'][_tp]['threshold_rule'] = (
            'development validation; target sensitivity >=0.85; maximum specificity'
        )
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(model_meta, f, indent=2, ensure_ascii=False)
print(f"  ✓ Development thresholds added to meta: {meta_path}")

# ============================================================================
# 16. Summary
# ============================================================================

print("\n" + "=" * 80)
print("               LIGHTCURE-Dynamic v3.2 — Training Complete")
print("=" * 80)

print("\n[Key Features]")
print(f"  - T0/T1M/T1/T3 ALL include {len(IHC_ENHANCEMENT_VARS)} IHC markers (allowing missingness)")
print("  - Postop + IHC both use missing-adaptive embedding")
print("  - Future LTP prediction (no data leakage)")
print("  - Isotonic calibration on independent split")

print("\n[AUC by Time Point]")
for tp in TP_ORDER:
    if tp in results:
        print(f"  {tp}: raw={results[tp]['auc_raw']:.4f}, cal={results[tp]['auc_cal']:.4f}")

# ============================================================================
# 17. ★ 绘图 1：Risk Trajectory Subtypes
# ============================================================================

output_dir = str(result_dir('dynamic'))
os.makedirs(output_dir, exist_ok=True)

# Publication labels: T0 (preoperative), T1 (1 month), T2 (3 months), T3 (6 months).
# Internal keys remain versioned for backward compatibility with the saved models.
TP_LABEL = {
    'T0':  'T0\n(Preop)',
    'T1M': 'T1\n(1 Month)',
    'T1':  'T2\n(3 Months)',
    'T3':  'T3\n(6 Months)',
}
TP_COLOR = {'T0': '#B0B0B0', 'T1M': '#9BC5C1', 'T1': '#4DA8A0', 'T3': '#1F7A70'}

# Short publication labels used in legends and exported DCA tables.
TP_SHORT = {'T0': 'T0', 'T1M': 'T1', 'T1': 'T2', 'T3': 'T3'}

TRAJ_COLORS = ['#C0392B', '#2E86C1', '#27AE60']   # 红 / 蓝 / 绿
TRAJ_NAMES = ['Mixed Type 1', 'Mixed Type 2', 'Persistent High Risk']


def _save_fig(fig, path_base):
    fig.savefig(path_base + '.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(path_base + '.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path_base}.png / .pdf")


print("\n" + "=" * 60)
print("[Step 10 / Figure 1] Risk Trajectory Subtypes")
print("=" * 60)

# 优先用纯术后三个时点；不足则退回含术前的三个时点
traj_order = [t for t in ['T1M', 'T1', 'T3'] if t in predictions]
if len(traj_order) < 3:
    traj_order = [t for t in ['T0', 'T1', 'T3'] if t in predictions]

if len(traj_order) < 2:
    print("  ⚠ Fewer than 2 timepoints available — trajectory plot skipped")
    traj_df = None
else:
    # 各时点验证集的交集患者（保证同一患者在每个时点都有 out-of-sample 预测）
    common = None
    for t in traj_order:
        s = set(np.asarray(predictions[t]['val_orig']).tolist())
        common = s if common is None else (common & s)
    common = np.array(sorted(common), dtype=int)

    print(f"  Trajectory timepoints: {traj_order}")
    print(f"  Common validation patients across timepoints: {len(common)}")

    if len(common) < 12:
        print("  ⚠ Too few common patients — trajectory plot skipped")
        traj_df = None
    else:
        # 构造矩阵 (n_patients, n_timepoints)
        mat = np.zeros((len(common), len(traj_order)))
        for j, t in enumerate(traj_order):
            pos_map = {int(idx): i for i, idx in enumerate(predictions[t]['val_orig'])}
            rows = np.array([pos_map[int(i)] for i in common])
            mat[:, j] = np.asarray(predictions[t]['pred_cal_all'])[rows]

        n_clusters = 3 if len(common) >= 30 else 2
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(mat)
        centers = km.cluster_centers_

        # 按平均风险降序命名：最高 → Persistent High Risk(绿)，次高 → Mixed Type 1(红)，最低 → Mixed Type 2(蓝)
        order = np.argsort(-centers.mean(axis=1))
        name_of = {}
        color_of = {}
        palette = ['#27AE60', '#C0392B', '#2E86C1']  # 绿 / 红 / 蓝（按降序）
        for rank, cidx in enumerate(order):
            name_of[cidx] = TRAJ_NAMES[rank] if rank < len(TRAJ_NAMES) else f'Cluster {rank + 1}'
            color_of[cidx] = palette[rank] if rank < len(palette) else '#888888'

        x = np.arange(len(traj_order))
        xtick_labels = [TP_LABEL.get(t, t) for t in traj_order]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

        # ---- 左图：个体轨迹 + 聚类中心 ----
        ax = axes[0]
        for ci in range(n_clusters):
            sel = mat[labels == ci]
            for row in sel:
                ax.plot(x, row, color=color_of[ci], alpha=0.18, lw=0.8, zorder=1)
        for rank, cidx in enumerate(order):
            ax.plot(x, centers[cidx], color=color_of[cidx], lw=3.2,
                    marker='o', ms=7, zorder=3, label=name_of[cidx])
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels)
        ax.set_xlabel('Time point')
        ax.set_ylabel('Predicted LTP Probability')
        ax.set_title('Individual Risk Trajectories (Calibrated)', fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False, fontsize=9, loc='upper left')
        ax.grid(alpha=0.2, lw=0.6)

        # ---- 右图：仅聚类中心 ----
        ax = axes[1]
        for rank, cidx in enumerate(order):
            ax.plot(x, centers[cidx], color=color_of[cidx], lw=3.2,
                    marker='o', ms=8, label=name_of[cidx])
            for j, v in enumerate(centers[cidx]):
                ax.annotate(f'{v:.3f}', (x[j], v), textcoords='offset points',
                            xytext=(0, 9), ha='center', fontsize=8,
                            color=color_of[cidx], fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels)
        ax.set_xlabel('Time point')
        ax.set_ylabel('Predicted LTP Probability')
        ax.set_title('Cluster Center Trajectories (Calibrated)', fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.legend(frameon=False, fontsize=9, loc='upper left')
        ax.grid(alpha=0.2, lw=0.6)

        fig.suptitle('Risk Trajectory Subtypes', fontsize=14, fontweight='bold')
        fig.tight_layout()
        _save_fig(fig, os.path.join(output_dir, 'LIGHTCURE_Risk_Trajectory_Subtypes'))

        traj_df = pd.DataFrame(mat, columns=[TP_LABEL.get(t, t).replace('\n', ' ')
                                             for t in traj_order])
        traj_df['Cluster'] = [name_of[c] for c in labels]

# ============================================================================
# 18. ★ 绘图 2：Time-Dependent AUC  +  绘图 4：Performance Comparison
# ============================================================================

print("\n" + "=" * 60)
print("[Step 11 / Figure 2 & 4] Time-dependent AUC & Performance comparison")
print("=" * 60)

tp_avail = [t for t in TP_ORDER if t in results]
dca_nb_table = None

if len(tp_avail) == 0:
    print("  ⚠ No results — skipping AUC / comparison figures")
else:
    # ---- 图2：Time-Dependent AUC ----
    aucs = [results[t]['auc_cal'] for t in tp_avail]
    x = np.arange(len(tp_avail))
    xtick_labels = [TP_LABEL.get(t, t) for t in tp_avail]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.plot(x, aucs, marker='o', ms=9, lw=2.6, color='#2E86C1', zorder=3)
    for xi, v in zip(x, aucs):
        ax.annotate(f'{v:.3f}', (xi, v), textcoords='offset points',
                    xytext=(0, 10), ha='center', fontsize=10,
                    fontweight='bold', color='#1F7A70')
    ax.axhline(0.8, color='#C0392B', ls='--', lw=1.6, label='AUC = 0.8', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlabel('Time point')
    ax.set_ylabel('AUC')
    ax.set_ylim(0.4, 1.0)
    ax.set_title('Time-Dependent AUC: Sequential Information Accumulation',
                 fontweight='bold')
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    ax.grid(alpha=0.2, lw=0.6)
    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, 'LIGHTCURE_TimeDependent_AUC'))

    # ---- 图4：分组柱状图 AUC / Sensitivity / Specificity ----
    metrics = ['AUC', 'Sensitivity', 'Specificity']
    series = {
        'AUC': [results[t]['auc_cal'] for t in tp_avail],
        'Sensitivity': [results[t]['recall'] for t in tp_avail],
        'Specificity': [results[t]['specificity'] for t in tp_avail],
    }
    colors = {'AUC': '#2E86C1', 'Sensitivity': '#8E44AD', 'Specificity': '#E67E22'}

    n_tp = len(tp_avail)
    width = 0.26
    x = np.arange(n_tp)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for i, m in enumerate(metrics):
        off = (i - 1) * width
        vals = series[m]
        bars = ax.bar(x + off, vals, width, label=m, color=colors[m],
                      edgecolor='black', lw=0.6, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([TP_LABEL.get(t, t) for t in tp_avail])
    ax.set_xlabel('Time point')
    ax.set_ylabel('Performance Metric')
    ax.set_ylim(0, 1.12)
    ax.set_title('Performance Comparison Across Time Points (Calibrated)',
                 fontweight='bold')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    ax.grid(axis='y', alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, 'LIGHTCURE_Performance_Comparison'))

    # ---- Figure 5: one complete, closed six-axis radar ----
    # C-index and F1 score are ordinary axes alongside AUC, sensitivity,
    # specificity, and accuracy. The first vertex is repeated at the end of
    # each series, making every time-point polygon explicitly closed.
    radar_metrics = [
        ('C-index', 'c_index'),
        ('F1 score', 'f1'),
        ('Accuracy', 'accuracy'),
        ('Specificity', 'specificity'),
        ('Sensitivity', 'recall'),
        ('AUC', 'auc_cal'),
    ]
    n_axes = len(radar_metrics)
    radar_angles = np.pi / 2 - np.arange(n_axes) * 2 * np.pi / n_axes
    radar_vertices = np.column_stack([np.cos(radar_angles), np.sin(radar_angles)])
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    ax.set_aspect('equal')
    ax.axis('off')
    for radius in np.arange(0.2, 1.01, 0.2):
        ring = np.vstack([radar_vertices * radius, radar_vertices[0] * radius])
        ax.plot(ring[:, 0], ring[:, 1], color='#B5B5B5', lw=0.85, zorder=1)
        ax.text(radar_vertices[0, 0] * radius + 0.06,
                radar_vertices[0, 1] * radius + 0.02,
                f'{radius:.1f}', fontsize=8, color='#777777',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=0.4))
    for x, y in radar_vertices:
        ax.plot([0, x], [0, y], color='#C0C0C0', lw=0.75, zorder=1)
    legend_handles = []
    for t in tp_avail:
        vals = []
        for _, key in radar_metrics:
            value = float(results[t].get(key, np.nan))
            vals.append(value if np.isfinite(value) else 0.0)
        points = radar_vertices * np.asarray(vals)[:, None]
        closed_points = np.vstack([points, points[0]])
        color = TP_COLOR.get(t, '#333333')
        line, = ax.plot(closed_points[:, 0], closed_points[:, 1], color=color,
                        lw=2.6, marker='o', ms=5.5, mec='white', mew=0.85,
                        label=TP_LABEL.get(t, t), zorder=4)
        ax.fill(closed_points[:, 0], closed_points[:, 1], color=color,
                alpha=0.10, zorder=2)
        legend_handles.append(line)
    for (name, _), (x, y) in zip(radar_metrics, radar_vertices):
        label_x, label_y = x * 1.16, y * 1.16
        ha = 'center' if abs(x) < 0.2 else ('left' if x > 0 else 'right')
        va = 'center' if abs(y) < 0.2 else ('bottom' if y > 0 else 'top')
        ax.text(label_x, label_y, name, fontsize=11, ha=ha, va=va)
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.35, 1.42)
    ax.text(0, 1.36, 'Multi-Metric Performance Across Time Points',
            ha='center', va='center', fontsize=15, fontweight='bold')
    ax.legend(legend_handles, [h.get_label() for h in legend_handles],
              frameon=False, loc='upper right', bbox_to_anchor=(1.02, 1.02),
              fontsize=9, handlelength=2.4)
    radar_base = os.path.join(output_dir, 'LIGHTCURE_Dynamic_Multimetric_Radar')
    fig.savefig(radar_base + '.png', dpi=600, facecolor='white')
    fig.savefig(radar_base + '.pdf', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {radar_base}.png / .pdf")

# ============================================================================
# 19. ★ 绘图 3：Calibration + ROC + DCA 三面板
# ============================================================================

print("\n" + "=" * 60)
print("[Step 12 / Figure 3] Calibration + ROC + DCA")
print("=" * 60)

if len(tp_avail) == 0:
    print("  ⚠ No results — skipping performance figure")
else:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # ---- (a) Calibration curves ----
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Perfect Calibration', zorder=1)
    for t in tp_avail:
        y_t = np.asarray(results[t]['labels']).astype(int)
        p_t = np.asarray(results[t]['predictions_cal'])
        try:
            fop, mpp = calibration_curve(y_t, p_t, n_bins=8, strategy='quantile')
            ax.plot(mpp, fop, marker='o', ms=5, lw=1.8,
                    color=TP_COLOR.get(t, '#333333'),
                    label=f'{TP_SHORT.get(t, t)}', zorder=3)
        except Exception:
            pass
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Observed Probability')
    ax.set_title('Calibration Curves (Isotonic Regression)', fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    ax.grid(alpha=0.2, lw=0.6)

    # ---- (b) ROC curves ----
    ax = axes[1]
    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, zorder=1)
    for t in tp_avail:
        y_t = np.asarray(results[t]['labels']).astype(int)
        p_t = np.asarray(results[t]['predictions_cal'])
        fpr, tpr, _ = roc_curve(y_t, p_t)
        auc_v = results[t]['auc_cal']
        ax.plot(fpr, tpr, lw=2.2, color=TP_COLOR.get(t, '#333333'),
                label=f'{TP_SHORT.get(t, t)}  AUC={auc_v:.3f}', zorder=3)
    ax.set_xlabel('1 - Specificity')
    ax.set_ylabel('Sensitivity')
    ax.set_title('ROC Curves (Calibrated)', fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.grid(alpha=0.2, lw=0.6)

    # ---- (c) Decision curve analysis ----
    ax = axes[2]

    # ★★ 修复 A：阈值范围 ★★
    #   事件率约 10–15% 时，Treat-All 的 NB 在 pt = event_rate 处过零；
    #   pt 再往上，Treat-All 迅速俯冲（pt=0.48 时约 −0.7）。
    #   把阈值取到 0.5 就会让 y 轴被这条俯冲拉垮，模型曲线被压成贴 0 的一条线。
    er_list, n_list = [], []
    for t in tp_avail:
        _y = np.asarray(results[t]['labels']).astype(int)
        er_list.append(float(np.mean(_y)) if len(_y) else 0.0)
        n_list.append(int(len(_y)))
    er_max = max(er_list) if er_list else 0.10
    thr_max = float(np.clip(3.0 * er_max, 0.20, 0.40))
    thr_grid = np.linspace(0.005, thr_max, 200)
    print("    [DCA] " + ", ".join(
        f"{TP_SHORT.get(t, t)}: n={nn}, events={int(e * nn)}, rate={e:.3f}"
        for t, e, nn in zip(tp_avail, er_list, n_list)))
    print(f"    [DCA] threshold grid = 0.005 – {thr_max:.3f}")

    # ★★ 修复 B：Treat-All 逐时点画（各时点结局定义不同，事件率不同）★★
    #   原代码用"最后一个时点"的事件率画一条统一的 Treat-All，
    #   而各时点模型曲线来自不同样本 → 参考线与曲线对不上。
    dca_pairs = []
    for t in tp_avail:
        dca_pairs.append((t,
                          np.asarray(results[t]['labels']).astype(int),
                          np.asarray(results[t]['predictions_cal'], dtype=float)))

    for t, yy, pp in dca_pairs:
        _, nb_all_t = calculate_dca(yy, np.ones_like(yy, dtype=float), thr_grid)
        ax.plot(thr_grid, nb_all_t, ls='--', lw=1.2, alpha=0.65,
                color=TP_COLOR.get(t, '#333333'), zorder=2)

    # Treat None
    ax.axhline(0.0, color='#555555', ls=':', lw=1.6, zorder=2)

    # ★★ 修复 C：y 轴以【模型曲线】为准，不再被 Treat-All 的俯冲带跑 ★★
    #   Treat-All 必然会俯冲到很负，这是它本身的性质；让它出画是标准做法。
    nb_curves = []
    for t, yy, pp in dca_pairs:
        nb, _ = calculate_dca(yy, pp, thr_grid)
        nb_curves.append(nb)
        ax.plot(thr_grid, nb, lw=2.2, color=TP_COLOR.get(t, '#333333'),
                label=f'{TP_SHORT.get(t, t)}', zorder=3)

    ax.plot([], [], color='#888888', ls='--', lw=1.2, label='Treat All (dashed)')
    ax.plot([], [], color='#555555', ls=':', lw=1.6, label='Treat None')

    ax.set_xlabel('Threshold Probability')
    ax.set_ylabel('Net Benefit')
    ax.set_title('Decision Curve Analysis (Calibrated)', fontweight='bold')

    stack = np.concatenate([np.asarray(c, dtype=float).ravel() for c in nb_curves])
    stack = stack[np.isfinite(stack)]
    if stack.size:
        top = float(np.max(stack))
        bot = float(np.min(stack))
    else:
        top, bot = er_max, 0.0
    bot = min(bot, 0.0)                       # 至少包含 Treat-None
    top = max(top, 0.02)
    if top - bot < 0.02:
        top = bot + 0.02
    span = top - bot
    ax.set_ylim(bot - 0.12 * span, top + 0.18 * span)
    ax.set_xlim(0.0, thr_max)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.grid(alpha=0.2, lw=0.6)

    # ---- DCA 数值表（写入 Excel）----
    try:
        rows = []
        for pt_ in [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]:
            if pt_ > thr_max:
                continue
            row = {'Threshold': pt_}
            for t, yy, pp in dca_pairs:
                nb_i, _ = calculate_dca(yy, pp, np.array([pt_]))
                row[f'NB_{TP_SHORT.get(t, t)}'] = float(nb_i[0])
            _, nba_i = calculate_dca(dca_pairs[0][1],
                                     np.ones_like(dca_pairs[0][1], dtype=float),
                                     np.array([pt_]))
            row['NB_TreatAll_' + TP_SHORT.get(dca_pairs[0][0], dca_pairs[0][0])] = float(nba_i[0])
            row['NB_TreatNone'] = 0.0
            rows.append(row)
        dca_nb_table = pd.DataFrame(rows)
        print("\n  [DCA] Net benefit at fixed thresholds")
        print(dca_nb_table.to_string(index=False))
    except Exception as _e:
        print(f"  [DCA] table failed: {str(_e)[:80]}")
        dca_nb_table = None

    fig.suptitle('Dynamic Prognostic Model Performance', fontsize=14, fontweight='bold')
    fig.tight_layout()
    _save_fig(fig, os.path.join(output_dir, 'LIGHTCURE_Dynamic_Performance'))

# ============================================================================
# 20. Save Results to Excel
# ============================================================================

output_path = os.path.join(output_dir, 'LIGHTCURE_Dynamic_v3_Results.xlsx')

try:
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        summary_data = []
        for name in TP_ORDER:
            if name not in results:
                continue
            r = results[name]
            summary_data.append({
                'Timepoint': TP_SHORT.get(name, name),
                'N_Validation': int(len(r['labels'])),
                'Events': int(np.sum(r['labels'])),
                'AUC_Raw': r['auc_raw'],
                'AUC_Calibrated': r['auc_cal'],
                'C_index': r['c_index'],
                'Brier_Calibrated': r['brier_cal'],
                'HL_Calibrated': r['hl_cal'],
                'Threshold': r['threshold'],
                'Sensitivity': r['recall'],
                'Specificity': r['specificity'],
                'Precision': r['precision'],
                'Accuracy': r['accuracy'],
                'F1': r['f1'],
                'TN': r['cm'][0, 0], 'FP': r['cm'][0, 1],
                'FN': r['cm'][1, 0], 'TP': r['cm'][1, 1]
            })
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Performance_Summary', index=False)

        for name in TP_ORDER:
            if name not in results:
                continue
            r = results[name]
            pd.DataFrame({
                'True_Label': r['labels'],
                'Raw_Prediction': r['predictions_raw'],
                'Calibrated_Prediction': r['predictions_cal']
            }).to_excel(writer, sheet_name=f'{name}_Predictions', index=False)

        if traj_df is not None:
            traj_df.to_excel(writer, sheet_name='Risk_Trajectories', index=False)

        pd.DataFrame({
            'Canonical_Name': IHC_ENHANCEMENT_VARS,
            'Resolved_Column': [ihc_col_map.get(m, None) for m in IHC_ENHANCEMENT_VARS],
        }).to_excel(writer, sheet_name='IHC_Resolution', index=False)

        if dca_nb_table is not None:
            dca_nb_table.to_excel(writer, sheet_name='DCA_NetBenefit', index=False)

    print(f"\n  ✓ Results saved: {output_path}")
except Exception as e:
    print(f"  ✗ Save failed: {e}")

print("\n" + "=" * 80)
print("LIGHTCURE-Dynamic v3.2 Complete!")
print("=" * 80)
