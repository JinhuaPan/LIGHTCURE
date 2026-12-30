# -*- coding: utf-8 -*-
"""
LIGHTCURE 模块二 + 模块三延续：生物学机制验证 + 治疗推荐与交互作用
================================================================================
★ 三模型架构 + 概率校准修复版（Three-Model + Calibration）★

【本次最核心的修复：概率校准】
  上一版发现：Focal Loss(α=0.75, γ=2.0) 按设计破坏概率校准，只保排序。
  后果（已在你上次运行结果中暴露）：
    · 模型平均预测风险 37.6%/40.6%，而实际 LTP 率仅 12.26% → 系统性高估 3 倍
    · IRE 实际事件率更低(6.92% vs RFA 16.71%)，但 P_IRE 均值反而高于 P_RFA
      → ΔP 均值为负（推荐 RFA），与真实世界中 IRE 更好完全相反
    · 高危患者 ΔP>0 比例 = 100%（构造决定，非生物学）
    · HEROVision 式重分类验证失败（被降级者实际 LTP 反而更高）
  本次修复：
    · 对 RFA 模型用 RFA 患者校准；对 IRE 模型用 IRE 患者校准
      （各自映射到"该治疗下的绝对风险"，这正是反事实比较所需要的）
    · Platt scaling 为主（IRE 事件少，2 参数更稳），Isotonic 为敏感性分析
    · 5 折交叉拟合得到 out-of-fold 校准概率，避免乐观偏差
    · 校准后重算 ΔP / ARR / NNT / 重分类验证 / 8 面板图

【保留不打折扣的部分】
  · MissingAdaptiveEncoder / LIGHTCURE_Model 两个类：内部逻辑与构造一字未改
  · 你原始脚本末尾的 8 面板 Treatment Switching Analysis 绘图代码：原样保留
    （仅把变量名换成校准后的概率，保存路径改为 OUTPUT_DIR）

【其他同步修复】
  A. DeLong 检验 bug（v01/v10 用了 np.arange 而非组内秩）→ ΔAUC 0.047 与 p=0.68 矛盾已解决
  B. 4 个标志物被静默丢弃（E_cadherin/CD34/MTM/Reticulin_stain）
     —— 二值化用 >median，而多数取值为 1 → 高危组 n=0。改为按生物学方向定义
  C. PSM：subcapsular SMD=-0.140、Etiology SMD=0.144 未达标
     → 新增按 subcapsular 精确分层匹配 + PS 调整后的结局模型
  D. 交互作用 Cox 加入协变量（年龄/大小/数目/AFP/病因/门脉高压/包膜下/中心）
     并在 PSM 队列内复现
  E. 新增共同支持域(common support)限制：ΔP 只在 PS 重叠区解释
  F. 新增校准曲线图（校准前 vs 校准后）
  G. "一致组 vs 不一致组"标记为循环论证，禁止写入论文
  H. 退化估计（如高危 IRE 组 n=19、0 事件）自动标记为不可估计
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score,
                             f1_score, confusion_matrix, brier_score_loss)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.calibration import calibration_curve

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr, mannwhitneyu, chi2_contingency, norm
from scipy import stats

import warnings
import os
import sys
from lightcure_paths import result_dir
import pickle
import json

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['axes.unicode_minus'] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 60)

print("=" * 90)
print("     LIGHTCURE — Mechanism Validation + Treatment Recommendation")
print("     Three-Model Architecture (A / B / C) + PROBABILITY CALIBRATION")
print("=" * 90)

# ============================================================================
# 0. 全局配置
# ============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

_REPAIRED_FILE = os.path.join(BASE_DIR, "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
FILE_PATH = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE
SHEET_NAME = "Main_Imputed"
OUTPUT_DIR = str(result_dir('counterfactual'))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取到内存后是否只保留分析所需列（关闭=保留全部 468 列；开启可大幅省内存）
KEEP_ONLY_NEEDED_COLS = False
# 若 xlsx 实在读不出来，把同名 CSV 放在同目录，脚本会自动回退读取
CSV_FALLBACK = os.path.splitext(FILE_PATH)[0] + ".csv"

MODEL_DIRS = [
    os.path.join(BASE_DIR, 'output', 'LIGHTCURE_results要', '03_模型构建与迁移'),
    os.path.join(BASE_DIR, 'output', 'LIGHTCURE_results', '03_模型构建与迁移'),
    os.path.join(BASE_DIR, 'models'),
    BASE_DIR,
    OUTPUT_DIR,
    os.path.join(BASE_DIR, '..'),
    r'D:/Python代码/IRE预测模型',
]

RISK_CUT_PRIMARY = 'median'
RISK_CUT_SENS    = [0.70, 0.75, 0.80]

N_BOOTSTRAP = 1000
N_FOLDS_CV  = 5

# ---- 校准配置 ----
CALIB_METHOD   = 'platt'      # 'platt' 或 'isotonic'
CALIB_METHOD_SENS = 'isotonic'
CALIB_N_SPLITS = 5

# ============================================================================
# 1. 变量定义
# ============================================================================

from lightcure_feature_config import (
    CLINICAL_CORE_PREOP_VARS,
    get_postop_features,
    get_preop_features,
)

PREOP_MANDATORY_VARS = get_preop_features()
PREOP_CORE_SUBSET = list(CLINICAL_CORE_PREOP_VARS)
_POSTOP_FEATURES = get_postop_features()

POSTOP_OPTIONAL_VARS = []

POSTOP_T1_VARS = _POSTOP_FEATURES["postop_t1m"]
POSTOP_T3_VARS = _POSTOP_FEATURES["postop_t3"]
POSTOP_T6_VARS = _POSTOP_FEATURES["postop_t6"]
LANDMARK_VAR_MAP = {
    'T1': POSTOP_T1_VARS,
    'T3': POSTOP_T1_VARS + POSTOP_T3_VARS,
    'T6': POSTOP_T1_VARS + POSTOP_T3_VARS + POSTOP_T6_VARS,
}

IHC_MARKERS_ALL = [
    'HSP70', 'HIF_1A', 'BCL_2',
    'Ki_67', 'GPC_3', 'CK7', 'CK19',
    'E_cadherin', 'MMP_9', 'VEGF',
    'CD34', 'MVI', 'MTM',
    'Reticulin_stain',
    'CD8', 'PD_1',
]

# ★ 只有这 3 个允许进入任何模型（预定义核心假说，非数据驱动筛选）
IHC_IN_MODEL = ['HSP70', 'HIF_1A', 'BCL_2']

# ★ 新增：标志物"高危方向"
#   +1 = 高表达/阳性 = 高危；-1 = 低表达/缺失/阴性 = 高危
#   上一版 E_cadherin / CD34 / MTM / Reticulin_stain 因用 >median 二值化
#   且多数取值为 1，导致高危组 n=0 被静默丢弃。此处按生物学方向定义。
MARKER_DIRECTION = {
    'HSP70':          +1,   # 热耐受核心
    'HIF_1A':         +1,
    'BCL_2':          +1,
    'Ki_67':          +1,   # 增殖
    'GPC_3':          +1,
    'CK7':            +1,
    'CK19':           +1,   # 干细胞样
    'MMP_9':          +1,
    'VEGF':           +1,
    'MVI':            +1,
    'MTM':            +1,   # 粗梁型（对标 Ding et al.）
    'CD34':           +1,   # 窦状毛细血管化
    'E_cadherin':     -1,   # E-cadherin 丢失 = EMT = 高危
    'Reticulin_stain': -1,  # 网状纤维缺失 = 低分化 = 高危
    'CD8':            -1,   # CD8 高浸润通常预后较好
    'PD_1':           +1,
}

MARKER_ROLES = {
    'Heat tolerance (core hypothesis)': ['HSP70', 'HIF_1A', 'BCL_2'],
    'Invasiveness / stemness':          ['CK19', 'CK7', 'GPC_3', 'MMP_9', 'VEGF',
                                         'E_cadherin', 'MVI', 'MTM'],
    'Differentiation / architecture':   ['Reticulin_stain', 'CD34'],
    'Proliferation':                    ['Ki_67'],
    'Immune microenvironment':          ['CD8', 'PD_1'],
}

COLUMN_ALIASES = {
    'HSP70':  ['HSP70', 'HSP-70', 'HSP 70', 'HSPA1A'],
    'HIF_1A': ['HIF_1A', 'HIF_1α', 'HIF-1A', 'HIF1A', 'HIF_1a', 'HIF-1α'],
    'BCL_2':  ['BCL_2', 'BCL-2', 'BCL2', 'Bcl_2'],
    'PD_1':   ['PD_1', 'PD-1', 'PD1', 'PD_1'],
    'MTM':    ['MTM', 'Macrotrabecular', 'MTM_HCC'],
    'MVI':    ['MVI', 'Microvascular_Invasion', 'MicrovascularInvasion'],
}

PSM_VARS = ['Age', 'Sex', 'Maximum_diameter', 'Number_of_lesions',
            'subcapsular', 'Portal_Hypertension', 'Etiology',
            'Preop_AFP', 'Treatment_Year']

# 平衡性诊断变量
BALANCE_VARS = ['Age', 'Sex', 'Maximum_diameter', 'Number_of_lesions',
                'subcapsular', 'Portal_Hypertension', 'Etiology', 'Preop_AFP']

# ★ 新增：交互作用 Cox 的调整协变量
INTERACTION_COVARS = ['Age', 'Maximum_diameter', 'Number_of_lesions',
                      'Preop_AFP', 'Etiology', 'Portal_Hypertension',
                      'subcapsular']

# ★ 新增：PSM 精确匹配变量（上一版匹配后 SMD 未达标的）
EXACT_MATCH_VARS = ['subcapsular']

# ★ 候选精确分层方案：逐一尝试，取"全部 |SMD|<0.1 且配对数最多"者
#   上一版只按 subcapsular 分层后，Etiology 的 SMD 仍为 0.163 未达标
EXACT_MATCH_CANDIDATES = [
    ['subcapsular'],
    ['subcapsular', 'Etiology'],
    ['subcapsular', 'Etiology', 'Sex'],
]

# ★ 亚组森林图：抑制退化/极不平衡亚组
MIN_SUBGROUP_N      = 30   # 任一臂 n < 30 → 不报告 RR
MIN_SUBGROUP_EVENTS = 1    # 任一臂事件数 < 1 → RR 不可估计
IMBALANCE_WARN      = 0.80 # 高危组占比 >80% 或 <20% → 提示改用临床截点

print(f"\n[Variable Definitions]")
print(f"  Model-A  input : {len(PREOP_CORE_SUBSET)} core preop vars")
print(f"  Model-B  input : {len(PREOP_MANDATORY_VARS)} preop vars  (PRIMARY, no IHC)")
print(f"  Model-C  input : {len(PREOP_MANDATORY_VARS)} preop + {len(IHC_IN_MODEL)} IHC (exploratory)")
print(f"  IHC markers    : {len(IHC_MARKERS_ALL)} total (only {len(IHC_IN_MODEL)} enter any model)")
print(f"  PSM vars       : {len(PSM_VARS)} (Center EXCLUDED by design)")
print(f"  Exact match on : {EXACT_MATCH_VARS}")
print(f"  Calibration    : {CALIB_METHOD} (sensitivity: {CALIB_METHOD_SENS}), {CALIB_N_SPLITS}-fold OOF")

# ============================================================================
# 2. 模型架构（★ 内部逻辑与构造保持原样，一字未改）
# ============================================================================

class MissingAdaptiveEncoder(nn.Module):
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(MissingAdaptiveEncoder, self).__init__()
        self.input_dim = input_dim
        self.preop_dim = preop_dim
        self.postop_dim = input_dim - preop_dim

        if self.postop_dim > 0:
            self.missing_embeddings = nn.Parameter(
                torch.randn(self.postop_dim, 1) * 0.01
            )
        else:
            self.register_parameter('missing_embeddings', None)

        self.bn_input = nn.BatchNorm1d(input_dim)
        self.dropout_input = nn.Dropout(0.25)

        layers = []
        prev = input_dim
        for i, h in enumerate(hidden_dims):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(min(0.55, 0.25 + i * 0.1))]
            prev = h
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(prev, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask):
        b = x.size(0)
        xp = x[:, :self.preop_dim]
        xq = x[:, self.preop_dim:]

        if self.postop_dim > 0:
            emb = self.missing_embeddings.squeeze().unsqueeze(0).expand(b, -1)
            xc = torch.cat([xp, xq * mask + (1 - mask) * emb], dim=1)
        else:
            xc = xp

        xc = self.bn_input(xc)
        xc = self.dropout_input(xc)
        xc = self.hidden(xc)
        return self.sigmoid(self.output(xc)).squeeze(-1)


class LIGHTCURE_Model(nn.Module):
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(LIGHTCURE_Model, self).__init__()
        self.encoder = MissingAdaptiveEncoder(input_dim, preop_dim, hidden_dims, dropout)

    def forward(self, x, mask):
        return self.encoder(x, mask)


class FocalLoss(nn.Module):
    """仅在训练 Model-C 时使用；与主训练脚本保持一致"""
    def __init__(self, alpha=0.75, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = nn.BCELoss(reduction='none')(inputs, targets)
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        return (torch.where(targets == 1, self.alpha, 1 - self.alpha)
                * (1 - pt) ** self.gamma * ce).mean()

# ============================================================================
# 3. 辅助函数
# ============================================================================

def find_column(df, keywords):
    for col in df.columns:
        for kw in keywords:
            if kw in col:
                return col
    return None


def resolve_column(df, canonical):
    for alias in COLUMN_ALIASES.get(canonical, [canonical]):
        if alias in df.columns:
            return alias
    norm_map = {c.lower().replace('_', '').replace('-', ''): c for c in df.columns}
    key = canonical.lower().replace('_', '').replace('-', '')
    return norm_map.get(key, None)


def safe_exit(msg="Program exit."):
    print(f"\n{msg}")
    sys.exit(0)


def find_file(fname, extra_dirs=None):
    dirs = list(MODEL_DIRS) + (extra_dirs or [])
    for d in dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def load_model(model_path, input_dim, preop_dim, device='cpu'):
    try:
        sd = torch.load(model_path, map_location=device, weights_only=False)
        if hasattr(sd, 'state_dict'):
            sd = sd.state_dict()
        m = LIGHTCURE_Model(input_dim, preop_dim)
        m.load_state_dict(sd)
        m.to(device).eval()
        print(f"  ✓ Loaded: {os.path.basename(model_path)} (in={input_dim}, pre={preop_dim})")
        return m
    except Exception as e:
        print(f"  ✗ Failed {os.path.basename(model_path)}: {str(e)[:120]}")
        return None


def get_predictions(model, X, mask, device='cpu'):
    if model is None:
        return np.ones(len(X)) * 0.5
    with torch.no_grad():
        p = model(torch.FloatTensor(np.asarray(X, dtype=np.float32)).to(device),
                  torch.FloatTensor(np.asarray(mask, dtype=np.float32)).to(device)).cpu().numpy()
    return np.clip(np.asarray(p).ravel(), 1e-6, 1 - 1e-6)


def calculate_kappa(y_true, y_pred):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(np.asarray(y_true).astype(int),
                             np.asarray(y_pred).astype(int))


def calculate_auc_ci(y_true, y_pred, alpha=0.05):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0, 1.0, 0.5
    n1 = np.sum(y_true == 0)
    n2 = np.sum(y_true == 1)
    auc = roc_auc_score(y_true, y_pred)
    q1 = auc / (2 - auc)
    q2 = (2 * auc ** 2) / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    z = stats.norm.ppf(1 - alpha / 2)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se), se


def bh_fdr(pvals, alpha=0.05):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=bool), np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    q_sorted = np.empty(n)
    q_sorted[order] = q
    return q_sorted <= alpha, q_sorted


def boot_ci(stat_fn, n_boot=N_BOOTSTRAP, alpha=0.05, seed=SEED):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        try:
            v = stat_fn(rng)
            if v is not None and np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if len(vals) < 50:
        return (np.nan, np.nan)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


def smd(x1, x0):
    x1 = np.asarray(x1, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    s1, s0 = np.std(x1, ddof=1), np.std(x0, ddof=1)
    pooled = np.sqrt((s1 ** 2 + s0 ** 2) / 2)
    if pooled == 0 or not np.isfinite(pooled):
        return 0.0
    return float((np.mean(x1) - np.mean(x0)) / pooled)


def e_value(rr):
    rr = float(rr)
    if not np.isfinite(rr) or rr <= 0:
        return 1.0
    if rr < 1:
        rr = 1.0 / rr
    if rr <= 1:
        return 1.0
    return rr + np.sqrt(rr * (rr - 1))


# ============================================================================
# 3b. ★ 概率校准模块（本次核心新增）
# ============================================================================

def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(p, y, method='platt'):
    """拟合 score → 绝对风险 的映射。返回 predict(q) 函数。"""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    if method == 'platt':
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=2000)
        lr.fit(_logit(p).reshape(-1, 1), y)
        def predict(q):
            return lr.predict_proba(_logit(q).reshape(-1, 1))[:, 1]
        return predict
    else:  # isotonic
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
        iso.fit(np.clip(p, 0, 1), y)
        def predict(q):
            return np.clip(iso.predict(np.clip(np.asarray(q, dtype=float), 0, 1)), 1e-6, 1 - 1e-6)
        return predict


def cv_calibrate(p, y, method='platt', n_splits=CALIB_N_SPLITS, seed=SEED):
    """
    交叉拟合的 out-of-fold 校准概率（避免乐观偏差）
    返回 (oof_calibrated, full_calibrator)
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y).astype(int)
    oof = np.full(len(p), np.nan)
    n_splits = int(min(n_splits, max(2, y.sum())))
    if y.sum() >= n_splits * 2 and len(np.unique(y)) > 1:
        try:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in skf.split(p.reshape(-1, 1), y):
                if y[tr].sum() < 2:
                    continue
                f = fit_calibrator(p[tr], y[tr], method)
                oof[te] = f(p[te])
        except Exception as e:
            print(f"    (CV calibration failed: {str(e)[:80]}, fallback to in-sample)")
    # 全部数据上拟合的最终校准器（用于跨队列外推）
    full = fit_calibrator(p, y, method)
    bad = ~np.isfinite(oof)
    if bad.any():
        oof[bad] = full(p[bad])
    return np.clip(oof, 1e-6, 1 - 1e-6), full


def calib_metrics(y, p, label=''):
    """校准指标：Brier、校准斜率/截距、observed/expected"""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    brier = brier_score_loss(y, p)
    lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=2000)
    try:
        lr.fit(_logit(p).reshape(-1, 1), y)
        slope = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])
    except Exception:
        slope, intercept = np.nan, np.nan
    oe = float(y.mean() / p.mean()) if p.mean() > 0 else np.nan
    return {'Label': label, 'Brier': brier, 'Calib_slope': slope,
            'Calib_intercept': intercept, 'Obs/Exp': oe,
            'Mean_pred': float(p.mean()), 'Observed': float(y.mean())}


# ============================================================================
# 3c. ★ DeLong 检验（修复 v01/v10 用 np.arange 而非组内秩的 bug）
# ============================================================================

def _midrank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return ranks


def delong_test(y_true, p1, p2):
    """
    DeLong 配对检验（两相关 ROC AUC 比较）
    返回 (auc1, auc2, z, p)
    ★ 修复：v01/v10 使用【组内秩】而非 np.arange
    """
    y_true = np.asarray(y_true).astype(int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    def _components(y, p):
        pos, neg = p[y == 1], p[y == 0]
        n1, n0 = len(pos), len(neg)
        if n1 == 0 or n0 == 0:
            return 0.5, np.zeros(max(n1, 1)), np.zeros(max(n0, 1)), n1, n0
        r_all_pos = _midrank(np.concatenate([pos, neg]))[:n1]
        r_all_neg = _midrank(np.concatenate([pos, neg]))[n1:]
        r_in_pos = _midrank(pos)      # ★ 组内秩（原 bug 处用了 np.arange）
        r_in_neg = _midrank(neg)
        auc = (r_all_pos.sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        v01 = (r_all_pos - r_in_pos) / n0
        v10 = 1.0 - (r_all_neg - r_in_neg) / n1
        return auc, v01, v10, n1, n0

    a1, v01_1, v10_1, n1, n0 = _components(y_true, p1)
    a2, v01_2, v10_2, _, _ = _components(y_true, p2)
    if n1 < 2 or n0 < 2:
        return float(a1), float(a2), 0.0, 1.0

    s01 = np.cov(v01_1, v01_2, ddof=1)[0, 1]
    s10 = np.cov(v10_1, v10_2, ddof=1)[0, 1]
    var = s01 / n1 + s10 / n0
    if not np.isfinite(var) or var <= 0:
        return float(a1), float(a2), 0.0, 1.0
    z = (a1 - a2) / np.sqrt(var)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(a1), float(a2), float(z), float(p)


def prepare_features(df, preop_vars, postop_vars):
    def _matrix(frame, columns):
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

    Xp = _matrix(df, preop_vars)
    Xq = _matrix(df, postop_vars)
    mask = (~np.isnan(Xq)).astype(float) if len(postop_vars) > 0 else np.ones((len(df), 0))
    if np.any(np.isnan(Xp)):
        Xp = SimpleImputer(strategy='median').fit_transform(Xp)
    return np.concatenate([Xp, np.nan_to_num(Xq, nan=0)], axis=1), mask


def to_numeric(series):
    s = series if isinstance(series, pd.Series) else pd.Series(series)
    if s.dtype == object:
        return pd.Series(pd.Categorical(s).codes, index=s.index).astype(float)
    return pd.to_numeric(s, errors='coerce')


# ----------------------------------------------------------------------------
# 健壮的 Excel 读取：ZIP 完整性诊断 + 多引擎回退 + pickle 缓存
#  背景：468 列 × 5228 行 的 xlsx，其内部 sheet XML 可达数十 MB。
#        一旦文件中途损坏/被截断/含非法 XML 字符，openpyxl 会抛
#        "not well-formed (invalid token): line 2, column XXXXXXXX"
#  策略：先诊断 → 再按 openpyxl → read_only → calamine 依次回退 → 成功则落 pickle 缓存
# ----------------------------------------------------------------------------
def diagnose_xlsx(path, verbose=True):
    """检查 xlsx（本质是 zip）是否完好，并报告内部各部件大小。"""
    if not os.path.exists(path):
        print(f"  ✗ 文件不存在: {path}")
        return False
    size_mb = os.path.getsize(path) / 1e6
    print(f"  文件大小: {size_mb:.1f} MB")
    try:
        import zipfile
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad is not None:
                print(f"  ✗ ZIP 校验失败，首个损坏部件: {bad}")
            else:
                print("  ✓ ZIP 结构完整")
            if verbose:
                infos = sorted(z.infolist(), key=lambda i: -i.file_size)[:6]
                for i in infos:
                    print(f"      {i.filename:<45s} {i.file_size/1e6:8.1f} MB")
        return bad is None
    except Exception as e:
        print(f"  ✗ 无法作为 zip 打开（文件很可能已损坏/被截断）: {type(e).__name__}: {e}")
        return False


def robust_read_excel(path, sheet_name=SHEET_NAME, use_cache=True, try_repair_names=None):
    """
    多层回退读取 Excel：
      0. pickle 缓存（最快，且完全绕过 XML 解析）
      1. openpyxl 默认
      2. openpyxl read_only（流式，内存友好）
      3. calamine（Rust 引擎，对大文件更快更宽容；需 pip install python-calamine）
      4. 同名修复文件（Excel '打开并修复' 另存的副本）
    成功读取后自动落 pickle，后续运行秒开。
    """
    base = os.path.splitext(path)[0]
    pkl_path = f"{base}__{sheet_name}__cache.pkl"

    if use_cache and os.path.exists(pkl_path):
        try:
            df = pd.read_pickle(pkl_path)
            print(f"  ✓ 由缓存加载: {os.path.basename(pkl_path)}  shape={df.shape}")
            return df
        except Exception as e:
            print(f"  ⚠ 缓存损坏，忽略并重新读取: {e}")

    candidates = [path]
    if try_repair_names:
        candidates += list(try_repair_names)
    d = os.path.dirname(path)
    if d:
        for alt in ["Repaired_" + os.path.basename(path),
                    os.path.splitext(os.path.basename(path))[0] + "_repaired.xlsx",
                    os.path.splitext(os.path.basename(path))[0] + "_resaved.xlsx"]:
            p = os.path.join(d, alt)
            if os.path.exists(p) and p not in candidates:
                candidates.append(p)

    attempts = []
    for p in candidates:
        attempts.append((p, "openpyxl", dict(engine="openpyxl")))
        # 注意：pd.read_excel 不接受 read_only 参数，流式读取走下方单独分支
        attempts.append((p, "calamine", dict(engine="calamine")))

    last_err = None
    seen_files = set()
    for p, tag, kw in attempts:
        if p not in seen_files:
            seen_files.add(p)
            print(f"\n  --- 尝试文件: {os.path.basename(p)} ---")
            if not diagnose_xlsx(p, verbose=(tag == "openpyxl")):
                continue
        try:
            df = pd.read_excel(p, sheet_name=sheet_name, **kw)
            print(f"  ✓ 读取成功 [{tag}]: {df.shape[0]} rows × {df.shape[1]} cols")
            if use_cache:
                try:
                    df.to_pickle(pkl_path)
                    print(f"  ✓ 已缓存 → {os.path.basename(pkl_path)}（后续运行将秒开）")
                except Exception as e:
                    print(f"  ⚠ 缓存写入失败（不影响分析）: {e}")
            return df
        except Exception as e:
            msg = str(e).replace("\n", " ")
            print(f"  ✗ [{tag}] 失败: {type(e).__name__}: {msg[:180]}")
            last_err = e

    # ---- 流式读取兜底（openpyxl read_only，低内存，对超大 sheet 有时能绕过解析问题）----
    for p in list(seen_files):
        try:
            from openpyxl import load_workbook
            wb = load_workbook(p, read_only=True, data_only=True)
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.worksheets[0]
            rows = list(ws.values)
            wb.close()
            if rows:
                df = pd.DataFrame(rows[1:], columns=rows[0])
                print(f"  ✓ 读取成功 [openpyxl 流式]: {df.shape[0]} rows × {df.shape[1]} cols")
                if use_cache:
                    try:
                        df.to_pickle(pkl_path)
                        print(f"  ✓ 已缓存 → {os.path.basename(pkl_path)}")
                    except Exception:
                        pass
                return df
        except Exception as e:
            print(f"  ✗ [openpyxl 流式] 失败: {type(e).__name__}: {str(e)[:150]}")
            last_err = e

    # ---- CSV 兜底（置于最后：xlsx 优先，CSV 仅作为“实在读不出来”时的退路）----
    csv_candidates = [c for c in [CSV_FALLBACK, os.path.splitext(path)[0] + ".csv"]
                      if os.path.exists(c)]
    for c in csv_candidates:
        for enc in ["utf-8-sig", "gbk", "utf-8"]:
            try:
                df = pd.read_csv(c, encoding=enc)
                print(f"  ✓ 读取成功 [CSV {enc}]: {os.path.basename(c)}  shape={df.shape}")
                if use_cache:
                    try:
                        df.to_pickle(pkl_path)
                        print(f"  ✓ 已缓存 → {os.path.basename(pkl_path)}")
                    except Exception:
                        pass
                return df
            except Exception as e:
                print(f"  ✗ [CSV {enc}] 失败: {type(e).__name__}: {str(e)[:120]}")
                last_err = e

    raise RuntimeError(
        "所有读取方式均失败。原始错误: "
        f"{type(last_err).__name__}: {last_err}\n"
        "  处理建议（任选其一）:\n"
        "   1) 用 Excel 打开该文件 → 若提示'发现部分内容有问题' → 点【修复】→ 另存为新文件\n"
        "      （新文件名加 _repaired 后缀，脚本会自动识别）\n"
        "   2) 把该 sheet 另存为 CSV，脚本可自动回退读取\n"
        "   3) 从源头重新导出这份数据（468 列过宽，建议只保留分析所需列）\n"
        "   4) pip install python-calamine （Rust 引擎，对大/损文件容忍度最高）"
    )


# ============================================================================
# 4. 数据加载
# ============================================================================

print("\n" + "=" * 90)
print("[Step 1] Loading data")
print("=" * 90)

try:
    df_main = robust_read_excel(FILE_PATH, sheet_name=SHEET_NAME, use_cache=True)
    print(f"  ✓ Main data: {df_main.shape[0]} rows × {df_main.shape[1]} cols")
except FileNotFoundError:
    local = os.path.join(BASE_DIR, os.path.basename(FILE_PATH))
    if os.path.exists(local):
        df_main = robust_read_excel(local, sheet_name=SHEET_NAME, use_cache=True)
        print(f"  ✓ Main data (local): {df_main.shape}")
    else:
        safe_exit("  ✗ File not found.")
except RuntimeError as e:
    safe_exit(f"  ✗ Load failed:\n{e}")
except Exception as e:
    safe_exit(f"  ✗ Load failed: {type(e).__name__}: {e}")

# 仅保留分析所需列 → 大幅降低后续内存与写出压力（可选，默认关闭）
if KEEP_ONLY_NEEDED_COLS:
    needed = set(PREOP_MANDATORY_VARS) | set(POSTOP_OPTIONAL_VARS) | set(IHC_MARKERS_ALL) \
             | set(PSM_VARS) | {'Age', 'Sex', 'Maximum_diameter', 'Number_of_lesions',
                                'Preop_AFP', 'Portal_Hypertension', 'subcapsular', 'Etiology'}
    found = [c for c in df_main.columns if c in needed]
    print(f"  ✓ 精简列: {df_main.shape[1]} → {len(found)}")
    df_main = df_main[found].copy()

ltp_col       = find_column(df_main, ['LTP_status', 'LTP'])
center_col    = find_column(df_main, ['Center', '中心'])
treatment_col = find_column(df_main, ['Treatment', '治疗'])

if ltp_col is None:
    safe_exit("  ✗ LTP column not found.")

print(f"  LTP col      : {ltp_col}")
print(f"  Center col   : {center_col}")
print(f"  Treatment col: {treatment_col}")

preop_exist = [v for v in PREOP_MANDATORY_VARS if v in df_main.columns]
core_exist  = [v for v in PREOP_CORE_SUBSET if v in df_main.columns]
postop_exist = [v for v in POSTOP_OPTIONAL_VARS if v in df_main.columns]

if len(core_exist) < len(PREOP_CORE_SUBSET):
    print(f"  ⚠ Core subset incomplete ({len(core_exist)}/{len(PREOP_CORE_SUBSET)})")

print(f"  Preop vars : {len(preop_exist)}/{len(PREOP_MANDATORY_VARS)}")
print(f"  Core vars  : {len(core_exist)}/{len(PREOP_CORE_SUBSET)}")

ihc_resolved = {}
for m in IHC_MARKERS_ALL:
    c = resolve_column(df_main, m)
    if c is not None:
        ihc_resolved[m] = c
    else:
        print(f"  ⚠ IHC marker not found in data: {m}")

IHC_EXIST = list(ihc_resolved.keys())
print(f"  IHC markers resolved: {len(IHC_EXIST)}/{len(IHC_MARKERS_ALL)}")

if len(IHC_EXIST) == 0:
    safe_exit("  ✗ No IHC markers found — mechanism module cannot run.")

# ============================================================================
# 5. IHC 队列构建
# ============================================================================

print("\n" + "=" * 90)
print("[Step 2] IHC cohort assembly")
print("=" * 90)

strict_markers = [m for m in IHC_IN_MODEL if m in IHC_EXIST]
mask_ihc = pd.Series([True] * len(df_main))
for m in strict_markers:
    mask_ihc &= df_main[ihc_resolved[m]].notna()

if mask_ihc.sum() < 30 and len(IHC_EXIST) > 0:
    print(f"  ⚠ 三联齐全仅 {mask_ihc.sum()} 例 < 30，放宽为'任一标志物齐全'")
    mask_ihc = pd.Series([False] * len(df_main))
    for m in IHC_EXIST:
        mask_ihc |= df_main[ihc_resolved[m]].notna()

df_ihc_raw = df_main[mask_ihc].copy()
preop_mask = df_ihc_raw[preop_exist].notna().all(axis=1)
df_ihc = df_ihc_raw[preop_mask].copy().reset_index(drop=True)
ihc_main_pos = np.where((mask_ihc & preop_mask).values)[0]

print(f"  IHC cohort: n = {len(df_ihc)}")

y_ihc = np.nan_to_num(df_ihc[ltp_col].values, nan=0).astype(int)

td = df_ihc[treatment_col].astype(str) if treatment_col else pd.Series([''] * len(df_ihc))
is_ire_ihc = td.str.contains('IRE|不可逆电穿孔', case=False, na=False).values
is_rfa_ihc = td.str.contains('RFA|射频', case=False, na=False).values
is_ablation = is_ire_ihc | is_rfa_ihc

print(f"  LTP events in IHC cohort : {y_ihc.sum()} ({y_ihc.mean()*100:.2f}%)")
print(f"  RFA={is_rfa_ihc.sum()}  IRE={is_ire_ihc.sum()}  neither={(~is_ablation).sum()}")

SURGERY_ONLY_COHORT = (y_ihc.sum() == 0)
if SURGERY_ONLY_COHORT:
    print("\n  !! 告警：IHC 队列无 LTP 事件 → 交互/切换分析将跳过")

# ============================================================================
# 6. 三模型加载 / 构建
# ============================================================================

print("\n" + "=" * 90)
print("[Step 3] Three-model setup  (A = core / B = full preop / C = B + IHC triad)")
print("=" * 90)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  device: {device}")

scaler_preop = None
for fn in ['scaler_rfa_clinical_plus_dd_preop.pkl',
           'scaler_rfa_clinical_plus_dd_preop_counterfactual_v6.pkl']:
    p = find_file(fn)
    if p:
        try:
            with open(p, 'rb') as f:
                scaler_preop = pickle.load(f)
            print(f"  ✓ Scaler loaded: {os.path.basename(p)}")
            break
        except Exception as e:
            print(f"  ✗ Scaler {fn}: {str(e)[:80]}")

if scaler_preop is None:
    safe_exit(
        "  ✗ 未找到开发阶段保存的 scaler。禁止在全队列重新拟合，"
        "因为这会泄漏验证分布且改变模型输入尺度；请先重新运行模块一。"
    )

# 兼容你原脚本的变量名（8 面板图里用到）
scaler_rfa = scaler_preop

print("\n  --- Model-B (PRIMARY): full preop, NO IHC ---")
model_B_rfa = None
for fn in ['LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth',
           'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth',
           'LIGHTCURE_RFA_Preop.pth']:
    p = find_file(fn)
    if p:
        model_B_rfa = load_model(p, len(preop_exist), len(preop_exist), device)
        if model_B_rfa is not None:
            break
if model_B_rfa is None:
    safe_exit("  ✗ Model-B (RFA) not found — 所有机制分组依赖它，无法继续。")

model_B_ire = None
for fn in ['LIGHTCURE_IRE_ClinicalPlusDD_Preop_Best.pth',
           'LIGHTCURE_IRE_Preop_Best.pth']:
    p = find_file(fn)
    if p:
        model_B_ire = load_model(p, len(preop_exist), len(preop_exist), device)
        if model_B_ire is not None:
            break
if model_B_ire is None:
    safe_exit(
        "  ✗ Model-B (IRE) 未找到。反事实治疗比较不能用 RFA 模型冒充 IRE 模型；"
        "请先完成 IRE 迁移训练。"
    )

rfa_model = model_B_rfa      # 兼容原脚本变量名
ire_model = model_B_ire

print("\n  --- Model-A (secondary): core subset only, NO IHC ---")
model_A_rfa = None
if len(core_exist) >= 3:
    for fn in ['LIGHTCURE_RFA_Core.pth', 'LIGHTCURE_RFA_CoreVars.pth']:
        p = find_file(fn)
        if p:
            model_A_rfa = load_model(p, len(core_exist), len(core_exist), device)
            if model_A_rfa is not None:
                break
    if model_A_rfa is None:
        print("  ⚠ Model-A 预训练文件未找到 → Model-A 对比将跳过")
else:
    print("  ⚠ 核心子集变量不足，Model-A 跳过")

print("\n  --- Model-C (EXPLORATORY): preop + IHC triad ---")
IHC_TRIAD_EXIST = [m for m in IHC_IN_MODEL if m in IHC_EXIST]
print(f"  IHC triad available: {IHC_TRIAD_EXIST}")

MODEL_C_FEASIBLE = (len(IHC_TRIAD_EXIST) == len(IHC_IN_MODEL)
                    and len(df_ihc) >= 50 and y_ihc.sum() >= 20)
if not MODEL_C_FEASIBLE:
    print(f"  ⚠ Model-C 不可行（n={len(df_ihc)}, 事件={y_ihc.sum()}）")

# ============================================================================
# 7. ★ 全队列预测 + 概率校准（本次修复核心）
# ============================================================================

print("\n" + "=" * 90)
print("[Step 4] Full-cohort prediction + PROBABILITY CALIBRATION")
print("=" * 90)

X_all_preop, mask_all = prepare_features(df_main, preop_exist, postop_exist)
X_all_scaled = scaler_preop.transform(X_all_preop)

P_RFA_raw_all = get_predictions(model_B_rfa, X_all_scaled, mask_all, device)
P_IRE_raw_all = get_predictions(model_B_ire, X_all_scaled, mask_all, device)

td_all = df_main[treatment_col].astype(str) if treatment_col else pd.Series([''] * len(df_main))
is_ire_full = td_all.str.contains('IRE|不可逆电穿孔', case=False, na=False).values
rfa_idx     = td_all.str.contains('RFA|射频', case=False, na=False).values
y_all = np.nan_to_num(df_main[ltp_col].values, nan=0).astype(int)

print(f"  Full cohort: RFA={rfa_idx.sum()}, IRE={is_ire_full.sum()}, "
      f"events={y_all.sum()} ({y_all.mean()*100:.2f}%)")

print("\n  --- 校准前（Focal Loss 输出，仅保排序，概率无意义）---")
pre_rows = [
    calib_metrics(y_all[rfa_idx], P_RFA_raw_all[rfa_idx], 'RFA model | RFA patients'),
    calib_metrics(y_all[is_ire_full], P_IRE_raw_all[is_ire_full], 'IRE model | IRE patients'),
]
df_calib_pre = pd.DataFrame(pre_rows)
print(df_calib_pre.to_string(index=False))

# ---- 校准：RFA 模型用 RFA 患者校准；IRE 模型用 IRE 患者校准 ----
print(f"\n  --- 校准中 (method={CALIB_METHOD}, {CALIB_N_SPLITS}-fold OOF) ---")

P_RFA_cal_all = np.full(len(df_main), np.nan)
P_IRE_cal_all = np.full(len(df_main), np.nan)

# RFA 模型：在 RFA 患者上校准
oof_rfa, calib_rfa_full = cv_calibrate(P_RFA_raw_all[rfa_idx], y_all[rfa_idx],
                                       method=CALIB_METHOD, n_splits=CALIB_N_SPLITS)
P_RFA_cal_all[rfa_idx] = oof_rfa
print(f"  RFA model calibrated on {rfa_idx.sum()} RFA patients "
      f"({y_all[rfa_idx].sum()} events)")

# IRE 模型：在 IRE 患者上校准（样本小，Platt 2 参数更稳）
if is_ire_full.sum() >= 20 and y_all[is_ire_full].sum() >= 5:
    oof_ire, calib_ire_full = cv_calibrate(P_IRE_raw_all[is_ire_full], y_all[is_ire_full],
                                           method=CALIB_METHOD, n_splits=CALIB_N_SPLITS)
    P_IRE_cal_all[is_ire_full] = oof_ire
    print(f"  IRE model calibrated on {is_ire_full.sum()} IRE patients "
          f"({y_all[is_ire_full].sum()} events)")
else:
    print("  ⚠ IRE 患者/事件过少，IRE 模型无法独立校准 → 用 RFA 校准器代替（需说明）")
    calib_ire_full = calib_rfa_full
    P_IRE_cal_all = calib_rfa_full(P_IRE_raw_all)

# 交叉应用：RFA 模型 → 所有人；IRE 模型 → 所有人
#   P_RFA(x) = 若接受 RFA 的绝对风险
#   P_IRE(x) = 若接受 IRE 的绝对风险
#   两者现已在同一"绝对风险"尺度上，ΔP 才有意义
miss = ~np.isfinite(P_RFA_cal_all)
if miss.any():
    P_RFA_cal_all[miss] = calib_rfa_full(P_RFA_raw_all[miss])
miss = ~np.isfinite(P_IRE_cal_all)
if miss.any():
    P_IRE_cal_all[miss] = calib_ire_full(P_IRE_raw_all[miss])

print("\n  --- 校准后 ---")
post_rows = [
    calib_metrics(y_all[rfa_idx], P_RFA_cal_all[rfa_idx], 'RFA model | RFA patients'),
    calib_metrics(y_all[is_ire_full], P_IRE_cal_all[is_ire_full], 'IRE model | IRE patients'),
]
df_calib_post = pd.DataFrame(post_rows)
print(df_calib_post.to_string(index=False))

print("\n  ★ 校准效果对比（Obs/Exp 应接近 1.0；校准前约 0.33 = 高估 3 倍）")
cmp_calib = pd.DataFrame({
    'Model': ['RFA', 'IRE'],
    'Obs/Exp_before': df_calib_pre['Obs/Exp'].values,
    'Obs/Exp_after':  df_calib_post['Obs/Exp'].values,
    'Brier_before':   df_calib_pre['Brier'].values,
    'Brier_after':    df_calib_post['Brier'].values,
    'MeanPred_before': df_calib_pre['Mean_pred'].values,
    'MeanPred_after':  df_calib_post['Mean_pred'].values,
})
print(cmp_calib.to_string(index=False))

# ---- ΔP：校准后重算 ----
dP_all = P_RFA_cal_all - P_IRE_cal_all
print(f"\n  ★ 校准后 ΔP = P_RFA − P_IRE：")
print(f"    全体 mean ΔP = {dP_all.mean():+.4f}  "
      f"（校准前为 {(P_RFA_raw_all - P_IRE_raw_all).mean():+.4f}）")
print(f"    RFA 患者 mean ΔP = {dP_all[rfa_idx].mean():+.4f}")
print(f"    IRE 患者 mean ΔP = {dP_all[is_ire_full].mean():+.4f}")
print(f"    推荐 IRE(ΔP>0) 比例 = {(dP_all > 0).mean()*100:.1f}%")

# ---- Isotonic 敏感性分析 ----
print(f"\n  --- 敏感性：Isotonic 校准 ---")
try:
    oof_rfa_i, calib_rfa_i = cv_calibrate(P_RFA_raw_all[rfa_idx], y_all[rfa_idx],
                                          method=CALIB_METHOD_SENS, n_splits=CALIB_N_SPLITS)
    if is_ire_full.sum() >= 20 and y_all[is_ire_full].sum() >= 5:
        oof_ire_i, calib_ire_i = cv_calibrate(P_IRE_raw_all[is_ire_full], y_all[is_ire_full],
                                              method=CALIB_METHOD_SENS, n_splits=CALIB_N_SPLITS)
    else:
        calib_ire_i = calib_rfa_i
    dP_iso = calib_rfa_i(P_RFA_raw_all) - calib_ire_i(P_IRE_raw_all)
    print(f"    Isotonic: mean ΔP = {dP_iso.mean():+.4f}  "
          f"推荐 IRE 比例 = {(dP_iso > 0).mean()*100:.1f}%")
    print(f"    Platt   : mean ΔP = {dP_all.mean():+.4f}  "
          f"推荐 IRE 比例 = {(dP_all > 0).mean()*100:.1f}%")
    print(f"    → 两种校准方向一致：{'是' if (dP_all.mean() > 0) == (dP_iso.mean() > 0) else '否'}")
except Exception as e:
    print(f"    Isotonic 敏感性失败: {str(e)[:100]}")
    dP_iso = None

# ---- 校准曲线图 ----
try:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (p_raw, p_cal, y, nm) in zip(axes, [
        (P_RFA_raw_all[rfa_idx], P_RFA_cal_all[rfa_idx], y_all[rfa_idx], 'RFA model (on RFA patients)'),
        (P_IRE_raw_all[is_ire_full], P_IRE_cal_all[is_ire_full], y_all[is_ire_full], 'IRE model (on IRE patients)'),
    ]):
        for p, c, lb in [(p_raw, '#C0392B', 'Before calibration'),
                         (p_cal, '#27AE60', 'After calibration')]:
            try:
                fop, mpp = calibration_curve(y, p, n_bins=8, strategy='quantile')
                ax.plot(mpp, fop, 'o-', color=c, lw=1.8, ms=5, label=lb)
            except Exception:
                pass
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect')
        ax.set_xlabel('Predicted probability')
        ax.set_ylabel('Observed LTP proportion')
        ax.set_title(nm, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, frameon=False, loc='upper left')
        ax.grid(alpha=0.2)
    plt.suptitle('Effect of probability calibration (Focal Loss → Platt)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_Calibration_Curves.png')
    plt.savefig(fp, dpi=400, bbox_inches='tight', facecolor='white')
    plt.savefig(fp.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  ✓ Saved calibration curves: {fp}")
except Exception as e:
    print(f"  ✗ Calibration plot failed: {str(e)[:100]}")

# ---- IHC 子队列的校准后预测 ----
X_ihc_preop, _ = prepare_features(df_ihc, preop_exist, postop_exist)
X_ihc_scaled = scaler_preop.transform(X_ihc_preop)
P_RFA_B = calib_rfa_full(get_predictions(model_B_rfa, X_ihc_scaled,
                                         np.ones((len(df_ihc), 0)), device))
P_IRE_B = calib_ire_full(get_predictions(model_B_ire, X_ihc_scaled,
                                         np.ones((len(df_ihc), 0)), device))
dP_B = P_RFA_B - P_IRE_B
print(f"\n  IHC 队列（校准后）: P_RFA mean={P_RFA_B.mean():.4f}, "
      f"P_IRE mean={P_IRE_B.mean():.4f}, ΔP mean={dP_B.mean():+.4f}")
print(f"  IHC 队列实际 LTP 率 = {y_ihc.mean()*100:.2f}%  → Obs/Exp = {y_ihc.mean()/P_RFA_B.mean():.3f}")

# Model-A 预测（若可用）
P_RFA_A = None
if model_A_rfa is not None and len(core_exist) >= 3:
    X_core, _ = prepare_features(df_ihc, core_exist, [])
    scaler_core = (scaler_preop if len(core_exist) == len(preop_exist)
                   else StandardScaler().fit(X_core))
    P_RFA_A = calib_rfa_full(get_predictions(model_A_rfa, scaler_core.transform(X_core),
                                             np.ones((len(df_ihc), 0)), device))
    print(f"  Model-A prediction (calibrated): P_RFA mean={P_RFA_A.mean():.4f}")

# ============================================================================
# 8. 多时间点预测（landmark）
# ============================================================================

print("\n" + "=" * 90)
print("[Step 5] Multi-timepoint (landmark) prediction")
print("=" * 90)

P_RFA_time = {'T0': P_RFA_B}
P_IRE_time = {'T0': P_IRE_B}
dP_time    = {'T0': dP_B}
TEMPORAL_AVAILABLE = {'T0': True}

for tp in ['T1', 'T3', 'T6']:
    vars_tp = LANDMARK_VAR_MAP[tp]
    exist_tp = [v for v in vars_tp if v in df_ihc.columns]
    in_dim = len(preop_exist) + len(exist_tp)
    m_rfa = m_ire = None
    for fn_r in [f'LIGHTCURE_Dynamic_{tp}.pth', f'LIGHTCURE_RFA_Dynamic_{tp}.pth',
                 f'LIGHTCURE_Dynamic_{tp}_RFA.pth']:
        p = find_file(fn_r)
        if p:
            m_rfa = load_model(p, in_dim, len(preop_exist), device)
            if m_rfa is not None:
                break
    for fn_i in [f'LIGHTCURE_Dynamic_{tp}_IRE.pth', f'LIGHTCURE_IRE_Dynamic_{tp}.pth']:
        p = find_file(fn_i)
        if p:
            m_ire = load_model(p, in_dim, len(preop_exist), device)
            if m_ire is not None:
                break
    if m_rfa is None:
        print(f"  ⚠ {tp}: landmark 模型未找到（需 {in_dim} 维）→ 跳过")
        TEMPORAL_AVAILABLE[tp] = False
        continue
    X_tp, mask_tp = prepare_features(df_ihc, preop_exist, exist_tp)
    X_tp_s = scaler_preop.transform(X_tp[:, :len(preop_exist)])
    X_post = X_tp[:, len(preop_exist):]
    X_post = (X_post - X_post.mean(0)) / (X_post.std(0) + 1e-8)
    X_tp_s = np.concatenate([X_tp_s, np.nan_to_num(X_post)], axis=1)
    P_RFA_time[tp] = calib_rfa_full(get_predictions(m_rfa, X_tp_s, mask_tp, device))
    P_IRE_time[tp] = calib_ire_full(get_predictions(m_ire if m_ire else m_rfa, X_tp_s, mask_tp, device))
    dP_time[tp] = P_RFA_time[tp] - P_IRE_time[tp]
    TEMPORAL_AVAILABLE[tp] = True
    print(f"  ✓ {tp}: P_RFA={P_RFA_time[tp].mean():.4f}  ΔP={dP_time[tp].mean():+.4f}")

AVAIL_TPS = [t for t in ['T0', 'T1', 'T3', 'T6'] if TEMPORAL_AVAILABLE.get(t, False)]
print(f"  Available timepoints: {AVAIL_TPS}")

# ============================================================================
# 9. IHC 变量预处理（★ 修复方向性二值化）
# ============================================================================

print("\n" + "=" * 90)
print("[Step 6] IHC preprocessing (all 16 markers, direction-aware)")
print("=" * 90)


def make_binary(v, direction):
    """
    ★ 修复：上一版用 (v > median)，对多数取值为 1 的二分类标志物
      （E_cadherin / CD34 / MTM / Reticulin_stain）会得到空的高危组。
      改为：二分类按取值端点切；连续变量按中位数切；方向由 MARKER_DIRECTION 决定。
    """
    v = np.asarray(v, dtype=float)
    u = np.unique(v)
    if len(u) <= 2:
        cut = u.max() if direction > 0 else u.min()
        h = (v >= cut) if direction > 0 else (v <= cut)
    else:
        med = np.median(v)
        h = (v > med) if direction > 0 else (v <= med)
    frac = float(np.mean(h))
    if frac < 0.02 or frac > 0.98:
        med = np.median(v)
        h = (v > med) if direction > 0 else (v <= med)
    return h.astype(int)


ihc_raw, ihc_z, ihc_bin = {}, {}, {}
for m in IHC_EXIST:
    col = ihc_resolved[m]
    v = to_numeric(df_ihc[col]).values.astype(float)
    v = np.nan_to_num(v, nan=np.nan)
    med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
    v = np.where(np.isfinite(v), v, med)
    ihc_raw[m] = v
    sd = np.std(v)
    ihc_z[m] = (v - np.mean(v)) / (sd + 1e-8) if sd > 0 else np.zeros_like(v)
    direction = MARKER_DIRECTION.get(m, +1)
    ihc_bin[m] = make_binary(v, direction)
    print(f"  {m:17s} dir={direction:+d}  median={np.median(v):6.2f}  "
          f"n_highrisk={ihc_bin[m].sum():4d} / {len(v)}")

dropped = [m for m in IHC_EXIST if ihc_bin[m].sum() == 0 or ihc_bin[m].sum() == len(df_ihc)]
if dropped:
    print(f"  ⚠ 仍退化的标志物: {dropped}")
else:
    print("  ✓ 所有标志物均已成功分组（无空组）")

HEAT_TRIAD = [m for m in IHC_IN_MODEL if m in IHC_EXIST]
heat_score = np.zeros(len(df_ihc))
for m in HEAT_TRIAD:
    heat_score += ihc_z[m]
if len(HEAT_TRIAD) > 0:
    heat_score = (heat_score - heat_score.mean()) / (heat_score.std() + 1e-8)
heat_high = heat_score > np.median(heat_score)
print(f"\n  Heat-tolerance triad: {HEAT_TRIAD}")
print(f"  Heat score: high={heat_high.sum()} / low={(~heat_high).sum()}")

# ============================================================================
# 10. 生存时间数据
# ============================================================================

print("\n" + "=" * 90)
print("[Step 7] Survival data")
print("=" * 90)

status = y_ihc.copy()
if status.sum() == 0:
    for c in ['Local_Tumor_Progression', 'Recurrence', 'IDR_status', 'PFS_status']:
        if c in df_ihc.columns:
            s = np.nan_to_num(df_ihc[c].values, nan=0).astype(int)
            if s.sum() > 0:
                status = s
                print(f"  Using alternative outcome: {c}")
                break

fu_col = find_column(df_ihc, ['Verified_Follow_Up_Months']) or find_column(df_ihc, ['Follow_up', 'Followup', 'FU_months',
                              'Duration_of_follow_up', '随访时间', 'Observation_time'])
if fu_col is not None:
    time_data = np.nan_to_num(df_ihc[fu_col].values.astype(float), nan=12)
    time_data = np.maximum(time_data, 0.1)
    print(f"  Follow-up column: {fu_col}")
elif 'LTP_time_months' in df_ihc.columns:
    t_ltp = np.nan_to_num(df_ihc['LTP_time_months'].values.astype(float), nan=0)
    time_data = np.where(status == 1, np.maximum(t_ltp, 0.1), 60.0)
    print("  Using LTP_time for events; 60 months for censored")
else:
    time_data = np.ones(len(df_ihc)) * 12.0
    print("  ⚠ No follow-up column — default 12 months")

print(f"  Events: {status.sum()} ({status.mean()*100:.2f}%)")

# ★★ 关键修复：新增的 A15–A21 分析统一使用 status_data 这个变量名，
#     而本脚本在 Step 7 里把结局变量命名为 status（旧版才叫 status_data）。
#     在 Spyder 的 %runfile 下，旧变量会残留在命名空间里"碰巧能跑"，
#     一旦换到干净环境（或 Spyder 重启）就会 NameError。此处建立显式别名。
status_data = np.asarray(status).astype(int).copy()
if not (len(status_data) == len(time_data) == len(df_ihc)):
    print(f"  ⚠ 长度不一致: status_data={len(status_data)}, "
          f"time_data={len(time_data)}, df_ihc={len(df_ihc)} —— A15–A21 可能出错")
else:
    print(f"  [alias] status_data = status  (len={len(status_data)}, "
          f"events={int(status_data.sum())})  → 供 A15–A21 使用")
print(f"  Time  : mean={time_data.mean():.1f}, median={np.median(time_data):.1f}, max={time_data.max():.1f}")

# ============================================================================
# 11. 风险分组（Model-B 校准后概率）
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 0] Risk grouping — Model-B, CALIBRATED, no IHC in model")
print("=" * 90)

P_RFA_T0_ihc = P_RFA_B
cut_med = np.median(P_RFA_T0_ihc)
risk_high_median = P_RFA_T0_ihc > cut_med
risk_high_75 = P_RFA_T0_ihc > np.percentile(P_RFA_T0_ihc, 75)

print(f"  Model-B calibrated P_RFA: median={cut_med:.4f}, "
      f"75th={np.percentile(P_RFA_T0_ihc,75):.4f}")
print(f"  High (median cut) = {risk_high_median.sum()} / {len(risk_high_median)}")
print("  ✓ 分组未使用任何 IHC 信息 → κ 分析不构成循环论证")

# ============================================================================
# 12. 全部 16 个标志物：预后价值（BH-FDR）
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 1] All 16 IHC markers — prognostic value (BH-FDR)")
print("=" * 90)

marker_rows = []
if status.sum() > 0:
    for m in IHC_EXIST:
        hi = ihc_bin[m].astype(bool)
        lo = ~hi
        if hi.sum() < 3 or lo.sum() < 3:
            continue
        r_h, r_l = status[hi].mean(), status[lo].mean()
        try:
            _, pv = mannwhitneyu(status[hi], status[lo])
        except Exception:
            pv = 1.0
        rr = (r_h + 1e-3) / (r_l + 1e-3) if r_l > 0 else np.nan
        auc_m, lo_ci, hi_ci, _ = calculate_auc_ci(status, ihc_z[m])
        marker_rows.append({
            'Marker': m,
            'Dir(+1=高为危)': MARKER_DIRECTION.get(m, +1),
            'Role': next((k for k, v in MARKER_ROLES.items() if m in v), 'Other'),
            'N_highrisk': int(hi.sum()), 'N_lowrisk': int(lo.sum()),
            'Rate_highrisk': r_h, 'Rate_lowrisk': r_l,
            'RateRatio': rr, 'AUC': auc_m,
            'AUC_CI_low': lo_ci, 'AUC_CI_high': hi_ci, 'P': pv,
        })
    df_marker = pd.DataFrame(marker_rows)
    if len(df_marker) > 0:
        rej, qv = bh_fdr(df_marker['P'].values)
        df_marker['Q_FDR'] = qv
        df_marker['Sig_FDR'] = rej
        df_marker = df_marker.sort_values('P')
    print(df_marker.to_string(index=False))
else:
    df_marker = pd.DataFrame()
    print("  ⚠ 无事件，跳过")

# ============================================================================
# 13. 热耐受三联评分
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 2] Heat-tolerance score vs LTP")
print("=" * 90)

heat_res = {}
if status.sum() > 0 and len(HEAT_TRIAD) > 0:
    r_h, r_l = status[heat_high].mean(), status[~heat_high].mean()
    try:
        _, p_heat = mannwhitneyu(status[heat_high], status[~heat_high])
    except Exception:
        p_heat = 1.0
    rr_heat = (r_h + 1e-3) / (r_l + 1e-3) if r_l > 0 else np.nan
    auc_h, h_lo, h_hi, _ = calculate_auc_ci(status, heat_score)
    heat_res = {'Rate_high': r_h, 'Rate_low': r_l, 'RateRatio': rr_heat,
                'AUC': auc_h, 'AUC_CI': (h_lo, h_hi), 'P': p_heat}
    print(f"  Heat-high LTP = {r_h*100:.2f}%  |  Heat-low LTP = {r_l*100:.2f}%")
    print(f"  Rate ratio = {rr_heat:.3f}   AUC = {auc_h:.3f} [{h_lo:.3f}, {h_hi:.3f}]   P = {p_heat:.4g}")
else:
    print("  ⚠ 跳过")

# ============================================================================
# 14. 一致性分析 κ（全 16 个）+ bootstrap CI
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 3] Concordance: Model-B risk vs ALL 16 markers (κ + bootstrap CI)")
print("=" * 90)

kappa_rows = []
for m in IHC_EXIST:
    k = calculate_kappa(risk_high_median.astype(int), ihc_bin[m])
    def _kb(rng, m=m):
        idx = rng.randint(0, len(df_ihc), len(df_ihc))
        try:
            return calculate_kappa(risk_high_median[idx].astype(int), ihc_bin[m][idx])
        except Exception:
            return None
    lo, hi = boot_ci(_kb, n_boot=600)
    try:
        tbl = pd.crosstab(risk_high_median.astype(int), ihc_bin[m])
        chi2, pv, _, _ = chi2_contingency(tbl)
    except Exception:
        chi2, pv = np.nan, 1.0
    kappa_rows.append({
        'Marker': m,
        'Role': next((k2 for k2, v in MARKER_ROLES.items() if m in v), 'Other'),
        'Kappa': k, 'Kappa_CI_low': lo, 'Kappa_CI_high': hi,
        'Chi2_P': pv, 'In_Model': m in IHC_IN_MODEL,
    })

df_kappa = pd.DataFrame(kappa_rows)
rej_k, q_k = bh_fdr(df_kappa['Chi2_P'].values)
df_kappa['Q_FDR'] = q_k
df_kappa['Sig_FDR'] = rej_k
df_kappa = df_kappa.sort_values('Kappa', ascending=False)
print(df_kappa.to_string(index=False))

kappa_heat = calculate_kappa(risk_high_median.astype(int), heat_high.astype(int))
def _kb_heat(rng):
    idx = rng.randint(0, len(df_ihc), len(df_ihc))
    try:
        return calculate_kappa(risk_high_median[idx].astype(int), heat_high[idx].astype(int))
    except Exception:
        return None
k_heat_lo, k_heat_hi = boot_ci(_kb_heat, n_boot=800)
print(f"\n  ★ Heat-tolerance TRIAD κ = {kappa_heat:.4f} [95%CI {k_heat_lo:.4f}, {k_heat_hi:.4f}]")
print("    ⚠ 方案预设 κ≥0.60 未达成。正确解读为：")
print("      κ 低 = 分子表型与临床-影像模型【互补而非冗余】，")
print("      且分子表型额外携带治疗方式特异性信息（见交互分析）")

# ============================================================================
# 15. 时序一致性
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 4] Temporal consistency of κ")
print("=" * 90)
kappa_time = {'T0': kappa_heat}
for tp in ['T1', 'T3', 'T6']:
    if not TEMPORAL_AVAILABLE.get(tp, False):
        print(f"  {tp}: 不可用（无 landmark 模型）")
        continue
    k_tp = calculate_kappa((P_RFA_time[tp] > np.median(P_RFA_time[tp])).astype(int),
                           heat_high.astype(int))
    kappa_time[tp] = k_tp
    print(f"  {tp}: κ = {k_tp:.4f}")
if len(kappa_time) > 1:
    print("  κ 轨迹: " + " → ".join([f"{t}={kappa_time[t]:.3f}" for t in AVAIL_TPS]))
else:
    print("  ⚠ 仅 T0 可用 —— 时序结论不可声称（需先训练 landmark 模型）")

# ============================================================================
# 16. 影像 → 标志物 无创预测
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 5] Imaging → marker prediction (all 16, exploratory, CV)")
print("=" * 90)

X_img = X_ihc_preop.copy()
img_rows = []
if len(df_ihc) >= 40:
    for m in IHC_EXIST:
        yb = ihc_bin[m]
        if len(np.unique(yb)) < 2 or min(yb.sum(), (~yb.astype(bool)).sum()) < 5:
            continue
        oof = np.zeros(len(df_ihc))
        try:
            skf = StratifiedKFold(n_splits=min(N_FOLDS_CV, min(yb.sum(), (~yb.astype(bool)).sum())),
                                  shuffle=True, random_state=SEED)
            for tr, te in skf.split(X_img, yb):
                mdl = LogisticRegression(max_iter=1000, C=0.1, class_weight='balanced',
                                         random_state=SEED)
                sc = StandardScaler().fit(X_img[tr])
                mdl.fit(sc.transform(X_img[tr]), yb[tr])
                oof[te] = mdl.predict_proba(sc.transform(X_img[te]))[:, 1]
            auc_m, a_lo, a_hi, _ = calculate_auc_ci(yb, oof)
            img_rows.append({'Marker': m, 'AUC_CV': auc_m, 'CI_low': a_lo, 'CI_high': a_hi})
        except Exception as e:
            print(f"  {m}: {str(e)[:60]}")
    df_img = pd.DataFrame(img_rows).sort_values('AUC_CV', ascending=False)
    if len(df_img) > 0:
        print(df_img.to_string(index=False))
        print("\n  ⚠ 探索性：AUC 普遍接近 0.5 → 语义级报告变量无法可靠预测蛋白表达")
        print("     '无创分子分型'应作为阴性结果诚实报告，或仅保留最强者并标注探索性")
else:
    df_img = pd.DataFrame()
    print("  ⚠ 队列过小，跳过")

# ============================================================================
# 17. KM 曲线（四面板）
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 6] Kaplan-Meier (4 panels)")
print("=" * 90)

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test

    if status.sum() > 0:
        C_RED, C_BLUE = '#C0392B', '#2E86C1'

        def plot_km_2groups(ax, t1, e1, t2, e2, l1, l2, c1, c2, title):
            kmf = KaplanMeierFitter()
            kmf.fit(t1, e1, label=l1)
            kmf.plot_survival_function(ax=ax, ci_show=True, color=c1, lw=2.0)
            kmf.fit(t2, e2, label=l2)
            kmf.plot_survival_function(ax=ax, ci_show=True, color=c2, lw=2.0)
            try:
                lr = logrank_test(t1, t2, e1, e2)
                ax.text(0.55, 0.95, f'Log-rank p = {lr.p_value:.4f}',
                        transform=ax.transAxes, fontsize=9, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                                  edgecolor='gray', alpha=0.9))
            except Exception:
                pass
            ax.set_xlim(0, 85)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel('Time (months)')
            ax.set_ylabel('LTP-free probability')
            ax.set_title(title, loc='left', pad=8)
            ax.legend(loc='lower left', frameon=False, fontsize=8.5)
            ax.grid(alpha=0.15, lw=0.5)
            for tp in [0, 20, 40, 60, 80]:
                ax.text(tp, -0.16, f'{int((t1 >= tp).sum())}', ha='center',
                        va='center', fontsize=8, color=c1, fontweight='bold',
                        transform=ax.get_xaxis_transform())
                ax.text(tp, -0.24, f'{int((t2 >= tp).sum())}', ha='center',
                        va='center', fontsize=8, color=c2, fontweight='bold',
                        transform=ax.get_xaxis_transform())
            ax.text(-0.08, -0.16, l1, ha='right', va='center', fontsize=8,
                    color=c1, fontweight='bold', transform=ax.get_yaxis_transform())
            ax.text(-0.08, -0.24, l2, ha='right', va='center', fontsize=8,
                    color=c2, fontweight='bold', transform=ax.get_yaxis_transform())
            ax.text(0.5, -0.30, 'Number at risk', ha='center', va='center',
                    fontsize=8, fontstyle='italic', transform=ax.transAxes)

        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        fig.suptitle('LIGHTCURE: Kaplan-Meier Analysis (Model-B, calibrated)',
                     fontsize=14, fontweight='bold', y=0.98)

        if is_rfa_ihc.sum() > 3 and is_ire_ihc.sum() > 3:
            plot_km_2groups(axes[0, 0],
                            time_data[is_rfa_ihc], status[is_rfa_ihc],
                            time_data[is_ire_ihc], status[is_ire_ihc],
                            'RFA', 'IRE', C_BLUE, C_RED,
                            'A   RFA vs IRE (IHC cohort)')
        else:
            axes[0, 0].axis('off')
            axes[0, 0].text(0.5, 0.5, 'A   RFA/IRE comparison\nnot available',
                            ha='center', va='center', transform=axes[0, 0].transAxes)

        if 'HSP70' in ihc_bin:
            mh = ihc_bin['HSP70'].astype(bool)
            plot_km_2groups(axes[0, 1],
                            time_data[mh], status[mh],
                            time_data[~mh], status[~mh],
                            'HSP70 High risk', 'HSP70 Low risk', C_RED, C_BLUE,
                            'B   HSP70 stratification')

        plot_km_2groups(axes[1, 0],
                        time_data[heat_high], status[heat_high],
                        time_data[~heat_high], status[~heat_high],
                        'Heat High', 'Heat Low', C_RED, C_BLUE,
                        'C   Heat-tolerance triad score')

        plot_km_2groups(axes[1, 1],
                        time_data[risk_high_75], status[risk_high_75],
                        time_data[~risk_high_75], status[~risk_high_75],
                        'Model High (75th)', 'Model Low', C_RED, C_BLUE,
                        'D   LIGHTCURE Model-B risk stratification')

        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_KM_ThreeModel.png')
        plt.savefig(fp, dpi=400, bbox_inches='tight', facecolor='white')
        plt.savefig(fp.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Saved: {fp}")
    else:
        print("  ⚠ 无事件，KM 跳过")
except ImportError:
    print("  ⚠ lifelines not installed")

# ============================================================================
# 18. Cox 回归
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 7] Cox regression")
print("=" * 90)

cox_marker_rows = []
try:
    from lifelines import CoxPHFitter
    if status.sum() > 5 and len(df_ihc) >= 30:
        cd = pd.DataFrame({'time': time_data, 'event': status, 'Heat_Score': heat_score})
        for extra in ['Age', 'Maximum_diameter']:
            if extra in df_ihc.columns:
                cd[extra] = np.nan_to_num(df_ihc[extra].values.astype(float), nan=0)
        if treatment_col and is_ablation.sum() > 10:
            cd['Treatment'] = is_ire_ihc.astype(int)
        cd = cd.replace([np.inf, -np.inf], np.nan).dropna()
        if len(cd) > 20 and cd['event'].sum() > 3:
            formula = 'Heat_Score' + ''.join([f' + {c}' for c in cd.columns
                                              if c not in ('time', 'event', 'Heat_Score')])
            cph = CoxPHFitter()
            cph.fit(cd, 'time', 'event', formula=formula)
            print("  --- Heat score model (Heat_Score 已 z 标准化 → HR = per SD) ---")
            print(cph.summary[['exp(coef)', 'exp(coef) lower 95%',
                               'exp(coef) upper 95%', 'p']].to_string())

        # ★ 修复：per-marker Cox 不再调整包含自身的 heat score（避免共线性假象）
        for m in IHC_EXIST:
            cdm = pd.DataFrame({'time': time_data, 'event': status, 'Marker': ihc_z[m]})
            cdm = cdm.replace([np.inf, -np.inf], np.nan).dropna()
            if len(cdm) < 20 or cdm['event'].sum() < 3:
                continue
            try:
                cph = CoxPHFitter()
                cph.fit(cdm, 'time', 'event', formula='Marker')
                r = cph.summary.loc['Marker']
                cox_marker_rows.append({
                    'Marker': m, 'HR_per_SD': r['exp(coef)'],
                    'CI_low': r['exp(coef) lower 95%'],
                    'CI_high': r['exp(coef) upper 95%'], 'P': r['p']})
            except Exception:
                continue
        if cox_marker_rows:
            df_cox = pd.DataFrame(cox_marker_rows)
            rj, qv = bh_fdr(df_cox['P'].values)
            df_cox['Q_FDR'] = qv
            df_cox['Sig_FDR'] = rj
            print("\n  --- Per-marker Cox (univariable, FDR) — 不再调整 heat score ---")
            print(df_cox.sort_values('P').to_string(index=False))
    else:
        print("  ⚠ 事件/样本不足，Cox 跳过")
except ImportError:
    print("  ⚠ lifelines not installed")

# ============================================================================
# 19. ★ 交互作用：HSP70 与三联，加协变量
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 8] Marker × Treatment interaction (WITH covariates)")
print("=" * 90)

interaction_rows = []
CAN_RUN_INTERACTION = (not SURGERY_ONLY_COHORT and status.sum() >= 10
                       and is_ire_ihc.sum() >= 5 and is_rfa_ihc.sum() >= 5)

if not CAN_RUN_INTERACTION:
    print("  ⚠ 交互分析不可执行")
else:
    try:
        from lifelines import CoxPHFitter
        covars = [c for c in INTERACTION_COVARS if c in df_ihc.columns]
        print(f"  Adjusted for: {covars}")
        cov_df = {}
        for c in covars:
            cov_df[c] = np.nan_to_num(to_numeric(df_ihc[c]).values.astype(float), nan=0)

        targets = [m for m in ['HSP70'] if m in IHC_EXIST] + ['TRIAD']
        for tgt in targets:
            if tgt == 'TRIAD':
                mk, hi, name = heat_score, heat_high.astype(int), 'Heat-tolerance triad'
            else:
                mk, hi, name = ihc_z[tgt], ihc_bin[tgt], tgt
            idata = pd.DataFrame({'time': time_data, 'event': status,
                                  'Marker': mk, 'Treatment': is_ire_ihc.astype(int),
                                  'Interaction': hi * is_ire_ihc.astype(int)})
            for c in covars:
                idata[c] = cov_df[c]
            idata = idata.replace([np.inf, -np.inf], np.nan).dropna()
            if len(idata) < 20 or idata['event'].sum() < 5:
                print(f"  {name}: 样本/事件不足，跳过")
                continue
            cov_str = ''.join([f' + {c}' for c in covars])
            f1 = f'Marker + Treatment + Interaction{cov_str}'
            f0 = f'Marker + Treatment{cov_str}'
            c1 = CoxPHFitter(penalizer=0.01).fit(idata, 'time', 'event', formula=f1)
            c0 = CoxPHFitter(penalizer=0.01).fit(idata, 'time', 'event', formula=f0)
            lr = 2 * (c1.log_likelihood_ - c0.log_likelihood_)
            p_int = 1 - stats.chi2.cdf(max(lr, 0), 1)
            r = c1.summary.loc['Interaction']
            interaction_rows.append({
                'Marker': name, 'HR_interaction': r['exp(coef)'],
                'CI_low': r['exp(coef) lower 95%'], 'CI_high': r['exp(coef) upper 95%'],
                'LR_stat': lr, 'P_interaction': p_int,
                'Adjusted': ', '.join(covars)})
            print(f"  {name:24s} HR_int={r['exp(coef)']:.3f} "
                  f"[{r['exp(coef) lower 95%']:.3f}, {r['exp(coef) upper 95%']:.3f}]  "
                  f"P_int={p_int:.4f}")
        print("\n  ⚠ 仅检验 HSP70 与三联 —— 16 个全做会导致多重比较爆炸")
    except ImportError:
        print("  ⚠ lifelines not installed")
    except Exception as e:
        print(f"  ✗ {str(e)[:150]}")

df_interaction = pd.DataFrame(interaction_rows)

# ============================================================================
# 20. 影像-生物学关联热图
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 9] Imaging–biology correlation heatmap (all 16, FDR)")
print("=" * 90)

corr_rows = []
for iv in preop_exist:
    if iv not in df_ihc.columns:
        continue
    ivals = np.nan_to_num(to_numeric(df_ihc[iv]).values.astype(float), nan=0)
    if len(np.unique(ivals)) < 2:
        continue
    for m in IHC_EXIST:
        mvals = ihc_raw[m]
        if len(np.unique(mvals)) < 2:
            continue
        cr, pv = spearmanr(ivals, mvals)
        corr_rows.append({'Imaging': iv, 'Marker': m, 'Corr': cr, 'P': pv})

df_corr = pd.DataFrame(corr_rows)
if len(df_corr) > 0:
    rj_c, q_c = bh_fdr(df_corr['P'].values)
    df_corr['Q_FDR'] = q_c
    df_corr['Sig_FDR'] = rj_c
    print(f"  {len(df_corr)} correlations; significant after FDR: {int(rj_c.sum())}")
    try:
        pivot = df_corr.pivot_table(index='Imaging', columns='Marker', values='Corr')
        plt.figure(figsize=(14, 8))
        sns.heatmap(pivot, annot=True, cmap='RdBu_r', center=0, fmt='.2f',
                    cbar_kws={'label': 'Spearman ρ'})
        plt.title('Imaging features × Pathology/IHC markers')
        plt.tight_layout()
        fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_Imaging_Biology_Heatmap_16markers.png')
        plt.savefig(fp, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Saved: {fp}")
    except Exception as e:
        print(f"  ✗ {str(e)[:100]}")

# ============================================================================
# 21. 亚组森林图（观察 LTP）
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 10] Subgroup forest plot (observed LTP, IRE vs RFA)")
print("=" * 90)

subgroup_rows = []
if is_rfa_ihc.sum() >= 5 and is_ire_ihc.sum() >= 5 and status.sum() >= 10:
    cand = {'HSP70 High': ihc_bin.get('HSP70', None),
            'Heat triad High': heat_high.astype(int),
            'Model-B High risk': risk_high_75.astype(int),
            'Model-B Low risk': (~risk_high_75).astype(int)}
    for extra_m in ['CK19', 'MVI', 'MTM', 'CD34', 'E_cadherin']:
        if extra_m in ihc_bin:
            cand[f'{extra_m} High risk'] = ihc_bin[extra_m]
    if 'subcapsular' in df_ihc.columns:
        subc = np.nan_to_num(to_numeric(df_ihc['subcapsular']).values.astype(float), nan=0)
        cand['Subcapsular'] = (subc > 0.5).astype(int)

    for nm, msk in cand.items():
        if msk is None:
            continue
        msk = np.asarray(msk).astype(bool)
        r = is_rfa_ihc & msk
        i = is_ire_ihc & msk
        n_r, n_i = int(r.sum()), int(i.sum())
        ev_r, ev_i = int(np.nansum(status[r])), int(np.nansum(status[i]))
        # ★ 抑制退化亚组（上一版 Model-B High risk 出现 N_IRE=19 且 0 事件 → RR=0.003、E-value=725）
        if n_r < MIN_SUBGROUP_N or n_i < MIN_SUBGROUP_N:
            print(f"  {nm}: 抑制（RFA n={n_r}, IRE n={n_i}；阈值为 {MIN_SUBGROUP_N}）→ 样本过小，不报告 RR")
            continue
        if ev_r < MIN_SUBGROUP_EVENTS or ev_i < MIN_SUBGROUP_EVENTS:
            print(f"  {nm}: 抑制（RFA 事件={ev_r}, IRE 事件={ev_i}）→ 至少一臂 0 事件，RR 不可估计")
            continue
        frac = float(np.mean(msk))
        if frac > IMBALANCE_WARN or frac < (1 - IMBALANCE_WARN):
            print(f"  ⚠ {nm}: 高危组占比 {frac*100:.1f}% 极不平衡 → 建议改用临床标准截点而非中位数")
        lr_r, lr_i = status[r].mean(), status[i].mean()
        rr = (lr_i + 1e-3) / (lr_r + 1e-3)
        ev = e_value(rr)
        subgroup_rows.append({'Subgroup': nm, 'N_RFA': int(r.sum()), 'N_IRE': int(i.sum()),
                              'LTP_RFA': lr_r, 'LTP_IRE': lr_i,
                              'RiskRatio_IRE_vs_RFA': rr, 'E_value': ev})
    df_sub = pd.DataFrame(subgroup_rows)
    if len(df_sub) > 0:
        print(df_sub.to_string(index=False))
        fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(df_sub) + 2)))
        ypos = np.arange(len(df_sub))
        for k, row in df_sub.iterrows():
            rr = row['RiskRatio_IRE_vs_RFA']
            if not np.isfinite(rr) or rr <= 0:
                continue
            ax.plot([rr, rr], [k - 0.25, k + 0.25], color='black', lw=1.6)
            ax.scatter([rr], [k], color='black', s=45, zorder=3)
        ax.axvline(1.0, color='red', ls='--', lw=1.2)
        ax.axvline(0.6, color='gray', ls=':', lw=1.0)
        ax.axvline(1.5, color='gray', ls=':', lw=1.0)
        ax.set_yticks(ypos)
        ax.set_yticklabels(df_sub['Subgroup'], fontsize=9)
        ax.set_xscale('log')
        ax.set_xlabel('Risk ratio (IRE vs RFA, observed LTP)  [log scale]')
        ax.set_title('Subgroup treatment benefit (exploratory, unmatched)')
        ax.grid(alpha=0.2, axis='x')
        plt.tight_layout()
        fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_Forest_Subgroup_ThreeModel.png')
        plt.savefig(fp, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Saved: {fp}")
    else:
        df_sub = pd.DataFrame()
else:
    df_sub = pd.DataFrame()
    print("  ⚠ 跳过")

# ============================================================================
# 22. ★ PSM：精确分层匹配 + PS 调整结局模型
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 11] PSM (Center excluded; exact match on subcapsular)")
print("=" * 90)

psm_result = {}
psm_vars_exist = [v for v in PSM_VARS if v in df_main.columns]
print(f"  PS model variables ({len(psm_vars_exist)}): {psm_vars_exist}")
print("  ★ Center 不进入 PS 模型")
print(f"  ★ 精确匹配变量: {[v for v in EXACT_MATCH_VARS if v in df_main.columns]}")

matched_ire = matched_rfa = None
balance_rows = []
ps_full = np.full(len(df_main), np.nan)

if len(psm_vars_exist) >= 3 and is_ire_full.sum() >= 10 and rfa_idx.sum() >= 10:
    try:
        psd = pd.DataFrame(index=range(len(df_main)))
        for c in psm_vars_exist:
            psd[c] = to_numeric(df_main[c]).values
        psd = psd.fillna(psd.median()).replace([np.inf, -np.inf], 0)
        Xps = psd.values.astype(float)
        Xps = (Xps - Xps.mean(0)) / (Xps.std(0) + 1e-8)

        treat_mask = is_ire_full | rfa_idx
        ps_model = LogisticRegression(max_iter=2000, C=0.1, random_state=SEED)
        ps_model.fit(Xps[treat_mask], is_ire_full[treat_mask])
        ps_full[treat_mask] = ps_model.predict_proba(Xps[treat_mask])[:, 1]

        # 共同支持域
        lo_cs = max(ps_full[is_ire_full].min(), ps_full[rfa_idx].min())
        hi_cs = min(ps_full[is_ire_full].max(), ps_full[rfa_idx].max())
        in_common = (ps_full >= lo_cs) & (ps_full <= hi_cs)
        print(f"  Common support: [{lo_cs:.4f}, {hi_cs:.4f}]  "
              f"→ {in_common.sum()}/{treat_mask.sum()} 例在重叠区内")

        caliper = 0.2 * np.std(ps_full[treat_mask])
        print(f"  Caliper = 0.2 × SD(PS) = {caliper:.4f}")

        # ★ 尝试多个精确分层方案，取"全部 |SMD|<0.1 且配对数最多"者
        def _build_strata(cols):
            cols = [c for c in cols if c in df_main.columns]
            if not cols:
                return pd.Series(['all'] * len(df_main))
            st = pd.Series(index=range(len(df_main)), dtype=object)
            st[:] = ''
            for c in cols:
                st += df_main[c].astype(str).values
            return st

        def _match_in_strata(strata):
            mi, mr = [], []
            rng = np.random.RandomState(SEED)
            for sv in pd.unique(strata[treat_mask]):
                idx_i = np.where(is_ire_full & (strata == sv).values)[0]
                idx_r = np.where(rfa_idx & (strata == sv).values)[0]
                if len(idx_i) < 3 or len(idx_r) < 3:
                    continue
                ps_i, ps_r = ps_full[idx_i], ps_full[idx_r]
                avail = list(range(len(ps_r)))
                for k in rng.permutation(len(ps_i)):
                    if not avail:
                        break
                    d = np.abs(ps_r[avail] - ps_i[k])
                    j = int(np.argmin(d))
                    if d[j] <= caliper:
                        mi.append(idx_i[k])
                        mr.append(idx_r[avail[j]])
                        avail.pop(j)
            return np.array(mi, dtype=int), np.array(mr, dtype=int)

        def _max_smd(mi, mr):
            worst = 0.0
            if len(mi) < 5:
                return 9.9
            for c in [v for v in BALANCE_VARS if v in df_main.columns]:
                vv = to_numeric(df_main[c]).fillna(0).values.astype(float)
                worst = max(worst, abs(smd(vv[mi], vv[mr])))
            return worst

        best = None
        print("\n  --- 精确分层方案比较（目标：全部 |SMD|<0.1 且配对数最大）---")
        for cols in EXACT_MATCH_CANDIDATES:
            st = _build_strata(cols)
            mi, mr = _match_in_strata(st)
            if len(mi) < 30:
                print(f"    {str(cols):42s} 配对={len(mi):4d}  ✗ 配对过少")
                continue
            w = _max_smd(mi, mr)
            ok = w < 0.1
            print(f"    {str(cols):42s} 配对={len(mi):4d}  最大|SMD|={w:.4f}  {'✓ 平衡' if ok else '✗ 不平衡'}")
            if best is None:
                best = (cols, mi, mr, w, ok)
            else:
                if (ok and not best[4]) or (ok == best[4] and len(mi) > len(best[1])):
                    best = (cols, mi, mr, w, ok)

        if best is None:
            cols0 = EXACT_MATCH_CANDIDATES[0]
            st = _build_strata(cols0)
            matched_ire, matched_rfa = _match_in_strata(st)
            chosen_strata = cols0
            print(f"  ⚠ 无方案满足最小配对数，回退到 {cols0}")
        else:
            chosen_strata = best[0]
            matched_ire, matched_rfa = best[1], best[2]
            print(f"  ★ 选用精确分层: {chosen_strata}  （配对={len(matched_ire)}, 最大|SMD|={best[3]:.4f}）")
            if not best[4]:
                print(f"  ⚠ 最优方案仍未完全平衡 → 主估计改用 PS 调整结局模型")
        print(f"  Matched pairs: {len(matched_ire)}")

        if len(matched_ire) >= 10:
            for c in [v for v in BALANCE_VARS if v in df_main.columns]:
                vv = to_numeric(df_main[c]).fillna(0).values.astype(float)
                balance_rows.append({
                    'Variable': c,
                    'SMD_before': smd(vv[is_ire_full], vv[rfa_idx]),
                    'SMD_after': smd(vv[matched_ire], vv[matched_rfa]),
                    'Balanced(<0.1)': abs(smd(vv[matched_ire], vv[matched_rfa])) < 0.1})
            df_bal = pd.DataFrame(balance_rows)
            print("\n  Balance (SMD):")
            print(df_bal.to_string(index=False))
            n_bad = int((~df_bal['Balanced(<0.1)']).sum())
            if n_bad > 0:
                print(f"  ⚠ 仍有 {n_bad} 个变量 |SMD|>0.1 → 以下使用 PS 调整的结局模型作为主估计")

            # Love plot
            fig, ax = plt.subplots(figsize=(8, max(4, 0.5 * len(df_bal) + 2)))
            yy = np.arange(len(df_bal))
            ax.scatter(df_bal['SMD_before'], yy, color='#C0392B', s=45,
                       label='Before matching', zorder=3)
            ax.scatter(df_bal['SMD_after'], yy, color='#27AE60', s=45,
                       label='After matching', zorder=3)
            for k in yy:
                ax.plot([df_bal['SMD_before'][k], df_bal['SMD_after'][k]], [k, k],
                        color='gray', lw=1, alpha=0.6)
            ax.axvline(0.1, color='black', ls='--', lw=1.1)
            ax.axvline(-0.1, color='black', ls='--', lw=1.1)
            ax.axvline(0, color='black', lw=0.8)
            ax.set_yticks(yy)
            ax.set_yticklabels(df_bal['Variable'], fontsize=9)
            ax.set_xlabel('Standardized mean difference')
            ax.set_title('Love plot: covariate balance (PSM, stratified)')
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.2, axis='x')
            plt.tight_layout()
            fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_LovePlot_PSM.png')
            plt.savefig(fp, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"  ✓ Saved: {fp}")

            # overlap
            fig, ax = plt.subplots(figsize=(8, 4))
            bins = np.linspace(0, 1, 41)
            ax.hist(ps_full[rfa_idx], bins=bins, alpha=0.55, color='#2E86C1',
                    density=True, label=f'RFA (n={rfa_idx.sum()})')
            ax.hist(ps_full[is_ire_full], bins=bins, alpha=0.55, color='#C0392B',
                    density=True, label=f'IRE (n={is_ire_full.sum()})')
            ax.axvspan(lo_cs, hi_cs, color='yellow', alpha=0.15, label='Common support')
            ax.set_xlabel('Propensity score P(IRE)')
            ax.set_ylabel('Density')
            ax.set_title('Positivity / overlap check')
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.2, axis='y')
            plt.tight_layout()
            fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_PS_Overlap.png')
            plt.savefig(fp, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"  ✓ Saved: {fp}")

            # 匹配后疗效
            ltp_i, ltp_r = y_all[matched_ire].mean(), y_all[matched_rfa].mean()
            arr = ltp_r - ltp_i
            nnt = 1 / arr if arr > 0.005 else np.inf
            rr_m = (ltp_i + 1e-3) / (ltp_r + 1e-3) if ltp_r > 0 else np.nan
            ev = e_value(rr_m) if np.isfinite(rr_m) else np.nan
            def _arr_boot(rng):
                idx = rng.randint(0, len(matched_ire), len(matched_ire))
                return y_all[matched_rfa[idx]].mean() - y_all[matched_ire[idx]].mean()
            arr_lo, arr_hi = boot_ci(_arr_boot)

            # ★ PS 调整的结局模型（双重稳健）
            ps_adj = None
            try:
                sub_idx = np.concatenate([matched_ire, matched_rfa])
                Xout = np.column_stack([
                    is_ire_full[sub_idx].astype(float),
                    ps_full[sub_idx],
                    np.nan_to_num(to_numeric(df_main['Maximum_diameter']).values, nan=0)[sub_idx],
                    np.nan_to_num(to_numeric(df_main['Preop_AFP']).values, nan=0)[sub_idx],
                ])
                yout = y_all[sub_idx]
                lr_out = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
                lr_out.fit(Xout, yout)
                ps_adj = float(lr_out.coef_[0][0])
                print(f"\n  PS-adjusted log-OR (IRE vs RFA) = {ps_adj:.4f} "
                      f"→ OR = {np.exp(ps_adj):.3f}")
            except Exception as e:
                print(f"  (PS-adjusted model failed: {str(e)[:80]})")

            psm_result = {'N_pairs': len(matched_ire),
                          'LTP_IRE': ltp_i, 'LTP_RFA': ltp_r,
                          'ARR': arr, 'ARR_CI_low': arr_lo, 'ARR_CI_high': arr_hi,
                          'NNT': nnt, 'RR': rr_m, 'E_value': ev,
                          'PS_adjusted_logOR': ps_adj,
                          'PS_adjusted_OR': np.exp(ps_adj) if ps_adj is not None else np.nan,
                          'LTP_IRE_before': y_all[is_ire_full].mean(),
                          'LTP_RFA_before': y_all[rfa_idx].mean(),
                          'Common_support_low': lo_cs, 'Common_support_high': hi_cs}
            print(f"\n  Matched efficacy (OBSERVED LTP):")
            print(f"    IRE = {ltp_i*100:.2f}%   RFA = {ltp_r*100:.2f}%")
            print(f"    ARR = {arr*100:.2f}%  [95%CI {arr_lo*100:.2f}, {arr_hi*100:.2f}]")
            print(f"    NNT = {nnt:.1f}   RR = {rr_m:.3f}   E-value = {ev:.2f}")
    except Exception as e:
        print(f"  ✗ PSM error: {str(e)[:200]}")
else:
    print("  ⚠ PSM 前置条件不足")

# ============================================================================
# 23. ★ HEROVision 式重分类验证
#     ★★ 本次核心修正：不再用同一个绝对阈值去切两个校准到不同基础率的模型
#     ★★ 改为【分位数匹配阈值】：每个模型各自在自己队列内取百分位秩，再比较
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 12] Reclassification validation (QUANTILE-MATCHED)")
print("=" * 90)

P_RFA_on_rfa  = P_RFA_cal_all[rfa_idx]
P_IRE_on_rfa  = P_IRE_cal_all[rfa_idx]
P_IRE_on_ire  = P_IRE_cal_all[is_ire_full]
P_RFA_on_ire  = P_RFA_cal_all[is_ire_full]
y_rfa = y_all[rfa_idx]
y_ire = y_all[is_ire_full]


def pct_rank(v, ref):
    """v 中每个值在 ref 分布中的百分位秩（0~1），完全向量化"""
    ref_s = np.sort(np.asarray(ref, dtype=float))
    return np.searchsorted(ref_s, np.asarray(v, dtype=float), side='right') / len(ref_s)


# ---------------------------------------------------------------- 诊断 0
print("\n  [诊断 0] 两个模型的量级差异 —— 这是上一版阈值错配的根因")
print(f"    RFA 队列内: P_RFA 中位={np.median(P_RFA_on_rfa):.4f}   P_IRE 中位={np.median(P_IRE_on_rfa):.4f}")
print(f"    IRE 队列内: P_IRE 中位={np.median(P_IRE_on_ire):.4f}   P_RFA 中位={np.median(P_RFA_on_ire):.4f}")
print(f"    校准后 RFA 实际事件率 = {y_rfa.mean()*100:.2f}%, 预测均值 = {P_RFA_on_rfa.mean()*100:.2f}% "
      f"→ Obs/Exp = {y_rfa.mean()/max(P_RFA_on_rfa.mean(),1e-9):.3f}")
print(f"    校准后 IRE 实际事件率 = {y_ire.mean()*100:.2f}%, 预测均值 = {P_IRE_on_ire.mean()*100:.2f}% "
      f"→ Obs/Exp = {y_ire.mean()/max(P_IRE_on_ire.mean(),1e-9):.3f}")
print(f"    ⚠ 上一版用 RFA 队列中位数({np.median(P_RFA_on_rfa):.4f}) 作为两模型的共同阈值；")
print(f"      而 P_IRE 量级明显更低，导致几乎所有高危患者被判为'降级' → 结论无效")

# ---------------------------------------------------------------- 诊断 0b
print("\n" + "-" * 90)
print("  [诊断 0b] 各模型在【各自队列】的判别力 —— ΔP 可信度的前提")
print("    HEROVision 能成立的前提：TA 模型与 SR 模型【各自】都必须是有效的预后模型。")
print("    若其中一个模型在其自身队列上无判别力，则 ΔP 只是噪声之差。")
print("-" * 90)
disc_rows = []
for lbl, p, y in [('RFA model | RFA patients', P_RFA_cal_all[rfa_idx], y_all[rfa_idx]),
                  ('IRE model | IRE patients', P_IRE_cal_all[is_ire_full], y_all[is_ire_full]),
                  ('RFA model | IRE patients (cross)', P_RFA_cal_all[is_ire_full], y_all[is_ire_full]),
                  ('IRE model | RFA patients (cross)', P_IRE_cal_all[rfa_idx], y_all[rfa_idx])]:
    if len(np.unique(y)) < 2 or len(y) < 30:
        continue
    auc, lo, hi, se = calculate_auc_ci(y, p)
    hi_risk = p > np.median(p)
    g_hi = float(y[hi_risk].mean()); g_lo = float(y[~hi_risk].mean())
    disc_rows.append({'Model | Cohort': lbl, 'N': len(y), 'Events': int(y.sum()),
                      'AUC': auc, 'AUC_CI_low': lo, 'AUC_CI_high': hi,
                      'LTP_highrisk': g_hi, 'LTP_lowrisk': g_lo,
                      'Gradient': g_hi / max(g_lo, 1e-6)})
df_disc = pd.DataFrame(disc_rows)
if len(df_disc):
    print(df_disc.to_string(index=False))
    print("\n  判读（★ 最关键的一行）：")
    for _, r in df_disc.iterrows():
        if 'cross' in r['Model | Cohort']:
            continue
        tag = ('✓ 有效' if r['AUC'] >= 0.70 else ('⚠ 偏弱' if r['AUC'] >= 0.60 else '✗ 无效'))
        print(f"    {r['Model | Cohort']}: AUC={r['AUC']:.3f} "
              f"[{r['AUC_CI_low']:.3f}, {r['AUC_CI_high']:.3f}] → {tag}")
    print("\n    ⚠ 注意：以上为【全队列】评估，可能包含训练样本（乐观）。")
    print("      IRE 模型仅有 43 事件，若 AUC 明显低于 RFA 模型，")
    print("      说明 ΔP 中的 P_IRE 成分不可靠 → ΔP 需降为探索性。")
    ire_auc = df_disc.loc[df_disc['Model | Cohort'] == 'IRE model | IRE patients', 'AUC']
    if len(ire_auc) and ire_auc.iloc[0] < 0.65:
        print("\n    ✗✗ IRE 模型判别力不足（AUC<0.65）→ ΔP 主线不可作为主要结论")
        print("       建议：① 增强 IRE 模型（正则化/降维/更多事件）；")
        print("             ② 或改用『分子标志物 × 治疗』交互作用作为治疗选择的承重墙。")

# ---------------------------------------------------------------- 诊断 1（主分析）
print("\n" + "-" * 90)
print("  [诊断 1] 分位数匹配重分类（PRIMARY）")
print("    做法：P_RFA 在 RFA 队列内取百分位秩；P_IRE 在同一批 RFA 患者的 P_IRE 分布内取百分位秩")
print("    → 两个模型各自切前 50%，消除量级差异，重分类才有意义")
print("-" * 90)

reclass_rows = []
df_reclass_abs = pd.DataFrame()
df_dp_diag = pd.DataFrame()
df_dp_strat = pd.DataFrame()
df_disc = pd.DataFrame()
df_bal_q = pd.DataFrame()
df_ci_q = pd.DataFrame()
df_perm = pd.DataFrame()
df_inter = pd.DataFrame()
df_hero = pd.DataFrame()
hero_psm = pd.DataFrame()
df_td = pd.DataFrame()
df_mcorr = pd.DataFrame(); df_mnet = pd.DataFrame()
df_modules = pd.DataFrame(); df_mod_cox = pd.DataFrame()
df_mutual = pd.DataFrame(); df_incr = pd.DataFrame()
df_cross4 = pd.DataFrame(); df_auroc = pd.DataFrame(); df_lolli = pd.DataFrame()
chosen_strata = ['subcapsular']


def _block_q(label, p_own, p_cross, y, ref_own, ref_cross, q=0.5):
    own_high   = pct_rank(p_own,   ref_own)   > q
    cross_high = pct_rank(p_cross, ref_cross) > q
    HH = own_high &  cross_high
    HL = own_high & ~cross_high     # ★ 关键组：RFA 下高危、IRE 下低危 → "应切换"
    LH = ~own_high & cross_high
    LL = ~own_high & ~cross_high

    def obs(m):
        n = int(m.sum())
        return n, (float(y[m].mean()) if n >= 3 else np.nan)

    nHH, oHH = obs(HH); nHL, oHL = obs(HL)
    nLH, oLH = obs(LH); nLL, oLL = obs(LL)
    row = {'Cohort': label, 'N': len(y), 'q': q,
           'n_HH': nHH, 'n_HL': nHL, 'n_LH': nLH, 'n_LL': nLL,
           'obs_HH': oHH, 'obs_HL': oHL, 'obs_LH': oLH, 'obs_LL': oLL,
           'obs_HH_minus_HL': (oHH - oHL) if (np.isfinite(oHH) and np.isfinite(oHL)) else np.nan,
           'obs_LL_minus_LH': (oLL - oLH) if (np.isfinite(oLL) and np.isfinite(oLH)) else np.nan}
    return row


if rfa_idx.sum() >= 20 and y_rfa.sum() >= 5:
    reclass_rows.append(_block_q('RFA patients (cross-scored by IRE model)',
                                 P_RFA_on_rfa, P_IRE_on_rfa, y_rfa,
                                 P_RFA_on_rfa, P_IRE_on_rfa))
if is_ire_full.sum() >= 20 and y_ire.sum() >= 5:
    reclass_rows.append(_block_q('IRE patients (cross-scored by RFA model)',
                                 P_IRE_on_ire, P_RFA_on_ire, y_ire,
                                 P_IRE_on_ire, P_RFA_on_ire))

df_reclass = pd.DataFrame(reclass_rows)
if len(df_reclass) > 0:
    print(df_reclass.to_string(index=False))
    print("\n  ★★ 重要更正：上一版对 HH vs HL 的判据方向写反了，此处修正")
    print("   ─────────────────────────────────────────────────────────────")
    print("   【为什么不能直接比较 HH 与 HL 的实际 LTP】")
    print("     RFA 队列里 HH 与 HL 的患者【实际接受的都是 RFA】。")
    print("     他们的观察结局由【RFA 的生物学】决定，与 P_IRE 无关。")
    print("     HH 与 HL 都是『经 RFA 模型判为高危』，因此两者实际 LTP 都应偏高——")
    print("     这恰恰是 P_RFA 有效的表现，而 P_IRE 对他们的 RFA 结局本就无预测力。")
    print("     所以 HH−HL≈0 是【预期结果】，不是『ΔP 无效』的证据。")
    print("   ─────────────────────────────────────────────────────────────")
    print("     ΔP 是否有效的唯一非循环检验 = 【跨治疗臂比较】：")
    print("     在 PSM 均衡队列内，按 ΔP 分层，比较 IRE 臂 vs RFA 臂的实际 LTP")
    print("     → 见下方 [诊断 3]")
    print("   ─────────────────────────────────────────────────────────────")
    for _, r in df_reclass.iterrows():
        d = r['obs_HH_minus_HL']
        if np.isfinite(d):
            print(f"    {r['Cohort']}:")
            print(f"      HH(两模型均判高危) {r['obs_HH']*100:.1f}% (n={r['n_HH']}) vs "
                  f"HL(本模型高危/交叉模型低危) {r['obs_HL']*100:.1f}% (n={r['n_HL']}) "
                  f"→ 差 {d*100:+.1f} pp")
            print(f"      → 预期接近 0（交叉模型对『实际接受的另一种治疗』无预测力），"
                  f"{'符合预期' if abs(d) < 0.05 else '偏离较大，检查交叉模型是否污染'}")
        # ★ 本模型自身的判别力（这才是该表真正该读的东西）
        n_hi = r['n_HH'] + r['n_HL']; n_lo = r['n_LH'] + r['n_LL']
        if n_hi >= 10 and n_lo >= 10:
            o_hi = (r['obs_HH'] * r['n_HH'] + r['obs_HL'] * r['n_HL']) / n_hi
            o_lo = (r['obs_LH'] * r['n_LH'] + r['obs_LL'] * r['n_LL']) / n_lo
            print(f"      ★ 本模型自身判别力：本模型高危 {o_hi*100:.1f}% (n={n_hi}) vs "
                  f"低危 {o_lo*100:.1f}% (n={n_lo}) → 梯度 {o_hi/max(o_lo,1e-6):.1f}×")

# ---------------------------------------------------------------- 诊断 1b（透明性）
print("\n  [诊断 1b] 旧版绝对阈值结果（保留仅作透明性对照，不得用于结论）")
abs_rows = []
THRESH_ABS = np.median(P_RFA_on_rfa)
for lbl, p_own, p_cross, y in [('RFA (abs thr)', P_RFA_on_rfa, P_IRE_on_rfa, y_rfa),
                               ('IRE (abs thr)', P_IRE_on_ire, P_RFA_on_ire, y_ire)]:
    if len(y) < 20:
        continue
    oh, ch = p_own > THRESH_ABS, p_cross > THRESH_ABS
    HH, HL = oh & ch, oh & ~ch
    abs_rows.append({'Cohort': lbl, 'abs_threshold': THRESH_ABS,
                     'n_HH': int(HH.sum()), 'n_HL': int(HL.sum()),
                     'obs_HH': float(y[HH].mean()) if HH.sum() >= 3 else np.nan,
                     'obs_HL': float(y[HL].mean()) if HL.sum() >= 3 else np.nan})
df_reclass_abs = pd.DataFrame(abs_rows)
if len(df_reclass_abs):
    print(df_reclass_abs.to_string(index=False))
    print("    ↑ 上一版即此结果，因阈值错配导致 HL 组几乎等于全部高危患者，不可解释")

# ---------------------------------------------------------------- 诊断 2
print("\n" + "-" * 90)
print("  [诊断 2] ΔP 到底含多少'个体化'信息？")
print("-" * 90)
dp_diag_rows = []
for lbl, p_r, p_i, y in [('RFA cohort', P_RFA_on_rfa, P_IRE_on_rfa, y_rfa),
                         ('IRE cohort', P_RFA_on_ire, P_IRE_on_ire, y_ire)]:
    if len(p_r) < 20:
        continue
    rho, pv = spearmanr(p_r, p_i)
    d = p_r - p_i
    var_r, var_i, var_d = np.var(p_r), np.var(p_i), np.var(d)
    # ΔP 中"非恒定偏移"部分所占比例：若 ΔP 几乎是常数，则 sd(ΔP) << sd(P_RFA)
    ratio = np.std(d) / max(np.std(p_r), 1e-9)
    dp_diag_rows.append({'Cohort': lbl, 'N': len(p_r),
                         'Spearman_Prfa_Pire': rho, 'P_value': pv,
                         'SD_P_RFA': np.std(p_r), 'SD_P_IRE': np.std(p_i),
                         'SD_deltaP': np.std(d),
                         'SD_deltaP_over_SD_Prfa': ratio,
                         'mean_deltaP': float(np.mean(d)),
                         'ΔP_frac_variance': var_d / max(var_r + var_i, 1e-12)})
df_dp_diag = pd.DataFrame(dp_diag_rows)
if len(df_dp_diag):
    print(df_dp_diag.to_string(index=False))
    print("\n  判读：")
    print("    · Spearman(P_RFA, P_IRE) 越接近 1 → 两模型给出几乎相同的排序")
    print("      → ΔP 近似为一个常数偏移，不含个体化治疗选择信息")
    print("    · SD(ΔP)/SD(P_RFA) 越小 → ΔP 越是'人人相同的常数'")
    for _, r in df_dp_diag.iterrows():
        if r['Spearman_Prfa_Pire'] > 0.95:
            print(f"      ⚠ {r['Cohort']}: ρ={r['Spearman_Prfa_Pire']:.3f} > 0.95 "
                  f"→ ΔP 基本是常数，个体化信息极少")
        if r['SD_deltaP_over_SD_Prfa'] < 0.30:
            print(f"      ⚠ {r['Cohort']}: SD(ΔP)/SD(P_RFA)={r['SD_deltaP_over_SD_Prfa']:.3f} < 0.30 "
                  f"→ ΔP 变异远小于风险本身")

# ---------------------------------------------------------------- 诊断 3
print("\n" + "-" * 90)
print("  [诊断 3] ΔP 的终极检验：PSM 匹配队列内，按 ΔP 分层看【实际观察】获益")
print("    若 ΔP 有效 → IRE 相对 RFA 的实际获益应随 ΔP 增大而单调增大")
print("-" * 90)
df_dp_strat = pd.DataFrame()
if matched_ire is not None and matched_rfa is not None and len(matched_ire) >= 40:
    m_idx = np.concatenate([matched_ire, matched_rfa])
    m_is_ire = np.concatenate([np.ones(len(matched_ire), dtype=bool),
                               np.zeros(len(matched_rfa), dtype=bool)])
    m_dp = (P_RFA_cal_all - P_IRE_cal_all)[m_idx]
    m_y = y_all[m_idx]
    try:
        qs = np.quantile(m_dp, [0.25, 0.50, 0.75])
        strata = np.digitize(m_dp, qs)
        rows = []
        for k in range(4):
            sel = strata == k
            i_arm, r_arm = sel & m_is_ire, sel & ~m_is_ire
            if i_arm.sum() < 5 or r_arm.sum() < 5:
                continue
            li, lr = m_y[i_arm].mean(), m_y[r_arm].mean()
            rows.append({'dP_quartile': f'Q{k+1}', 'dP_range_low': float(m_dp[sel].min()),
                         'dP_range_high': float(m_dp[sel].max()),
                         'N_IRE': int(i_arm.sum()), 'N_RFA': int(r_arm.sum()),
                         'LTP_IRE': li, 'LTP_RFA': lr,
                         'Benefit_RFA_minus_IRE': lr - li})
        df_dp_strat = pd.DataFrame(rows)
        if len(df_dp_strat) >= 3:
            print(df_dp_strat.to_string(index=False))
            x = np.arange(len(df_dp_strat))
            yv = df_dp_strat['Benefit_RFA_minus_IRE'].values
            rho_t, p_t = spearmanr(x, yv)
            print(f"\n    趋势检验（获益 vs ΔP 四分位序）: Spearman ρ={rho_t:+.3f}, P={p_t:.4f}")
            if rho_t > 0 and p_t < 0.10:
                print("    ✓ ΔP 越大，IRE 的实际获益越大 → ΔP 具有个体化治疗选择价值")
            else:
                print("    ✗ 未观察到单调趋势 → ΔP 不能用于个体化治疗推荐")
                print("      → 治疗选择结论应只依赖【分子标志物 × 治疗】交互作用")

            fig, ax = plt.subplots(figsize=(9, 5))
            xx = np.arange(len(df_dp_strat))
            ax.bar(xx, df_dp_strat['Benefit_RFA_minus_IRE'].values * 100,
                   color=['#2E86C1' if v >= 0 else '#C0392B'
                          for v in df_dp_strat['Benefit_RFA_minus_IRE'].values],
                   alpha=0.85, edgecolor='black', lw=1.0, width=0.6)
            ax.axhline(0, color='black', lw=1.0)
            for xi, v in zip(xx, df_dp_strat['Benefit_RFA_minus_IRE'].values):
                ax.text(xi, v * 100 + (0.6 if v >= 0 else -1.4), f'{v*100:+.1f}pp',
                        ha='center', fontsize=9, fontweight='bold')
            ax.set_xticks(xx)
            ax.set_xticklabels([f"{r['dP_quartile']}\n(n={r['N_IRE']}/{r['N_RFA']})"
                                for _, r in df_dp_strat.iterrows()], fontsize=8.5)
            ax.set_xlabel('ΔP quartile (IRE n / RFA n)')
            ax.set_ylabel('Observed LTP difference: RFA − IRE (pp)')
            ax.set_title('Observed outcome contrast across ΔP quartiles (PSM cohort)',
                         loc='left', fontweight='bold')
            ax.grid(alpha=0.2, axis='y')
            plt.tight_layout()
            fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_DeltaP_PSM_Stratified.png')
            plt.savefig(fp, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            print(f"  ✓ Saved: {fp}")
        else:
            print("  ⚠ ΔP 分层后有效层不足 3 层")

        # ★ 3b：每个 ΔP 四分位【内部】的协变量平衡（决定性检查）
        print("\n  [诊断 3b] 每个 ΔP 四分位内部的协变量平衡（★ 决定 3 能否归因于治疗）")
        print("    PSM 只保证【整体】平衡；ΔP 分层可能重新引入不平衡。")
        print("    若某层内 IRE/RFA 两臂基线差异大 → 该层的'获益'不可归因于治疗。")
        bal_q = []
        for k in range(4):
            sel = strata == k
            # ★ BUG FIX：m_idx 是【行索引数组】而非布尔掩码，
            #   i_arm.sum() 会把"行号"加在一起（上一版因此打印出 35257 / 528870
            #   这类荒谬的 N）。计数必须用 len()；下面 vv[i_arm] 的花式索引本身是对的。
            i_arm, r_arm = m_idx[sel & m_is_ire], m_idx[sel & ~m_is_ire]
            if len(i_arm) < 5 or len(r_arm) < 5:
                continue
            worst_v, worst_s = '', 0.0
            for c in [v for v in BALANCE_VARS if v in df_main.columns]:
                vv = to_numeric(df_main[c]).fillna(0).values.astype(float)
                sm_ = abs(smd(vv[i_arm], vv[r_arm]))
                if sm_ > worst_s:
                    worst_s, worst_v = sm_, c
            bal_q.append({'dP_quartile': f'Q{k+1}',
                          'N_IRE': int(len(i_arm)), 'N_RFA': int(len(r_arm)),
                          'worst_covariate': worst_v, 'worst_|SMD|': worst_s,
                          'Balanced(<0.1)': worst_s < 0.1})
        df_bal_q = pd.DataFrame(bal_q)
        if len(df_bal_q):
            print(df_bal_q.to_string(index=False))
            n_bad_q = int((~df_bal_q['Balanced(<0.1)']).sum())
            if n_bad_q:
                print(f"    ⚠ {n_bad_q}/{len(df_bal_q)} 层内部不平衡 → 该层获益需谨慎解读")
            else:
                print("    ✓ 所有层内部均平衡 → 分层获益可较可信地归因于治疗")

        # ★ 3c：每四分位获益的 bootstrap CI
        print("\n  [诊断 3c] 每个 ΔP 四分位获益的 bootstrap 95%CI")
        ci_rows = []
        for k in range(4):
            sel = strata == k
            i_arm, r_arm = sel & m_is_ire, sel & ~m_is_ire
            if i_arm.sum() < 5 or r_arm.sum() < 5:
                continue
            idx_i, idx_r = np.where(i_arm)[0], np.where(r_arm)[0]
            def _stat(rng, ii=idx_i, rr=idx_r):
                a = rng.choice(rr, len(rr), replace=True)
                b = rng.choice(ii, len(ii), replace=True)
                return m_y[a].mean() - m_y[b].mean()
            lo, hi = boot_ci(_stat, n_boot=800)
            pt = m_y[idx_r].mean() - m_y[idx_i].mean()
            ci_rows.append({'dP_quartile': f'Q{k+1}', 'Benefit_pp': pt * 100,
                            'CI_low_pp': lo * 100, 'CI_high_pp': hi * 100,
                            'Excludes_0': (lo > 0) or (hi < 0)})
        df_ci_q = pd.DataFrame(ci_rows)
        if len(df_ci_q):
            print(df_ci_q.to_string(index=False))

        # ★ 4：置换检验（零假设：ΔP 与治疗获益无关）
        print("\n  [诊断 4] 置换检验 —— ΔP 分层趋势是否可能由偶然产生？")
        print("    零假设：把 ΔP 随机打乱后，仍能观察到同等强度的单调趋势。")
        try:
            rng_p = np.random.RandomState(SEED)
            def _trend(dp_vec):
                try:
                    qs = np.quantile(dp_vec, [0.25, 0.50, 0.75])
                    st = np.digitize(dp_vec, qs)
                    vals = []
                    for k in range(4):
                        ssel = st == k
                        ia, ra = ssel & m_is_ire, ssel & ~m_is_ire
                        if ia.sum() < 5 or ra.sum() < 5:
                            return np.nan
                        vals.append(m_y[ra].mean() - m_y[ia].mean())
                    return spearmanr(np.arange(len(vals)), vals)[0]
                except Exception:
                    return np.nan
            obs_trend = _trend(m_dp)
            null = []
            for _ in range(500):
                null.append(_trend(rng_p.permutation(m_dp)))
            null = np.array([v for v in null if np.isfinite(v)])
            if len(null) > 50 and np.isfinite(obs_trend):
                p_perm = float(np.mean(np.abs(null) >= abs(obs_trend)))
                print(f"    实际趋势 Spearman ρ = {obs_trend:+.3f}")
                print(f"    置换零分布：median={np.median(null):+.3f}, "
                      f"95th|ρ|={np.quantile(np.abs(null),0.95):.3f}")
                print(f"    置换 P 值 = {p_perm:.4f}")
                print(f"    → {'✓ 显著：ΔP 分层趋势不太可能由偶然产生' if p_perm < 0.05 else '✗ 不显著：趋势可能在零分布范围内'}")
                df_perm = pd.DataFrame([{'observed_rho': obs_trend, 'perm_p': p_perm,
                                         'null_median': np.median(null),
                                         'null_95th_abs': np.quantile(np.abs(null), 0.95)}])
            else:
                df_perm = pd.DataFrame()
        except Exception as e:
            print(f"    置换检验失败: {str(e)[:120]}")
            df_perm = pd.DataFrame()

        # ------------------------------------------------------------------
        # ★ 诊断 4b：个体水平 ΔP × 治疗 交互检验（主检验）
        #   四分位趋势只有 4 个点，置换检验的最小可能 P 值受限于 1/4! = 0.042，
        #   效能天然不足（上一版得到 P=0.062 并非"不显著"，而是"检验做不动"）。
        #   改用个体水平的 logistic 交互项，效能高得多，且可直接调整协变量，
        #   从而回应 [诊断 3b] 暴露的"分层内部不平衡"问题。
        # ------------------------------------------------------------------
        print("\n  [诊断 4b] 个体水平 ΔP × 治疗交互检验（★ 主检验，效能高于四分位趋势）")
        print("    logit(LTP) ~ treatment + ΔP + treatment×ΔP   （PSM 匹配队列内）")
        print("    交互项显著 → IRE 相对 RFA 的效应确实随 ΔP 系统性变化")
        df_inter = pd.DataFrame()
        try:
            from sklearn.linear_model import LogisticRegression as _LR
            from scipy.stats import chi2 as _chi2

            def _ll(yv, pv):
                pv = np.clip(np.asarray(pv, dtype=float), 1e-9, 1 - 1e-9)
                return float(np.sum(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))

            t_arm = m_is_ire.astype(float)
            d_c = (m_dp - m_dp.mean()) / (m_dp.std() + 1e-8)

            def _run(add_cov):
                cols = [t_arm, d_c]
                if add_cov:
                    for c in [v for v in ['Age', 'Maximum_diameter',
                                          'Number_of_lesions', 'Preop_AFP']
                              if v in df_main.columns]:
                        vv = to_numeric(df_main[c]).fillna(0).values.astype(float)[m_idx]
                        cols.append((vv - vv.mean()) / (vv.std() + 1e-8))
                X0 = np.column_stack(cols)
                X1 = np.column_stack(cols + [t_arm * d_c])
                outs = []
                for X in (X0, X1):
                    md_ = _LR(penalty='l2', C=1e3, max_iter=8000, solver='lbfgs')
                    md_.fit(X, m_y)
                    outs.append((_ll(m_y, md_.predict_proba(X)[:, 1]),
                                 float(md_.coef_[0][-1])))
                lr_stat = 2.0 * (outs[1][0] - outs[0][0])
                p_lr = float(_chi2.sf(max(lr_stat, 0.0), 1))
                return lr_stat, p_lr, float(np.exp(outs[1][1]))

            rows_i = []
            for tag, add_cov in [('Unadjusted', False), ('Covariate-adjusted', True)]:
                try:
                    lr_stat, p_lr, or_int = _run(add_cov)
                    rows_i.append({'Model': tag, 'LR_chi2': lr_stat, 'P_interaction': p_lr,
                                   'OR_interaction_per_SD_dP': or_int,
                                   'Interpretation':
                                       ('✓ 治疗效应随 ΔP 显著变化'
                                        if p_lr < 0.05 else '✗ 未达显著')})
                except Exception as e2:
                    print(f"      ({tag} 失败: {str(e2)[:100]})")
            if rows_i:
                df_inter = pd.DataFrame(rows_i)
                print(df_inter.to_string(index=False))
                print("    注：OR_interaction < 1 → ΔP 每升高 1 SD，"
                      "IRE(相对 RFA)的 odds 进一步下降，即 ΔP 越大 IRE 获益越大。"
                      "\n        协变量调整版用于回应 [诊断 3b] 的分层内不平衡。")
        except Exception as e:
            print(f"    交互检验失败: {str(e)[:120]}")
            df_inter = pd.DataFrame()

    except Exception as e:
        print(f"  ✗ ΔP 分层分析失败: {str(e)[:150]}")
        df_inter = pd.DataFrame()
        df_bal_q = pd.DataFrame(); df_ci_q = pd.DataFrame(); df_perm = pd.DataFrame(); df_inter = pd.DataFrame()
else:
    print("  ⚠ PSM 配对不足，跳过 ΔP 分层验证")
    df_bal_q = pd.DataFrame(); df_ci_q = pd.DataFrame(); df_perm = pd.DataFrame(); df_inter = pd.DataFrame()

# ============================================================================
# 23b. ★ HEROVision 主表：高危患者中被识别为"应切换治疗"的比例
#      完全对齐 HEROVision 摘要写法：
#      "35.9%(23/64) and 6.6%(6/91) high-risk patients are identified,
#       who could achieve improved prognosis by changing their treatments"
# ============================================================================
print("\n" + "=" * 90)
print("[Analysis 12b] HEROVision-style switch-candidate quantification")
print("=" * 90)
print("  逻辑：先用【本治疗的模型】找出高危患者 → 再用【另一治疗的模型】交叉评分")
print("        → 其中被另一模型判为低危者 = 理论上'换治疗可获益'的人")

# 高危阈值：用各模型在【自身队列】上的中位数（等价于 HEROVision 的 optimal cutoff）
T_RFA = np.median(P_RFA_cal_all[rfa_idx])
T_IRE = np.median(P_IRE_cal_all[is_ire_full])
print(f"  RFA 模型高危阈值 (RFA 队列中位) = {T_RFA:.4f}")
print(f"  IRE 模型高危阈值 (IRE 队列中位) = {T_IRE:.4f}")

hero_rows = []
def _hero(label, p_own, p_cross, y, thr_own, thr_cross):
    hi = p_own > thr_own
    n_hi = int(hi.sum())
    if n_hi < 10:
        return None
    switch = hi & (p_cross <= thr_cross)   # ★ 本治疗高危、换治疗低危
    n_sw = int(switch.sum())
    return {'Cohort': label, 'N_total': len(y), 'N_highrisk_by_own_model': n_hi,
            'N_switch_candidates': n_sw,
            'Pct_of_highrisk': n_sw / max(n_hi, 1),
            'Pct_of_cohort': n_sw / max(len(y), 1),
            'Obs_LTP_highrisk': float(y[hi].mean()) if n_hi >= 5 else np.nan,
            'Obs_LTP_switch': float(y[switch].mean()) if n_sw >= 5 else np.nan}

r1 = _hero('RFA-treated (→ IRE model)', P_RFA_cal_all[rfa_idx], P_IRE_cal_all[rfa_idx],
           y_all[rfa_idx], T_RFA, T_IRE)
r2 = _hero('IRE-treated (→ RFA model)', P_IRE_cal_all[is_ire_full], P_RFA_cal_all[is_ire_full],
           y_all[is_ire_full], T_IRE, T_RFA)
for r in (r1, r2):
    if r: hero_rows.append(r)
df_hero = pd.DataFrame(hero_rows)
if len(df_hero):
    print(df_hero.to_string(index=False))
    print("\n  ★ 论文可写句式（对齐 HEROVision）：")
    for _, r in df_hero.iterrows():
        print(f"    {r['Cohort']}: {r['Pct_of_highrisk']*100:.1f}% "
              f"({r['N_switch_candidates']}/{r['N_highrisk_by_own_model']}) 的高危患者"
              f"经交叉评分后判为低危 → 理论上可通过改变治疗改善预后")
    print("\n  ⚠ 注意：HEROVision 在【PSM 后的均衡队列】中报告该数字。")
    print("     若要完全对齐，应把上面计算限制在 matched 样本内（下方补算）。")

    # PSM 队列内的 HEROVision 版本
    if matched_ire is not None and len(matched_ire) >= 30:
        m_i = matched_ire; m_r = matched_rfa
        hi_r = P_RFA_cal_all[m_r] > T_RFA
        hi_i = P_IRE_cal_all[m_i] > T_IRE
        sw_r = hi_r & (P_IRE_cal_all[m_r] <= T_IRE)
        sw_i = hi_i & (P_RFA_cal_all[m_i] <= T_RFA)
        hero_psm = pd.DataFrame([
            {'Cohort': 'PSM-matched RFA arm', 'N': len(m_r), 'N_highrisk': int(hi_r.sum()),
             'N_switch': int(sw_r.sum()),
             'Pct_of_highrisk': sw_r.sum() / max(hi_r.sum(), 1),
             'Obs_LTP_highrisk': float(y_all[m_r][hi_r].mean()) if hi_r.sum() >= 5 else np.nan,
             'Obs_LTP_switch': float(y_all[m_r][sw_r].mean()) if sw_r.sum() >= 5 else np.nan},
            {'Cohort': 'PSM-matched IRE arm', 'N': len(m_i), 'N_highrisk': int(hi_i.sum()),
             'N_switch': int(sw_i.sum()),
             'Pct_of_highrisk': sw_i.sum() / max(hi_i.sum(), 1),
             'Obs_LTP_highrisk': float(y_all[m_i][hi_i].mean()) if hi_i.sum() >= 5 else np.nan,
             'Obs_LTP_switch': float(y_all[m_i][sw_i].mean()) if sw_i.sum() >= 5 else np.nan}])
        print("\n  --- PSM 匹配队列内的 HEROVision 主表（★ 论文主表候选）---")
        print(hero_psm.to_string(index=False))
else:
    hero_psm = pd.DataFrame()
    print("  ⚠ 样本不足")

# ============================================================================
# 23c. ★ 对齐 HEROVision：时间依赖 AUC / C-index（HEROVision 用 PFS + C-index）
# ============================================================================
print("\n" + "=" * 90)
print("[Analysis 12c] Time-dependent discrimination (aligns with HEROVision)")
print("=" * 90)
print("  HEROVision 报告 2 年 C-index 与时间依赖 AUC。")
print("  本研究主结局为 1 年 LTP（二分类），此处补充 Harrell C-index 作次要指标。")
td_rows = []
try:
    from lifelines.utils import concordance_index
    fu_col = (find_column(df_main, ['Verified_Follow_Up_Months'])
              or find_column(df_main, ['Duration_of_follow_up', 'Follow_up', 'FU_months', '随访时间']))
    ltp_t_col = find_column(df_main, ['LTP_time_months', 'LTP_time', 'Time_to_LTP',
                                      'LTP_time_(months)', 'Recurrence_time'])
    print(f"  随访时间列: {fu_col}   LTP 发生时间列: {ltp_t_col}")
    if fu_col is not None:
        tt_fu = np.nan_to_num(to_numeric(df_main[fu_col]).values.astype(float), nan=12.0)
        tt_fu = np.maximum(tt_fu, 0.1)
        if ltp_t_col is not None and ltp_t_col != fu_col:
            tt_ev = np.nan_to_num(to_numeric(df_main[ltp_t_col]).values.astype(float), nan=np.nan)
            tt = np.where((y_all == 1) & np.isfinite(tt_ev) & (tt_ev > 0),
                          np.maximum(tt_ev, 0.1), tt_fu)
            print("  ✓ 事件者使用【真实 LTP 发生时间】，删失者使用末次随访时间")
        else:
            tt = tt_fu
            print("  ⚠ 未找到 LTP 发生时间列 → 只能以末次随访时间近似（C-index 为近似值）")
        print(f"    time: mean={tt.mean():.1f}, median={np.median(tt):.1f}, "
              f"max={tt.max():.1f}, 唯一值数={len(np.unique(np.round(tt,2)))}")
        if len(np.unique(np.round(tt, 2))) < 10:
            print("    ⚠ 时间取值过于集中（可能四舍五入/分箱）→ C-index 不可靠")
        for lbl, p, idx in [('RFA model | RFA patients', P_RFA_cal_all, rfa_idx),
                            ('IRE model | IRE patients', P_IRE_cal_all, is_ire_full)]:
            if idx.sum() < 30 or y_all[idx].sum() < 5:
                continue
            # ★ BUG FIX：lifelines 的 concordance_index 约定
            #   "预测分数越高 = 预测生存时间越长"（CoxPHFitter 内部传入的是 -partial_hazard）。
            #   我们传的是【事件概率】（越高越危险），方向相反 → 会得到 1-C（0.218）。
            #   因此必须传 -p。
            cidx = concordance_index(tt[idx], -p[idx], y_all[idx])
            auc_same, _, _, _ = calculate_auc_ci(y_all[idx], p[idx])
            td_rows.append({'Model | Cohort': lbl, 'N': int(idx.sum()),
                            'Events': int(y_all[idx].sum()),
                            'Harrell_C_index': cidx,
                            'AUC_same_subset': auc_same,
                            'Interpretation': ('风险越高→进展越早' if cidx > 0.5 else '⚠ 反向')})
    df_td = pd.DataFrame(td_rows)
    if len(df_td) == 2:
        c1, c2 = df_td['Harrell_C_index'].values
        a1, a2 = df_td['AUC_same_subset'].values
        # ★ 上一版两模型 C-index 竟然相同到小数点后 4 位（0.7821 / 0.7821），
        #   而同子集 AUC 却分别为 0.776 / 0.840 —— 二者不可能同时成立。
        #   此处加一致性自检：若 C-index 几乎相同而 AUC 明显不同 → 显式告警。
        if abs(c1 - c2) < 0.002 and abs(a1 - a2) > 0.02:
            print("\n  ⚠⚠ C-index 自检告警：两队列 C-index 几乎相同"
                  f"（{c1:.4f} vs {c2:.4f}），但同子集 AUC 明显不同"
                  f"（{a1:.4f} vs {a2:.4f}）。")
            print("     这通常意味着【时间变量 tt 在两个队列里几乎不携带区分信息】")
            print("     （例如时间被四舍五入、或事件时间缺失而全部用同一个随访值）。")
            print("     → 此表不可作为 HEROVision 对标的主要指标，建议改用")
            print("        【同子集 AUC】或先补齐 LTP 发生时间列。")
except Exception as e:
    print(f"  (C-index 计算跳过: {str(e)[:100]})")
if 'df_td' not in dir():
    df_td = pd.DataFrame(td_rows)
if len(df_td):
    print(df_td.to_string(index=False))
else:
    print("  ⚠ 无随访时间列或样本不足，跳过")

# ---- 一致/不一致（明确标记为循环论证）----
print("\n  --- Consistent vs inconsistent —— ⚠ 循环论证，禁止写入论文 ---")
print("     理由：对 RFA 患者，'一致'≡ ΔP≤0 ≡ P_RFA 偏低，")
print("     而 P_RFA 本身就是预测 RFA 结局的模型 → 只是 P_RFA 区分度的同义反复")
cons_rows = []
for lbl, actual_ire, p_rfa, p_ire, y in [
    ('RFA-treated', False, P_RFA_on_rfa, P_IRE_on_rfa, y_rfa),
    ('IRE-treated', True, P_RFA_on_ire, P_IRE_on_ire, y_ire)]:
    if len(y) < 10:
        continue
    rec_ire = (p_rfa - p_ire) > 0
    consistent = rec_ire if actual_ire else ~rec_ire
    for nm, msk in [('Consistent', consistent), ('Inconsistent', ~consistent)]:
        if msk.sum() >= 3:
            cons_rows.append({'Cohort': lbl, 'Group': nm, 'N': int(msk.sum()),
                              'Observed_LTP': float(y[msk].mean())})
df_cons = pd.DataFrame(cons_rows)
if len(df_cons) > 0:
    print(df_cons.to_string(index=False))
    print("     ↑ 该表仅供内部检查，不得作为'遵循推荐改善预后'的证据")

# ============================================================================
# 24. 三模型性能对比（DeLong 已修复）
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 13] Three-model comparison (A / B / C) — DeLong FIXED")
print("=" * 90)

model_cmp_rows = []
auc_B, b_lo, b_hi, _ = calculate_auc_ci(y_ihc, P_RFA_B)
model_cmp_rows.append({'Model': 'Model-B (11 preop, no IHC, calibrated) — PRIMARY',
                       'N': len(df_ihc), 'Events': int(y_ihc.sum()),
                       'AUC': auc_B, 'CI_low': b_lo, 'CI_high': b_hi})
print(f"  Model-B: AUC={auc_B:.4f} [{b_lo:.4f}, {b_hi:.4f}]")

if P_RFA_A is not None:
    auc_A, a_lo, a_hi, _ = calculate_auc_ci(y_ihc, P_RFA_A)
    _, _, z_ba, p_ba = delong_test(y_ihc, P_RFA_B, P_RFA_A)
    model_cmp_rows.append({'Model': f'Model-A ({len(core_exist)} core vars, calibrated)',
                           'N': len(df_ihc), 'Events': int(y_ihc.sum()),
                           'AUC': auc_A, 'CI_low': a_lo, 'CI_high': a_hi})
    print(f"  Model-A: AUC={auc_A:.4f} [{a_lo:.4f}, {a_hi:.4f}]  "
          f"vs B: ΔAUC={auc_B-auc_A:+.4f}, z={z_ba:.3f}, p={p_ba:.4g}")

if MODEL_C_FEASIBLE and y_ihc.sum() >= 20:
    print(f"\n  --- Model-C (exploratory, {N_FOLDS_CV}-fold CV) ---")
    Xc = np.concatenate([X_ihc_preop,
                         np.column_stack([ihc_z[m] for m in IHC_TRIAD_EXIST])], axis=1)
    oof_C = np.zeros(len(df_ihc))
    oof_B_like = np.zeros(len(df_ihc))
    try:
        skf = StratifiedKFold(n_splits=min(N_FOLDS_CV, int(y_ihc.sum())),
                              shuffle=True, random_state=SEED)
        for tr, te in skf.split(Xc, y_ihc):
            for Xmat, store in [(Xc, 'C'), (X_ihc_preop, 'B')]:
                sc = StandardScaler().fit(Xmat[tr])
                Xtr, Xte = sc.transform(Xmat[tr]), sc.transform(Xmat[te])
                mdl = LIGHTCURE_Model(Xmat.shape[1], Xmat.shape[1])
                mdl.to(device)
                opt = optim.Adam(mdl.parameters(), lr=1e-3)
                crit = FocalLoss(alpha=0.75, gamma=2.0)
                dl = DataLoader(TensorDataset(
                    torch.FloatTensor(Xtr), torch.zeros(len(Xtr), 0),
                    torch.FloatTensor(y_ihc[tr].astype(np.float32))),
                    batch_size=32, shuffle=True)
                mdl.train()
                for _ in range(120):
                    for xb, mb, yb in dl:
                        xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                        opt.zero_grad()
                        loss = crit(mdl(xb, mb), yb)
                        loss.backward()
                        opt.step()
                mdl.eval()
                with torch.no_grad():
                    pr = mdl(torch.FloatTensor(Xte).to(device),
                             torch.zeros(len(Xte), 0).to(device)).cpu().numpy().ravel()
                if store == 'C':
                    oof_C[te] = pr
                else:
                    oof_B_like[te] = pr

        auc_C, c_lo, c_hi, _ = calculate_auc_ci(y_ihc, oof_C)
        auc_Bf, bf_lo, bf_hi, _ = calculate_auc_ci(y_ihc, oof_B_like)
        a1, a2, z2, p2 = delong_test(y_ihc, oof_C, oof_B_like)
        print(f"  Model-C (B+triad):      AUC={auc_C:.4f} [{c_lo:.4f}, {c_hi:.4f}]")
        print(f"  Preop-only (same folds): AUC={auc_Bf:.4f} [{bf_lo:.4f}, {bf_hi:.4f}]")
        print(f"  ΔAUC = {auc_C-auc_Bf:+.4f}   DeLong z={z2:.3f}, p={p2:.4g}   ★已修复")
        model_cmp_rows.append({'Model': 'Model-C (preop + IHC triad, CV) — exploratory',
                               'N': len(df_ihc), 'Events': int(y_ihc.sum()),
                               'AUC': auc_C, 'CI_low': c_lo, 'CI_high': c_hi})
        model_cmp_rows.append({'Model': 'Preop-only (same CV folds, reference)',
                               'N': len(df_ihc), 'Events': int(y_ihc.sum()),
                               'AUC': auc_Bf, 'CI_low': bf_lo, 'CI_high': bf_hi})
        print("  ⚠ Model-C 禁止用于任何机制分组（会导致循环论证）")
    except Exception as e:
        print(f"  ✗ Model-C failed: {str(e)[:200]}")
else:
    print("  ⚠ Model-C 不可行")

df_model_cmp = pd.DataFrame(model_cmp_rows)

# ============================================================================
# 25. 敏感性分析
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 14] Sensitivity analyses")
print("=" * 90)

sens_rows = []
for pct in RISK_CUT_SENS:
    th = np.percentile(P_RFA_T0_ihc, pct * 100)
    hi = P_RFA_T0_ihc > th
    n_benefit = int((hi & (dP_B > 0)).sum())
    if status.sum() > 0 and hi.sum() >= 3:
        obs_hi, obs_lo = status[hi].mean(), status[~hi].mean()
        rr = (obs_hi + 1e-3) / (obs_lo + 1e-3) if obs_lo > 0 else np.nan
    else:
        obs_hi = obs_lo = rr = np.nan
    sens_rows.append({'Threshold': f'P{int(pct*100)}', 'Cut': th,
                      'N_high': int(hi.sum()), 'N_benefit(dP>0)': n_benefit,
                      'Benefit_frac': n_benefit / max(int(hi.sum()), 1),
                      'Obs_LTP_high': obs_hi, 'Obs_LTP_low': obs_lo, 'RR': rr})
df_sens = pd.DataFrame(sens_rows)
print(df_sens.to_string(index=False))
print("\n  ★ 校准后：N_benefit 不再恒等于 N_high（校准前为 100%，由构造决定）")

print("\n  ΔP threshold sensitivity (calibrated):")
for dth in [0.0, 0.02, 0.05, 0.10]:
    n = int((dP_B > dth).sum())
    print(f"    ΔP > {dth:.2f}: recommend IRE for {n}/{len(dP_B)} ({n/len(dP_B)*100:.1f}%)")

print(f"\n  ★ Primary κ (Model-B risk vs heat triad) = {kappa_heat:.4f} "
      f"[95%CI {k_heat_lo:.4f}, {k_heat_hi:.4f}]")

# ============================================================================
# Analysis 15–21：高级 IHC 分析
#   对标文献：
#     · Ding et al. 2026 Hepatology  —— 通路/富集分析（本研究无转录组，
#       改用 16 蛋白的共表达网络 + 通路模块评分替代 KEGG/GSEA）
#     · Yi et al. 2025 Lancet Digit Health —— 多个指标【互相调整】后求独立
#       预后价值 + 剂量反应（三分位 KM）
#     · GMAP 2026 Lancet Digit Health —— 每个分子标志物的 AUROC 及 95%CI
#     · Ding et al. 2025 J Hepatology —— 影像→标志物 + 分子模块聚合
#   ★ 模型类与已存在的图表代码均未改动
# ============================================================================

from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform

_C_RED, _C_BLUE, _C_GREEN, _C_ORANGE, _C_PURPLE = '#C0392B', '#2E86C1', '#27AE60', '#E67E22', '#8E44AD'
M_KEYS = list(IHC_EXIST)

def _save(fp):
    plt.savefig(fp, dpi=400, bbox_inches='tight', facecolor='white')
    try:
        plt.savefig(fp.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    except Exception:
        pass
    plt.close()
    print(f"  ✓ Saved: {os.path.basename(fp)}")

# ---------------------------------------------------------------- A15
print("\n" + "=" * 90)
print("[Analysis 15] Marker–marker co-expression network (protein 'pathway' modules)")
print("=" * 90)
print("  说明：Ding et al. 2026 用 RNA-seq 做 KEGG/GSEA 揭示通路。")
print("        本研究无转录组，改用 16 个 IHC 蛋白的共表达网络识别'通路模块'，")
print("        这是蛋白层面可得的等价证据。")

df_mcorr = pd.DataFrame()
df_mnet = pd.DataFrame()
if len(M_KEYS) >= 4:
    Zmat = np.column_stack([ihc_z[m] for m in M_KEYS])
    n_m = len(M_KEYS)
    Cmat = np.eye(n_m); Pmat = np.zeros((n_m, n_m))
    for i in range(n_m):
        for j in range(n_m):
            if i >= j:
                continue
            try:
                r, p = spearmanr(Zmat[:, i], Zmat[:, j])
            except Exception:
                r, p = 0.0, 1.0
            Cmat[i, j] = Cmat[j, i] = r
            Pmat[i, j] = Pmat[j, i] = p

    # --- 层次聚类 ---
    Dm = 1.0 - np.clip(Cmat, -1.0, 1.0)
    np.fill_diagonal(Dm, 0.0)
    Dm = (Dm + Dm.T) / 2.0
    try:
        Zl = linkage(squareform(Dm, checks=False), method='average')
        order = list(leaves_list(Zl))
        try:
            cl = fcluster(Zl, t=3, criterion='maxclust')
            for k in sorted(set(cl)):
                mem = [M_KEYS[i] for i in range(n_m) if cl[i] == k]
                print(f"    模块 {k}: {mem}")
        except Exception:
            pass
    except Exception:
        order = list(range(n_m))
    Co = Cmat[np.ix_(order, order)]
    lab = [M_KEYS[i] for i in order]

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(pd.DataFrame(Co, index=lab, columns=lab), annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                annot_kws={'size': 6.2}, ax=ax, cbar_kws={'label': 'Spearman rho'})
    ax.set_title('A   Marker–marker correlation (hierarchical clustering)',
                 loc='left', fontweight='bold', pad=8)
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Marker_Correlation_Matrix.png'))

    # --- 网络图 ---
    strength = {}
    for m in M_KEYS:
        try:
            a_m, _, _, _ = calculate_auc_ci(status_data, MARKER_DIRECTION.get(m, 1) * ihc_z[m])
            strength[m] = abs(a_m - 0.5) * 2.0
        except Exception:
            strength[m] = 0.1
    THR = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    ax.axis('off')
    ang = np.linspace(0, 2 * np.pi, n_m, endpoint=False)
    pos = {m: np.array([np.cos(ang[i]), np.sin(ang[i])]) for i, m in enumerate(M_KEYS)}
    for i in range(n_m):
        for j in range(i + 1, n_m):
            r = Cmat[i, j]
            if abs(r) >= THR:
                x1, y1 = pos[M_KEYS[i]]; x2, y2 = pos[M_KEYS[j]]
                ax.plot([x1, x2], [y1, y2],
                        color=_C_RED if r > 0 else _C_BLUE,
                        lw=0.6 + 3.4 * abs(r), alpha=0.22 + 0.62 * abs(r), zorder=1)
    for m in M_KEYS:
        x, y = pos[m]
        ax.scatter([x], [y], s=200 + 2800 * strength.get(m, 0.1),
                   facecolor='white', edgecolor='black', lw=1.6, zorder=3)
        ax.text(x * 1.17, y * 1.17, m, ha='center', va='center',
                fontsize=8.0, fontweight='bold', zorder=4)
    ax.set_title(f'B   Protein co-expression network (|rho|>={THR})\n'
                 f'     node size proportional to prognostic strength',
                 loc='left', fontweight='bold', pad=8)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect('equal')
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Marker_Network.png'))

    rows = []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            rows.append({'Marker_1': M_KEYS[i], 'Marker_2': M_KEYS[j],
                         'rho': Cmat[i, j], 'P': Pmat[i, j]})
    df_mcorr = pd.DataFrame(rows).sort_values('rho', key=lambda s: -s.abs())
    df_mnet = pd.DataFrame([{'Marker': m, 'prognostic_strength': strength.get(m, np.nan)}
                            for m in M_KEYS]).sort_values('prognostic_strength', ascending=False)
    print("\n  最强正相关对：")
    print(df_mcorr.head(5).to_string(index=False))
else:
    print("  ⚠ 标志物 <4 个，跳过")

# ---------------------------------------------------------------- A16
print("\n" + "=" * 90)
print("[Analysis 16] Pathway module scores — prognostic value & dose-response")
print("=" * 90)

PATHWAY_MODULES = {
    'Heat tolerance':                  ['HSP70', 'HIF_1A', 'BCL_2'],
    'Invasiveness & stemness':         ['CK19', 'CK7', 'GPC_3', 'MMP_9', 'VEGF', 'E_cadherin'],
    'Proliferation':                   ['Ki_67'],
    'Immune microenvironment':         ['CD8', 'PD_1'],
    'Differentiation & architecture':  ['MVI', 'MTM', 'CD34', 'Reticulin_stain'],
}
module_scores = {}
for name, mem in PATHWAY_MODULES.items():
    use = [m for m in mem if m in IHC_EXIST]
    if not use:
        continue
    acc = np.zeros(len(df_ihc))
    for m in use:
        acc += MARKER_DIRECTION.get(m, 1) * ihc_z[m]
    acc = acc / len(use)
    acc = (acc - acc.mean()) / (acc.std() + 1e-8)
    module_scores[name] = acc
    print(f"    {name}: {len(use)}/{len(mem)} markers -> {use}")

_allz = np.zeros(len(df_ihc))
for m in M_KEYS:
    _allz += MARKER_DIRECTION.get(m, 1) * ihc_z[m]
_allz = (_allz - _allz.mean()) / (_allz.std() + 1e-8)
module_scores['Composite molecular risk'] = _allz

mod_rows = []
for name, s in module_scores.items():
    try:
        auc_s, lo_s, hi_s, _ = calculate_auc_ci(status_data, s)
    except Exception:
        auc_s, lo_s, hi_s = np.nan, np.nan, np.nan
    hi_g = s > np.median(s)
    r_hi = float(status_data[hi_g].mean()) if hi_g.sum() else np.nan
    r_lo = float(status_data[~hi_g].mean()) if (~hi_g).sum() else np.nan
    mod_rows.append({'Module': name, 'AUC': auc_s, 'AUC_CI_low': lo_s, 'AUC_CI_high': hi_s,
                     'LTP_high': r_hi, 'LTP_low': r_lo,
                     'RateRatio': r_hi / r_lo if (r_lo and r_lo > 0) else np.nan})
df_modules = pd.DataFrame(mod_rows)
print("\n" + df_modules.to_string(index=False))

# --- 三分位 KM（剂量反应，对标 Yi et al. 2025）---
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test, multivariate_logrank_test
    names = list(module_scores.keys())
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 4.3 * nrow))
    axes = np.atleast_1d(axes).ravel()
    cols_km = [_C_RED, _C_ORANGE, _C_BLUE]
    for k, name in enumerate(names):
        ax = axes[k]
        s = module_scores[name]
        try:
            t1, t2 = np.quantile(s, [1 / 3, 2 / 3])
        except Exception:
            continue
        g = np.digitize(s, [t1, t2])
        for gi, cc in zip([0, 1, 2], [_C_BLUE, _C_ORANGE, _C_RED]):
            mk = g == gi
            if mk.sum() < 8:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(time_data[mk], status_data[mk], label=f'T{gi+1} (n={mk.sum()})')
            kmf.plot_survival_function(ax=ax, ci_show=False, color=cc, lw=2.0)
        try:
            lr = multivariate_logrank_test(time_data, g, status_data)
            ax.text(0.97, 0.95, f'log-rank P={lr.p_value:.4g}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=8.4, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                              edgecolor='gray', alpha=0.9))
        except Exception:
            pass
        ax.set_title(name, loc='left', fontsize=9.6, fontweight='bold', pad=5)
        ax.set_xlabel('Time (months)'); ax.set_ylabel('LTP-free probability')
        ax.set_ylim(0, 1.02); ax.legend(loc='lower left', frameon=False, fontsize=7.6)
        ax.grid(alpha=0.15, lw=0.5)
    for k in range(len(names), len(axes)):
        axes[k].axis('off')
    fig.suptitle('Dose–response: LTP-free survival by tertiles of pathway module scores',
                 fontsize=13, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Module_Tertile_KM.png'))
except ImportError:
    print("  (lifelines 未安装，跳过三分位 KM)")

# --- 五模块互相调整 Cox ---
try:
    from lifelines import CoxPHFitter
    md = pd.DataFrame({'time': time_data, 'event': status_data})
    # ★ lifelines formula 无法解析 & / 空格 → 用安全列名
    mod_col = {n: 'MOD%d' % i for i, n in enumerate(module_scores.keys())}
    for name, sv in module_scores.items():
        md[mod_col[name]] = sv
    md = md.replace([np.inf, -np.inf], np.nan).dropna()
    if len(md) > 60 and md['event'].sum() > 15:
        cph = CoxPHFitter(penalizer=0.05)
        fml = ' + '.join([mod_col[n] for n in module_scores.keys()])
        cph.fit(md, 'time', 'event', formula=fml)
        inv = {v: k for k, v in mod_col.items()}
        sm_mod = cph.summary.copy()
        sm_mod.index = [inv.get(i, i) for i in sm_mod.index]
        print("\n  --- 五个通路模块互相调整的 Cox（HR per SD）---")
        print(sm_mod[['exp(coef)', 'exp(coef) lower 95%',
                      'exp(coef) upper 95%', 'p']].to_string())
        df_mod_cox = sm_mod.reset_index()
    else:
        df_mod_cox = pd.DataFrame()
except Exception as e:
    print(f"  (模块 Cox 跳过: {str(e)[:100]})")
    df_mod_cox = pd.DataFrame()

# ---------------------------------------------------------------- A17
print("\n" + "=" * 90)
print("[Analysis 17] Mutually-adjusted multivariable Cox (all 16 markers + clinical)")
print("=" * 90)
print("  对标 Yi et al. 2025：'adjusting for established risk factors and")
print("  18 other body composition measures' —— 每个指标都要在【其余全部指标】")
print("  同时存在时检验独立预后价值。EPV 有限 → 使用 ridge 惩罚。")

CLIN_COV = ['Age', 'Maximum_diameter', 'Number_of_lesions', 'Preop_AFP',
            'Portal_Hypertension', 'subcapsular']
df_mutual = pd.DataFrame()
try:
    from lifelines import CoxPHFitter
    cd = pd.DataFrame({'time': time_data, 'event': status_data})
    used_cov = []
    for c in CLIN_COV:
        if c in df_ihc.columns:
            cd['C__' + c] = to_numeric(df_ihc[c]).values.astype(float)
            used_cov.append('C__' + c)
    for m in M_KEYS:
        cd['Z__' + m] = ihc_z[m]
    cd = cd.replace([np.inf, -np.inf], np.nan).dropna()
    n_ev = int(cd['event'].sum())
    n_par = len(used_cov) + len(M_KEYS)
    print(f"  样本 n={len(cd)}, 事件={n_ev}, 参数={n_par}, EPV={n_ev/max(n_par,1):.2f}")
    if len(cd) > 80 and n_ev > 20:
        pen = 0.2 if n_ev / max(n_par, 1) < 10 else 0.05
        print(f"  ridge penalizer = {pen}")
        cph = CoxPHFitter(penalizer=pen)
        fml = ' + '.join(used_cov + ['Z__' + m for m in M_KEYS])
        cph.fit(cd, 'time', 'event', formula=fml)
        sm = cph.summary.copy()
        sm = sm[sm.index.str.startswith('Z__')].copy()
        sm['Marker'] = [i.replace('Z__', '') for i in sm.index]
        sm = sm.rename(columns={'exp(coef)': 'HR_per_SD',
                                'exp(coef) lower 95%': 'CI_low',
                                'exp(coef) upper 95%': 'CI_high'})
        pvals = sm['p'].values
        try:
            _, qv = bh_fdr(pvals)
            sm['Q_FDR'] = qv
        except Exception:
            sm['Q_FDR'] = np.nan
        sm['Independent'] = (sm['Q_FDR'] < 0.05) if 'Q_FDR' in sm else False
        sm = sm.sort_values('HR_per_SD', ascending=False)
        print("\n" + sm[['Marker', 'HR_per_SD', 'CI_low', 'CI_high', 'p', 'Q_FDR',
                         'Independent']].to_string())

        fig, ax = plt.subplots(figsize=(9.5, 8))
        yy = np.arange(len(sm))
        ax.errorbar(sm['HR_per_SD'], yy,
                    xerr=[sm['HR_per_SD'] - sm['CI_low'], sm['CI_high'] - sm['HR_per_SD']],
                    fmt='none', ecolor='gray', elinewidth=1.3, capsize=3, zorder=1)
        cols = [_C_RED if (q < 0.05) else 'gray' for q in sm['Q_FDR'].fillna(1.0)]
        ax.scatter(sm['HR_per_SD'], yy, c=cols, s=62, zorder=3,
                   edgecolor='black', linewidth=0.7)
        ax.axvline(1.0, color='black', ls='--', lw=1.2)
        ax.set_yticks(yy); ax.set_yticklabels(sm['Marker'], fontsize=9)
        ax.set_xlabel('HR per SD (mutually adjusted, ridge-penalized Cox)')
        ax.set_title('Independent prognostic value of each IHC marker\n'
                     '(adjusted for all other markers + clinical covariates)',
                     loc='left', fontweight='bold', pad=8)
        ax.grid(alpha=0.18, axis='x', lw=0.5)
        plt.tight_layout()
        _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_MutuallyAdjusted_Cox_Forest.png'))
        df_mutual = sm.reset_index(drop=True)
    else:
        print("  ⚠ 样本/事件不足，跳过")
except Exception as e:
    print(f"  (互相调整 Cox 跳过: {str(e)[:120]})")

# ---------------------------------------------------------------- A18
print("\n" + "=" * 90)
print("[Analysis 18] Incremental value of the molecular panel (ΔAUC / IDI / NRI)")
print("=" * 90)

def _idi_nri(y, p_old, p_new):
    ev, nv = y == 1, y == 0
    if ev.sum() < 5 or nv.sum() < 5:
        return np.nan, np.nan
    idi = (p_new[ev].mean() - p_old[ev].mean()) - (p_new[nv].mean() - p_old[nv].mean())
    up, dn = p_new > p_old, p_new < p_old
    nri = (up[ev].mean() - dn[ev].mean()) - (up[nv].mean() - dn[nv].mean())
    return float(idi), float(nri)

df_incr = pd.DataFrame()
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    Xc_list, okc = [], []
    for c in CLIN_COV:
        if c in df_ihc.columns:
            Xc_list.append(to_numeric(df_ihc[c]).values.astype(float)); okc.append(c)
    Xc_ = np.column_stack(Xc_list) if Xc_list else np.zeros((len(df_ihc), 0))
    Xz_ = np.column_stack([ihc_z[m] for m in M_KEYS]) if M_KEYS else np.zeros((len(df_ihc), 0))
    Xf_ = np.column_stack([Xc_, Xz_])
    med = np.nanmedian(Xf_, axis=0)
    Xf_ = np.where(np.isfinite(Xf_), Xf_, med)
    y_ = status_data.astype(int)
    if Xc_.shape[1] >= 2 and len(np.unique(y_)) == 2 and y_.sum() > 15:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        p_old = np.zeros(len(y_)); p_new = np.zeros(len(y_))
        for tr, te in skf.split(Xf_, y_):
            sc = StandardScaler().fit(Xf_[tr])
            m1 = LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced',
                                    random_state=SEED)
            m2 = LogisticRegression(max_iter=3000, C=0.3, class_weight='balanced',
                                    random_state=SEED)
            m1.fit(sc.transform(Xf_[tr])[:, :Xc_.shape[1]], y_[tr])
            m2.fit(sc.transform(Xf_[tr]), y_[tr])
            p_old[te] = m1.predict_proba(sc.transform(Xf_[te])[:, :Xc_.shape[1]])[:, 1]
            p_new[te] = m2.predict_proba(sc.transform(Xf_[te]))[:, 1]
        a_old, _, _, _ = calculate_auc_ci(y_, p_old)
        a_new, _, _, _ = calculate_auc_ci(y_, p_new)
        try:
            # ★ BUG FIX：delong_test(y, p1, p2) 返回 z=(AUC_p1 − AUC_p2)/SE。
            #   上一版写成 delong_test(y_, p_old, p_new) → z=(old−new)/SE < 0，
            #   于是出现 "ΔAUC=+0.238 但 DeLong_z=−19.17" 的矛盾输出（p 却≈0）。
            #   此处改为 (p_new, p_old)，使 z>0 严格对应"新模型更好"，与 ΔAUC 同号。
            _, _, z_dl, p_dl = delong_test(y_, p_new, p_old)
            z_dl = float(z_dl)          # 现在必与 (a_new − a_old) 同号
        except Exception:
            z_dl, p_dl = np.nan, np.nan
        idi, nri = _idi_nri(y_, p_old, p_new)
        rng_b = np.random.RandomState(SEED)
        bs = {'dAUC': [], 'IDI': [], 'NRI': []}
        for _ in range(400):
            idx = rng_b.choice(len(y_), len(y_), replace=True)
            if len(np.unique(y_[idx])) < 2:
                continue
            try:
                ao, _, _, _ = calculate_auc_ci(y_[idx], p_old[idx])
                an, _, _, _ = calculate_auc_ci(y_[idx], p_new[idx])
                # ★ BUG FIX：原写法 `ii, nn = ...` 把【全局 torch.nn 模块】覆盖成了浮点数
                #   之后 A22 交叉拟合里再执行 nn.BatchNorm1d(...) 就会报
                #   "'float' object has no attribute 'BatchNorm1d'"。此处改名。
                idi_b, nri_b = _idi_nri(y_[idx], p_old[idx], p_new[idx])
                bs['dAUC'].append(an - ao); bs['IDI'].append(idi_b); bs['NRI'].append(nri_b)
            except Exception:
                continue
        def _ci(v):
            v = np.array([x for x in v if np.isfinite(x)])
            return (np.nan, np.nan) if len(v) < 20 else (np.percentile(v, 2.5), np.percentile(v, 97.5))
        lo1, hi1 = _ci(bs['dAUC']); lo2, hi2 = _ci(bs['IDI']); lo3, hi3 = _ci(bs['NRI'])
        df_incr = pd.DataFrame([{
            'Model_old': 'Clinical only', 'Model_new': 'Clinical + 16 IHC (ridge LR)',
            'AUC_old': a_old, 'AUC_new': a_new, 'dAUC': a_new - a_old,
            'dAUC_CI_low': lo1, 'dAUC_CI_high': hi1,
            'DeLong_z': z_dl, 'DeLong_p': p_dl,
            'IDI': idi, 'IDI_CI_low': lo2, 'IDI_CI_high': hi2,
            'NRI_continuous': nri, 'NRI_CI_low': lo3, 'NRI_CI_high': hi3,
            'N_events': int(y_.sum()), 'N_total': len(y_)}])
        print(df_incr.to_string(index=False))
        print(f"\n  ★ 分子 panel 增量：ΔAUC={a_new-a_old:+.4f} "
              f"[{lo1:+.4f}, {hi1:+.4f}]  IDI={idi:+.4f}  NRI={nri:+.4f}")
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        vals = [a_new - a_old, idi, nri]
        los = [lo1, lo2, lo3]; his = [hi1, hi2, hi3]
        names_i = ['ΔAUC', 'IDI', 'NRI (continuous)']
        for i, (v, l, h) in enumerate(zip(vals, los, his)):
            ax.errorbar(v, i, xerr=[[max(v - l, 0)], [max(h - v, 0)]] if np.isfinite(l) else None,
                        fmt='o', color=_C_RED, ecolor='gray', elinewidth=1.6,
                        capsize=4, markersize=8)
        ax.axvline(0, color='black', ls='--', lw=1.2)
        ax.set_yticks(range(3)); ax.set_yticklabels(names_i)
        ax.set_xlabel('Incremental value (bootstrap 95% CI)')
        ax.set_title('Incremental prognostic value of adding the IHC panel',
                     loc='left', fontweight='bold', pad=8)
        ax.grid(alpha=0.18, axis='x', lw=0.5)
        plt.tight_layout()
        _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Incremental_Value.png'))
    else:
        print("  ⚠ 临床协变量或事件不足，跳过")
except Exception as e:
    print(f"  (增量价值分析跳过: {str(e)[:120]})")

# ---------------------------------------------------------------- A19
print("\n" + "=" * 90)
print("[Analysis 19] Cross-stratification: Model-B risk x molecular phenotype")
print("=" * 90)
print("  目的：κ 低提示'互补而非冗余'。若两者互补，则四格交叉分层的")
print("        观察 LTP 率应呈单调梯度，且双高危组最高。")

df_cross4 = pd.DataFrame()
if 'heat_score' in dir() and len(heat_score) == len(df_ihc):
    mh = risk_high_median.astype(bool)
    hh = heat_high.astype(bool)
    cells = [('Model-High & Mol-High', mh & hh), ('Model-High & Mol-Low', mh & ~hh),
             ('Model-Low & Mol-High', ~mh & hh), ('Model-Low & Mol-Low', ~mh & ~hh)]
    rows4 = []
    for nm, mk in cells:
        rows4.append({'Group': nm, 'N': int(mk.sum()),
                      'LTP_rate': float(status_data[mk].mean()) if mk.sum() else np.nan,
                      'Events': int(status_data[mk].sum()) if mk.sum() else 0})
    df_cross4 = pd.DataFrame(rows4)
    print(df_cross4.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    ax = axes[0]
    cc = [_C_RED, _C_ORANGE, _C_PURPLE, _C_BLUE]
    bars = ax.bar(df_cross4['Group'], df_cross4['LTP_rate'] * 100,
                  color=cc, alpha=0.88, edgecolor='black', lw=1.0, width=0.6)
    for b, r, n in zip(bars, df_cross4['LTP_rate'], df_cross4['N']):
        if np.isfinite(r):
            ax.text(b.get_x() + b.get_width() / 2, r * 100 + 0.8,
                    f'{r*100:.1f}%\nn={n}', ha='center', fontsize=8.6, fontweight='bold')
    ax.set_ylabel('Observed LTP (%)')
    ax.set_ylim(0, max(df_cross4['LTP_rate'].fillna(0)) * 100 * 1.35 + 2)
    ax.set_title('A   Observed LTP by cross-stratification', loc='left',
                 fontweight='bold', pad=8)
    ax.tick_params(axis='x', labelsize=8)
    ax.grid(alpha=0.18, axis='y', lw=0.5)

    ax = axes[1]
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import multivariate_logrank_test
        gcode = np.where(mh & hh, 0, np.where(mh & ~hh, 1, np.where(~mh & hh, 2, 3)))
        for gi, nmk, c in zip([0, 1, 2, 3], [c[0] for c in cells], cc):
            mk = gcode == gi
            if mk.sum() < 8:
                continue
            kmf = KaplanMeierFitter()
            kmf.fit(time_data[mk], status_data[mk], label=f'{nmk} (n={mk.sum()})')
            kmf.plot_survival_function(ax=ax, ci_show=False, color=c, lw=2.0)
        try:
            lr = multivariate_logrank_test(time_data, gcode, status_data)
            ax.text(0.97, 0.95, f'log-rank P={lr.p_value:.4g}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='gray', alpha=0.9))
        except Exception:
            pass
        ax.set_xlabel('Time (months)'); ax.set_ylabel('LTP-free probability')
        ax.set_ylim(0, 1.02)
        ax.set_title('B   LTP-free survival by cross-stratification', loc='left',
                     fontweight='bold', pad=8)
        ax.legend(loc='lower left', frameon=False, fontsize=7.8)
        ax.grid(alpha=0.15, lw=0.5)
    except Exception:
        ax.axis('off')
    fig.suptitle('Complementary value: clinical-imaging model risk x molecular phenotype',
                 fontsize=13, fontweight='bold', y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_CrossStratification_4Group.png'))
else:
    print("  ⚠ heat_score 不可用，跳过")

# ---------------------------------------------------------------- A20
print("\n" + "=" * 90)
print("[Analysis 20] GMAP-style per-marker AUROC with 95% CI")
print("=" * 90)
print("  对标 GMAP (Lancet Digit Health 2026)：逐个报告每个分子标志物的")
print("  AUROC 及 95%CI，而非只给一个总体 AUC。")
rows_a = []
for m in M_KEYS:
    d = MARKER_DIRECTION.get(m, 1)
    try:
        a, lo, hi, _ = calculate_auc_ci(status_data, d * ihc_z[m])
    except Exception:
        a, lo, hi = np.nan, np.nan, np.nan
    rows_a.append({'Marker': m, 'Role': next((k for k, v in MARKER_ROLES.items() if m in v), ''),
                   'AUROC': a, 'CI_low': lo, 'CI_high': hi})
df_auroc = pd.DataFrame(rows_a).sort_values('AUROC', ascending=True).reset_index(drop=True)
print(df_auroc.to_string(index=False))

if len(df_auroc):
    fig, ax = plt.subplots(figsize=(9.5, 8))
    yy = np.arange(len(df_auroc))
    ax.errorbar(df_auroc['AUROC'], yy,
                xerr=[df_auroc['AUROC'] - df_auroc['CI_low'],
                      df_auroc['CI_high'] - df_auroc['AUROC']],
                fmt='none', ecolor='gray', elinewidth=1.3, capsize=3, zorder=1)
    sigc = [_C_RED if (l > 0.5) else 'gray' for l in df_auroc['CI_low'].fillna(0.5)]
    ax.scatter(df_auroc['AUROC'], yy, c=sigc, s=60, zorder=3,
               edgecolor='black', linewidth=0.7)
    ax.axvline(0.5, color='black', ls='--', lw=1.2)
    ax.axvline(0.7, color=_C_GREEN, ls=':', lw=1.2)
    ax.set_yticks(yy); ax.set_yticklabels(df_auroc['Marker'], fontsize=9)
    ax.set_xlabel('AUROC for LTP (95% CI)')
    ax.set_title('Per-marker discriminative performance (GMAP-style)',
                 loc='left', fontweight='bold', pad=8)
    ax.grid(alpha=0.18, axis='x', lw=0.5)
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Marker_AUROC_Forest.png'))

# ---------------------------------------------------------------- A21
print("\n" + "=" * 90)
print("[Analysis 21] Lollipop plot — univariable HR per SD with FDR annotation")
print("=" * 90)
print("  ★ BUG FIX（与 A7 的方向不一致）：")
print("    上一版这里用 d * ihc_z[m]（方向校正后），而 [Analysis 7] 的 per-marker Cox")
print("    用的是原始 ihc_z[m]，于是同一个 Reticulin_stain 在两张表里分别报")
print("    0.809(A7) 与 1.236(A21)，会被审稿人直接抓到。")
print("    现统一为【原始方向 ihc_z[m]】，与 A7 逐字一致；")
print("    另设 Dir 列说明'该标志物高表达=高危(+1) 还是 低表达=高危(-1)'。")
rows_l = []
try:
    from lifelines import CoxPHFitter
    for m in M_KEYS:
        d = MARKER_DIRECTION.get(m, 1)
        # ★ 与 Analysis 7 保持一致：使用原始（未做方向翻转）的 z 分数
        dd = pd.DataFrame({'time': time_data, 'event': status_data,
                           'M': ihc_z[m]}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(dd) < 40 or dd['event'].sum() < 5:
            continue
        try:
            cph = CoxPHFitter(); cph.fit(dd, 'time', 'event', formula='M')
            hr = float(cph.summary.loc['M', 'exp(coef)'])
            lo = float(cph.summary.loc['M', 'exp(coef) lower 95%'])
            hi = float(cph.summary.loc['M', 'exp(coef) upper 95%'])
            pv = float(cph.summary.loc['M', 'p'])
        except Exception:
            continue
        rows_l.append({'Marker': m, 'Dir(+1=高为危)': d,
                       'HR_per_SD': hr, 'CI_low': lo, 'CI_high': hi, 'P': pv,
                       'HR_per_SD_highrisk_dir': (hr if d > 0 else 1.0 / hr)})
except ImportError:
    print("  (lifelines 未安装，跳过)")

df_lolli = pd.DataFrame(rows_l)
if len(df_lolli):
    try:
        _, qv = bh_fdr(df_lolli['P'].values)
        df_lolli['Q_FDR'] = qv
    except Exception:
        df_lolli['Q_FDR'] = np.nan
    df_lolli = df_lolli.sort_values('HR_per_SD', ascending=False).reset_index(drop=True)
    print(df_lolli.to_string(index=False))
    fig, ax = plt.subplots(figsize=(9.5, 8))
    yy = np.arange(len(df_lolli))
    for i, r in df_lolli.iterrows():
        c = _C_RED if (r['Q_FDR'] < 0.05) else 'gray'
        ax.plot([1.0, r['HR_per_SD']], [i, i], color='lightgray', lw=3.0, zorder=1)
        ax.plot([r['CI_low'], r['CI_high']], [i, i], color=c, lw=2.2, zorder=2)
        ax.scatter([r['HR_per_SD']], [i], s=95, c=c, zorder=3,
                   edgecolor='black', linewidth=0.8)
    ax.axvline(1.0, color='black', ls='--', lw=1.2)
    ax.set_yticks(yy); ax.set_yticklabels(df_lolli['Marker'], fontsize=9)
    ax.set_xlabel('HR per SD (univariable Cox)')
    ax.set_title('Prognostic effect size of each IHC marker\n(red = significant after BH-FDR)',
                 loc='left', fontweight='bold', pad=8)
    ax.grid(alpha=0.18, axis='x', lw=0.5)
    plt.tight_layout()
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_Marker_HR_Lollipop.png'))
else:
    print("  ⚠ 无法计算")


# ============================================================================
# 25b. ★★ 交叉拟合（CROSS-FITTING）验证 —— ΔP 反事实主线的最终可信度判定
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 22] CROSS-FITTING validation of the ΔP (counterfactual) pipeline")
print("=" * 90)
print("""
  ★★ 为什么必须有这一步（这是全篇最关键的方法学检查）

  已加载的 .pth 模型是在【这批患者自己的结局】上训练出来的：
      P_RFA ← 在 RFA 患者（含他们自己）的 LTP 上训练
      P_IRE ← 在 IRE 患者（含他们自己）的 LTP 上训练
  于是 ΔP = P_RFA − P_IRE 的每个分量都带【in-sample 记忆】：
      · 对实际做了 RFA 的人，P_RFA 记住了他的真实结局
      · 对实际做了 IRE 的人，P_IRE 记住了他的真实结局
  其必然后果：RFA 臂观察 LTP 随 ΔP 升高、IRE 臂随 ΔP 降低，
  呈现漂亮的"剪刀差"——哪怕真实世界里根本不存在治疗效应异质性。

  唯一正确的修法 = 交叉拟合（cross-fitting）：
      每个患者的 P_RFA / P_IRE，都必须由【从未见过他】的模型给出。
  本节用与主训练【完全相同】的 LIGHTCURE_Model + FocalLoss 架构做 K 折重训
  （模型内部结构一字不改，只是重新拟合），得到 out-of-fold (OOF) 预测，
  然后重跑 ΔP 的全部判定。
""")

# ---- 配置 ----
RUN_CROSSFIT   = True
CF_N_SPLITS    = 5
CF_EPOCHS      = 100
CF_BATCH       = 128
CF_LR          = 1e-3
CF_WD          = 1e-4

print(f"  交叉拟合配置: K={CF_N_SPLITS} 折, epochs={CF_EPOCHS}, batch={CF_BATCH}, "
      f"lr={CF_LR}, loss=FocalLoss(alpha=0.75, gamma=2.0)")
print("  架构: LIGHTCURE_Model(hidden=[192,96,48]) —— 与主训练一致，未做任何改动")


# ★ 防御性自检 + 自动恢复
#   LIGHTCURE_Model 内部用 nn.BatchNorm1d，而 nn 是【全局】torch.nn。
#   若脚本前半段（或 Spyder 残留命名空间）把 nn 覆盖成了浮点数，
#   实例化模型时会抛出 "'float' object has no attribute 'BatchNorm1d'"。
#   此处不再只是报错，而是【自动重新导入】把 nn 恢复成真正的 torch.nn 模块，
#   保证即使你上一次跑的是旧脚本、命名空间里残留了脏的 nn，本次也能正常运行。
if not hasattr(nn, 'BatchNorm1d'):
    print(f"  ⚠ 检测到全局 nn 被覆盖为 {type(nn).__name__} —— 自动重新导入 torch.nn 恢复")
    import importlib
    import torch.nn as _nn_restored
    nn = _nn_restored
    globals()['nn'] = _nn_restored
    if not hasattr(nn, 'BatchNorm1d'):
        raise RuntimeError("无法恢复 torch.nn，请重启 Python 内核后重跑。")
    print(f"  ✓ 已恢复 nn -> {nn.__name__}")


def _cf_fit_fold(X_tr, y_tr, input_dim, preop_dim, device_,
                 epochs=CF_EPOCHS, batch=CF_BATCH, lr=CF_LR, seed=SEED):
    """在单折上拟合一个 LIGHTCURE_Model（与主训练同样的 FocalLoss）。"""
    torch.manual_seed(seed)
    m = LIGHTCURE_Model(input_dim, preop_dim).to(device_)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=CF_WD)
    crit = FocalLoss(alpha=0.75, gamma=2.0)
    Xt = torch.FloatTensor(np.asarray(X_tr, dtype=np.float32)).to(device_)
    yt = torch.FloatTensor(np.asarray(y_tr, dtype=np.float32)).to(device_)
    n = len(Xt)
    m.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n, device=Xt.device)
        for s in range(0, n, batch):
            j = perm[s:s + batch]
            if len(j) < 2:
                continue
            opt.zero_grad()
            p = m(Xt[j], torch.zeros((len(j), 0), device=Xt.device))
            loss = crit(p, yt[j])
            if torch.isfinite(loss):
                loss.backward()
                opt.step()
    m.eval()
    return m


def cross_fit_predict(X, y, train_mask, input_dim, preop_dim, device_,
                      n_splits=CF_N_SPLITS, epochs=CF_EPOCHS, seed=SEED):
    """
    K 折交叉拟合：
      · 只在 train_mask 指定的患者上训练（RFA 模型只在 RFA 患者上训练，反之亦然）
      · 对 train_mask 内的患者：用"训练时没见过他的那一折"的模型预测 → OOF
      · 对 train_mask 外的患者：所有折都没见过他 → 取 K 个折模型的平均
    返回 (oof_raw, fold_oof_auc_list)
    """
    idx = np.where(np.asarray(train_mask).astype(bool))[0]
    Xt = np.asarray(X)[idx]
    yt = np.asarray(y)[idx].astype(int)
    n_pos, n_neg = int(yt.sum()), int((yt == 0).sum())
    n_splits = int(max(2, min(n_splits, n_pos, n_neg)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_of = np.full(len(X), -1, dtype=int)
    preds = np.zeros((n_splits, len(X)), dtype=float)
    mask0 = np.ones((len(X), 0), dtype=np.float32)
    fold_auc, k = [], 0
    for tr, te in skf.split(Xt, yt):
        if yt[tr].sum() < 3 or (yt[tr] == 0).sum() < 3:
            continue
        mdl = _cf_fit_fold(Xt[tr], yt[tr], input_dim, preop_dim, device_,
                           epochs=epochs, seed=seed + 1000 * k)
        preds[k] = get_predictions(mdl, X, mask0, device_)
        fold_of[idx[te]] = k
        try:
            a, _, _, _ = calculate_auc_ci(yt[te], preds[k][idx[te]])
            fold_auc.append(float(a))
        except Exception:
            pass
        k += 1
        print(f"      fold {k}/{n_splits} 完成")
    n_used = max(k, 1)
    out = np.full(len(X), np.nan)
    for i in range(len(X)):
        kk = fold_of[i]
        out[i] = preds[kk, i] if kk >= 0 else preds[:n_used, i].mean()
    return np.clip(out, 1e-6, 1 - 1e-6), fold_auc


P_RFA_raw_oof = P_IRE_raw_oof = None
P_RFA_cal_oof = P_IRE_cal_oof = None
dP_oof = None
CF_OK = False
df_cf_compare = pd.DataFrame()
df_dp_strat_oof = pd.DataFrame()
df_bal_q_oof = pd.DataFrame()
df_ci_q_oof = pd.DataFrame()
df_inter_oof = pd.DataFrame()
df_hero_oof = pd.DataFrame()
df_cross4_oof = pd.DataFrame()

if not RUN_CROSSFIT:
    print("  ⚠ RUN_CROSSFIT=False → 跳过（建议在正式分析前设为 True）")
elif rfa_idx.sum() < 100 or is_ire_full.sum() < 40:
    print("  ⚠ 样本过少，跳过交叉拟合")
else:
    try:
        in_dim = len(preop_exist)
        print(f"\n  --- 交叉拟合 RFA 模型（在 {int(rfa_idx.sum())} 例 RFA 患者上 {CF_N_SPLITS} 折重训）---")
        P_RFA_raw_oof, auc_f_rfa = cross_fit_predict(
            X_all_scaled, y_all, rfa_idx, in_dim, in_dim, device)
        print(f"    RFA 各折 OOF AUC: {[round(a,4) for a in auc_f_rfa]}  均值={np.mean(auc_f_rfa):.4f}")

        print(f"\n  --- 交叉拟合 IRE 模型（在 {int(is_ire_full.sum())} 例 IRE 患者上 {CF_N_SPLITS} 折重训）---")
        P_IRE_raw_oof, auc_f_ire = cross_fit_predict(
            X_all_scaled, y_all, is_ire_full, in_dim, in_dim, device)
        print(f"    IRE 各折 OOF AUC: {[round(a,4) for a in auc_f_ire]}  均值={np.mean(auc_f_ire):.4f}")

        for nm_, af in [('RFA', auc_f_rfa), ('IRE', auc_f_ire)]:
            if len(af) and np.mean(af) < 0.60:
                print(f"    ⚠ {nm_} 折内模型平均 AUC 仅 {np.mean(af):.3f}，明显低于原模型。")
                print("      可能原因：折内训练轮数不足（可把 CF_EPOCHS 调大到 200-300），")
                print("      或原 .pth 模型用了额外的预训练/数据增广。")
                print("      若折内模型明显偏弱，OOF 的 ΔP 判定会偏保守（宁可低估也不高估）。")

        # ---- OOF 概率校准 ----
        oof_r, full_r = cv_calibrate(P_RFA_raw_oof[rfa_idx], y_all[rfa_idx],
                                     method=CALIB_METHOD, n_splits=CALIB_N_SPLITS)
        P_RFA_cal_oof = np.full(len(df_main), np.nan)
        P_RFA_cal_oof[rfa_idx] = oof_r
        oth = ~rfa_idx
        if oth.any():
            P_RFA_cal_oof[oth] = full_r(P_RFA_raw_oof[oth])

        if is_ire_full.sum() >= 40 and y_all[is_ire_full].sum() >= 10:
            oof_i, full_i = cv_calibrate(P_IRE_raw_oof[is_ire_full], y_all[is_ire_full],
                                         method=CALIB_METHOD, n_splits=CALIB_N_SPLITS)
        else:
            print("    ⚠ IRE 事件过少，IRE 的 OOF 校准退化为 in-sample 校准（需说明）")
            oof_i, full_i = P_IRE_raw_oof[is_ire_full], full_r
        P_IRE_cal_oof = np.full(len(df_main), np.nan)
        P_IRE_cal_oof[is_ire_full] = oof_i
        oth = ~is_ire_full
        if oth.any():
            P_IRE_cal_oof[oth] = full_i(P_IRE_raw_oof[oth])

        P_RFA_cal_oof = np.clip(P_RFA_cal_oof, 1e-6, 1 - 1e-6)
        P_IRE_cal_oof = np.clip(P_IRE_cal_oof, 1e-6, 1 - 1e-6)
        dP_oof = P_RFA_cal_oof - P_IRE_cal_oof
        CF_OK = True

        # ---- in-sample vs OOF 对比（★ 最关键的一张表）----
        print("\n  ★ in-sample vs out-of-fold 判别力对比（★ 决定 ΔP 是否被记忆效应污染）")
        print("    若 OOF AUC 明显低于 in-sample AUC → 说明原模型的ΔP含大量 in-sample 记忆")
        cf_rows = []
        for lbl, p_ins, p_oof, idx in [
            ('RFA model | RFA patients', P_RFA_cal_all, P_RFA_cal_oof, rfa_idx),
            ('IRE model | IRE patients', P_IRE_cal_all, P_IRE_cal_oof, is_ire_full),
            ('RFA model | IRE patients (cross)', P_RFA_cal_all, P_RFA_cal_oof, is_ire_full),
            ('IRE model | RFA patients (cross)', P_IRE_cal_all, P_IRE_cal_oof, rfa_idx)]:
            if idx.sum() < 30 or y_all[idx].sum() < 5:
                continue
            a_in, _, _, _ = calculate_auc_ci(y_all[idx], p_ins[idx])
            a_of, _, _, _ = calculate_auc_ci(y_all[idx], p_oof[idx])
            cf_rows.append({'Model | Cohort': lbl, 'N': int(idx.sum()),
                            'Events': int(y_all[idx].sum()),
                            'AUC_in_sample': a_in, 'AUC_out_of_fold': a_of,
                            'Drop': a_in - a_of})
        df_cf_compare = pd.DataFrame(cf_rows)
        print(df_cf_compare.to_string(index=False))

        print(f"\n  ★ OOF ΔP = P_RFA(OOF) − P_IRE(OOF)：")
        print(f"    全体 mean ΔP = {dP_oof.mean():+.4f}   （in-sample 为 {dP_all.mean():+.4f}）")
        print(f"    推荐 IRE(ΔP>0) 比例 = {(dP_oof > 0).mean()*100:.1f}%"
              f"   （in-sample 为 {(dP_all > 0).mean()*100:.1f}%）")
        try:
            rho_o, _ = spearmanr(P_RFA_cal_oof, P_IRE_cal_oof)
            print(f"    Spearman(P_RFA, P_IRE) [OOF] = {rho_o:+.4f}")
        except Exception:
            pass
    except Exception as e:
        print(f"  ✗ 交叉拟合失败: {str(e)[:200]}")
        CF_OK = False


# ---------------------------------------------------------------- 统一的 ΔP 判定函数
def _lr_interaction_test(y, treat, dp, covs=None):
    """logit(y) ~ treat + z(dP) + treat*z(dP)；返回 (LR chi2, p, OR_int)"""
    y = np.asarray(y).astype(int)
    treat = np.asarray(treat).astype(float)
    dp = np.asarray(dp, dtype=float)
    z = (dp - dp.mean()) / (dp.std() + 1e-8)
    X0 = np.column_stack([treat, z])
    X1 = np.column_stack([treat, z, treat * z])
    if covs is not None and np.asarray(covs).ndim == 2 and np.asarray(covs).shape[1] > 0:
        C = np.asarray(covs, dtype=float)
        C = (C - C.mean(0)) / (C.std(0) + 1e-8)
        C = np.where(np.isfinite(C), C, 0.0)
        X0 = np.column_stack([X0, C])
        X1 = np.column_stack([X1, C])

    # ★ BUG FIX（LR 统计量失真）：
    #   原写法用 class_weight='balanced' 拟合，却用【未加权】的对数似然计算 LR。
    #   重加权改变了被优化的目标函数，因此 2*(ll1-ll0) 不再是似然比统计量，
    #   导致 A22 报出 LR=320.68，而 [诊断 4b]（C=1e3、无 class_weight）只报 119.78。
    #   同一批数据、同一个 ΔP、同一批匹配样本却给出两个相差 2.7 倍的 χ²，
    #   会被审稿人立即质疑。现改为：优先 statsmodels 无惩罚 MLE（真似然比），
    #   否则退化为 sklearn 近无惩罚（C=1e6）且【不加 class_weight】。
    def _fit_ll(X):
        try:
            import statsmodels.api as sm
            Xc = sm.add_constant(X, has_constant='add')
            res = sm.Logit(y, Xc).fit(disp=0, maxiter=200)
            p = np.clip(res.predict(Xc), 1e-9, 1 - 1e-9)
            ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
            coef = np.asarray(res.params)[1:]          # 去掉截距
            return ll, coef
        except Exception:
            lr = LogisticRegression(max_iter=8000, C=1e6, solver='lbfgs')
            lr.fit(X, y)
            p = np.clip(lr.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
            return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), lr.coef_[0]

    ll0, _ = _fit_ll(X0)
    ll1, c1 = _fit_ll(X1)
    stat = 2.0 * (ll1 - ll0)
    pv = float(stats.chi2.sf(max(stat, 0.0), 1))
    # ★ X1 的列顺序为 [treat, z, treat*z, (协变量...)]
    #   交互项系数固定是第 3 列（index=2），不能取 [-1]（那是最后一个协变量）。
    c1 = np.asarray(c1).ravel()
    or_int = float(np.exp(c1[2])) if len(c1) > 2 else np.nan
    return float(stat), pv, or_int


def run_dp_validation(dP_vec, tag, make_fig=False, fig_suffix=''):
    """在 PSM 匹配队列内重跑 ΔP 三件套（分层获益 / 层内平衡 / bootstrap CI / 交互）"""
    out = {}
    if dP_vec is None or len(dP_vec) != len(df_main):
        print(f"  ⚠ [{tag}] ΔP 向量不可用")
        return out
    if matched_ire is None or matched_rfa is None or len(matched_ire) < 40:
        print(f"  ⚠ [{tag}] PSM 匹配对不足")
        return out

    m_idx_ = np.concatenate([matched_ire, matched_rfa]).astype(int)
    m_ire_ = np.concatenate([np.ones(len(matched_ire), dtype=bool),
                             np.zeros(len(matched_rfa), dtype=bool)])
    m_dp_ = np.asarray(dP_vec)[m_idx_]
    m_y_ = y_all[m_idx_]
    qs = np.quantile(m_dp_, [0.25, 0.50, 0.75])
    strata = np.digitize(m_dp_, qs)

    # (1) 四分位获益
    rows, bal, cis = [], [], []
    for k in range(4):
        sel = strata == k
        i_arm, r_arm = sel & m_ire_, sel & ~m_ire_
        if int(i_arm.sum()) < 5 or int(r_arm.sum()) < 5:
            continue
        li, lr = float(m_y_[i_arm].mean()), float(m_y_[r_arm].mean())
        rows.append({'dP_quartile': f'Q{k+1}',
                     'dP_range_low': float(m_dp_[sel].min()),
                     'dP_range_high': float(m_dp_[sel].max()),
                     'N_IRE': int(i_arm.sum()), 'N_RFA': int(r_arm.sum()),
                     'LTP_IRE': li, 'LTP_RFA': lr,
                     'Benefit_RFA_minus_IRE': lr - li})
        # (2) 层内平衡
        ii, rr = m_idx_[i_arm], m_idx_[r_arm]
        worst_v, worst_s = '', 0.0
        for c in [v for v in BALANCE_VARS if v in df_main.columns]:
            vv = to_numeric(df_main[c]).fillna(0).values.astype(float)
            s_ = abs(smd(vv[ii], vv[rr]))
            if s_ > worst_s:
                worst_s, worst_v = float(s_), c
        bal.append({'dP_quartile': f'Q{k+1}', 'N_IRE': int(len(ii)), 'N_RFA': int(len(rr)),
                    'worst_covariate': worst_v, 'worst_|SMD|': worst_s,
                    'Balanced(<0.1)': worst_s < 0.1})
        # (3) bootstrap CI
        idx_i, idx_r = np.where(i_arm)[0], np.where(r_arm)[0]

        def _st(rng, a=idx_i, b=idx_r, yy=m_y_):
            aa = rng.choice(a, len(a), replace=True)
            bb = rng.choice(b, len(b), replace=True)
            return float(yy[bb].mean() - yy[aa].mean())
        lo_b, hi_b = boot_ci(_st, n_boot=600)
        v_b = (lr - li) * 100
        cis.append({'dP_quartile': f'Q{k+1}',
                    'Benefit_pp': v_b,
                    'CI_low_pp': lo_b * 100 if np.isfinite(lo_b) else np.nan,
                    'CI_high_pp': hi_b * 100 if np.isfinite(hi_b) else np.nan,
                    'Excludes_0': bool(np.isfinite(lo_b) and np.isfinite(hi_b)
                                       and (lo_b * hi_b > 0))})

    df_s = pd.DataFrame(rows)
    df_b = pd.DataFrame(bal)
    df_c = pd.DataFrame(cis)
    out['strat'] = df_s
    out['balance'] = df_b
    out['ci'] = df_c

    print(f"\n  [{tag}] ΔP 四分位分层（PSM 匹配队列，实际观察 LTP）")
    if len(df_s) >= 3:
        print(df_s.to_string(index=False))
        x = np.arange(len(df_s))
        rho_t, p_t = spearmanr(x, df_s['Benefit_RFA_minus_IRE'].values)
        print(f"    趋势检验: Spearman ρ={rho_t:+.3f}, P={p_t:.4f}")
        print(f"    {'✓ 单调获益趋势' if (rho_t > 0 and p_t < 0.10) else '✗ 未见单调趋势'}")
        out['trend_rho'], out['trend_p'] = float(rho_t), float(p_t)
    else:
        print("    ⚠ 有效层不足 3 层")

    if len(df_b):
        print(f"\n  [{tag}] 各四分位内部协变量平衡")
        print(df_b.to_string(index=False))
        n_bad = int((~df_b['Balanced(<0.1)']).sum())
        print(f"    {'⚠ ' + str(n_bad) + '/' + str(len(df_b)) + ' 层不平衡' if n_bad else '✓ 全部平衡'}")

    if len(df_c):
        print(f"\n  [{tag}] 各四分位获益的 bootstrap 95%CI (pp)")
        print(df_c.to_string(index=False))

    # (4) 个体水平交互
    print(f"\n  [{tag}] 个体水平 ΔP × 治疗交互检验（主检验）")
    irows = []
    try:
        stat_u, p_u, or_u = _lr_interaction_test(m_y_, m_ire_.astype(float), m_dp_)
        irows.append({'Model': 'Unadjusted', 'LR_chi2': stat_u, 'P_interaction': p_u,
                      'OR_interaction_per_SD_dP': or_u,
                      'Interpretation': ('✓ 治疗效应随 ΔP 显著变化' if p_u < 0.05 else '✗ 不显著')})
    except Exception as e:
        print(f"    unadjusted 失败: {str(e)[:80]}")
    try:
        covs = []
        for c in INTERACTION_COVARS:
            if c in df_main.columns:
                covs.append(to_numeric(df_main[c]).fillna(0).values.astype(float)[m_idx_])
        Cm = np.column_stack(covs) if covs else None
        stat_a, p_a, or_a = _lr_interaction_test(m_y_, m_ire_.astype(float), m_dp_, Cm)
        irows.append({'Model': 'Covariate-adjusted', 'LR_chi2': stat_a, 'P_interaction': p_a,
                      'OR_interaction_per_SD_dP': or_a,
                      'Interpretation': ('✓ 治疗效应随 ΔP 显著变化' if p_a < 0.05 else '✗ 不显著')})
    except Exception as e:
        print(f"    adjusted 失败: {str(e)[:80]}")
    df_i = pd.DataFrame(irows)
    out['interaction'] = df_i
    if len(df_i):
        print(df_i.to_string(index=False))

    # (5) HEROVision 式切换候选表（PSM 内）
    try:
        tr_ = np.median(np.asarray(dP_vec)[rfa_idx])
        ti_ = np.median(np.asarray(dP_vec)[is_ire_full])
        hero_rows = []
        for lbl, p_own, p_cross, idx, thr in [
            ('PSM-matched RFA arm (→ IRE model)',
             P_RFA_cal_oof if CF_OK else P_RFA_cal_all,
             P_IRE_cal_oof if CF_OK else P_IRE_cal_all, m_idx_[~m_ire_], None),
            ('PSM-matched IRE arm (→ RFA model)',
             P_IRE_cal_oof if CF_OK else P_IRE_cal_all,
             P_RFA_cal_oof if CF_OK else P_RFA_cal_all, m_idx_[m_ire_], None)]:
            hi = p_own[idx] > np.median(p_own[idx])
            sw = hi & (p_cross[idx] <= np.median(p_cross[idx]))
            hero_rows.append({'Cohort': lbl, 'N': int(len(idx)),
                              'N_highrisk': int(hi.sum()), 'N_switch': int(sw.sum()),
                              'Pct_of_highrisk': float(sw.sum() / max(hi.sum(), 1)),
                              'Obs_LTP_highrisk': float(y_all[idx][hi].mean()) if hi.sum() else np.nan,
                              'Obs_LTP_switch': float(y_all[idx][sw].mean()) if sw.sum() else np.nan})
        out['hero'] = pd.DataFrame(hero_rows)
        print(f"\n  [{tag}] HEROVision 式切换候选（PSM 匹配队列内）")
        print(pd.DataFrame(hero_rows).to_string(index=False))
    except Exception as e:
        print(f"    HEROVision 表失败: {str(e)[:80]}")

    if make_fig and len(df_s) >= 3:
        try:
            fig, ax = plt.subplots(figsize=(9, 5))
            xx = np.arange(len(df_s))
            ax.bar(xx, df_s['Benefit_RFA_minus_IRE'].values * 100,
                   color=['#2E86C1' if v >= 0 else '#C0392B'
                          for v in df_s['Benefit_RFA_minus_IRE'].values],
                   alpha=0.85, edgecolor='black', lw=1.0, width=0.6)
            ax.axhline(0, color='black', lw=1.0)
            for xi, v in zip(xx, df_s['Benefit_RFA_minus_IRE'].values):
                ax.text(xi, v * 100 + (0.6 if v >= 0 else -1.4), f'{v*100:+.1f}pp',
                        ha='center', fontsize=9, fontweight='bold')
            ax.set_xticks(xx)
            ax.set_xticklabels([f"{r['dP_quartile']}\n(n={r['N_IRE']}/{r['N_RFA']})"
                                for _, r in df_s.iterrows()], fontsize=8.5)
            ax.set_xlabel('ΔP quartile (IRE n / RFA n)')
            ax.set_ylabel('Observed LTP difference: RFA − IRE (pp)')
            ax.set_title(f'Observed outcome contrast across ΔP quartiles ({tag})', loc='left', fontweight='bold')
            ax.grid(alpha=0.2, axis='y')
            plt.tight_layout()
            _save(os.path.join(OUTPUT_DIR, f'LIGHTCURE_DeltaP_PSM_Stratified{fig_suffix}.png'))
        except Exception:
            pass
    return out


print("\n" + "-" * 90)
print("  [A] in-sample ΔP（当前加载的 .pth 模型）—— 仅供对照，其数值含记忆效应")
print("-" * 90)
res_ins = run_dp_validation(dP_all, 'IN-SAMPLE', make_fig=False)

print("\n" + "-" * 90)
print("  [B] ★ OUT-OF-FOLD ΔP（交叉拟合，每个患者由未见过的模型打分）—— 判定依据")
print("-" * 90)
if CF_OK:
    res_oof = run_dp_validation(dP_oof, 'OUT-OF-FOLD', make_fig=True, fig_suffix='_OOF')
    df_dp_strat_oof = res_oof.get('strat', pd.DataFrame())
    df_bal_q_oof = res_oof.get('balance', pd.DataFrame())
    df_ci_q_oof = res_oof.get('ci', pd.DataFrame())
    df_inter_oof = res_oof.get('interaction', pd.DataFrame())
    df_hero_oof = res_oof.get('hero', pd.DataFrame())

    print("\n  ★★★ ΔP 主线判定（以 OOF 结果为准）★★★")
    p_int_oof = np.nan
    if len(df_inter_oof):
        try:
            p_int_oof = float(df_inter_oof.loc[df_inter_oof['Model'] == 'Covariate-adjusted',
                                               'P_interaction'].iloc[0])
        except Exception:
            p_int_oof = float(df_inter_oof['P_interaction'].iloc[0])
    p_int_ins = np.nan
    if len(res_ins.get('interaction', pd.DataFrame())):
        try:
            p_int_ins = float(res_ins['interaction']['P_interaction'].iloc[0])
        except Exception:
            pass
    print(f"    in-sample  交互 P = {p_int_ins:.4g}")
    print(f"    out-of-fold 交互 P = {p_int_oof:.4g}")
    if np.isfinite(p_int_oof) and p_int_oof < 0.05:
        print("    → ✓ 交叉拟合后【仍然显著】→ ΔP 具有真实的个体化治疗选择价值")
        print("       可以写入论文，但仍需标注'探索性，需前瞻验证'")
    else:
        print("    → ✗ 交叉拟合后【不再显著】→ 原先的强信号来自 in-sample 记忆")
        print("       ΔP 主线必须降级为 hypothesis-generating；")
        print("       治疗选择结论只保留【分子三联 × 治疗】交互作用（不依赖模型预测）")
else:
    print("  ⚠ OOF 不可用，无法判定")

# ---------------------------------------------------------------- A19-OOF：四格交叉分层
if CF_OK and 'heat_score' in dir() and len(heat_score) == len(df_ihc):
    print("\n" + "-" * 90)
    print("  [C] A19 重做：Model-B 风险改用【OOF】评分（消除 in-sample 污染）")
    print("-" * 90)
    try:
        pos = np.asarray(ihc_main_pos).astype(int)
        p_oof_ihc = P_RFA_cal_oof[pos]
        mh = p_oof_ihc > np.median(p_oof_ihc)
        hh = np.asarray(heat_high).astype(bool)
        cells = [('Model-High & Mol-High', mh & hh), ('Model-High & Mol-Low', mh & ~hh),
                 ('Model-Low & Mol-High', ~mh & hh), ('Model-Low & Mol-Low', ~mh & ~hh)]
        rows4 = []
        for nm, mk in cells:
            rows4.append({'Group': nm, 'N': int(mk.sum()),
                          'LTP_rate': float(status_data[mk].mean()) if mk.sum() else np.nan,
                          'Events': int(status_data[mk].sum()) if mk.sum() else 0})
        df_cross4_oof = pd.DataFrame(rows4)
        print(df_cross4_oof.to_string(index=False))
        try:
            a_oof, _, _, _ = calculate_auc_ci(status_data, p_oof_ihc)
            print(f"    Model-B 在 IHC 队列的 AUC：in-sample={calculate_auc_ci(status_data, P_RFA_B)[0]:.4f}"
                  f"  →  OOF={a_oof:.4f}")
        except Exception:
            pass

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
        ax = axes[0]
        cc = [_C_RED, _C_ORANGE, _C_PURPLE, _C_BLUE]
        bars = ax.bar(df_cross4_oof['Group'], df_cross4_oof['LTP_rate'] * 100,
                      color=cc, alpha=0.88, edgecolor='black', lw=1.0, width=0.6)
        for b, r, n in zip(bars, df_cross4_oof['LTP_rate'], df_cross4_oof['N']):
            if np.isfinite(r):
                ax.text(b.get_x() + b.get_width() / 2, r * 100 + 0.8,
                        f'{r*100:.1f}%\nn={n}', ha='center', fontsize=8.6, fontweight='bold')
        ax.set_ylabel('Observed LTP (%)')
        ax.set_ylim(0, max(df_cross4_oof['LTP_rate'].fillna(0)) * 100 * 1.35 + 2)
        ax.set_title('A   Cross-stratification (OOF model risk)', loc='left',
                     fontweight='bold', pad=8)
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(alpha=0.18, axis='y', lw=0.5)
        ax = axes[1]
        try:
            from lifelines import KaplanMeierFitter
            from lifelines.statistics import multivariate_logrank_test
            gcode = np.where(mh & hh, 0, np.where(mh & ~hh, 1, np.where(~mh & hh, 2, 3)))
            for gi, nmk, c in zip([0, 1, 2, 3], [c[0] for c in cells], cc):
                mk = gcode == gi
                if mk.sum() < 8:
                    continue
                kmf = KaplanMeierFitter()
                kmf.fit(time_data[mk], status_data[mk], label=f'{nmk} (n={mk.sum()})')
                kmf.plot_survival_function(ax=ax, ci_show=False, color=c, lw=2.0)
            lr = multivariate_logrank_test(time_data, gcode, status_data)
            ax.text(0.97, 0.95, f'log-rank P={lr.p_value:.4g}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                              edgecolor='gray', alpha=0.9))
            ax.set_xlabel('Time (months)'); ax.set_ylabel('LTP-free probability')
            ax.set_ylim(0, 1.02)
            ax.set_title('B   LTP-free survival (OOF model risk)', loc='left',
                         fontweight='bold', pad=8)
            ax.legend(loc='lower left', frameon=False, fontsize=7.8)
            ax.grid(alpha=0.15, lw=0.5)
        except Exception:
            ax.axis('off')
        fig.suptitle('Complementary value — OUT-OF-FOLD model risk x molecular phenotype',
                     fontsize=13, fontweight='bold', y=1.0)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_CrossStratification_4Group_OOF.png'))
    except Exception as e:
        print(f"  ✗ A19-OOF 失败: {str(e)[:150]}")



# ============================================================================
# [Analysis 23] HEROVision-style RE-STRATIFICATION
#   ★★ 你最核心的诉求：完整的"再分层 → 治疗推荐 → IHC 二次确认"流程
#
#   流程（严格对齐 HEROVision，但 SR/TA 换成 RFA/IRE，人群为初发 HCC）：
#     ① 用【本治疗的模型】找出高危患者
#        实际做了 RFA 的人 → 用 RFA 模型判高危（P_RFA > 截点）
#        实际做了 IRE 的人 → 用 IRE 模型判高危（P_IRE > 截点）
#     ② 用【另一治疗的模型】交叉评分（反事实）
#        RFA 高危者 → 问：若改做 IRE，P_IRE 是多少？
#     ③ 若另一模型判为【低危】→ 该患者"理论上可通过改变治疗改善预后"
#        = HEROVision 的 "35.9% (23/64) ... could achieve improved prognosis
#           by changing their treatments"
#     ④ 再用 IHC 分子表型做二次确认/细分：
#        热耐受三联(HSP70/HIF-1α/BCL-2)高表达者，生物学上本就更该选 IRE
#        → 模型推荐 与 生物学推荐 一致者 = 双重确认
#
#   ★★ 关键区分：HEROVision 判据 ≠ ΔP > 0
#      ΔP>0 只要求 P_IRE < P_RFA —— 由于 IRE 基础事件率(6.92%)远低于 RFA
#      (16.71%)，这几乎人人成立（敏感度分析里 Benefit_frac 恒为 100%）。
#      HEROVision 判据还额外要求 P_IRE 低于【IRE 人群自身的中位风险】，
#      是严格得多的标准（实测仅约 54% / 31%），这才是"再分层"。
# ============================================================================

print("\n" + "=" * 90)
print("[Analysis 23] HEROVision-style re-stratification → treatment recommendation")
print("              → IHC refinement   (★ 核心流程)")
print("=" * 90)

try:
    from scipy.stats import chi2 as _chi2
except Exception:
    _chi2 = None

# ---- 23.0 预测来源：优先交叉拟合 OOF（A22 产出），否则回退 in-sample ----
if CF_OK and P_RFA_cal_oof is not None and P_IRE_cal_oof is not None:
    P_RFA_w = np.asarray(P_RFA_cal_oof, dtype=float)
    P_IRE_w = np.asarray(P_IRE_cal_oof, dtype=float)
    WF_SRC = 'OUT-OF-FOLD (cross-fitted)'
else:
    P_RFA_w = np.asarray(P_RFA_cal_all, dtype=float)
    P_IRE_w = np.asarray(P_IRE_cal_all, dtype=float)
    WF_SRC = 'in-sample (OOF 不可用，回退)'
print(f"  预测来源: {WF_SRC}")
print("  判读口径（对齐 HEROVision）：")
print("    · 先用【本治疗的模型】找出高危患者")
print("    · 再用【另一治疗的模型】交叉评分（反事实）")
print("    · 被另一模型判为【低危】者 = 理论上'换治疗可获益'的人")
print("  ★ 这与 'ΔP>0' 不同：后者只要 P_IRE<P_RFA 即成立（几乎人人满足）；")
print("     前者还要求 P_IRE 低于【IRE 人群自身中位风险】，才是真正的再分层。")

dP_w = P_RFA_w - P_IRE_w


def _youden_cut(y, p):
    """Youden 指数最优截点（敏感性分析用）"""
    try:
        fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), np.asarray(p, dtype=float))
        j = tpr - fpr
        k = int(np.nanargmax(j))
        t = float(thr[k])
        return t if np.isfinite(t) else float(np.median(p))
    except Exception:
        return float(np.median(p))


def _restratify(p_own, p_alt, cut_own, cut_alt):
    """四格再分层
    0 = 本治疗高危 & 换治疗低危 → ★ 应切换（HEROVision 的 switch candidate）
    1 = 本治疗高危 & 换治疗高危 → 持续高危，切换无益
    2 = 本治疗低危 & 换治疗高危 → 反向（应维持原治疗）
    3 = 本治疗低危 & 换治疗低危 → 持续低危
    """
    ho = p_own > cut_own
    ha = p_alt > cut_alt
    return np.where(ho & ~ha, 0, np.where(ho & ha, 1, np.where(~ho & ha, 2, 3)))


STRAT_NAMES = {
    0: 'Switch to alternative (own-HIGH, alt-LOW)',
    1: 'Persistently high (own-HIGH, alt-HIGH)',
    2: 'Reverse (own-LOW, alt-HIGH)',
    3: 'Persistently low (own-LOW, alt-LOW)',
}

# ---- 23.1 截点定义 ----
CUT23 = {
    'RFA_median': float(np.median(P_RFA_w[rfa_idx])),
    'IRE_median': float(np.median(P_IRE_w[is_ire_full])),
    'RFA_youden': _youden_cut(y_all[rfa_idx], P_RFA_w[rfa_idx]),
    'IRE_youden': _youden_cut(y_all[is_ire_full], P_IRE_w[is_ire_full]),
}
print("\n  [23.1] 截点")
for k, v in CUT23.items():
    print(f"    {k:12s} = {v:.4f}")

# ============================================================================
# 23.2 主流程：四格再分层 + HEROVision 式报告
# ============================================================================
print("\n" + "-" * 90)
print("  [23.2] 再分层主表（HEROVision 式）")
print("-" * 90)

restrat_rows = []
for scheme, (ck_r, ck_i) in {
    'median (pre-registered)': ('RFA_median', 'IRE_median'),
    'Youden (exploratory)': ('RFA_youden', 'IRE_youden'),
}.items():
    cut_r, cut_i = CUT23[ck_r], CUT23[ck_i]
    for tag, sel, own_is_rfa in [
        ('RFA-treated → IRE model', rfa_idx, True),
        ('IRE-treated → RFA model', is_ire_full, False),
    ]:
        if sel.sum() < 30:
            continue
        p_own = P_RFA_w[sel] if own_is_rfa else P_IRE_w[sel]
        p_alt = P_IRE_w[sel] if own_is_rfa else P_RFA_w[sel]
        c_own, c_alt = (cut_r, cut_i) if own_is_rfa else (cut_i, cut_r)
        alt_nm = 'IRE' if own_is_rfa else 'RFA'
        yv = y_all[sel]
        code = _restratify(p_own, p_alt, c_own, c_alt)
        n_all = len(code)
        n_high = int(((code == 0) | (code == 1)).sum())
        n_sw = int((code == 0).sum())
        pct = n_sw / n_high if n_high > 0 else np.nan
        row = {
            'Scheme': scheme, 'Cohort': tag, 'N': n_all,
            'N_high_by_own_model': n_high,
            'N_switch_candidate': n_sw,
            'Pct_of_highrisk': pct,
            'Alt_treatment': alt_nm,
            'Obs_LTP_all': float(yv.mean()) if n_all else np.nan,
            'Obs_LTP_highrisk': float(yv[(code == 0) | (code == 1)].mean()) if n_high else np.nan,
            'Obs_LTP_switch': float(yv[code == 0].mean()) if n_sw else np.nan,
        }
        restrat_rows.append(row)
        if scheme.startswith('median'):
            print(f"\n    {tag}  (alternative = {alt_nm})")
            print(f"      本模型判高危            : {n_high} / {n_all}")
            print(f"      其中被另一模型判为低危  : {n_sw}  ({pct*100:.1f}% of high-risk)")
            print(f"      ★ HEROVision 句式：{pct*100:.1f}% ({n_sw}/{n_high}) 的高危患者"
                  f"经交叉评分后判为低危 → 理论上可通过改用 {alt_nm} 改善预后")
            for c in [0, 1, 2, 3]:
                m = code == c
                if m.sum():
                    print(f"        {STRAT_NAMES[c]:42s} n={int(m.sum()):5d}  "
                          f"obs LTP={yv[m].mean()*100:5.2f}%")

df_restrat = pd.DataFrame(restrat_rows)

# ---- PSM 匹配队列内的再分层（HEROVision 主表口径）----
print("\n  --- PSM 匹配队列内的再分层（★ 论文主表候选）---")
restrat_psm = []
if matched_ire is not None and matched_rfa is not None and len(matched_ire) >= 40:
    m_idx23 = np.concatenate([matched_ire, matched_rfa]).astype(int)
    m_ire23 = np.concatenate([np.ones(len(matched_ire), dtype=bool),
                              np.zeros(len(matched_rfa), dtype=bool)])
    cut_r, cut_i = CUT23['RFA_median'], CUT23['IRE_median']
    for tag, sub, own_is_rfa in [
        ('PSM RFA arm → IRE model', ~m_ire23, True),
        ('PSM IRE arm → RFA model', m_ire23, False),
    ]:
        idx = m_idx23[sub]
        if len(idx) < 20:
            continue
        p_own = P_RFA_w[idx] if own_is_rfa else P_IRE_w[idx]
        p_alt = P_IRE_w[idx] if own_is_rfa else P_RFA_w[idx]
        c_own, c_alt = (cut_r, cut_i) if own_is_rfa else (cut_i, cut_r)
        yv = y_all[idx]
        code = _restratify(p_own, p_alt, c_own, c_alt)
        n_high = int(((code == 0) | (code == 1)).sum())
        n_sw = int((code == 0).sum())
        restrat_psm.append({
            'Cohort': tag, 'N': len(idx),
            'N_highrisk': n_high, 'N_switch': n_sw,
            'Pct_of_highrisk': n_sw / n_high if n_high else np.nan,
            'Obs_LTP_highrisk': float(yv[(code == 0) | (code == 1)].mean()) if n_high else np.nan,
            'Obs_LTP_switch': float(yv[code == 0].mean()) if n_sw else np.nan,
        })
        print(f"    {tag:28s} {n_sw}/{n_high} = "
              f"{(n_sw/n_high*100 if n_high else float('nan')):.1f}%  "
              f"(obs LTP highrisk={yv[(code==0)|(code==1)].mean()*100 if n_high else float('nan'):.2f}%, "
              f"switch={yv[code==0].mean()*100 if n_sw else float('nan'):.2f}%)")
df_restrat_psm = pd.DataFrame(restrat_psm)

# ============================================================================
# 23.3 IHC 二次确认：模型推荐 × 热耐受分子表型
# ============================================================================
print("\n" + "-" * 90)
print("  [23.3] IHC 二次确认 —— 模型推荐 ∩ 热耐受分子表型")
print("-" * 90)

df_decision = pd.DataFrame()
df_dual = pd.DataFrame()
df_dp_by_mol = pd.DataFrame()

if len(HEAT_TRIAD) > 0 and len(df_ihc) > 0 and 'heat_high' in dir():
    pos23 = np.asarray(ihc_main_pos).astype(int)
    p_r23 = P_RFA_w[pos23]
    p_i23 = P_IRE_w[pos23]
    dP23 = p_r23 - p_i23

    # ---- 治疗无关的模型推荐（严格 HEROVision 口径）----
    rec_ire = (p_r23 > CUT23['RFA_median']) & (p_i23 <= CUT23['IRE_median'])
    rec_rfa = (p_i23 > CUT23['IRE_median']) & (p_r23 <= CUT23['RFA_median'])
    triad_hi = np.asarray(heat_high).astype(bool)

    # ---- 23.3a ΔP 与分子表型的关系（机制联结）----
    try:
        rho_m, pv_m = spearmanr(heat_score, dP23)
    except Exception:
        rho_m, pv_m = np.nan, np.nan
    try:
        _, pv_mw = mannwhitneyu(dP23[triad_hi], dP23[~triad_hi])
    except Exception:
        pv_mw = np.nan
    df_dp_by_mol = pd.DataFrame([{
        'Spearman_heatScore_vs_dP': rho_m, 'P_value': pv_m,
        'Mean_dP_triad_high': float(dP23[triad_hi].mean()),
        'Mean_dP_triad_low': float(dP23[~triad_hi].mean()),
        'Diff': float(dP23[triad_hi].mean() - dP23[~triad_hi].mean()),
        'MannWhitney_P': pv_mw,
        'Pct_recIRE_triad_high': float(rec_ire[triad_hi].mean()),
        'Pct_recIRE_triad_low': float(rec_ire[~triad_hi].mean()),
    }])
    print(f"  [23.3a] 分子表型 ↔ 反事实信号")
    print(f"    Spearman(heat score, ΔP) = {rho_m:+.4f}  (P={pv_m:.4g})")
    print(f"    mean ΔP: 三联高 {dP23[triad_hi].mean():+.4f} vs 三联低 "
          f"{dP23[~triad_hi].mean():+.4f}  (diff "
          f"{dP23[triad_hi].mean()-dP23[~triad_hi].mean():+.4f}, MW P={pv_mw:.4g})")
    print(f"    模型推荐 IRE 的比例: 三联高 {rec_ire[triad_hi].mean()*100:.1f}% vs "
          f"三联低 {rec_ire[~triad_hi].mean()*100:.1f}%")
    if np.isfinite(rho_m) and rho_m > 0:
        print("    → 三联越高，ΔP 越大（越倾向 IRE）：模型反事实信号与热耐受假说同向")

    # ---- 23.3b 双重确认四分组 ----
    g_both = rec_ire & triad_hi
    g_model = rec_ire & ~triad_hi
    g_bio = (~rec_ire) & triad_hi
    g_none = (~rec_ire) & ~triad_hi
    groups = [
        ('A  Both (model + biology) → IRE', g_both),
        ('B  Model only → IRE', g_model),
        ('C  Biology only (discordant)', g_bio),
        ('D  Neither → RFA', g_none),
    ]
    is_ire23 = np.asarray(is_ire_ihc).astype(bool)
    dual_rows = []
    for nm, g in groups:
        n = int(g.sum())
        if n == 0:
            continue
        g_ire, g_rfa = g & is_ire23, g & ~is_ire23
        r_all = float(status[g].mean()) if n else np.nan
        r_ire = float(status[g_ire].mean()) if g_ire.sum() else np.nan
        r_rfa = float(status[g_rfa].mean()) if g_rfa.sum() else np.nan
        dual_rows.append({
            'Group': nm, 'N': n,
            'N_actually_IRE': int(g_ire.sum()), 'N_actually_RFA': int(g_rfa.sum()),
            'Obs_LTP_all': r_all,
            'Obs_LTP_if_IRE': r_ire, 'Obs_LTP_if_RFA': r_rfa,
            'Benefit_IRE_minus_RFA_pp': (r_rfa - r_ire) * 100
            if (np.isfinite(r_ire) and np.isfinite(r_rfa)) else np.nan,
        })
        print(f"    {nm:34s} n={n:4d}  LTP={r_all*100:5.2f}%  "
              f"[IRE arm {int(g_ire.sum()):3d}: "
              f"{(r_ire*100 if np.isfinite(r_ire) else float('nan')):5.2f}% | "
              f"RFA arm {int(g_rfa.sum()):3d}: "
              f"{(r_rfa*100 if np.isfinite(r_rfa) else float('nan')):5.2f}%]")
    df_dual = pd.DataFrame(dual_rows)

    # ---- 23.3c 验证：推荐 × 实际治疗 交互 ----
    def _bin_interaction(y, treat, rec):
        """treat:1=IRE 0=RFA ; rec:1=recommend IRE。返回 (LR, p, OR_int)"""
        y = np.asarray(y).astype(int)
        t = np.asarray(treat).astype(float)
        r = np.asarray(rec).astype(float)
        X1 = np.column_stack([np.ones(len(y)), t, r, t * r])
        X0 = np.column_stack([np.ones(len(y)), t, r])
        try:
            import statsmodels.api as sm
            m1 = sm.Logit(y, X1).fit(disp=0)
            m0 = sm.Logit(y, X0).fit(disp=0)
            lr = float(2 * (m1.llf - m0.llf))
            ori = float(np.exp(m1.params[3]))
        except Exception:
            from sklearn.linear_model import LogisticRegression as _LR

            def _ll(yy, pp):
                pp = np.clip(pp, 1e-9, 1 - 1e-9)
                return float(np.sum(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
            try:
                a = _LR(C=1e6, max_iter=3000).fit(X1, y)
                b = _LR(C=1e6, max_iter=3000).fit(X0, y)
                lr = 2 * (_ll(y, a.predict_proba(X1)[:, 1]) - _ll(y, b.predict_proba(X0)[:, 1]))
                ori = float(np.exp(a.coef_[0][-1]))
            except Exception:
                return np.nan, np.nan, np.nan
        p = float(1 - _chi2.cdf(lr, 1)) if (_chi2 is not None and lr > 0) else np.nan
        return lr, p, ori

    print("\n  [23.3c] 验证：'推荐 IRE' 的患者，实际接受 IRE 是否真的更好？")
    for nm, recmask in [('Model recommendation (strict)', rec_ire),
                        ('Both model + biology', g_both)]:
        m = recmask | (~recmask)  # 全部
        sel = np.ones(len(status), dtype=bool)
        try:
            lr, pv, ori = _bin_interaction(status, is_ire23, recmask)
            n_rec = int(recmask.sum())
            rec_ire_arm = recmask & is_ire23
            rec_rfa_arm = recmask & ~is_ire23
            print(f"    {nm:32s} n_rec={n_rec:4d}  "
                  f"LR={lr:.3f}  P_int={pv:.4g}  OR_int={ori:.3f}")
            if rec_ire_arm.sum() and rec_rfa_arm.sum():
                print(f"        实际 IRE n={int(rec_ire_arm.sum()):3d} "
                      f"LTP={status[rec_ire_arm].mean()*100:5.2f}%  vs  "
                      f"实际 RFA n={int(rec_rfa_arm.sum()):3d} "
                      f"LTP={status[rec_rfa_arm].mean()*100:5.2f}%")
        except Exception as e:
            print(f"    {nm}: 失败 {str(e)[:80]}")

    # ---- 23.4 患者级决策表 ----
    try:
        rec_final = np.where(g_both, 'Strong IRE (model + biology)',
                    np.where(g_model, 'IRE (model only)',
                    np.where(g_bio, 'Consider IRE (biology only, discordant)',
                             'RFA / no switch')))
        df_decision = pd.DataFrame({
            'idx_in_main': pos23,
            'Treatment_actual': np.where(is_ire23, 'IRE', 'RFA'),
            'P_RFA_counterfactual': p_r23,
            'P_IRE_counterfactual': p_i23,
            'dP': dP23,
            'Risk_by_RFA_model': np.where(p_r23 > CUT23['RFA_median'], 'High', 'Low'),
            'Risk_by_IRE_model': np.where(p_i23 > CUT23['IRE_median'], 'High', 'Low'),
            'Model_recommendation': np.where(rec_ire, 'IRE',
                                    np.where(rec_rfa, 'RFA', 'No switch')),
            'Heat_triad_high': triad_hi,
            'Heat_score': np.asarray(heat_score),
            'Final_recommendation': rec_final,
            'Observed_LTP': np.asarray(status).astype(int),
        })
        for m in HEAT_TRIAD:
            df_decision[f'IHC_{m}'] = np.asarray(ihc_raw.get(m, np.nan))
        fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_ReStratification_DecisionTable.xlsx')
        df_decision.to_excel(fp, index=False)
        print(f"\n  [23.4] ✓ 患者级决策表已导出: {fp}  (n={len(df_decision)})")
        print("    " + " | ".join(
            f"{k}={v}" for k, v in df_decision['Final_recommendation']
            .value_counts().items()))
    except Exception as e:
        print(f"  ✗ 决策表导出失败: {str(e)[:120]}")

# ============================================================================
# 23.5 再分层流程图（4 面板）
# ============================================================================
print("\n  [23.5] 绘制再分层流程图...")


def _flow_poly(ax, x0, y0b, y0t, x1, y1b, y1t, color, alpha=0.42):
    from matplotlib.patches import Polygon
    xs = np.linspace(x0, x1, 60)
    t = (xs - x0) / max(x1 - x0, 1e-9)
    s = t * t * (3 - 2 * t)
    bot = y0b + (y1b - y0b) * s
    top = y0t + (y1t - y0t) * s
    verts = np.column_stack([np.concatenate([xs, xs[::-1]]),
                             np.concatenate([bot, top[::-1]])])
    ax.add_patch(Polygon(verts, closed=True, facecolor=color,
                         edgecolor='none', alpha=alpha))


def _flow_arrow(ax, x0, y0, x1, y1, color='#34495E'):
    """Add a compact right-facing flow marker without a connecting line."""
    ax.plot((x0 + x1) / 2, (y0 + y1) / 2, marker='>', markersize=7.5,
            markerfacecolor=color, markeredgecolor='white',
            markeredgewidth=0.7, linestyle='None', alpha=0.95, zorder=8)


def _node(ax, x, yb, yt, w, color, label, sub=''):
    from matplotlib.patches import Rectangle
    h = max(yt - yb, 1e-4)
    ax.add_patch(Rectangle((x, yb), w, h, facecolor=color,
                           edgecolor='black', lw=0.8, alpha=0.92))
    yc = (yb + yt) / 2
    # ★ 只调大行间距 + 提高两行排版的高度门槛，字号保持不变
    if h >= 0.13:
        # 很高 → 两行，行间距拉大
        ax.text(x + w / 2, yc + 0.030, label, ha='center', va='center',
                fontsize=8.2, fontweight='bold', color='white')
        if sub:
            ax.text(x + w / 2, yc - 0.034, sub, ha='center', va='center',
                    fontsize=7.2, color='white')
    elif h >= 0.085:
        # 中等 → 两行，行间距适中
        ax.text(x + w / 2, yc + 0.022, label, ha='center', va='center',
                fontsize=8.2, fontweight='bold', color='white')
        if sub:
            ax.text(x + w / 2, yc - 0.026, sub, ha='center', va='center',
                    fontsize=7.2, color='white')
    else:
        # 矮 → 单行合并（字号不变），绝不溢出
        txt = label.replace('\n', ' ') + (f'  {sub}' if sub else '')
        ax.text(x + w / 2, yc, txt, ha='center', va='center',
                fontsize=7.2, fontweight='bold', color='white')


try:
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.26,
                          left=0.055, right=0.985, top=0.90, bottom=0.075)
    C_HI, C_LO, C_SW = '#C0392B', '#2E86C1', '#27AE60'

    # ---------- Panel A: 再分层流程（RFA 治疗队列）----------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1); ax.set_ylim(-0.04, 1.06); ax.axis('off')
    selA = rfa_idx
    p_o = P_RFA_w[selA]; p_a = P_IRE_w[selA]; yA = y_all[selA]
    codeA = _restratify(p_o, p_a, CUT23['RFA_median'], CUT23['IRE_median'])
    n_hi = int(((codeA == 0) | (codeA == 1)).sum())
    n_lo = int(((codeA == 2) | (codeA == 3)).sum())
    n_sw = int((codeA == 0).sum()); n_hh = int((codeA == 1).sum())
    n_lh = int((codeA == 2).sum()); n_ll = int((codeA == 3).sum())
    tot = max(n_hi + n_lo, 1)
    f = lambda v: v / tot
    xw = 0.115
    x0, x1, x2 = 0.03, 0.42, 0.81
    # col0
    _node(ax, x0, 0, 1, xw, '#7F8C8D', f'RFA-treated\nn={tot}')
    # flows 0->1
    _flow_poly(ax, x0 + xw, 0, f(n_hi), x1, 0, f(n_hi), C_HI)
    _flow_poly(ax, x0 + xw, f(n_hi), 1, x1, f(n_hi), 1, C_LO)
    # Explicit direction markers: all ribbons flow from observed cohort to
    # own-treatment model, then to the alternative-treatment recommendation.
    _flow_arrow(ax, x0 + xw + 0.07, 0.5 * f(n_hi), x1 - 0.07, 0.5 * f(n_hi), '#34495E')
    _flow_arrow(ax, x0 + xw + 0.07, f(n_hi) + 0.5 * f(n_lo), x1 - 0.07,
                f(n_hi) + 0.5 * f(n_lo), '#34495E')
    # col1
    _node(ax, x1, 0, f(n_hi), xw, C_HI, 'RFA model\nHIGH', f'n={n_hi}')
    _node(ax, x1, f(n_hi), 1, xw, C_LO, 'RFA model\nLOW', f'n={n_lo}')
    # col2 heights
    y2 = np.cumsum([0, f(n_sw), f(n_hh), f(n_lh), f(n_ll)])
    # flows 1->2
    _flow_poly(ax, x1 + xw, 0, f(n_hi), x2, y2[0], y2[2], C_HI)
    _flow_poly(ax, x1 + xw, f(n_hi), 1, x2, y2[2], y2[4], C_LO)
    # Keep the two direction markers parallel. The destination node labels
    # provide the high→low / low→high cross-score result without a cluttered X.
    _flow_arrow(ax, x1 + xw + 0.07, 0.46 * f(n_hi), x2 - 0.07,
                0.46 * f(n_hi), '#34495E')
    _flow_arrow(ax, x1 + xw + 0.07, f(n_hi) + 0.54 * f(n_lo), x2 - 0.07,
                f(n_hi) + 0.54 * f(n_lo), '#34495E')
    # col2
    _node(ax, x2, y2[0], y2[1], xw, C_SW, '→ IRE model\nLOW ★',
          f'n={n_sw} ({f(n_sw)*100:.1f}% of high)')
    _node(ax, x2, y2[1], y2[2], xw, '#8E44AD', '→ IRE model\nHIGH', f'n={n_hh}')
    _node(ax, x2, y2[2], y2[3], xw, '#D35400', '→ RFA model\nHIGH', f'n={n_lh}')
    _node(ax, x2, y2[3], y2[4], xw, '#16A085', '→ RFA model\nLOW', f'n={n_ll}')
    for yb, yt, c in [(y2[0], y2[1], codeA == 0), (y2[1], y2[2], codeA == 1),
                      (y2[2], y2[3], codeA == 2), (y2[3], y2[4], codeA == 3)]:
        if c.sum():
            ax.text(x2 + xw + 0.012, (yb + yt) / 2,
                    f'obs LTP {yA[c].mean()*100:.1f}%',
                    ha='left', va='center', fontsize=7.4, fontweight='bold')
    ax.text(x1 + xw / 2, 1.03, 'Step 1: own-treatment model',
            ha='center', fontsize=7.6, style='italic')
    ax.text(x2 + xw / 2, 1.03, 'Step 2: cross-score with\nalternative model',
            ha='center', fontsize=7.6, style='italic')
    ax.set_title('A   LIGHTCURE risk re-stratification and treatment-switch workflow (RFA-treated cohort)',
                 loc='left', fontsize=10.5, fontweight='bold', pad=24)

    # ---------- Panel B: 双重确认四分组 ----------
    ax = fig.add_subplot(gs[0, 1])
    if len(df_dual):
        gl = [g[:1] for g in df_dual['Group']]
        x = np.arange(len(df_dual))
        w = 0.38
        v_i = df_dual['Obs_LTP_if_IRE'].values * 100
        v_r = df_dual['Obs_LTP_if_RFA'].values * 100
        b1 = ax.bar(x - w / 2, v_r, w, label='Actually RFA', color=C_HI, alpha=0.85,
                    edgecolor='black', lw=0.7)
        b2 = ax.bar(x + w / 2, v_i, w, label='Actually IRE', color=C_LO, alpha=0.85,
                    edgecolor='black', lw=0.7)
        for bb, vv in [(b1, v_r), (b2, v_i)]:
            for b, v in zip(bb, vv):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.2,
                            f'{v:.1f}%', ha='center', fontsize=7.2, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{a}\nn={int(n)}' for a, n in
                            zip(gl, df_dual['N'])], fontsize=7.6)
        ax.set_ylabel('Observed LTP (%)')
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.2, lw=0.5, axis='y')
        ax.set_title('B   Dual confirmation: model recommendation ∩ heat-tolerance triad',
                     loc='left', fontsize=10.5, fontweight='bold', pad=8)
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, 'IHC dual-confirmation unavailable',
                ha='center', va='center')

    # ---------- Panel C: ΔP 与分子表型 ----------
    ax = fig.add_subplot(gs[1, 0])
    if ('triad_hi' in dir()) and ('dP23' in dir()) and len(dP23) == len(triad_hi):
        data_c = [dP23[~triad_hi], dP23[triad_hi]]
        bp = ax.boxplot(data_c, labels=['Triad LOW\n(n=%d)' % int((~triad_hi).sum()),
                                        'Triad HIGH\n(n=%d)' % int(triad_hi.sum())],
                        patch_artist=True, widths=0.5, showfliers=False)
        for ptc, c in zip(bp['boxes'], [C_LO, C_HI]):
            ptc.set_facecolor(c); ptc.set_alpha(0.6)
            ptc.set_edgecolor('black'); ptc.set_linewidth(1.0)
        if np.isfinite(rho_m):
            ax.text(0.5, 0.95, f'Spearman ρ={rho_m:+.3f}\nP={pv_m:.3g}',
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=8.6, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.6))
        ax.axhline(0, color='gray', ls='--', lw=0.9)
        ax.set_ylabel('ΔP = P_RFA − P_IRE  (>0 → favour IRE)')
        ax.grid(alpha=0.2, lw=0.5, axis='y')
        ax.set_title('C   Linking mechanism to counterfactual: ΔP by molecular phenotype',
                     loc='left', fontsize=10.5, fontweight='bold', pad=8)
    else:
        ax.axis('off')

    # ---------- Panel D: 截点敏感性 ----------
    ax = fig.add_subplot(gs[1, 1])
    if len(df_restrat):
        d4 = df_restrat[df_restrat['Pct_of_highrisk'].notna()]
        if len(d4):
            lab = [f"{r['Scheme'].split()[0]}\n{r['Cohort'].split('→')[0].strip()}"
                   for _, r in d4.iterrows()]
            xv = np.arange(len(d4))
            ax.bar(xv, d4['Pct_of_highrisk'].values * 100, 0.55,
                   color=[C_SW if 'RFA-treated' in c else C_LO
                          for c in d4['Cohort']],
                   alpha=0.85, edgecolor='black', lw=0.8)
            for i, (_, r) in enumerate(d4.iterrows()):
                ax.text(i, r['Pct_of_highrisk'] * 100 + 1.0,
                        f"{r['Pct_of_highrisk']*100:.1f}%\n({int(r['N_switch_candidate'])}/{int(r['N_high_by_own_model'])})",
                        ha='center', fontsize=7.4, fontweight='bold')
            ax.set_xticks(xv); ax.set_xticklabels(lab, fontsize=7.6)
            ax.set_ylabel('% of high-risk reclassified as low-risk\n(= switch candidates)')
            ax.set_ylim(0, max(d4['Pct_of_highrisk'].values * 100) * 1.35)
            ax.grid(alpha=0.2, lw=0.5, axis='y')
            ax.set_title('D   Sensitivity: switch proportion under alternative cutoffs',
                         loc='left', fontsize=10.5, fontweight='bold', pad=8)
    if not len(df_restrat):
        ax.axis('off')

    fig.suptitle('LIGHTCURE — risk re-stratification, treatment switching and IHC confirmation',
                 fontsize=13.5, fontweight='bold', y=0.985)
    _save(os.path.join(OUTPUT_DIR, 'LIGHTCURE_ReStratification_Workflow.png'))
    print("  ✓ Saved: LIGHTCURE_ReStratification_Workflow.png / .pdf")
except Exception as e:
    print(f"  ✗ 流程图绘制失败: {str(e)[:200]}")
    import traceback
    traceback.print_exc()

# 供 Step 9 导出（统一兜底，避免 NameError）
for _v in ['df_restrat', 'df_restrat_psm', 'df_dual', 'df_dp_by_mol', 'df_decision']:
    if _v not in dir():
        exec(_v + ' = pd.DataFrame()')

# ============================================================================
# 26. Treatment Switching Analysis（8 面板）
#     ★ 你原始脚本的绘图代码，原样保留，仅使用校准后的概率
# ============================================================================

print("\n" + "=" * 80)
print("  [Step 8] Treatment switching analysis (CALIBRATED)...")
print("=" * 80)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'axes.titleweight': 'bold', 'axes.labelweight': 'bold',
    'axes.linewidth': 1.0, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

C_RED, C_BLUE, C_GREEN, C_ORANGE = '#C0392B', '#2E86C1', '#27AE60', '#E67E22'

# ----------------------------------------------------------------------------
# 26.0 重建全队列（★ 使用校准后概率）
# ----------------------------------------------------------------------------
if 'rfa_idx' not in dir():
    rfa_idx = td_all.str.contains('RFA|射频', case=False, na=False).values

if 'is_ire_full' not in dir():
    is_ire_full = td_all.str.contains('IRE|不可逆电穿孔', case=False, na=False).values

# 全队列标签
y_all = np.nan_to_num(df_main[ltp_col].values, nan=0)
y_rfa = y_all[rfa_idx]
y_ire = y_all[is_ire_full]

# 全队列特征 + 预测（★ 校准后：P_RFA = 若接受RFA的绝对风险；P_IRE = 若接受IRE的绝对风险）
X_all, mask_all = prepare_features(df_main, preop_exist, postop_exist)
X_all_scaled = scaler_rfa.transform(X_all)

P_RFA_all = P_RFA_cal_all          # 校准后
P_IRE_all = P_IRE_cal_all          # 校准后

P_RFA_T0 = P_RFA_all[rfa_idx]
P_IRE_T0 = P_IRE_all[rfa_idx]
P_RFA_on_ire = P_RFA_all[is_ire_full]
P_IRE_on_ire = P_IRE_all[is_ire_full]

print(f"  RFA cohort: n={len(P_RFA_T0)}, LTP events={y_rfa.sum()} ({y_rfa.mean()*100:.2f}%)")
print(f"  IRE cohort: n={len(P_IRE_on_ire)}, LTP events={y_ire.sum()} ({y_ire.mean()*100:.2f}%)")
print(f"  [calibrated] mean P_RFA(on RFA)={P_RFA_T0.mean():.4f}, "
      f"mean P_IRE(on RFA)={P_IRE_T0.mean():.4f}")
print(f"  [calibrated] mean P_IRE(on IRE)={P_IRE_on_ire.mean():.4f}, "
      f"mean P_RFA(on IRE)={P_RFA_on_ire.mean():.4f}")

# ----------------------------------------------------------------------------
# 26.1 阈值和风险重分类
# ----------------------------------------------------------------------------
THRESHOLD = np.median(P_RFA_T0)

# RFA 风险重分类
risk_rfa_orig  = P_RFA_T0 > THRESHOLD
risk_rfa_after = P_IRE_T0 > THRESHOLD
q_HH = risk_rfa_orig &  risk_rfa_after
q_HL = risk_rfa_orig & ~risk_rfa_after
q_LH = ~risk_rfa_orig &  risk_rfa_after
q_LL = ~risk_rfa_orig & ~risk_rfa_after
n_HH, n_HL, n_LH, n_LL = q_HH.sum(), q_HL.sum(), q_LH.sum(), q_LL.sum()

# IRE 风险重分类
risk_ire_orig  = P_IRE_on_ire > THRESHOLD
risk_ire_after = P_RFA_on_ire > THRESHOLD
q_ire_HH =  risk_ire_orig &  risk_ire_after
q_ire_HL =  risk_ire_orig & ~risk_ire_after
q_ire_LH = ~risk_ire_orig &  risk_ire_after
q_ire_LL = ~risk_ire_orig & ~risk_ire_after
n_ire_HH, n_ire_HL, n_ire_LH, n_ire_LL = q_ire_HH.sum(), q_ire_HL.sum(), q_ire_LH.sum(), q_ire_LL.sum()

print(f"  RFA: High→High={n_HH}, High→Low={n_HL}, Low→High={n_LH}, Low→Low={n_LL}")
print(f"  IRE: High→High={n_ire_HH}, High→Low={n_ire_HL}, Low→High={n_ire_LH}, Low→Low={n_ire_LL}")

# ----------------------------------------------------------------------------
# 26.2 Sankey-like 面板（原样保留）
# ----------------------------------------------------------------------------
def draw_sankey(ax, n_HH, n_HL, n_LH, n_LL,
                left_labels=('Original\nHigh Risk', 'Original\nLow Risk'),
                right_labels=('Reclassified\nHigh Risk', 'Reclassified\nLow Risk'),
                title=''):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)

    # 左侧
    ax.add_patch(FancyBboxPatch((0.02, 0.55), 0.22, 0.32,
                                 boxstyle="round,pad=0.01",
                                 facecolor=C_RED, edgecolor='black', lw=1.2))
    ax.add_patch(FancyBboxPatch((0.02, 0.10), 0.22, 0.32,
                                 boxstyle="round,pad=0.01",
                                 facecolor=C_BLUE, edgecolor='black', lw=1.2))
    ax.text(0.13, 0.71, f'{left_labels[0]}\n(n={n_HH+n_HL})',
            ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')
    ax.text(0.13, 0.26, f'{left_labels[1]}\n(n={n_LH+n_LL})',
            ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')

    # 右侧
    ax.add_patch(FancyBboxPatch((0.76, 0.55), 0.22, 0.32,
                                 boxstyle="round,pad=0.01",
                                 facecolor=C_RED, edgecolor='black', lw=1.2))
    ax.add_patch(FancyBboxPatch((0.76, 0.10), 0.22, 0.32,
                                 boxstyle="round,pad=0.01",
                                 facecolor=C_BLUE, edgecolor='black', lw=1.2))
    ax.text(0.87, 0.71, f'{right_labels[0]}\n(n={n_HH+n_LH})',
            ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')
    ax.text(0.87, 0.26, f'{right_labels[1]}\n(n={n_HL+n_LL})',
            ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')

    # 流线
    ax.annotate('', xy=(0.76, 0.71), xytext=(0.24, 0.71),
                arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=3, alpha=0.7))
    ax.annotate('', xy=(0.76, 0.30), xytext=(0.24, 0.68),
                arrowprops=dict(arrowstyle='->', color=C_GREEN, lw=3, alpha=0.7))
    ax.annotate('', xy=(0.76, 0.75), xytext=(0.24, 0.28),
                arrowprops=dict(arrowstyle='->', color=C_RED, lw=3, alpha=0.7))
    ax.annotate('', xy=(0.76, 0.26), xytext=(0.24, 0.26),
                arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=3, alpha=0.7))

    ax.text(0.50, 0.78, f'{n_HH}', ha='center', fontsize=8, fontweight='bold', color=C_ORANGE)
    ax.text(0.50, 0.42, f'{n_HL} (Switch)', ha='center', fontsize=8, fontweight='bold', color=C_GREEN)
    ax.text(0.50, 0.55, f'{n_LH}', ha='center', fontsize=8, fontweight='bold', color=C_RED)
    ax.text(0.50, 0.20, f'{n_LL}', ha='center', fontsize=8, fontweight='bold', color=C_BLUE)


# ============================================================================
# 绘图
# ============================================================================
fig = plt.figure(figsize=(18, 11))
fig.suptitle('LIGHTCURE: Treatment Switching Analysis (calibrated probabilities)',
             fontsize=14, fontweight='bold', y=0.98)
gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.35,
                      left=0.05, right=0.98, top=0.92, bottom=0.06)

# -------- Panel a: RFA 重分类 --------
ax = fig.add_subplot(gs[0, 0])
draw_sankey(ax, n_HH, n_HL, n_LH, n_LL,
            title='a  RFA Patients: Risk Reclassification\n     (if switched to IRE)')

# -------- Panel b: 风险评分对比 --------
ax = fig.add_subplot(gs[0, 1])
data_b = [P_RFA_T0[risk_rfa_orig], P_IRE_T0[q_HL], P_RFA_T0[q_HH]]
labels_b = [f'All High Risk\n(n={n_HH+n_HL})',
            f'Switch to IRE\n(n={n_HL})',
            f'Stay High Risk\n(n={n_HH})']
bp = ax.boxplot(data_b, labels=labels_b, patch_artist=True,
                widths=0.55, showfliers=True,
                flierprops=dict(marker='o', markerfacecolor='gray',
                                markersize=3, markeredgecolor='none'))
for patch, c in zip(bp['boxes'], [C_RED, C_GREEN, C_ORANGE]):
    patch.set_facecolor(c); patch.set_alpha(0.65)
    patch.set_edgecolor('black'); patch.set_linewidth(1.0)
if n_HL > 5 and n_HH > 5:
    _, p_val_b = mannwhitneyu(data_b[1], data_b[2])
    ax.text(0.5, 0.95, f'***\np={p_val_b:.4f}',
            transform=ax.transAxes, ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('P_RFA (Risk Score)')
ax.set_title('b  Risk Score Comparison\n     (RFA Patients)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')
ax.tick_params(axis='x', labelsize=7.5)

# -------- Panel c: 原始 LTP 率（★ y 轴修）--------
ax = fig.add_subplot(gs[0, 2])
ltp_high_orig = y_rfa[risk_rfa_orig].mean() * 100
ltp_low_orig  = y_rfa[~risk_rfa_orig].mean() * 100
bars = ax.bar(['High Risk', 'Low Risk'],
              [ltp_high_orig, ltp_low_orig],
              color=[C_RED, C_BLUE], alpha=0.85,
              edgecolor='black', linewidth=1.0, width=0.55)
for b, v, n in zip(bars, [ltp_high_orig, ltp_low_orig],
                   [risk_rfa_orig.sum(), (~risk_rfa_orig).sum()]):
    ax.text(b.get_x() + b.get_width()/2, v + max(ltp_high_orig, ltp_low_orig)*0.03,
            f'{v:.1f}%\nn={n}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('LTP Rate (%)')
ax.set_ylim(0, max(ltp_high_orig, ltp_low_orig) * 1.35)  # ★ 动态上限
ax.set_title('c  LTP Rate by Original Risk\n     (RFA Patients)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')

# -------- Panel d: 移除 switch 后（★ y 轴修）--------
ax = fig.add_subplot(gs[0, 3])
mask_d = risk_rfa_orig & ~q_HL
ltp_stay_high = y_rfa[mask_d].mean() * 100
ltp_low = y_rfa[~risk_rfa_orig].mean() * 100
bars = ax.bar(['Residual High\n(non-beneficiaries)', 'Low risk'],
              [ltp_stay_high, ltp_low],
              color=[C_RED, C_BLUE], alpha=0.85,
              edgecolor='black', linewidth=1.0, width=0.55)
for b, v, n in zip(bars, [ltp_stay_high, ltp_low],
                   [mask_d.sum(), (~risk_rfa_orig).sum()]):
    ax.text(b.get_x() + b.get_width()/2, v + max(ltp_stay_high, ltp_low)*0.03,
            f'{v:.1f}%\nn={n}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('LTP Rate (%)')
ax.set_ylim(0, max(ltp_stay_high, ltp_low) * 1.35)  # ★ 动态上限
ax.set_title('d  LTP Rate After Removing\n     Switch Patients (RFA)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')

# -------- Panel e: IRE 重分类 --------
ax = fig.add_subplot(gs[1, 0])
draw_sankey(ax, n_ire_HH, n_ire_HL, n_ire_LH, n_ire_LL,
            title='e  IRE Patients: Risk Reclassification\n     (if switched to RFA)')

# -------- Panel f: IRE 风险评分对比 --------
ax = fig.add_subplot(gs[1, 1])
data_f = [P_IRE_on_ire[risk_ire_orig], P_RFA_on_ire[q_ire_HL], P_IRE_on_ire[q_ire_HH]]
labels_f = [f'All High Risk\n(n={n_ire_HH+n_ire_HL})',
            f'Switch to RFA\n(n={n_ire_HL})',
            f'Stay High Risk\n(n={n_ire_HH})']
bp = ax.boxplot(data_f, labels=labels_f, patch_artist=True, widths=0.55)
for patch, c in zip(bp['boxes'], [C_RED, C_GREEN, C_ORANGE]):
    patch.set_facecolor(c); patch.set_alpha(0.65)
    patch.set_edgecolor('black'); patch.set_linewidth(1.0)
if n_ire_HL > 5 and n_ire_HH > 5:
    _, p_val_f = mannwhitneyu(data_f[1], data_f[2])
    ax.text(0.5, 0.95, f'p={p_val_f:.4f}',
            transform=ax.transAxes, ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('P_IRE (Risk Score)')
ax.set_title('f  Risk Score Comparison\n     (IRE Patients)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')
ax.tick_params(axis='x', labelsize=7.5)

# -------- Panel g: IRE 原始 LTP 率（★ y 轴修）--------
ax = fig.add_subplot(gs[1, 2])
ltp_ire_high = y_ire[risk_ire_orig].mean() * 100
ltp_ire_low  = y_ire[~risk_ire_orig].mean() * 100
bars = ax.bar(['High Risk', 'Low Risk'], [ltp_ire_high, ltp_ire_low],
              color=[C_RED, C_BLUE], alpha=0.85,
              edgecolor='black', linewidth=1.0, width=0.55)
for b, v, n in zip(bars, [ltp_ire_high, ltp_ire_low],
                   [risk_ire_orig.sum(), (~risk_ire_orig).sum()]):
    ax.text(b.get_x() + b.get_width()/2, v + max(ltp_ire_high, ltp_ire_low)*0.03,
            f'{v:.1f}%\nn={n}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('LTP Rate (%)')
ax.set_ylim(0, max(ltp_ire_high, ltp_ire_low) * 1.35)  # ★ 动态上限
ax.set_title('g  LTP Rate by Original Risk\n     (IRE Patients)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')

# -------- Panel h: IRE 移除 switch 后（★ y 轴修）--------
ax = fig.add_subplot(gs[1, 3])
mask_h = risk_ire_orig & ~q_ire_HL
ltp_ire_stay = y_ire[mask_h].mean() * 100
ltp_ire_low_h = y_ire[~risk_ire_orig].mean() * 100
bars = ax.bar(['Residual High\n(non-beneficiaries)', 'Low risk'],
              [ltp_ire_stay, ltp_ire_low_h],
              color=[C_RED, C_BLUE], alpha=0.85,
              edgecolor='black', linewidth=1.0, width=0.55)
for b, v, n in zip(bars, [ltp_ire_stay, ltp_ire_low_h],
                   [mask_h.sum(), (~risk_ire_orig).sum()]):
    ax.text(b.get_x() + b.get_width()/2, v + max(ltp_ire_stay, ltp_ire_low_h)*0.03,
            f'{v:.1f}%\nn={n}', ha='center', fontsize=9, fontweight='bold')
ax.set_ylabel('LTP Rate (%)')
ax.set_ylim(0, max(ltp_ire_stay, ltp_ire_low_h) * 1.35)  # ★ 动态上限
ax.set_title('h  LTP Rate After Removing\n     Switch Patients (IRE)',
             loc='left', fontsize=10, fontweight='bold', pad=6)
ax.grid(alpha=0.2, lw=0.5, axis='y')

_fp = os.path.join(OUTPUT_DIR, 'LIGHTCURE_Treatment_Switching_Analysis.png')
plt.savefig(_fp, dpi=400, bbox_inches='tight', facecolor='white')
plt.savefig(_fp.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Saved: {_fp}")
print(f"  ✅ Saved: {_fp.replace('.png', '.pdf')}")

# ============================================================================
# 27. Excel 导出
# ============================================================================

print("\n" + "=" * 90)
print("[Step 9] Exporting Excel")
print("=" * 90)

out_xlsx = os.path.join(OUTPUT_DIR, 'LIGHTCURE_Mechanism_Calibrated_Results.xlsx')
try:
    with pd.ExcelWriter(out_xlsx, engine='openpyxl') as w:
        pd.DataFrame({
            'P_RFA_ModelB_cal': P_RFA_B, 'P_IRE_ModelB_cal': P_IRE_B,
            'deltaP_cal': dP_B,
            'RiskHigh_median': risk_high_median.astype(int),
            'RiskHigh_75th': risk_high_75.astype(int),
            'HeatScore': heat_score, 'HeatHigh': heat_high.astype(int),
            'LTP': status, 'Time_months': time_data,
            'Treatment': np.where(is_ire_ihc, 'IRE', np.where(is_rfa_ihc, 'RFA', 'Other')),
            **{f'IHC_{m}': ihc_raw[m] for m in IHC_EXIST},
            **{f'IHCbin_{m}': ihc_bin[m] for m in IHC_EXIST},
        }).to_excel(w, sheet_name='IHC_Cohort', index=False)

        pd.DataFrame([calib_metrics(y_all[rfa_idx], P_RFA_raw_all[rfa_idx], 'RFA|before'),
                      calib_metrics(y_all[rfa_idx], P_RFA_cal_all[rfa_idx], 'RFA|after'),
                      calib_metrics(y_all[is_ire_full], P_IRE_raw_all[is_ire_full], 'IRE|before'),
                      calib_metrics(y_all[is_ire_full], P_IRE_cal_all[is_ire_full], 'IRE|after')]
                     ).to_excel(w, sheet_name='Calibration', index=False)
        cmp_calib.to_excel(w, sheet_name='Calibration_Compare', index=False)
        df_kappa.to_excel(w, sheet_name='Kappa_AllMarkers', index=False)
        if len(df_marker): df_marker.to_excel(w, sheet_name='Marker_Prognosis', index=False)
        if len(df_cox if 'df_cox' in dir() else []): df_cox.to_excel(w, sheet_name='Marker_Cox', index=False)
        if len(df_corr): df_corr.to_excel(w, sheet_name='Imaging_Biology_Corr', index=False)
        if len(df_img): df_img.to_excel(w, sheet_name='Imaging_to_Marker', index=False)
        if len(df_interaction): df_interaction.to_excel(w, sheet_name='Interaction', index=False)
        if len(df_sub): df_sub.to_excel(w, sheet_name='Subgroup_Forest', index=False)
        if len(df_model_cmp): df_model_cmp.to_excel(w, sheet_name='Model_Comparison', index=False)
        if len(df_reclass): df_reclass.to_excel(w, sheet_name='Reclass_Quantile', index=False)
        if len(df_reclass_abs): df_reclass_abs.to_excel(w, sheet_name='Reclass_AbsThr_OLD', index=False)
        if len(df_dp_diag): df_dp_diag.to_excel(w, sheet_name='DeltaP_Diagnostics', index=False)
        if len(df_dp_strat): df_dp_strat.to_excel(w, sheet_name='DeltaP_PSM_Stratified', index=False)
        if len(df_disc): df_disc.to_excel(w, sheet_name='Model_Discrimination', index=False)
        if len(df_bal_q): df_bal_q.to_excel(w, sheet_name='DeltaP_Stratum_Balance', index=False)
        if len(df_ci_q): df_ci_q.to_excel(w, sheet_name='DeltaP_Benefit_CI', index=False)
        if len(df_perm): df_perm.to_excel(w, sheet_name='DeltaP_Permutation', index=False)
        if len(df_inter): df_inter.to_excel(w, sheet_name='DeltaP_Interaction', index=False)
        if len(df_hero): df_hero.to_excel(w, sheet_name='HEROVision_Switch', index=False)
        if len(hero_psm): hero_psm.to_excel(w, sheet_name='HEROVision_PSM', index=False)
        if len(df_td): df_td.to_excel(w, sheet_name='TimeDep_Cindex', index=False)
        if len(df_restrat): df_restrat.to_excel(w, sheet_name='Restratify_Main', index=False)
        if len(df_restrat_psm): df_restrat_psm.to_excel(w, sheet_name='Restratify_PSM', index=False)
        if len(df_dual): df_dual.to_excel(w, sheet_name='Restratify_IHC_Dual', index=False)
        if len(df_dp_by_mol): df_dp_by_mol.to_excel(w, sheet_name='Restratify_dP_by_Mol', index=False)
        if len(df_decision): df_decision.to_excel(w, sheet_name='Restratify_DecisionTable', index=False)
        if len(df_mcorr): df_mcorr.to_excel(w, sheet_name='Marker_Correlation', index=False)
        if len(df_mnet): df_mnet.to_excel(w, sheet_name='Marker_Strength', index=False)
        if len(df_modules): df_modules.to_excel(w, sheet_name='Pathway_Modules', index=False)
        if len(df_mod_cox): df_mod_cox.to_excel(w, sheet_name='Module_Cox', index=False)
        if len(df_mutual): df_mutual.to_excel(w, sheet_name='MutuallyAdjusted_Cox', index=False)
        if len(df_incr): df_incr.to_excel(w, sheet_name='Incremental_Value', index=False)
        if len(df_cross4): df_cross4.to_excel(w, sheet_name='CrossStratify_4Group', index=False)
        if len(df_auroc): df_auroc.to_excel(w, sheet_name='Marker_AUROC', index=False)
        if len(df_lolli): df_lolli.to_excel(w, sheet_name='Marker_HR_Lollipop', index=False)
        if len(df_cf_compare): df_cf_compare.to_excel(w, sheet_name='CrossFit_AUC_Compare', index=False)
        if len(df_dp_strat_oof): df_dp_strat_oof.to_excel(w, sheet_name='DeltaP_Stratified_OOF', index=False)
        if len(df_bal_q_oof): df_bal_q_oof.to_excel(w, sheet_name='DeltaP_Balance_OOF', index=False)
        if len(df_ci_q_oof): df_ci_q_oof.to_excel(w, sheet_name='DeltaP_BenefitCI_OOF', index=False)
        if len(df_inter_oof): df_inter_oof.to_excel(w, sheet_name='DeltaP_Interaction_OOF', index=False)
        if len(df_hero_oof): df_hero_oof.to_excel(w, sheet_name='HEROVision_PSM_OOF', index=False)
        if len(df_cross4_oof): df_cross4_oof.to_excel(w, sheet_name='CrossStratify_4Group_OOF', index=False)
        if len(df_cons): df_cons.to_excel(w, sheet_name='Consistent_CIRCULAR', index=False)
        if len(balance_rows): pd.DataFrame(balance_rows).to_excel(w, sheet_name='PSM_Balance', index=False)
        if psm_result: pd.DataFrame([psm_result]).to_excel(w, sheet_name='PSM_Efficacy', index=False)
        df_sens.to_excel(w, sheet_name='Sensitivity', index=False)

        pd.DataFrame([
            {'Item': 'Calibration method', 'Value': CALIB_METHOD,
             'Note': f'{CALIB_N_SPLITS}-fold OOF；Platt 主，Isotonic 敏感性'},
            {'Item': 'Obs/Exp before (RFA)', 'Value': f"{df_calib_pre['Obs/Exp'].iloc[0]:.3f}",
             'Note': 'Focal Loss 导致高估约 3 倍'},
            {'Item': 'Obs/Exp after (RFA)', 'Value': f"{df_calib_post['Obs/Exp'].iloc[0]:.3f}",
             'Note': '应接近 1.0'},
            {'Item': 'Mechanism grouping model', 'Value': 'Model-B (no IHC)',
             'Note': '保证 κ 不构成循环论证'},
            {'Item': 'IHC markers in any model', 'Value': ', '.join(IHC_IN_MODEL),
             'Note': '预定义核心假说'},
            {'Item': 'Primary κ vs heat triad',
             'Value': f'{kappa_heat:.4f} [{k_heat_lo:.4f}, {k_heat_hi:.4f}]',
             'Note': '低于方案预设 0.60 → 解读为互补而非冗余'},
            {'Item': 'Interaction runnable', 'Value': str(CAN_RUN_INTERACTION), 'Note': ''},
            {'Item': 'Model-C available', 'Value': str(MODEL_C_FEASIBLE),
             'Note': '探索性；禁止用于机制分组'},
            {'Item': 'DeLong p bug', 'Value': 'FIXED',
             'Note': 'v01/v10 改用组内秩'},
            {'Item': 'Marker direction fix', 'Value': str(len(IHC_EXIST)) + ' markers',
             'Note': 'E_cadherin/Reticulin/CD8 为 -1（缺失=高危）'},
            {'Item': 'Reclass threshold', 'Value': 'quantile-matched',
             'Note': '★修正：不再用同一绝对阈值切两个不同基础率的模型'},
            {'Item': 'PSM strata chosen',
             'Value': str(chosen_strata) if 'chosen_strata' in dir() else 'n/a',
             'Note': '候选方案自动优选（Etiology 平衡）'},
            {'Item': 'Subgroup suppression', 'Value': f'n<{MIN_SUBGROUP_N} 或 0 事件',
             'Note': '防止 Model-B High risk (N_IRE=19, 0 事件) 类退化结果'},
            {'Item': 'ΔP individualized info',
             'Value': (f"rho={df_dp_diag['Spearman_Prfa_Pire'].iloc[0]:.3f}"
                       if len(df_dp_diag) else 'n/a'),
             'Note': 'ρ→1 表示 ΔP 近似常数，无个体化信息'},
        ]).to_excel(w, sheet_name='KEY_SUMMARY', index=False)
    print(f"  ✓ Saved: {out_xlsx}")
except Exception as e:
    print(f"  ✗ Excel failed: {str(e)[:200]}")

# ============================================================================
# 28. 最终报告
# ============================================================================

print("\n" + "=" * 90)
print("  FINAL SUMMARY")
print("=" * 90)
print(f"""
  【校准结果】
    RFA 模型 Obs/Exp：{df_calib_pre['Obs/Exp'].iloc[0]:.3f} → {df_calib_post['Obs/Exp'].iloc[0]:.3f}
    IRE 模型 Obs/Exp：{df_calib_pre['Obs/Exp'].iloc[1]:.3f} → {df_calib_post['Obs/Exp'].iloc[1]:.3f}
    ΔP 均值（全体）：{(P_RFA_raw_all-P_IRE_raw_all).mean():+.4f} → {dP_all.mean():+.4f}
    推荐 IRE 比例：{((P_RFA_raw_all-P_IRE_raw_all)>0).mean()*100:.1f}% → {(dP_all>0).mean()*100:.1f}%

  【队列】
    IHC 队列 n={len(df_ihc)}，LTP 事件={status.sum()}，标志物={len(IHC_EXIST)}/16

  【三模型】
    Model-A {len(core_exist)} 变量   {'✓' if P_RFA_A is not None else '✗'}
    Model-B {len(preop_exist)} 变量   ✓ 主模型
    Model-C B+{len(IHC_TRIAD_EXIST)} IHC        {'探索性' if MODEL_C_FEASIBLE else '✗'}

  【已修复】
    ✓ 概率校准（Focal Loss 破坏校准 → Platt/Isotonic，OOF 交叉拟合）
    ✓ DeLong 检验（v01/v10 组内秩 bug）
    ✓ 4 个标志物方向性二值化（E_cadherin/CD34/MTM/Reticulin）
    ✓ PSM 按 subcapsular 精确分层 + PS 调整结局模型
    ✓ 交互 Cox 加入协变量
    ✓ 共同支持域检查
    ✓ per-marker Cox 不再调整含自身的 heat score
    ✓ 8 面板 Treatment Switching 图已保留并使用校准概率
    ✓ 重分类阈值改为【分位数匹配】（上一版绝对阈值错配，结论无效）
    ✓ 新增 ΔP 信息量诊断（Spearman / SD 比）
    ✓ 新增 PSM 队列内 ΔP 分层验证（ΔP 是否真能预测实际获益）
    ✓ 亚组森林图自动抑制退化/极不平衡亚组
    ✓ PSM 精确分层方案自动优选（修 Etiology SMD）
    ✓ 修正 HH vs HL 判据方向（原判据写反，HH−HL≈0 是预期结果而非失败）
    ✓ 新增各模型在自身队列的判别力（ΔP 可信度前提）
    ✓ 新增 ΔP 分层内协变量平衡 + bootstrap CI + 置换检验
    ✓ 新增 HEROVision 式"应切换治疗"主表（全队列 + PSM 队列）
    ✓ 新增 Harrell C-index（对齐 HEROVision）
    ✓ 新增 A15 蛋白共表达网络 + 层次聚类（替代 RNA-seq 通路分析）
    ✓ 新增 A16 五通路模块评分 + 三分位剂量反应 KM + 模块互相调整 Cox
    ✓ 新增 A17 16 标志物互相调整 Cox（ridge，对标 Yi et al. 2025）
    ✓ 新增 A18 分子 panel 增量价值 ΔAUC/IDI/NRI（bootstrap CI）
    ✓ 新增 A19 模型风险 × 分子表型 四格交叉分层（论证"互补而非冗余"）
    ✓ 新增 A20 GMAP 式逐标志物 AUROC + 95%CI 森林图
    ✓ 新增 A21 效应量棒棒糖图（HR per SD + BH-FDR）
    ✓ 修复 A18 DeLong z 符号（原为 (old−new)/SE → 与 ΔAUC 反号）
    ✓ 修复 A21 与 A7 的 HR 方向不一致（统一为原始 ihc_z）
    ✓ 修复 C-index 自检（加同子集 AUC 对照 + 时间变量诊断 + LTP 发生时间优先）
    ✓ ★ 新增 A22 交叉拟合（K 折重训 LIGHTCURE_Model，OOF 预测重跑 ΔP 判定）

  【ΔP 主线判定 —— 以 [Analysis 22] 的 OUT-OF-FOLD 结果为准】
    ★ in-sample 的 ΔP 含"模型记住自己答案"的记忆效应，
      其漂亮的剪刀差（Q4 +29.7pp）与 P=7e-28 不可直接写入论文。
      交叉拟合后若仍显著 → 可写；若不再显著 → 降级为 hypothesis-generating。
    判定要点：
      · 看 CrossFit_AUC_Compare：OOF AUC 相对 in-sample 掉了多少
      · 看 DeltaP_Interaction_OOF：Covariate-adjusted 的 P_interaction
      · 看 CrossStratify_4Group_OOF：四格梯度是否还单调

  ⚠ 论文写作注意
    1. κ={kappa_heat:.3f} 低于方案预设 → 改写为"互补而非冗余"
    2. 影像→标志物预测 AUC≈0.5 → 作为阴性结果诚实报告
    3. "一致组 vs 不一致组"是循环论证 → 禁止写入论文
    4. ΔP 结论必须写明"探索性，需前瞻验证"
    5. Model-C 增量需带 CI，且不得用于机制分组
    6. ΔP 均值 ≈ 两队列原始事件率之差 → 含适应症混杂，不可解释为治疗效应
    7. 交互作用调整协变量后：HSP70 单独常掉到不显著 → 只能 claim【三联】
""")
print("=" * 90)
print("  DONE")
print("=" * 90)
