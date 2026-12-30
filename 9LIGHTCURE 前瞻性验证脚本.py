# -*- coding: utf-8 -*-
"""
LIGHTCURE 前瞻性真实世界验证脚本（★ v3.2: IHC 变量来源统一 + 特征顺序对齐 + 校准器外部加载）

================================================================================
★ 本次修改的唯一主题：IHC 变量纳入问题（以及由它连带出来的两个隐患）
================================================================================

【改动 1】IHC 变量来源统一 —— 根治 HIF_1α 静默丢失 + ihc_dim 不匹配
------------------------------------------------------------------
原代码：
    IHC_ENHANCEMENT_VARS = ["HSP70", "HIF_1α", "BCL_2", "MVI", ...]
    ihc_dim = len(IHC_ENHANCEMENT_VARS)

问题有两层：
  (a) "HIF_1α"（希腊字母）在多数环境下与数据列名 HIF_1A 对不上，
      而这里并没有"找不到就报错"的机制 —— 于是 HIF-1α 被静默丢弃，
      ihc_dim 变成 7，加载训练好的 8 维权重时 state_dict 维度不匹配直接崩；
      即便侥幸能跑，特征含义也已经错位。
  (b) 训练脚本（7LIGHTCURE-Dynamic v3.2）用的是【别名解析】后的实际列名，
      并且把结果写进了 LIGHTCURE_Dynamic_meta.json 的 'ihc_vars'。

修复：
    ★ 优先从 meta.json 读取训练时【实际使用】的 IHC 列名与 ihc_dim；
      meta 不存在时，才退回本地别名解析（HIF_1A / HIF_1α / HIF-1A / HIF1A ...）。
    这样验证端的变量集合、顺序、维度与训练端逐字一致。

【改动 2】术后变量特征顺序对齐（★ 这是一个真 bug，不是理论风险）
------------------------------------------------------------------
原代码：
    POSTOP_VARS_T3_COMBINED = list(set(POSTOP_VARS_T1 + POSTOP_VARS_T3))
训练脚本里同样写了 list(set(...))。但 Python 的 set 对字符串的排列顺序
受 PYTHONHASHSEED 影响 —— 两次运行的顺序可能不同！
    训练时顺序: [A, B, C]   验证时顺序: [C, A, B]
→ 特征错位，模型输入语义全乱，AUC 会莫名其妙地掉。
修复：一律使用 meta.json 里保存的 postop_vars_T1 / postop_vars_T3_combined 顺序。

【改动 3】★ 分类变量编码的静默破坏 bug（顺手修，否则预测全是噪声）
------------------------------------------------------------------
原代码对 CATEGORICAL_ENCODING 里出现的所有列无条件执行：
    df[var] = df[var].apply(lambda x: mapping.get(str(x).strip(), np.nan) ...)
若前瞻数据里这些列【本来就是数值 0/1】（训练脚本正是直接 astype(float) 读的），
那么 str(0).strip() == '0'，mapping 里没有 '0' 这个键 → 返回 NaN。
    结果：11 个术前变量被整体清空成 NaN，再被填成 0 → 预测退化成常数。
这是"跑得通但结果全错"的典型，必须修：
    现在只有当列的 dtype 为 object / 字符串时才做映射，且映射失败保留原值。

【改动 4】校准器改为【外部加载】，不在验证集上现拟合
------------------------------------------------------------------
原代码：iso.fit_transform(y_pred_raw, y_true) —— 在验证集上拟合 isotonic，
再用同一批数据算 Brier / 阈值 / 混淆矩阵。这是循环评估，会系统性高估校准，
也会让最优阈值偷看答案。
修复：加载训练阶段保存的 LIGHTCURE_Dynamic_{tp}_iso.pkl 并直接 transform；
    找不到时才退回使用原始概率并明确告警（不在测试集上拟合）。

【改动 5】补齐 T1M（术后 1 月）时点
------------------------------------------------------------------
训练脚本 v3.2 可选训练 T1M；本脚本现在也会尝试加载它（缺失则自动跳过）。

【改动 6】术前缺失不再填 0
------------------------------------------------------------------
原代码缺失填 0（等于"取了标准化后很极端的一个值"）。
改为用前瞻队列自身的中位数填充，并对每列缺失数给出告警。

================================================================================
★ 未改动（严格保持原样）
================================================================================
  · MissingAdaptiveEncoder / LIGHTCURE_Dynamic_Model：模型结构与 forward 逻辑零改动
  · FocalLoss 相关：本脚本只做推理，不涉及
  · calc_metrics：Youden 自动阈值与全部指标定义原样
  · 风险分层 0.2 / 0.5、4 面板绘图（饼图 / ROC / 雷达图 / 混淆矩阵）原样
  · 数据来源：只读取你自己的前瞻数据文件，无任何模拟/合成数据
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
import json
import os
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    confusion_matrix, brier_score_loss, precision_score, recall_score,
    average_precision_score, precision_recall_curve
)
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from lightcure_paths import result_dir

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.dpi'] = 600

print("=" * 80)
print("     LIGHTCURE 前瞻性真实世界验证（★ v3.2）")
print("     IHC 变量来源统一 · 特征顺序对齐 · 校准器外部加载")
print("=" * 80)

# ============================================================================
# 0. 路径配置
# ============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

# 训练产物目录（与 7LIGHTCURE-Dynamic v3.2 的 artifact_dir 必须一致）
ARTIFACT_DIR = os.path.join(str(result_dir('dynamic')), 'models')

OUTPUT_DIR = str(result_dir('prospective'))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 前瞻数据文件（★ 你自己的真实数据；按顺序尝试）
PROSPECTIVE_DATA_CANDIDATES = [
    os.path.join(BASE_DIR, 'Prospective_Validation.xlsx'),
    r"D:/浙一/Papers/IRE预测模型/最终分析数据/Prospective_Validation.xlsx",
    r"D:\浙一\Papers\IRE预测模型\最终分析数据\Prospective_Validation.xlsx",
]

MODEL_DIRS = [
    ARTIFACT_DIR,
    r'D:/浙一/Papers/IRE预测模型/最终分析数据/models',
    os.path.join(BASE_DIR, 'models'),
    BASE_DIR,
    '.',
    '../models',
    r'D:/Python代码/IRE预测模型/LIGHTCURE_Deployment/models',
]

# ============================================================================
# 1. 变量定义（★ IHC 以训练端 meta 为准；此处仅作为 meta 缺失时的回退）
# ============================================================================

from lightcure_feature_config import (
    FEATURE_CONFIG_VERSION,
    get_postop_features,
    get_preop_features,
)

PREOP_MANDATORY_VARS = get_preop_features()
_POSTOP_FEATURES = get_postop_features()

POSTOP_VARS_T1M = _POSTOP_FEATURES["postop_t1m"]

POSTOP_VARS_T1 = _POSTOP_FEATURES["postop_t3"]

POSTOP_VARS_T3 = _POSTOP_FEATURES["postop_t6"]

# ★ IHC 档位（与训练脚本 7LIGHTCURE-Dynamic v3.2 的 IHC_SET 保持一致）
#   训练脚本当前默认 = 'original8'。若你改了训练端档位，这里也要同步改。
IHC_TRIAD_ONLY = ['HSP70', 'HIF_1A', 'BCL_2']
IHC_ORIGINAL_8 = ['HSP70', 'HIF_1A', 'BCL_2',
                  'MVI', 'E_cadherin', 'CK19', 'VEGF', 'MMP_9']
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

# ★★ 回退档位：必须与训练脚本的 IHC_SET 一致（当前训练脚本为 'original8'）★★
IHC_SET_FALLBACK = 'original8'

# ★ IHC 别名表（解决 HIF_1α / HIF-1A 等写法的坑）
IHC_ALIASES = {
    'HSP70':  ['HSP70', 'HSP-70', 'HSP 70', 'HSPA1A'],
    'HIF_1A': ['HIF_1A', 'HIF_1α', 'HIF-1A', 'HIF1A', 'HIF_1a', 'HIF-1α'],
    'BCL_2':  ['BCL_2', 'BCL-2', 'BCL2', 'Bcl_2'],
    'PD_1':   ['PD_1', 'PD-1', 'PD1'],
    'MTM':    ['MTM', 'Macrotrabecular', 'MTM_HCC'],
    'MVI':    ['MVI', 'Microvascular_Invasion', 'MicrovascularInvasion'],
}

CATEGORICAL_ENCODING = {
    "Sex": {
        '女': 0, 'Female': 0, 'F': 0,
        '男': 1, 'Male': 1, 'M': 1,
    },
    "us_well_defined_margin_preop": {'否': 0, '是': 1},
    "Etiology": {'Other': 0, 'HBV': 1, 'HCV': 2, 'NAFLD': 3, 'ALD': 4},
    "Recurrence_or_Primary": {
        'Primary': 0, '初发': 0, '首发': 0,
        'Recurrent': 1, '复发': 1,
    },
    "Portal_Hypertension": {'否': 0, '无': 0, 'No': 0, '是': 1, '有': 1, 'Yes': 1},
    "us_enlarged_lymph_nodes_preop": {'否': 0, '是': 1},
    "DWI_High_preop": {'否': 0, '是': 1},
    "Restricted_Diffusion_preop": {'否': 0, '是': 1},
    "Arterial_Enhancement_preop": {'否': 0, '是': 1},
    "location": {'Left': 0, 'Right': 1, 'Other': 2},
    "us_gallbladder_invasion_preop": {'否': 0, '是': 1},
    "Margin_Ill_Defined_preop": {'否': 0, '是': 1},

    "Complete_Ablation_post1m": {'否': 0, '是': 1},
    "Margil_Enhancement_post1m": {'否': 0, '是': 1},

    "Complete_Ablation_post3m": {'否': 0, '是': 1},
    "New_Nodule_post3m": {'否': 0, '是': 1},
    "New_Nodule_Enhancement_post3m": {'否': 0, '是': 1},
    "Margil_Enhancement_post3m": {'否': 0, '是': 1},
    "Arterial_Enhancement_post3m": {'否': 0, '是': 1},

    "Complete_Ablation_post6m": {'否': 0, '是': 1},
    "Margil_Enhancement_post6m": {'否': 0, '是': 1},
    "New_Nodule_post6m": {'否': 0, '是': 1},
    "New_Nodule_Enhancement_post6m": {'否': 0, '是': 1},
    "Arterial_Enhancement_post6m": {'否': 0, '是': 1},

    "MVI": {'否': 0, '是': 1},
}

# 时点顺序（与训练脚本 TP_ORDER 一致）
TP_ORDER = ['T0', 'T1M', 'T1', 'T3']
# Publication labels: T0 (preoperative), T1 (1 month), T2 (3 months), T3 (6 months).
TP_LABEL = {'T0': 'T0', 'T1M': 'T1', 'T1': 'T2', 'T3': 'T3'}

print(f"\n[Variable Definitions]")
print(f"  Preoperative variables : {len(PREOP_MANDATORY_VARS)}")
print(f"  Postop 1-month vars    : {len(POSTOP_VARS_T1M)}")
print(f"  Postop 3-month vars    : {len(POSTOP_VARS_T1)}")
print(f"  Postop 6-month vars    : {len(POSTOP_VARS_T3)}")
print(f"  IHC fallback set       : {IHC_SET_FALLBACK} "
      f"({len(IHC_SETS[IHC_SET_FALLBACK])} markers)")
print(f"  ★ IHC / 变量顺序将以训练端 meta.json 为准（若存在）")

# ============================================================================
# 2. 模型定义（★ 零改动，与训练脚本逐字一致）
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
# 3. 变量解析辅助函数（★ IHC 别名解析 + 安全转数值）
# ============================================================================

def find_file(fname, model_dirs):
    for d in model_dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


def resolve_ihc_column(df, canonical):
    """按别名表在 df 里找 IHC 列；返回真实列名或 None"""
    for alias in IHC_ALIASES.get(canonical, [canonical]):
        if alias in df.columns:
            return alias
    norm_map = {c.lower().replace('_', '').replace('-', ''): c for c in df.columns}
    key = canonical.lower().replace('_', '').replace('-', '')
    return norm_map.get(key, None)


def resolve_ihc_list(df, canonical_list):
    """批量解析 IHC 列，返回 (已解析列名列表, 未找到列表)"""
    found, missing = [], []
    for m in canonical_list:
        c = resolve_ihc_column(df, m)
        if c is None:
            missing.append(m)
        else:
            found.append(c)
    return found, missing


def to_numeric_series(s):
    """★ 安全转数值：字符串型 IHC（如 '阳性'/'阴性'）不会崩，而是编码为整数"""
    s = s if isinstance(s, pd.Series) else pd.Series(s)
    if s.dtype == object:
        return pd.Series(pd.Categorical(s).codes, index=s.index).astype(float)
    return pd.to_numeric(s, errors='coerce')


def load_artifact_meta():
    """
    ★ 读取训练端保存的 meta.json —— 这是本次修改的核心。
    它记录了训练时【真实使用】的变量名与顺序，以及各时点的 exact dims。
    """
    meta_path = find_file('LIGHTCURE_Dynamic_meta.json', MODEL_DIRS)
    if meta_path is None:
        return None
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        artifact_version = meta.get('feature_config_version')
        if artifact_version != FEATURE_CONFIG_VERSION:
            raise ValueError(
                "训练产物的特征版本不匹配："
                f"artifact={artifact_version!r}, code={FEATURE_CONFIG_VERSION!r}。"
                "请按新特征清单重新训练动态模型，不能混用旧权重。"
            )
        print(f"  ✅ 训练端 meta 已加载: {meta_path}")
        return meta
    except ValueError:
        raise
    except Exception as e:
        print(f"  ⚠ meta 读取失败（{str(e)[:80]}），将使用本地变量定义")
        return None


# ============================================================================
# 4. 模型加载（★ 维度与变量顺序一律以 meta 为准）
# ============================================================================

def load_models(meta=None, df=None):
    print("\n[Step 1] 加载术后动态模型...")

    # ---- 4.1 决定变量清单与维度 ----
    if meta is not None:
        preop_vars = list(meta.get('preop_vars', PREOP_MANDATORY_VARS))
        postop_map = {
            'T0':  [],
            'T1M': list(meta.get('postop_vars_T1M', POSTOP_VARS_T1M)),
            'T1':  list(meta.get('postop_vars_T1',
                                 list(dict.fromkeys(POSTOP_VARS_T1M + POSTOP_VARS_T1)))),
            'T3':  list(meta.get('postop_vars_T3_combined',
                                 list(dict.fromkeys(POSTOP_VARS_T1M + POSTOP_VARS_T1 + POSTOP_VARS_T3)))),
        }
        ihc_vars = list(meta.get('ihc_vars', IHC_SETS[IHC_SET_FALLBACK]))
        src = 'meta.json（训练端实际使用）'
    else:
        preop_vars = [v for v in PREOP_MANDATORY_VARS if (df is None or v in df.columns)]
        postop_map = {
            'T0':  [],
            'T1M': POSTOP_VARS_T1M,
            'T1':  list(dict.fromkeys(POSTOP_VARS_T1M + POSTOP_VARS_T1)),
            'T3':  list(dict.fromkeys(POSTOP_VARS_T1M + POSTOP_VARS_T1 + POSTOP_VARS_T3)),
        }
        if df is not None:
            ihc_vars, ihc_missing = resolve_ihc_list(df, IHC_SETS[IHC_SET_FALLBACK])
            if ihc_missing:
                print(f"  ⚠ 未找到的 IHC 标志物: {ihc_missing}")
        else:
            ihc_vars = list(IHC_SETS[IHC_SET_FALLBACK])
        src = f'本地定义（回退档位 {IHC_SET_FALLBACK}）'

    print(f"\n  --- 变量来源: {src} ---")
    print(f"  Preop vars : {len(preop_vars)}")
    print(f"  IHC vars   : {len(ihc_vars)}  → {ihc_vars}")
    for tp in TP_ORDER:
        print(f"  {tp:4s} postop: {len(postop_map.get(tp, []))}")

    # ---- 4.2 逐时点加载 ----
    def load_tp(tp_name, postop_vars):
        postop_dim = len(postop_vars)
        preop_dim = len(preop_vars)
        ihc_dim = len(ihc_vars)
        input_dim = preop_dim + postop_dim + ihc_dim

        model_path = find_file(f'LIGHTCURE_Dynamic_{tp_name}.pth', MODEL_DIRS)
        scaler_path = find_file(f'LIGHTCURE_Dynamic_{tp_name}_scaler.pkl', MODEL_DIRS)

        if model_path is None or scaler_path is None:
            print(f"  ⚠️ {tp_name} 文件缺失（跳过该时点）")
            return None, None, None

        # ★ 若 meta 给了 exact dims，优先用 meta 的（防止变量清单解析有出入）
        if meta is not None and tp_name in meta.get('timepoints', {}):
            tm = meta['timepoints'][tp_name]
            input_dim = int(tm['input_dim'])
            preop_dim = int(tm['preop_dim'])
            postop_dim = int(tm['postop_dim'])
            ihc_dim = int(tm['ihc_dim'])
            dim_src = 'meta'
        else:
            dim_src = 'computed'

        model = LIGHTCURE_Dynamic_Model(
            input_dim=input_dim,
            preop_dim=preop_dim,
            postop_dim=postop_dim,
            ihc_dim=ihc_dim,
            hidden_dims=[192, 96, 48],
            dropout=0.45
        )

        state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
        state_dict = {k: (v.float() if v.dtype == torch.float16 else v)
                      for k, v in state_dict.items()}

        try:
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"  ❌ {tp_name} 权重加载失败（维度不匹配）: {str(e)[:160]}")
            print(f"     模型期望 input_dim={input_dim}, preop={preop_dim}, "
                  f"postop={postop_dim}, ihc={ihc_dim} (src={dim_src})")
            print(f"     ★ 请确认训练端与验证端的 IHC 档位一致 "
                  f"（训练 IHC_SET vs 本脚本 IHC_SET_FALLBACK={IHC_SET_FALLBACK}）")
            return None, None, None

        model.eval()

        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)

        # ★ 外部校准器（训练阶段保存）
        iso = None
        iso_path = find_file(f'LIGHTCURE_Dynamic_{tp_name}_iso.pkl', MODEL_DIRS)
        if iso_path is not None:
            try:
                with open(iso_path, 'rb') as f:
                    iso = pickle.load(f)
            except Exception:
                iso = None

        print(f"  ✅ {tp_name} 加载成功 (in={input_dim}, pre={preop_dim}, "
              f"post={postop_dim}, ihc={ihc_dim}, src={dim_src}, "
              f"iso={'✓' if iso is not None else '✗'})")
        return model, scaler, iso

    bundle = {}
    for tp in TP_ORDER:
        pv = postop_map.get(tp, [])
        m, s, iso = load_tp(tp, pv)
        if m is None:
            continue
        bundle[tp] = {
            'model': m,
            'scaler': s,
            'iso': iso,
            'preop_vars': preop_vars,
            'postop_vars': pv,
            'ihc_vars': ihc_vars,
        }

    if len(bundle) == 0:
        print("  ❌ 没有任何时点加载成功")
    return bundle


# ============================================================================
# 5. 预测函数（★ 使用 bundle 内保存的变量清单，顺序与训练端一致）
# ============================================================================

def predict_at_tp(bundle, tp_name, row):
    tp = bundle.get(tp_name)
    if tp is None or tp['model'] is None:
        return None

    model = tp['model']
    scaler = tp['scaler']
    preop_vars = tp['preop_vars']
    postop_vars = tp['postop_vars']
    ihc_vars = tp['ihc_vars']

    # ---- 术前 ----
    X_preop = np.array([row.get(v, np.nan) for v in preop_vars], dtype=float).reshape(1, -1)
    X_preop = np.nan_to_num(X_preop, nan=0.0)

    # ---- 术后（允许缺失 → mask=0）----
    X_postop = np.zeros((1, len(postop_vars)))
    postop_mask = np.zeros((1, len(postop_vars)))
    for i, v in enumerate(postop_vars):
        val = row.get(v, np.nan)
        if val is not None and not pd.isna(val):
            try:
                X_postop[0, i] = float(val)
                postop_mask[0, i] = 1.0
            except Exception:
                pass

    # ---- IHC（允许缺失 → mask=0，走缺失嵌入）----
    X_ihc = np.zeros((1, len(ihc_vars)))
    ihc_mask = np.zeros((1, len(ihc_vars)))
    for i, v in enumerate(ihc_vars):
        val = row.get(v, np.nan)
        if val is not None and not pd.isna(val):
            try:
                X_ihc[0, i] = float(val)
                ihc_mask[0, i] = 1.0
            except Exception:
                pass

    X_raw = np.concatenate([X_preop, X_postop, X_ihc], axis=1)
    X_scaled = scaler.transform(X_raw)

    X_t = torch.FloatTensor(X_scaled)
    pm_t = torch.FloatTensor(postop_mask)
    im_t = torch.FloatTensor(ihc_mask)

    with torch.no_grad():
        prob = model(X_t, pm_t, im_t).numpy().flatten()

    prob = float(np.clip(prob[0], 1e-6, 1 - 1e-6))
    prob_cal = prob

    # ★ 应用训练端保存的校准器（不在验证集上现拟合）
    iso = tp.get('iso', None)
    if iso is not None:
        try:
            prob_cal = float(np.clip(
                np.asarray(iso.transform([prob])).ravel()[0], 1e-6, 1 - 1e-6))
        except Exception:
            prob_cal = prob

    # 风险分层（保持原阈值不变）
    if prob_cal < 0.2:
        risk_group = 'Low'
    elif prob_cal < 0.5:
        risk_group = 'Intermediate'
    else:
        risk_group = 'High'

    n_postop = int(postop_mask.sum())
    n_ihc = int(ihc_mask.sum())
    total_vars = len(postop_vars) + len(ihc_vars)
    completeness = ((n_postop + n_ihc) / total_vars * 100) if total_vars > 0 else 100.0

    return {
        f'P_LTP_{tp_name}': prob,
        f'P_LTP_{tp_name}_cal': prob_cal,
        f'Risk_Group_{tp_name}': risk_group,
        f'Completeness_{tp_name}': completeness,
        f'n_postop_{tp_name}': n_postop,
        f'n_ihc_{tp_name}': n_ihc,
    }


# ============================================================================
# 6. 验证指标计算（自动 Youden 阈值）★ 原样保留
# ============================================================================

def _wilson_ci(successes, total, z=1.959963984540054):
    if total <= 0:
        return np.nan, np.nan
    p = successes / total
    den = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / den
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def calc_metrics(y_true, y_pred, threshold=None, threshold_source='exploratory_youden'):
    if len(np.unique(y_true)) < 2:
        return None

    if threshold is None:
        try:
            fpr, tpr, thr = roc_curve(y_true, y_pred)
            youden = tpr - fpr
            best = np.flatnonzero(np.isclose(youden, np.nanmax(youden)))
            # If Youden ties, favour the point with higher sensitivity.
            best_idx = int(best[np.argmax(tpr[best])])
            threshold = float(thr[best_idx])
            threshold = float(np.clip(threshold, 0.01, 0.99))
        except Exception:
            threshold = 0.5

    auc = roc_auc_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_pred)

    pred_bin = (y_pred >= threshold).astype(int)
    acc = accuracy_score(y_true, pred_bin)
    f1 = f1_score(y_true, pred_bin, zero_division=0)
    prec = precision_score(y_true, pred_bin, zero_division=0)
    rec = recall_score(y_true, pred_bin, zero_division=0)

    cm = confusion_matrix(y_true, pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    ap = average_precision_score(y_true, y_pred)
    ppv_lo, ppv_hi = _wilson_ci(tp, tp + fp)
    npv_lo, npv_hi = _wilson_ci(tn, tn + fn)
    sens_lo, sens_hi = _wilson_ci(tp, tp + fn)
    spec_lo, spec_hi = _wilson_ci(tn, tn + fp)
    lr_pos = rec / max(1 - spec, 1e-12)
    lr_neg = (1 - rec) / max(spec, 1e-12)

    # ★ 追加：校准斜率 / Obs-Exp（仅供报告，不参与阈值选择）
    slope, intercept, oe = np.nan, np.nan, np.nan
    try:
        lp = np.log(np.clip(y_pred, 1e-6, 1 - 1e-6) / (1 - np.clip(y_pred, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=2000)
        lr.fit(lp.reshape(-1, 1), y_true)
        slope = float(lr.coef_[0][0])
        intercept = float(lr.intercept_[0])
    except Exception:
        pass
    try:
        oe = float(np.mean(y_true) / (np.mean(y_pred) + 1e-9))
    except Exception:
        pass

    return {
        'AUC': auc, 'AUPRC': ap, 'Brier': brier, 'Threshold': threshold,
        'Threshold_Source': threshold_source,
        'Accuracy': acc, 'F1': f1,
        'Precision': prec, 'PPV_CI_Lower': ppv_lo, 'PPV_CI_Upper': ppv_hi,
        'NPV': npv, 'NPV_CI_Lower': npv_lo, 'NPV_CI_Upper': npv_hi,
        'Recall': rec, 'Sensitivity_CI_Lower': sens_lo,
        'Sensitivity_CI_Upper': sens_hi,
        'Specificity': spec, 'Specificity_CI_Lower': spec_lo,
        'Specificity_CI_Upper': spec_hi,
        'LR_Positive': lr_pos, 'LR_Negative': lr_neg,
        'CM': cm,
        'Calib_Slope': slope, 'Calib_Intercept': intercept, 'Obs_Exp': oe,
    }


# ============================================================================
# 7. 绘图（4 面板）★ 结构原样，仅补齐 T1M 配色与动态时点
# ============================================================================

def plot_validation(df_results, metrics_dict, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelweight': 'bold', 'legend.fontsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.linewidth': 0.9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    C_MAIN = '#2A9D8F'
    C_MAIN_D = '#1F7A70'
    C_MAIN_L = '#8ECFC8'
    C_GRAY = '#B0B0B0'
    C_DARK = '#333333'
    C_TP_COLORS = {'T0': '#B0B0B0', 'T1M': '#8ECFC8', 'T1': '#4DA8A0', 'T3': '#1F7A70'}
    pie_mask = df_results.get('Eligible_T0', pd.Series(True, index=df_results.index)).astype(bool)
    y_true = df_results.loc[pie_mask, 'Label_T0'].values
    fig = plt.figure(figsize=(18, 4.8))
    gs = fig.add_gridspec(1, 4, wspace=0.35, left=0.04, right=0.98, top=0.86, bottom=0.12)
    ax_a = fig.add_subplot(gs[0, 0])
    n_ltp = int(y_true.sum())
    n_nonltp = int(len(y_true) - n_ltp)
    n_total = len(y_true)
    sizes = [n_nonltp, n_ltp]
    labels = [f'No LTP by 12 months\n{n_nonltp}\n({n_nonltp / n_total * 100:.1f}%)', f'LTP\n{n_ltp}\n({n_ltp / n_total * 100:.1f}%)']
    colors_a = [C_MAIN_L, C_MAIN_D]
    explode = (0.03, 0.03)
    ax_a.pie(sizes, labels=labels, colors=colors_a, explode=explode, startangle=90, counterclock=False, wedgeprops=dict(edgecolor='white', linewidth=1.5), textprops=dict(fontsize=10, fontweight='bold', color=C_DARK))
    ax_a.set_title('a   12-month event status', loc='left', pad=30)
    ax_a.axis('equal')
    ax_b = fig.add_subplot(gs[0, 1])
    roc_data = {}
    for tp in TP_ORDER:
        col = f'P_LTP_{tp}_cal'
        if col not in df_results.columns:
            col = f'P_LTP_{tp}'
        if col not in df_results.columns:
            continue
        label_col = f'Label_{tp}'
        eligible_col = f'Eligible_{tp}'
        if label_col not in df_results.columns or eligible_col not in df_results.columns:
            continue
        mask = df_results[eligible_col].astype(bool).values
        y_true_tp = df_results.loc[mask, label_col].values
        y_pred = df_results.loc[mask, col].values
        if len(np.unique(y_true_tp)) < 2 or np.isnan(y_pred).any():
            continue
        fpr, tpr, _ = roc_curve(y_true_tp, y_pred)
        auc = roc_auc_score(y_true_tp, y_pred)
        roc_data[tp] = (fpr, tpr, auc)
    ax_b.plot([0, 1], [0, 1], '--', color=C_GRAY, lw=1.2, zorder=1)
    for tp, (fpr, tpr, auc) in roc_data.items():
        lw = 2.8 if tp == 'T3' else 2.0
        ax_b.plot(fpr, tpr, color=C_TP_COLORS.get(tp, C_GRAY), lw=lw, zorder=3, label=f'{TP_LABEL.get(tp, tp)}  AUC={auc:.3f}')
    if roc_data:
        best_tp = max(roc_data.items(), key=lambda kv: kv[1][2])[0]
        best_auc = roc_data[best_tp][2]
        ax_b.text(0.5, 0.72, f'Best: {TP_LABEL.get(best_tp, best_tp)}\nAUC = {best_auc:.3f}', ha='center', va='center', fontsize=9, color=C_MAIN_D, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=C_MAIN, linewidth=1.0), zorder=5)
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_xlabel('False Positive Rate')
    ax_b.set_ylabel('True Positive Rate')
    ax_b.set_title('b   ROC curves', loc='left', pad=10)
    ax_b.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#CCCCCC', fontsize=9)
    ax_b.grid(alpha=0.2, lw=0.6)
    ax_b.set_aspect('equal', adjustable='box')
    ax_c = fig.add_subplot(gs[0, 2], projection='polar')
    metrics_names = ['AUC', 'Recall', 'PPV', 'NPV', 'Specificity', 'Accuracy']
    radar_values = {}
    for tp in TP_ORDER:
        m = metrics_dict.get(tp)
        if m is None:
            continue
        sens = m['Recall']
        spec = m['Specificity']
        ppv = m['Precision']
        event_rate = float(m['Event_Rate'])
        if sens < 1.0:
            npv = spec * (1 - event_rate) / (spec * (1 - event_rate) + (1 - sens) * event_rate + 1e-09)
        else:
            npv = 1.0
        acc = m['Accuracy']
        auc = m['AUC'] if not np.isnan(m['AUC']) else m['Accuracy']
        radar_values[tp] = [auc, sens, ppv, npv, spec, acc]
    N = len(metrics_names)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    for tp, vals0 in radar_values.items():
        vals = vals0 + vals0[:1]
        ax_c.plot(angles, vals, color=C_TP_COLORS.get(tp, C_GRAY), lw=2.4, label=TP_LABEL.get(tp, tp))
        ax_c.fill(angles, vals, color=C_TP_COLORS.get(tp, C_GRAY), alpha=0.1)
    ax_c.set_xticks(angles[:-1])
    ax_c.set_xticklabels(metrics_names, fontsize=10, fontweight='bold')
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_c.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7.5)
    ax_c.set_rlabel_position(30)
    ax_c.grid(alpha=0.35, lw=0.6)
    ax_c.set_title('c   Multi-metric comparison', loc='left', pad=20)
    if radar_values:
        ax_c.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=False, fontsize=9)
    ax_d = fig.add_subplot(gs[0, 3])
    focus_tp = None
    if 'T3' in metrics_dict and metrics_dict['T3'] is not None:
        focus_tp = 'T3'
    else:
        best_auc = -1
        for tp, m in metrics_dict.items():
            if m is None:
                continue
            if m['AUC'] > best_auc:
                best_auc = m['AUC']
                focus_tp = tp
    if focus_tp is not None and metrics_dict[focus_tp] is not None:
        m = metrics_dict[focus_tp]
        cm = m['CM']
        total = cm.sum()
        cm_pct = cm / total * 100
        from matplotlib.colors import LinearSegmentedColormap
        cmap_d = LinearSegmentedColormap.from_list('custom_blue', ['#E8F0F6', '#2A9D8F'], N=256)
        ax_d.imshow(cm, cmap=cmap_d, aspect='auto')
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_pct[i, j]
                text_color = 'white' if pct > 25 else '#333333'
                ax_d.text(j, i, f'{val}\n{pct:.1f}%', ha='center', va='center', fontsize=14, fontweight='bold', color=text_color)
        ax_d.set_xticks([0, 1])
        ax_d.set_yticks([0, 1])
        ax_d.set_xticklabels(['0', '1'], fontsize=12, fontweight='bold')
        ax_d.set_yticklabels(['0', '1'], fontsize=12, fontweight='bold')
        ax_d.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax_d.set_ylabel('Actual', fontsize=11, fontweight='bold')
        ax_d.set_title(f"d   Confusion matrix ({TP_LABEL.get(focus_tp, focus_tp)}, thr={m['Threshold']:.2f})", loc='left', pad=10)
        for s in ax_d.spines.values():
            s.set_visible(False)
        ax_d.tick_params(length=0)
    else:
        ax_d.text(0.5, 0.5, 'No confusion matrix', ha='center', va='center', transform=ax_d.transAxes)
        ax_d.axis('off')
    fig.suptitle(f'LIGHTCURE shadow validation ({len(df_results)} enrolled; {n_total} evaluable at T0; 12-month LTP: {n_ltp}/{n_total}, {n_ltp / n_total * 100:.1f}%)', fontsize=13, fontweight='bold', y=0.98)
    save_path = os.path.join(output_dir, 'Validation_Results.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  ✅ Figure saved: {save_path}')
    print(f"  ✅ Figure saved: {save_path.replace('.png', '.pdf')}")


def plot_advanced_validation(df_results, metrics_dict, output_dir):
    """TRIPOD-aligned discrimination, calibration and utility display."""
    colors = {'T0': '#00468B', 'T1M': '#4DBBD5', 'T1': '#00A087', 'T3': '#ED0000'}
    available = [tp for tp in TP_ORDER if metrics_dict.get(tp) is not None]
    if not available:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.3), constrained_layout=True)

    # A: precision-recall curves; the horizontal reference is event prevalence.
    ax = axes[0, 0]
    for tp in available:
        mask = df_results[f'Eligible_{tp}'].astype(bool)
        y = df_results.loc[mask, f'Label_{tp}'].to_numpy(int)
        p = df_results.loc[mask, f'P_LTP_{tp}_cal'].to_numpy(float)
        precision, recall, _ = precision_recall_curve(y, p)
        ax.plot(recall, precision, color=colors[tp], lw=1.8,
                label=f'{TP_LABEL.get(tp,tp)} AP={metrics_dict[tp]["AUPRC"]:.2f}')
    ax.set(xlabel='Recall (sensitivity)', ylabel='Precision (PPV)', xlim=(0, 1), ylim=(0, 1))
    ax.set_title('A  Precision–recall', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=7)

    # B: quantile calibration curves.
    ax = axes[0, 1]
    ax.plot([0, 1], [0, 1], '--', color='#777777', lw=1)
    for tp in available:
        mask = df_results[f'Eligible_{tp}'].astype(bool)
        y = df_results.loc[mask, f'Label_{tp}'].to_numpy(int)
        p = df_results.loc[mask, f'P_LTP_{tp}_cal'].to_numpy(float)
        n_bins = max(3, min(5, int(np.sum(y))))
        obs, pred = calibration_curve(y, p, n_bins=n_bins, strategy='quantile')
        ax.plot(pred, obs, marker='o', ms=3, color=colors[tp], lw=1.4,
                label=TP_LABEL.get(tp, tp))
    ax.set(xlabel='Mean predicted risk', ylabel='Observed risk', xlim=(0, 1), ylim=(0, 1))
    ax.set_title('B  Calibration', loc='left', fontweight='bold')

    # C: threshold-free performance.
    ax = axes[0, 2]
    ypos = np.arange(len(available))
    aucs = [metrics_dict[tp]['AUC'] for tp in available]
    aps = [metrics_dict[tp]['AUPRC'] for tp in available]
    ax.scatter(aucs, ypos - 0.12, marker='s', color='#00468B', label='AUROC')
    ax.scatter(aps, ypos + 0.12, marker='o', color='#ED0000', label='Average precision')
    for i, tp in enumerate(available):
        ax.hlines(i, aps[i], aucs[i], color='#BDBDBD', lw=1)
    ax.set_yticks(ypos, [TP_LABEL.get(tp, tp) for tp in available])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Performance')
    ax.set_title('C  Threshold-free performance', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=7)

    # D: clinically interpretable operating characteristics with 95% CI for PPV.
    ax = axes[1, 0]
    ppv = np.asarray([metrics_dict[tp]['Precision'] for tp in available])
    lo = np.asarray([metrics_dict[tp]['PPV_CI_Lower'] for tp in available])
    hi = np.asarray([metrics_dict[tp]['PPV_CI_Upper'] for tp in available])
    ax.errorbar(ppv, ypos, xerr=[ppv - lo, hi - ppv], fmt='o', color='#ED0000',
                capsize=3, label='PPV (95% CI)')
    ax.scatter([metrics_dict[tp]['Recall'] for tp in available], ypos,
               marker='^', color='#00A087', label='Sensitivity')
    ax.scatter([metrics_dict[tp]['Specificity'] for tp in available], ypos,
               marker='s', color='#00468B', label='Specificity')
    ax.set_yticks(ypos, [TP_LABEL.get(tp, tp) for tp in available])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Estimate')
    ax.set_title('D  Operating-point metrics', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=7)

    focus = available[-1]
    mask = df_results[f'Eligible_{focus}'].astype(bool)
    y = df_results.loc[mask, f'Label_{focus}'].to_numpy(int)
    p = df_results.loc[mask, f'P_LTP_{focus}_cal'].to_numpy(float)

    # E: threshold trade-off (exploratory visual; selected threshold is fixed).
    ax = axes[1, 1]
    thresholds = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 60)))
    sens, spec, ppvs = [], [], []
    for threshold in thresholds:
        z = p >= threshold
        tp_n, fp_n = np.sum(z & (y == 1)), np.sum(z & (y == 0))
        fn_n, tn_n = np.sum(~z & (y == 1)), np.sum(~z & (y == 0))
        sens.append(tp_n / max(tp_n + fn_n, 1))
        spec.append(tn_n / max(tn_n + fp_n, 1))
        ppvs.append(tp_n / max(tp_n + fp_n, 1))
    ax.plot(thresholds, sens, color='#00A087', label='Sensitivity')
    ax.plot(thresholds, spec, color='#00468B', label='Specificity')
    ax.plot(thresholds, ppvs, color='#ED0000', label='PPV')
    ax.axvline(metrics_dict[focus]['Threshold'], color='#333333', ls='--', lw=1,
               label=('Prespecified cut-off' if str(metrics_dict[focus].get('Threshold_Source', '')).startswith('prespecified')
                      else 'Exploratory cut-off'))
    ax.set(xlabel='Risk threshold', ylabel='Metric', ylim=(0, 1))
    ax.set_title(f'E  Threshold trade-off ({TP_LABEL.get(focus,focus)})', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=7)

    # F: decision curve analysis.
    ax = axes[1, 2]
    pts = np.linspace(0.01, min(0.40, max(0.05, float(np.quantile(p, 0.98)))), 80)
    prevalence = float(np.mean(y))
    nb_model, nb_all = [], []
    for pt in pts:
        z = p >= pt
        tp_n = np.sum(z & (y == 1))
        fp_n = np.sum(z & (y == 0))
        nb_model.append(tp_n / len(y) - fp_n / len(y) * pt / (1 - pt))
        nb_all.append(prevalence - (1 - prevalence) * pt / (1 - pt))
    ax.plot(pts, nb_model, color=colors[focus], lw=2, label='LIGHTCURE')
    ax.plot(pts, nb_all, color='#777777', ls='--', label='Treat all')
    ax.axhline(0, color='black', lw=1, label='Treat none')
    ax.set(xlabel='Threshold probability', ylabel='Net benefit')
    ax.set_title(f'F  Decision curve ({TP_LABEL.get(focus,focus)})', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=7)

    for ax in axes.flat:
        ax.grid(alpha=0.18, lw=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(output_dir, f'Validation_Advanced_6Panel.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("  ✅ Advanced validation figure saved: Validation_Advanced_6Panel.png / .pdf")


# ============================================================================
# 8. 主流程
# ============================================================================

def run_validation():
    # ---- 8.0 定位前瞻数据 ----
    print("\n" + "=" * 60)
    print("[Step 0] 加载前瞻数据")
    print("=" * 60)

    data_file = None
    for p in PROSPECTIVE_DATA_CANDIDATES:
        if os.path.exists(p):
            data_file = p
            break
    if data_file is None:
        print("  ❌ 未找到前瞻数据文件，已尝试：")
        for p in PROSPECTIVE_DATA_CANDIDATES:
            print(f"     - {p}")
        return None, None

    df = pd.read_excel(data_file)
    print(f"  ✅ 数据加载成功: {df.shape}  ← {data_file}")

    # ---- 8.1 结局列 ----
    ltp_col = None
    for col in df.columns:
        cu = str(col).upper()
        if 'LTP' in cu and 'STATUS' in cu:
            ltp_col = col
            break
    if ltp_col is None:
        for col in df.columns:
            if str(col).lower() == 'ltp':
                ltp_col = col
                break
    if ltp_col is None:
        print("  ❌ 未找到 LTP 列")
        return None, None

    df['LTP_status'] = pd.to_numeric(df[ltp_col], errors='coerce')
    invalid_outcome = ~df['LTP_status'].isin([0, 1])
    if invalid_outcome.any():
        print(f"  Warning: excluding {int(invalid_outcome.sum())} rows with missing/invalid outcomes")
        df = df.loc[~invalid_outcome].copy().reset_index(drop=True)
    df['LTP_status'] = df['LTP_status'].astype(int)
    print(f"  LTP 列: {ltp_col}  → 事件 {int(df['LTP_status'].sum())} / {len(df)} "
          f"({df['LTP_status'].mean()*100:.2f}%)")

    # ---- 8.2 读取训练端 meta（★ IHC 与变量顺序的来源）----
    print("\n" + "=" * 60)
    print("[Step 0b] 读取训练端 artifact meta")
    print("=" * 60)
    # 构造与训练端一致的 landmark 结局。随访未达到预测终点的无事件患者
    # 不能当作已知阴性，否则会系统性低估风险。
    time_col = next((c for c in ['LTP_time_months', 'LTP_time'] if c in df.columns), None)
    followup_col = next(
        (c for c in ['Verified_Follow_Up_Months', 'Duration_of_follow_up_(months)', 'follow_up_months', 'followup_months']
         if c in df.columns),
        None,
    )
    if time_col is None or followup_col is None:
        print("  Error: prospective validation requires LTP time and follow-up duration columns")
        return None, None

    event_time = pd.to_numeric(df[time_col], errors='coerce').to_numpy(dtype=float)
    followup = pd.to_numeric(df[followup_col], errors='coerce').to_numpy(dtype=float)
    status_arr = df['LTP_status'].to_numpy(dtype=float)

    def _landmark_label(landmark, horizon, include_landmark=False):
        after = event_time >= landmark if include_landmark else event_time > landmark
        event = ((status_arr == 1) & np.isfinite(event_time)
                 & after & (event_time <= horizon))
        late_event = ((status_arr == 1) & np.isfinite(event_time)
                      & (event_time > horizon))
        control = ((status_arr == 0) & np.isfinite(followup)
                   & (followup >= horizon))
        return event.astype(int), event | late_event | control

    for tp, landmark, horizon, inclusive in [
        ('T0', 0, 12, True), ('T1M', 1, 12, False),
        ('T1', 3, 12, False), ('T3', 6, 24, False),
    ]:
        label, eligible = _landmark_label(landmark, horizon, inclusive)
        df[f'Label_{tp}'] = label
        df[f'Eligible_{tp}'] = eligible
        print(f"  {tp}: eligible={int(eligible.sum())}, events={int(label[eligible].sum())}")

    meta = load_artifact_meta()
    if meta is not None:
        print(f"  训练端 IHC 变量 ({len(meta.get('ihc_vars', []))}): "
              f"{meta.get('ihc_vars', [])}")
        print(f"  训练端时点: {list(meta.get('timepoints', {}).keys())}")

    # ---- 8.3 分类变量编码（★ 修复：仅对字符串列做映射）----
    print("\n" + "=" * 60)
    print("[Step 0c] 分类变量编码（仅作用于字符串列）")
    print("=" * 60)

    encoded, skipped_numeric, missing_col = [], [], []
    for var, mapping in CATEGORICAL_ENCODING.items():
        if var not in df.columns:
            missing_col.append(var)
            continue
        if pd.api.types.is_numeric_dtype(df[var]):
            skipped_numeric.append(var)   # ★ 已是数值 → 绝不再映射（否则会全变 NaN）
            continue
        before_na = int(df[var].isna().sum())
        df[var] = df[var].apply(
            lambda x: mapping.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan
        )
        after_na = int(df[var].isna().sum())
        encoded.append(f"{var}(NA {before_na}→{after_na})")

    if encoded:
        print(f"  ✅ 已编码字符串列 ({len(encoded)}): {encoded}")
    if skipped_numeric:
        print(f"  ⚪ 跳过数值列 ({len(skipped_numeric)}): {skipped_numeric}")
        print(f"     （原 v3.1 会对这些列强行映射 → 0/1 被 mapping.get('0') 判为 NaN，"
              f"术前变量被清空；此处已修复）")
    if missing_col:
        print(f"  ⚠ 数据中不存在的列 ({len(missing_col)}): {missing_col}")

    # ---- 8.4 所有模型变量强制转数值 ----
    all_model_vars = set()
    if meta is not None:
        all_model_vars |= set(meta.get('preop_vars', []))
        all_model_vars |= set(meta.get('postop_vars_T1M', []))
        all_model_vars |= set(meta.get('postop_vars_T1', []))
        all_model_vars |= set(meta.get('postop_vars_T3_combined', []))
        all_model_vars |= set(meta.get('ihc_vars', []))
    all_model_vars |= set(PREOP_MANDATORY_VARS + POSTOP_VARS_T1M
                          + POSTOP_VARS_T1 + POSTOP_VARS_T3)

    for v in all_model_vars:
        if v in df.columns and not pd.api.types.is_numeric_dtype(df[v]):
            df[v] = to_numeric_series(df[v])

    # ---- 8.5 术前缺失填充（★ 不再填 0）----
    preop_for_check = (meta.get('preop_vars', []) if meta is not None
                       else PREOP_MANDATORY_VARS)
    print("\n  [术前变量缺失检查]")
    for v in preop_for_check:
        if v in df.columns:
            n_na = int(df[v].isna().sum())
            if n_na > 0:
                med = float(df[v].median())
                df[v] = df[v].fillna(med)
                print(f"    ⚠ {v}: {n_na} 例缺失 → 以本队列中位数 {med:.3f} 填充")
    print(f"    （共 {len([v for v in preop_for_check if v in df.columns])} 个术前变量检查完毕）")

    # ---- 8.6 加载模型 ----
    bundle = load_models(meta=meta, df=df)
    if len(bundle) == 0:
        return None, None

    # ---- 8.7 批量预测 ----
    print("\n" + "=" * 60)
    print("[Step 2] 批量预测")
    print("=" * 60)

    rows = []
    for idx, row in df.iterrows():
        r = {'Patient_ID': row.get('Patient_ID', f'P{idx+1:03d}'),
             'LTP_status': row['LTP_status']}
        for tp_label in TP_ORDER:
            r[f'Label_{tp_label}'] = row.get(f'Label_{tp_label}', np.nan)
            r[f'Eligible_{tp_label}'] = bool(row.get(f'Eligible_{tp_label}', False))
        for tp in TP_ORDER:
            if tp not in bundle:
                continue
            res = predict_at_tp(bundle, tp, row)
            if res is not None:
                r.update(res)
        rows.append(r)

    df_results = pd.DataFrame(rows)
    print(f"  ✅ 完成 {len(df_results)} 例预测")

    # ---- 8.8 校准状态汇总 ----
    print("\n" + "=" * 60)
    print("[Step 3] 概率校准（★ 使用训练端保存的 isotonic 校准器）")
    print("=" * 60)

    for tp in [t for t in TP_ORDER if t in bundle]:
        raw_col = f'P_LTP_{tp}'
        cal_col = f'P_LTP_{tp}_cal'
        if raw_col not in df_results.columns:
            continue
        used_iso = bundle[tp].get('iso', None) is not None
        if not used_iso:
            df_results[cal_col] = df_results[raw_col]
            print(f"  [{tp}] ⚠ 未找到训练端校准器 → 使用原始概率（不在验证集上现拟合）")
            continue
        mask = df_results[f'Eligible_{tp}'].astype(bool).values
        y_true = df_results.loc[mask, f'Label_{tp}'].values
        brier_raw = brier_score_loss(y_true, df_results.loc[mask, raw_col].values)
        brier_cal = brier_score_loss(y_true, df_results.loc[mask, cal_col].values)
        print(f"  [{tp}] Brier: {brier_raw:.4f} → {brier_cal:.4f} "
              f"(Obs/Exp={float(y_true.mean())/(df_results.loc[mask, cal_col].mean()+1e-9):.3f})")

    # ---- 8.9 指标 ----
    print("\n" + "=" * 60)
    print("[Step 4] 计算验证指标（优先使用开发集预设阈值）")
    print("=" * 60)

    metrics_dict = {}
    for tp in [t for t in TP_ORDER if t in bundle]:
        col = f'P_LTP_{tp}_cal'
        if col not in df_results.columns:
            continue
        mask = df_results[f'Eligible_{tp}'].astype(bool).values
        y_true = df_results.loc[mask, f'Label_{tp}'].values
        y_pred = df_results.loc[mask, col].values
        dev_threshold = None
        if meta is not None:
            dev_threshold = (
                meta.get('timepoints', {}).get(tp, {}).get('threshold_sens85')
            )
        if dev_threshold is None:
            print(f"  [{tp}] ⚠ 旧模型元数据没有开发集阈值；"
                  "本次阈值依赖指标标记为 exploratory_youden")
            m = calc_metrics(
                y_true, y_pred, threshold=None,
                threshold_source='exploratory_youden_external_cohort'
            )
        else:
            m = calc_metrics(
                y_true, y_pred, threshold=float(dev_threshold),
                threshold_source='prespecified_development_sens85'
            )
        if m:
            m['N'] = int(mask.sum())
            m['Events'] = int(y_true.sum())
            m['Event_Rate'] = float(y_true.mean())
        metrics_dict[tp] = m
        if m:
            _slope = m['Calib_Slope']
            _slope_txt = f"{_slope:.3f}" if np.isfinite(_slope) else "NA"
            print(f"  [{tp}] AUC={m['AUC']:.4f}  Brier={m['Brier']:.4f}  "
                  f"AUPRC={m['AUPRC']:.4f}  PPV={m['Precision']:.4f}  "
                  f"Thr={m['Threshold']:.3f}  "
                  f"Sens={m['Recall']:.4f}  Spec={m['Specificity']:.4f}  "
                  f"Slope={_slope_txt}")

    # ---- 8.10 保存 ----
    print("\n" + "=" * 60)
    print("[Step 5] 保存结果")
    print("=" * 60)

    df_results.to_excel(os.path.join(OUTPUT_DIR, 'Validation_Predictions.xlsx'), index=False)
    print("  ✅ Predictions saved")

    summary_rows = []
    for tp in [t for t in TP_ORDER if t in bundle]:
        m = metrics_dict.get(tp)
        if m:
            summary_rows.append({
                'Timepoint': tp,
                'Label': TP_LABEL.get(tp, tp),
                'N': m['N'],
                'Events': m['Events'],
                'AUC': m['AUC'],
                'AUPRC': m['AUPRC'],
                'Brier': m['Brier'],
                'Threshold': m['Threshold'],
                'Threshold_Source': m['Threshold_Source'],
                'Accuracy': m['Accuracy'],
                'F1': m['F1'],
                'Precision': m['Precision'],
                'PPV_CI_Lower': m['PPV_CI_Lower'],
                'PPV_CI_Upper': m['PPV_CI_Upper'],
                'NPV': m['NPV'],
                'NPV_CI_Lower': m['NPV_CI_Lower'],
                'NPV_CI_Upper': m['NPV_CI_Upper'],
                'Recall': m['Recall'],
                'Sensitivity_CI_Lower': m['Sensitivity_CI_Lower'],
                'Sensitivity_CI_Upper': m['Sensitivity_CI_Upper'],
                'Specificity': m['Specificity'],
                'Specificity_CI_Lower': m['Specificity_CI_Lower'],
                'Specificity_CI_Upper': m['Specificity_CI_Upper'],
                'LR_Positive': m['LR_Positive'],
                'LR_Negative': m['LR_Negative'],
                'Calib_Slope': m['Calib_Slope'],
                'Calib_Intercept': m['Calib_Intercept'],
                'Obs_Exp': m['Obs_Exp'],
                'TN': m['CM'][0, 0], 'FP': m['CM'][0, 1],
                'FN': m['CM'][1, 0], 'TP': m['CM'][1, 1],
            })
    pd.DataFrame(summary_rows).to_excel(
        os.path.join(OUTPUT_DIR, 'Validation_Metrics.xlsx'), index=False
    )
    print("  ✅ Metrics saved")

    # 变量解析留痕（★ 便于核对 IHC 是否与训练端一致）
    var_rows = []
    if meta is not None:
        for k in ['preop_vars', 'postop_vars_T1M', 'postop_vars_T1',
                  'postop_vars_T3_combined', 'ihc_vars']:
            for i, v in enumerate(meta.get(k, [])):
                var_rows.append({'Block': k, 'Order': i, 'Column': v,
                                 'Present_In_Prospective': v in df.columns})
    if var_rows:
        pd.DataFrame(var_rows).to_excel(
            os.path.join(OUTPUT_DIR, 'Variable_Resolution.xlsx'), index=False)
        print("  ✅ Variable resolution saved")

    # ---- 8.11 绘图 ----
    df_plot = df_results.copy()
    for tp in [t for t in TP_ORDER if t in bundle]:
        if f'P_LTP_{tp}_cal' in df_plot.columns:
            df_plot[f'P_LTP_{tp}'] = df_plot[f'P_LTP_{tp}_cal']

    plot_validation(df_plot, metrics_dict, OUTPUT_DIR)
    plot_advanced_validation(df_plot, metrics_dict, OUTPUT_DIR)

    return metrics_dict, df_results


if __name__ == "__main__":
    metrics_dict, df_results = run_validation()

    if metrics_dict:
        print("\n📊 验证摘要（Youden 阈值 + 训练端 isotonic 校准后）:")
        for tp in TP_ORDER:
            m = metrics_dict.get(tp)
            if m:
                print(f"  {tp}: AUC = {m['AUC']:.4f}, Brier = {m['Brier']:.4f}, "
                      f"Thr = {m['Threshold']:.3f}, Sens = {m['Recall']:.4f}, "
                      f"Spec = {m['Specificity']:.4f}")

        # Additional real-data shadow-validation figures and tables.
        # This runs only after the primary predictions/metrics have been saved.
        try:
            import prospective_shadow_extras
            prospective_shadow_extras.run_extras(OUTPUT_DIR)
            print("  ✅ Additional prospective shadow-validation figures/tables generated")
        except Exception as exc:
            print(f"  ⚠️ Additional prospective outputs failed: {exc}")
