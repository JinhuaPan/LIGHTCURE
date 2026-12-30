# -*- coding: utf-8 -*-
"""
LIGHTCURE-IRE 专用模型开发（迁移学习）
依据方案：第六部分 - 模块一延续

变量定义与RFA模型一致（临床先验强制保留 + 数据驱动增量变量）
- 术前变量：顺序由统一特征清单确定
- 术后变量（0个）：本版本仅构建术前迁移模型
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, f1_score,
    confusion_matrix, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
import os
import sys
import pickle
from lightcure_paths import result_dir

MODEL_OUTPUT_DIR = str(result_dir('model_development'))
import json
import re
warnings.filterwarnings('ignore')
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.dpi'] = 600

# ============================================================================
# 尝试导入SMOTE
# ============================================================================
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("  ⚠️ imbalanced-learn未安装，SMOTE功能将禁用")

# ============================================================================
# 0. 全局设置
# ============================================================================
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.titlesize'] = 12
matplotlib.rcParams['axes.labelsize'] = 11
matplotlib.rcParams['legend.fontsize'] = 9
matplotlib.rcParams['xtick.labelsize'] = 9
matplotlib.rcParams['ytick.labelsize'] = 9

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("="*80)
print("     LIGHTCURE-IRE 迁移学习（临床先验 + 数据驱动变量）")
print("="*80)

# ============================================================================
# 1. 变量定义（与RFA模型一致，基于最终筛选结果）
# ============================================================================

# 1.1 术前变量（从版本化特征清单读取）
from lightcure_feature_config import FEATURE_CONFIG_VERSION, get_preop_features

# 与 RFA 开发模型共用同一版本化特征清单，禁止迁移端自行重排变量。
PREOP_MANDATORY_VARS = get_preop_features()

# 1.2 术后可选变量（0个）
POSTOP_OPTIONAL_VARS = []

ALL_VARS = PREOP_MANDATORY_VARS + POSTOP_OPTIONAL_VARS

print(f"\n【变量定义】")
print(f"  术前必填变量: {len(PREOP_MANDATORY_VARS)}个")
print(f"  术后可选变量: {len(POSTOP_OPTIONAL_VARS)}个")
print(f"  总变量数: {len(ALL_VARS)}个")

# ============================================================================
# 2. 辅助函数
# ============================================================================

def find_column(df, keywords):
    for col in df.columns:
        for kw in keywords:
            if kw in col:
                return col
    return None

def safe_exit():
    print("\n程序退出。")
    sys.exit(0)

def calculate_dca(y_true, y_pred, thresholds):
    n = len(y_true)
    event_rate = np.mean(y_true)
    net_benefit = []
    net_benefit_all = []
    
    for threshold in thresholds:
        pred_positive = (y_pred > threshold).astype(int)
        tp = np.sum((pred_positive == 1) & (y_true == 1))
        fp = np.sum((pred_positive == 1) & (y_true == 0))
        nb = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        net_benefit.append(nb)
        nb_all = event_rate - (1 - event_rate) * (threshold / (1 - threshold))
        net_benefit_all.append(nb_all)
    
    return np.array(net_benefit), np.array(net_benefit_all)

def calculate_auc_ci(y_true, y_pred, alpha=0.05):
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    
    n1 = np.sum(y_true == 0)
    n2 = np.sum(y_true == 1)
    
    if n1 == 0 or n2 == 0:
        return 0.5, 0, 1, 0.5
    
    auc = roc_auc_score(y_true, y_pred)
    
    q1 = auc / (2 - auc)
    q2 = (2 * auc ** 2) / (1 + auc)
    
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    
    z = stats.norm.ppf(1 - alpha / 2)
    ci_lower = max(0, auc - z * se)
    ci_upper = min(1, auc + z * se)
    
    return auc, ci_lower, ci_upper, se

# ============================================================================
# 3. 缺失自适应编码器 + 模型定义（与RFA完全一致）
# ============================================================================

class MissingAdaptiveEncoder(nn.Module):
    """
    缺失自适应编码器
    每个变量配有缺失指示器 + 可学习缺失嵌入 + 一致性损失
    """
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(MissingAdaptiveEncoder, self).__init__()
        
        self.input_dim = input_dim
        self.preop_dim = preop_dim
        self.postop_dim = input_dim - preop_dim
        
        # 可学习的缺失嵌入（仅对术后变量）
        if self.postop_dim > 0:
            self.missing_embeddings = nn.Parameter(
                torch.randn(self.postop_dim, 1) * 0.01
            )
        else:
            self.register_parameter('missing_embeddings', None)
        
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
    
    def forward(self, x, mask):
        batch_size = x.size(0)
        
        x_preop = x[:, :self.preop_dim]
        x_postop = x[:, self.preop_dim:]
        
        if self.postop_dim > 0:
            missing_emb_expanded = self.missing_embeddings.squeeze().unsqueeze(0).expand(batch_size, -1)
            x_postop_encoded = x_postop * mask + (1 - mask) * missing_emb_expanded
            x_combined = torch.cat([x_preop, x_postop_encoded], dim=1)
        else:
            x_combined = x_preop
        
        x_combined = self.bn_input(x_combined)
        x_combined = self.dropout_input(x_combined)
        x_combined = self.hidden(x_combined)
        x_combined = self.output(x_combined)
        
        return self.sigmoid(x_combined).squeeze(-1)
    
    def get_consistency_loss(self, x, mask_complete, mask_missing):
        if self.postop_dim == 0:
            return torch.tensor(0.0, device=x.device)
        
        pred_complete = self.forward(x, mask_complete)
        pred_missing = self.forward(x, mask_missing)
        return torch.mean((pred_complete - pred_missing) ** 2)


class LIGHTCURE_Model(nn.Module):
    """LIGHTCURE模型（RFA/IRE共享架构）"""
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(LIGHTCURE_Model, self).__init__()
        
        self.input_dim = input_dim
        self.preop_dim = preop_dim
        
        self.encoder = MissingAdaptiveEncoder(
            input_dim, preop_dim, hidden_dims, dropout
        )
    
    def forward(self, x, mask):
        return self.encoder(x, mask)
    
    def get_consistency_loss(self, x, mask_complete, mask_missing):
        return self.encoder.get_consistency_loss(x, mask_complete, mask_missing)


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
# 4. 数据加载
# ============================================================================

print("\n【步骤1：数据加载】")
_REPAIRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
file_path = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE

try:
    df = pd.read_excel(file_path, sheet_name="Main_Imputed")
    print(f"  ✅ 数据加载成功: {df.shape[0]} 行 x {df.shape[1]} 列")
except FileNotFoundError:
    if os.path.exists(_REPAIRED_FILE):
        df = pd.read_excel(_REPAIRED_FILE, sheet_name="Main_Imputed")
        print(f"  ✅ 数据加载成功（本地）")
    else:
        print("  ❌ 文件未找到")
        safe_exit()

ltp_col = find_column(df, ['LTP_status', 'LTP'])
center_col = find_column(df, ['Center', '中心'])
treatment_col = find_column(df, ['Treatment', '治疗'])

if ltp_col is None:
    print("  ❌ 未找到LTP列")
    safe_exit()

print(f"  LTP列: {ltp_col}")

# ============================================================================
# 5. 变量筛选与数据准备
# ============================================================================

print("\n【步骤2：变量筛选与数据准备】")

preop_exist = [v for v in PREOP_MANDATORY_VARS if v in df.columns]
postop_exist = [v for v in POSTOP_OPTIONAL_VARS if v in df.columns]
all_vars_exist = preop_exist + postop_exist

print(f"  术前变量可用: {len(preop_exist)}/{len(PREOP_MANDATORY_VARS)}")
print(f"  术后变量可用: {len(postop_exist)}/{len(POSTOP_OPTIONAL_VARS)}")
print(f"  总变量数: {len(all_vars_exist)}")

if len(preop_exist) < 3:
    print("  ❌ 可用变量太少")
    safe_exit()

# 术前变量零缺失筛选
preop_mask = df[preop_exist].notna().all(axis=1)
print(f"  术前变量完整样本: {preop_mask.sum()} 例")
print(f"  排除样本: {(~preop_mask).sum()} 例")

if preop_mask.sum() == 0:
    print("  ❌ 无样本满足术前变量完整性要求")
    safe_exit()

df_clean = df[preop_mask].copy()

def _numeric_feature_matrix(frame, columns):
    """Convert numeric and categorical clinical fields to float features."""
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
            out.append(s.astype(object).map(lambda v: mapping.get(str(v), np.nan) if pd.notna(v) else np.nan).to_numpy(dtype=float))
    return np.column_stack(out).astype(float)

# 提取数据
X_preop = _numeric_feature_matrix(df_clean, preop_exist)
X_postop = _numeric_feature_matrix(df_clean, postop_exist)

# 术后变量缺失指示器
postop_mask_array = (~np.isnan(X_postop)).astype(float) if len(postop_exist) > 0 else np.ones((len(df_clean), 0))

# 填充
if np.any(np.isnan(X_preop)):
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_preop = imputer.fit_transform(X_preop)

X_postop_filled = np.nan_to_num(X_postop, nan=0)
X_combined = np.concatenate([X_preop, X_postop_filled], axis=1)

# 标签
y = df_clean[ltp_col].values
y = np.nan_to_num(y, nan=0)

print(f"  最终样本数: {len(y)}")
print(f"  LTP事件数: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")

# ============================================================================
# 6. 提取RFA和IRE数据
# ============================================================================

print("\n【步骤3：提取RFA和IRE数据】")

treatment_data = df_clean[treatment_col].astype(str) if treatment_col else pd.Series([''] * len(df_clean))
is_rfa = treatment_data.str.contains('RFA|射频', case=False, na=False).values
is_ire = treatment_data.str.contains('IRE|不可逆电穿孔', case=False, na=False).values

# RFA数据
X_rfa = X_combined[is_rfa]
y_rfa = y[is_rfa]
mask_rfa = postop_mask_array[is_rfa]
print(f"  RFA患者数: {X_rfa.shape[0]} 例, LTP事件: {y_rfa.sum()} ({y_rfa.sum()/len(y_rfa)*100:.2f}%)")

# IRE数据
X_ire = X_combined[is_ire]
y_ire = y[is_ire]
mask_ire = postop_mask_array[is_ire]
# Keep a stable link back to the repaired workbook.  This is needed when
# plotting the held-out-centre survival curves after the transfer model has
# been trained; predictions must never be re-ordered by a second dataframe
# read or by a guessed row number.
ire_original_indices = df_clean.index.to_numpy()[is_ire]
ire_centers = df_clean.loc[is_ire, center_col].astype(str).to_numpy() if center_col else np.array([''] * len(X_ire))
ire_center_counts = pd.Series(ire_centers).value_counts()
ire_heldout_center = str(ire_center_counts.index[0]) if len(ire_center_counts) else ''
ire_heldout_positions = np.flatnonzero(ire_centers == ire_heldout_center)
ire_development_positions = np.flatnonzero(ire_centers != ire_heldout_center)
print(f"  IRE held-out中心: {ire_heldout_center} ({len(ire_heldout_positions)}例)")
print(f"  IRE迁移开发池: {len(ire_development_positions)}例")
print(f"  IRE患者数: {X_ire.shape[0]} 例, LTP事件: {y_ire.sum()} ({y_ire.sum()/len(y_ire)*100:.2f}%)")

if X_ire.shape[0] == 0:
    print("  ❌ 未找到IRE数据")
    safe_exit()

# ============================================================================
# 7. 标准化（使用RFA数据拟合）
# ============================================================================

print("\n【步骤4：加载RFA开发模型标准化器】")

# 迁移模型必须使用源 RFA 模型训练时的同一个 scaler。旧实现重新在全部
# RFA 病例上 fit，不仅引入验证信息，而且会改变源模型每个输入的数值含义。
scaler_candidates = [
    os.path.join(MODEL_OUTPUT_DIR, 'scaler_rfa_clinical_plus_dd_preop.pkl'),
    'scaler_rfa_clinical_plus_dd_preop.pkl',
    'D:/Python代码/IRE预测模型/scaler_rfa_clinical_plus_dd_preop.pkl',
    'D:/浙一/Papers/IRE预测模型/最终分析数据/scaler_rfa_clinical_plus_dd_preop.pkl',
]
scaler_path = next((p for p in scaler_candidates if os.path.exists(p)), None)
if scaler_path is None:
    raise FileNotFoundError(
        "未找到RFA开发模型的标准化器。请先运行 2模块一模型构建.py，"
        "再进行IRE迁移学习。"
    )
with open(scaler_path, 'rb') as f:
    scaler_rfa = pickle.load(f)
if getattr(scaler_rfa, 'n_features_in_', X_rfa.shape[1]) != X_rfa.shape[1]:
    raise ValueError(
        f"RFA scaler维度={getattr(scaler_rfa, 'n_features_in_', 'NA')}，"
        f"当前特征维度={X_rfa.shape[1]}；请按新特征清单重新训练模块一。"
    )
X_rfa_scaled = scaler_rfa.transform(X_rfa)
print(f"  ✅ 已加载: {scaler_path}")

# 转换IRE数据
X_ire_scaled = scaler_rfa.transform(X_ire)

# 分割IRE数据；显式保存位置索引，保证逐例预测能回写到原始病例。
ire_train_pos, ire_val_pos = train_test_split(
    ire_development_positions, test_size=0.3, random_state=42,
    stratify=y_ire[ire_development_positions]
)
X_ire_train, X_ire_val = X_ire_scaled[ire_train_pos], X_ire_scaled[ire_val_pos]
y_ire_train, y_ire_val = y_ire[ire_train_pos], y_ire[ire_val_pos]
mask_ire_train, mask_ire_val = mask_ire[ire_train_pos], mask_ire[ire_val_pos]

print(f"  IRE训练集: {len(X_ire_train)} 例, LTP事件: {y_ire_train.sum()}")
print(f"  IRE验证集: {len(X_ire_val)} 例, LTP事件: {y_ire_val.sum()}")

# ============================================================================
# 8. SMOTE（仅对特征，mask保持对应）
# ============================================================================

print("\n【步骤5：SMOTE过采样】")

n_pos = y_ire_train.sum()
n_neg = len(y_ire_train) - n_pos

USE_SMOTE = True

if USE_SMOTE and SMOTE_AVAILABLE and n_pos > 0 and n_neg > 0 and n_pos > 1:
    try:
        k_neighbors = min(3, n_pos - 1)
        if k_neighbors >= 1:
            smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
            X_ire_train_resampled, y_ire_train_resampled = smote.fit_resample(X_ire_train, y_ire_train)
            
            # 对mask也需要进行同样的过采样（采用最近邻策略）
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=k_neighbors)
            nn.fit(X_ire_train)
            
            distances, indices = nn.kneighbors(X_ire_train_resampled)
            n_original = len(X_ire_train)
            mask_resampled = np.zeros((len(X_ire_train_resampled), mask_ire_train.shape[1]) if mask_ire_train.ndim > 1 else (len(X_ire_train_resampled),))
            for i in range(len(X_ire_train_resampled)):
                if i < n_original:
                    mask_resampled[i] = mask_ire_train[i]
                else:
                    mask_resampled[i] = mask_ire_train[indices[i][0]]
            
            X_ire_train = X_ire_train_resampled
            y_ire_train = y_ire_train_resampled
            mask_ire_train = mask_resampled
            
            print(f"  ✅ SMOTE完成: {len(X_ire_train)} 例")
            print(f"    正样本: {y_ire_train.sum()}, 负样本: {len(y_ire_train) - y_ire_train.sum()}")
        else:
            print(f"  ⚠️ 正样本太少({n_pos})，无法使用SMOTE")
    except Exception as e:
        print(f"  ⚠️ SMOTE失败: {e}, 使用原始数据")

# ============================================================================
# 9. 加载预训练RFA模型
# ============================================================================

print("\n【步骤6：加载预训练RFA模型】")

# 查找RFA模型文件（与前面 RFA 术前模型保存的文件名保持一致）
rfa_model_paths = [
    os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth'),
    os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth'),
    'LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth',
    'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth',
    'D:/Python代码/IRE预测模型/LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth',
    'D:/Python代码/IRE预测模型/LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth',
]

rfa_model_path = None
for path in rfa_model_paths:
    if os.path.exists(path):
        rfa_model_path = path
        break

if rfa_model_path is not None:
    print(f"  ✅ 找到RFA模型: {rfa_model_path}")
    
    # 创建RFA模型实例
    rfa_model = LIGHTCURE_Model(
        input_dim=len(all_vars_exist),
        preop_dim=len(preop_exist),
        hidden_dims=[192, 96, 48],
        dropout=0.45
    )
    
    try:
        state_dict = torch.load(
            rfa_model_path, map_location=torch.device('cpu'), weights_only=True
        )
        rfa_model.load_state_dict(state_dict)
        print("  ✅ RFA模型加载成功")
    except Exception as e:
        print(f"  ⚠️ 加载失败: {e}")
        rfa_model = None
else:
    print("  ⚠️ 未找到预训练RFA模型文件")
    print("  将使用随机初始化的模型进行对比训练")
    rfa_model = None

# ============================================================================
# 10. 训练函数
# ============================================================================

def train_model(model, train_loader, val_loader, epochs, lr, patience, device, model_name=""):
    """通用训练函数（包含一致性损失）"""
    model = model.to(device)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    best_val_auc = 0
    patience_counter = 0
    best_state = None
    val_aucs = []
    train_losses = []
    
    print(f"\n  训练 {model_name}...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        batch_count = 0
        for batch in train_loader:
            if len(batch) == 3:
                X_b, mask_b, y_b = batch
            else:
                X_b, y_b = batch
                mask_b = torch.ones(X_b.size(0), len(postop_exist))
            
            if len(X_b) < 2:
                continue
            X_b = X_b.to(device)
            mask_b = mask_b.to(device)
            y_b = y_b.to(device)
            
            optimizer.zero_grad()
            pred = model(X_b, mask_b)
            focal_loss = criterion(pred, y_b)
            
            # 一致性损失
            mask_all_missing = torch.zeros_like(mask_b)
            consistency_loss = model.get_consistency_loss(X_b, mask_b, mask_all_missing)
            
            loss = focal_loss + 0.1 * consistency_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            batch_count += 1
        
        if batch_count == 0:
            continue
        
        train_losses.append(train_loss / batch_count)
        
        # 验证
        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 3:
                    X_b, mask_b, y_b = batch
                else:
                    X_b, y_b = batch
                    mask_b = torch.ones(X_b.size(0), len(postop_exist))
                
                if len(X_b) < 1:
                    continue
                X_b = X_b.to(device)
                mask_b = mask_b.to(device)
                pred = model(X_b, mask_b)
                val_preds.extend(pred.cpu().numpy())
                val_labels.extend(y_b.numpy())
        
        if len(val_preds) == 0:
            continue
        
        val_preds = np.array(val_preds)
        val_preds = np.clip(val_preds, 1e-6, 1-1e-6)
        
        try:
            val_auc = roc_auc_score(np.asarray(val_labels), val_preds)
        except:
            val_auc = 0.5
        
        val_aucs.append(val_auc)
        scheduler.step(val_auc)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
        
        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Val AUC: {val_auc:.4f}")
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, best_val_auc, val_aucs

# ============================================================================
# 11. 评估函数
# ============================================================================

def evaluate_model(model, data_loader, dataset_name, device='cpu'):
    if model is None:
        return None
    
    model.eval()
    all_preds = []
    all_labels = []
    all_masks = []
    
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                X_b, mask_b, y_b = batch
            else:
                X_b, y_b = batch
                mask_b = torch.ones(X_b.size(0), len(postop_exist))
            
            X_b = X_b.to(device)
            mask_b = mask_b.to(device)
            pred = model(X_b, mask_b)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y_b.numpy())
            all_masks.extend(mask_b.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_masks = np.array(all_masks)
    
    if len(np.unique(all_labels)) < 2:
        print(f"  ⚠️ {dataset_name} 只有单类别")
        return None
    
    auc, ci_lower, ci_upper, se = calculate_auc_ci(all_labels, all_preds)
    
    brier = brier_score_loss(all_labels, all_preds)
    pred_binary = (all_preds > 0.5).astype(int)
    accuracy = accuracy_score(all_labels, pred_binary)
    f1 = f1_score(all_labels, pred_binary)
    cm = confusion_matrix(all_labels, pred_binary)
    
    if all_masks.size > 0 and all_masks.shape[1] > 0:
        completeness = all_masks.mean(axis=1) * 100
        avg_completeness = np.mean(completeness)
    else:
        avg_completeness = 100.0
    
    try:
        prob_true, prob_pred = calibration_curve(all_labels, all_preds, n_bins=10)
    except:
        prob_true, prob_pred = np.array([]), np.array([])
    
    thresholds = np.linspace(0.01, 0.99, 50)
    net_benefit, net_benefit_all = calculate_dca(all_labels, all_preds, thresholds)
    
    print(f"\n  {dataset_name}:")
    print(f"    AUC: {auc:.4f} (95% CI: {ci_lower:.4f} - {ci_upper:.4f})")
    print(f"    Brier Score: {brier:.4f}")
    print(f"    Accuracy: {accuracy:.4f}")
    print(f"    F1 Score: {f1:.4f}")
    print(f"    CM: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
    print(f"    术后变量完整度: {avg_completeness:.1f}%")
    
    return {
        'dataset_name': dataset_name,
        'auc': auc,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'se': se,
        'brier': brier,
        'accuracy': accuracy,
        'f1': f1,
        'cm': cm,
        'predictions': all_preds,
        'labels': all_labels,
        'masks': all_masks,
        'completeness': avg_completeness,
        'prob_true': prob_true,
        'prob_pred': prob_pred,
        'net_benefit': net_benefit,
        'net_benefit_all': net_benefit_all,
        'thresholds': thresholds
    }

# ============================================================================
# 12. 创建DataLoader
# ============================================================================

print("\n【步骤7：创建DataLoader】")

train_dataset = TensorDataset(
    torch.FloatTensor(X_ire_train),
    torch.FloatTensor(mask_ire_train),
    torch.FloatTensor(y_ire_train)
)
val_dataset = TensorDataset(
    torch.FloatTensor(X_ire_val),
    torch.FloatTensor(mask_ire_val),
    torch.FloatTensor(y_ire_val)
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# ============================================================================
# 13. 三种策略对比训练
# ============================================================================

print("\n" + "="*60)
print("【策略对比】三种训练策略")
print("="*60)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  使用设备: {device}")
input_dim = len(all_vars_exist)
preop_dim = len(preop_exist)

all_models = {}
all_results = {}

# 策略1: 从头训练
print("\n" + "-"*60)
print("策略1: 从头训练 (Scratch)")
print("-"*60)

model_scratch = LIGHTCURE_Model(input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45)
model_scratch, best_auc_scratch, scratch_aucs = train_model(
    model_scratch, train_loader, val_loader,
    epochs=200, lr=1e-4, patience=30,
    device=device, model_name="从头训练"
)
all_models['scratch'] = model_scratch
print(f"  最佳验证AUC: {best_auc_scratch:.4f}")

# 策略2: 冻结训练
print("\n" + "-"*60)
print("策略2: 迁移学习 - 冻结训练 (Freeze)")
print("-"*60)

if rfa_model is not None:
    model_freeze = LIGHTCURE_Model(input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45)
    model_freeze.load_state_dict(rfa_model.state_dict())
    
    # 冻结除输出层外的所有层
    for name, param in model_freeze.named_parameters():
        if 'output' not in name:
            param.requires_grad = False
    
    # 替换输出层
    model_freeze.encoder.output = nn.Linear(48, 1)
    model_freeze.encoder.sigmoid = nn.Sigmoid()
    
    model_freeze, best_auc_freeze, freeze_aucs = train_model(
        model_freeze, train_loader, val_loader,
        epochs=50, lr=1e-3, patience=15,
        device=device, model_name="冻结训练"
    )
    all_models['freeze'] = model_freeze
    print(f"  最佳验证AUC: {best_auc_freeze:.4f}")
else:
    print("  ⚠️ 跳过（无RFA预训练模型）")
    model_freeze = None
    best_auc_freeze = 0.5

# 策略3: 微调训练
print("\n" + "-"*60)
print("策略3: 迁移学习 - 微调训练 (Fine-tune)")
print("-"*60)

if rfa_model is not None:
    model_finetune = LIGHTCURE_Model(input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45)
    model_finetune.load_state_dict(rfa_model.state_dict())
    
    # 替换输出层
    model_finetune.encoder.output = nn.Linear(48, 1)
    model_finetune.encoder.sigmoid = nn.Sigmoid()
    
    model_finetune, best_auc_finetune, finetune_aucs = train_model(
        model_finetune, train_loader, val_loader,
        epochs=100, lr=1e-5, patience=20,
        device=device, model_name="微调训练"
    )
    all_models['finetune'] = model_finetune
    print(f"  最佳验证AUC: {best_auc_finetune:.4f}")
else:
    print("  ⚠️ 跳过（无RFA预训练模型）")
    model_finetune = None
    best_auc_finetune = 0.5

# ============================================================================
# 14. 评估三种策略
# ============================================================================

print("\n" + "="*60)
print("【策略评估】")
print("="*60)

results_summary = []
all_eval_results = {}

for name, model in all_models.items():
    if model is not None:
        result = evaluate_model(model, val_loader, f"IRE验证集 - {name}", device)
        if result is not None:
            all_eval_results[name] = result
            results_summary.append({
                'Strategy': name,
                'AUC': result['auc'],
                'AUC_Lower_95CI': result['ci_lower'],
                'AUC_Upper_95CI': result['ci_upper'],
                'Brier': result['brier'],
                'Accuracy': result['accuracy'],
                'F1': result['f1'],
                'Completeness': result['completeness']
            })

# ============================================================================
# 15. 打印对比结果
# ============================================================================

print("\n" + "="*60)
print("【三种策略对比结果】")
print("="*60)

df_compare = pd.DataFrame(results_summary)
if not df_compare.empty:
    print("\n" + df_compare.to_string(index=False))
    best_idx = df_compare['AUC'].idxmax()
    best_strategy = df_compare.loc[best_idx]
    print(f"\n🏆 最优策略: {best_strategy['Strategy']} (AUC={best_strategy['AUC']:.4f}, 95% CI: {best_strategy['AUC_Lower_95CI']:.3f} - {best_strategy['AUC_Upper_95CI']:.3f})")

# 保存逐例验证预测和训练轨迹，供后续可重复绘图使用（不改变模型选择流程）。
transfer_bundle_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_IRE_Transfer_Predictions.pkl')
transfer_bundle = {
    'results': {
        k: {
            'labels': np.asarray(v['labels'], dtype=float),
            'predictions': np.asarray(v['predictions'], dtype=float),
            'preds_calibrated': np.asarray(v.get('preds_cal', v['predictions']), dtype=float),
            'cm': np.asarray(v['cm']).tolist(),
            'thresholds': np.asarray(v['thresholds'], dtype=float),
            'net_benefit': np.asarray(v['net_benefit'], dtype=float),
            'net_benefit_all': np.asarray(v['net_benefit_all'], dtype=float),
            'prob_true': np.asarray(v['prob_true'], dtype=float),
            'prob_pred': np.asarray(v['prob_pred'], dtype=float),
        } for k, v in all_eval_results.items()
    },
    'training': {
        'scratch': {'val_auc': list(map(float, scratch_aucs))},
        'freeze': {'val_auc': list(map(float, freeze_aucs))} if 'freeze_aucs' in locals() else None,
        'finetune': {'val_auc': list(map(float, finetune_aucs))} if 'finetune_aucs' in locals() else None,
    },
    'meta': {'n_ire': int(len(y_ire)), 'n_train': int(len(y_ire_train)), 'n_val': int(len(y_ire_val)),
             'events_ire': int(np.sum(y_ire)), 'events_val': int(np.sum(y_ire_val)),
             'preop_vars': list(preop_exist), 'postop_vars': list(postop_exist)}
}
with open(transfer_bundle_path, 'wb') as fh:
    pickle.dump(transfer_bundle, fh)
print(f"  ✅ 逐例迁移预测/训练轨迹已保存: {transfer_bundle_path}")

# ============================================================================
# 16. 保存模型
# ============================================================================

print("\n【保存模型】")

# 选择最佳模型
best_model = None
best_name = ""
best_auc = 0

for name, model in all_models.items():
    if model is not None:
        model.eval()
        preds = []
        with torch.no_grad():
            for batch in val_loader:
                X_b, mask_b, _ = batch
                X_b = X_b.to(device)
                mask_b = mask_b.to(device)
                pred = model(X_b, mask_b)
                preds.extend(pred.cpu().numpy())
        preds = np.array(preds)
        try:
            auc = roc_auc_score(y_ire_val, preds)
            if auc > best_auc:
                best_auc = auc
                best_model = model
                best_name = name
        except:
            continue

if best_model is not None:
    model_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_IRE_ClinicalPlusDD_Preop_Best.pth')
    torch.save(best_model.state_dict(), model_path)
    print(f"  ✅ 最佳模型已保存: {model_path} (策略: {best_name}, AUC={best_auc:.4f})")

    # 校准器只使用 IRE 训练分区拟合。旧版本把验证分区同时用于拟合和
    # 评价，导致校准曲线乐观偏倚；训练分区校准虽然仍需外部验证，至少
    # 不再泄漏验证结局。另存一个 Platt 校准器，便于在小事件数时比较
    # 更平滑的概率映射。
    best_model.eval()
    with torch.no_grad():
        best_train_preds = best_model(
            torch.FloatTensor(X_ire_train).to(device),
            torch.FloatTensor(mask_ire_train).to(device)
        ).cpu().numpy().astype(float)
    best_val_preds = []
    with torch.no_grad():
        for X_b, mask_b, _ in val_loader:
            pred = best_model(X_b.to(device), mask_b.to(device))
            best_val_preds.extend(pred.cpu().numpy())
    best_val_preds = np.asarray(best_val_preds, dtype=float)
    iso_ire = None
    platt_ire = None
    if len(np.unique(y_ire_train)) >= 2 and len(np.unique(best_train_preds)) >= 2:
        iso_ire = IsotonicRegression(out_of_bounds='clip', y_min=1e-6,
                                     y_max=1 - 1e-6)
        iso_ire.fit(best_train_preds, y_ire_train)
        ire_iso_path = os.path.join(MODEL_OUTPUT_DIR, 'iso_calibrator_ire_clinical_plus_dd_preop.pkl')
        with open(ire_iso_path, 'wb') as f:
            pickle.dump(iso_ire, f)
        print("  ✅ IRE训练分区等距校准器已保存: iso_calibrator_ire_clinical_plus_dd_preop.pkl")
        try:
            from sklearn.linear_model import LogisticRegression
            platt_ire = LogisticRegression(C=1.0, solver='lbfgs')
            platt_ire.fit(best_train_preds.reshape(-1, 1), y_ire_train.astype(int))
            platt_path = os.path.join(MODEL_OUTPUT_DIR, 'platt_calibrator_ire_clinical_plus_dd_preop.pkl')
            with open(platt_path, 'wb') as f:
                pickle.dump(platt_ire, f)
            print("  ✅ IRE训练分区Platt校准器已保存: platt_calibrator_ire_clinical_plus_dd_preop.pkl")
        except Exception as e:
            print(f"  ⚠️ Platt校准器未生成: {e}")

    # 保存整个 IRE 队列的逐例预测，并保存原始行索引、中心和训练/验证
    # 位置。这样生存曲线可以严格使用 IRE 迁移模型，而不是误用 RFA 分数。
    def _predict_full(model, x_np, mask_np):
        if model is None:
            return np.full(len(x_np), np.nan, dtype=float)
        model.eval()
        with torch.no_grad():
            return model(torch.FloatTensor(x_np).to(device),
                         torch.FloatTensor(mask_np).to(device)).cpu().numpy().astype(float)

    all_ire_raw = {}
    all_ire_cal = {}
    all_ire_platt = {}
    for strategy_name, strategy_model in all_models.items():
        raw_all = _predict_full(strategy_model, X_ire_scaled, mask_ire)
        all_ire_raw[strategy_name] = raw_all
        all_ire_cal[strategy_name] = (iso_ire.predict(raw_all).astype(float)
                                      if iso_ire is not None else raw_all.copy())
        all_ire_platt[strategy_name] = (platt_ire.predict_proba(raw_all.reshape(-1, 1))[:, 1].astype(float)
                                        if platt_ire is not None else raw_all.copy())

    transfer_bundle['all_ire'] = {
        'original_indices': np.asarray(ire_original_indices, dtype=int),
        'centers': np.asarray(ire_centers, dtype=str),
        'train_positions': np.asarray(ire_train_pos, dtype=int),
        'validation_positions': np.asarray(ire_val_pos, dtype=int),
        'labels': np.asarray(y_ire, dtype=float),
        'raw_predictions': all_ire_raw,
        'isotonic_predictions': all_ire_cal,
        'platt_predictions': all_ire_platt,
        'calibration_fit': 'IRE training partition only',
        'best_strategy': best_name,
    }
    transfer_bundle['meta'].update({
        'ire_original_indices': np.asarray(ire_original_indices, dtype=int),
        'ire_train_positions': np.asarray(ire_train_pos, dtype=int),
        'ire_validation_positions': np.asarray(ire_val_pos, dtype=int),
        'calibration_fit': 'IRE training partition only',
    })
    with open(transfer_bundle_path, 'wb') as fh:
        pickle.dump(transfer_bundle, fh)
    print("  ✅ 已保存 IRE 全队列逐例预测、中心和分割索引")
    
    output_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_IRE_ClinicalPlusDD_Preop_Results.xlsx')
    try:
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            if not df_compare.empty:
                df_compare.to_excel(writer, sheet_name='Strategy_Comparison', index=False)
            
            # 保存模型信息
            model_info = {
                'feature_config_version': FEATURE_CONFIG_VERSION,
                'input_dim': input_dim,
                'preop_dim': preop_dim,
                'postop_dim': input_dim - preop_dim,
                'preop_vars': preop_exist,
                'postop_vars': postop_exist,
                'best_strategy': best_name,
                'best_auc': best_auc
            }
            pd.DataFrame([model_info]).to_excel(writer, sheet_name='Model_Info', index=False)
        
        print(f"  ✅ 结果已保存: {output_path}")
    except Exception as e:
        print(f"  ❌ 保存失败: {e}")

# ============================================================================
# 17. 绘制对比图
# ============================================================================

print("\n【绘制对比图】")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
name_map = {'scratch': 'Scratch', 'freeze': 'Freeze', 'finetune': 'Fine-tune'}

# 子图1: AUC对比
ax1 = axes[0, 0]
if not df_compare.empty:
    names = [name_map.get(n, n) for n in df_compare['Strategy'].values]
    aucs = df_compare['AUC'].values
    ci_lowers = df_compare['AUC_Lower_95CI'].values
    ci_uppers = df_compare['AUC_Upper_95CI'].values
    
    bars = ax1.bar(names, aucs, color=colors[:len(names)], edgecolor='black', linewidth=1.2)
    for i, (bar, val, ci_l, ci_u) in enumerate(zip(bars, aucs, ci_lowers, ci_uppers)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax1.plot([bar.get_x() + bar.get_width()/2, bar.get_x() + bar.get_width()/2],
                 [ci_l, ci_u], 'k-', linewidth=2)
        ax1.plot([bar.get_x() + bar.get_width()/2 - 0.05, bar.get_x() + bar.get_width()/2 + 0.05],
                 [ci_l, ci_l], 'k-', linewidth=2)
        ax1.plot([bar.get_x() + bar.get_width()/2 - 0.05, bar.get_x() + bar.get_width()/2 + 0.05],
                 [ci_u, ci_u], 'k-', linewidth=2)
    
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel('AUC', fontsize=12)
    ax1.set_title('AUC Comparison Across Strategies', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)

# 子图2: 训练过程
ax2 = axes[0, 1]
if 'finetune_aucs' in locals() and len(finetune_aucs) > 0:
    ax2.plot(range(1, len(finetune_aucs)+1), finetune_aucs, 'b-', lw=2.5, color='#2ca02c')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation AUC', fontsize=12)
    ax2.set_title('Fine-tune Training Progress', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    best_idx = np.argmax(finetune_aucs)
    ax2.plot(best_idx+1, finetune_aucs[best_idx], 'ro', markersize=8)
    ax2.annotate(f'Best: {finetune_aucs[best_idx]:.4f}', 
                 xy=(best_idx+1, finetune_aucs[best_idx]),
                 xytext=(best_idx+1+5, finetune_aucs[best_idx]-0.05),
                 fontsize=9)

# 子图3: 雷达图
ax3 = axes[1, 0]
if not df_compare.empty:
    metrics = ['AUC', 'F1', 'Accuracy']
    n_metrics = len(metrics)
    angles = np.linspace(0, 2*np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]
    
    for i, row in df_compare.iterrows():
        values = [row['AUC'], row['F1'], row['Accuracy']]
        values += values[:1]
        strategy_name = name_map.get(row['Strategy'], row['Strategy'])
        ax3.plot(angles, values, 'o-', lw=2.5, label=strategy_name, 
                 color=colors[i % len(colors)])
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(metrics, fontsize=11)
    ax3.set_ylim(0, 1)
    ax3.set_title('Performance Radar Chart', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3)

# 子图4: 结果表格
ax4 = axes[1, 1]
ax4.axis('off')
if not df_compare.empty:
    table_data = []
    for _, row in df_compare.iterrows():
        strategy_name = name_map.get(row['Strategy'], row['Strategy'])
        table_data.append([
            strategy_name,
            f"{row['AUC']:.4f}",
            f"{row['F1']:.4f}",
            f"{row['Accuracy']:.4f}",
            f"{row['Brier']:.4f}"
        ])
    table = ax4.table(cellText=table_data,
                      colLabels=['Strategy', 'AUC', 'F1', 'Accuracy', 'Brier'],
                      loc='center',
                      cellLoc='center',
                      colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_text_props(fontweight='bold')
            cell.set_facecolor('#4472C4')
            cell.set_text_props(color='white', fontweight='bold')
    ax4.set_title('Performance Summary', fontsize=13, fontweight='bold')
    
    if not df_compare.empty:
        best_idx = df_compare['AUC'].idxmax()
        best_row = df_compare.loc[best_idx]
        best_name_display = name_map.get(best_row['Strategy'], best_row['Strategy'])
        ax4.text(0.5, -0.15, 
                 f"Best: {best_name_display} (AUC={best_row['AUC']:.4f}, 95% CI: {best_row['AUC_Lower_95CI']:.3f}-{best_row['AUC_Upper_95CI']:.3f})",
                 ha='center', fontsize=10, fontweight='bold', transform=ax4.transAxes)

plt.tight_layout()
transfer_figure = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_IRE_ClinicalPlusDD_Preop_Transfer_Learning.png')
plt.savefig(transfer_figure, dpi=600, bbox_inches='tight')
plt.savefig(transfer_figure.replace('.png', '.pdf'), bbox_inches='tight')
plt.close()
print("  ✅ Chart saved: LIGHTCURE_IRE_ClinicalPlusDD_Preop_Transfer_Learning.png / .pdf")

# ============================================================================
# 18. 最终报告
# ============================================================================

print("\n" + "="*80)
print("               LIGHTCURE-IRE 迁移学习完成报告")
print("="*80)

print("\n【数据信息】")
print(f"  RFA数据: {X_rfa.shape[0]} 例")
print(f"  IRE数据: {X_ire.shape[0]} 例")
print(f"  IRE训练集: {len(X_ire_train)} 例")
print(f"  IRE验证集: {len(X_ire_val)} 例")
print(f"  术前变量: {len(preop_exist)}个 (预测时必填)")
print(f"  术后变量: {len(postop_exist)}个 (预测时可缺失)")

print("\n【三种策略对比】")
if not df_compare.empty:
    print(df_compare.to_string(index=False))
    best = df_compare.loc[df_compare['AUC'].idxmax()]
    print(f"\n🏆 推荐策略: {best['Strategy']}")
    print(f"   AUC: {best['AUC']:.4f} (95% CI: {best['AUC_Lower_95CI']:.4f} - {best['AUC_Upper_95CI']:.4f})")

print("\n【输出文件】")
print(f"  最佳模型: LIGHTCURE_IRE_ClinicalPlusDD_Preop_Best.pth")
print(f"  结果Excel: LIGHTCURE_IRE_ClinicalPlusDD_Preop_Results.xlsx")
print(f"  对比图: LIGHTCURE_IRE_ClinicalPlusDD_Preop_Transfer_Learning.png")

print("\n" + "="*80)
print("迁移学习完成！")
print("="*80)
