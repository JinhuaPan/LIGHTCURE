# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 22:38:47 2026

@author: panjinhua
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 22:16:50 2026

@author: panjinhua
"""

# -*- coding: utf-8 -*-
"""
LIGHTCURE-Predictor RFA专用模型构建（临床先验 + 数据驱动术前变量）
依据方案：模块一 - LIGHTCURE-Predictor

变量分类：
• 术前变量：由版本化特征清单读取（临床核心无条件保留）
• 术后可选变量（0个）：本版本仅构建术前模型

说明：
本代码保持原有模型结构、缺失自适应编码器、Focal Loss、一致性损失、
训练流程、评估流程和导出 patch 不变，仅根据最新变量筛选结果更新变量列表。
并在评估之后增加：
• 先验校正
• Isotonic Regression 校准
• 重新绘制校准曲线（仅 RFA 队列，n_bins=5，quantile）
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
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import warnings
import os
import sys
import pickle
import json
import re

from lightcure_paths import result_dir

MODEL_OUTPUT_DIR = str(result_dir('model_development'))

warnings.filterwarnings('ignore')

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
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['savefig.dpi'] = 600

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("="*80)
print("     LIGHTCURE-Predictor RFA专用模型（临床先验 + 数据驱动变量）")
print("="*80)

# ============================================================================
# 1. 变量定义（基于最终筛选结果）
# ============================================================================

from lightcure_feature_config import FEATURE_CONFIG_VERSION, get_preop_features

# 唯一特征来源：临床核心变量（强制）+ 开发队列数据驱动增量变量。
# 变量顺序会随训练产物一并保存；修改后必须重新训练，不可加载旧 11 变量权重。
PREOP_MANDATORY_VARS = get_preop_features()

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

def prior_correction(p, p_train, p_target):
    """
    先验校正：把训练集先验概率下的预测概率，转换到目标队列先验概率下。
    p        : 原始预测概率
    p_train  : 训练集事件率
    p_target : 目标队列事件率
    """
    p = np.clip(p, 1e-6, 1 - 1e-6)
    p_train = np.clip(p_train, 1e-6, 1 - 1e-6)
    p_target = np.clip(p_target, 1e-6, 1 - 1e-6)
    odds = p / (1 - p)
    odds_corrected = odds * (p_target / (1 - p_target)) / (p_train / (1 - p_train))
    return odds_corrected / (1 + odds_corrected)

def safe_exit():
    print("\n程序退出。")
    sys.exit(0)

# ============================================================================
# 3. 数据加载
# ============================================================================

print("\n【步骤1：数据加载】")

_REPAIRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
FILE_NAME = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE

print(f"  尝试加载文件: {FILE_NAME}")

try:
    df = pd.read_excel(FILE_NAME, sheet_name="Main_Imputed")
    print(f"  ✅ 数据加载成功: {df.shape[0]} 行 x {df.shape[1]} 列")
except FileNotFoundError:
    local_file = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE
    if os.path.exists(local_file):
        df = pd.read_excel(local_file, sheet_name="Main_Imputed")
        print(f"  ✅ 数据加载成功（本地）: {df.shape[0]} 行 x {df.shape[1]} 列")
    else:
        print(f"  ❌ 文件未找到")
        safe_exit()
except Exception as e:
    print(f"  ❌ 加载失败: {e}")
    safe_exit()

# ============================================================================
# 4. 数据预处理（含缺失自适应编码器准备）
# ============================================================================

print("\n【步骤2：数据预处理】")

ltp_col = find_column(df, ['LTP_status', 'LTP'])
center_col = find_column(df, ['Center', '中心'])
treatment_col = find_column(df, ['Treatment', '治疗'])

if ltp_col is None:
    print("  ❌ 错误: 未找到LTP状态列")
    safe_exit()

print(f"  LTP列: {ltp_col}")
print(f"  中心列: {center_col}")
print(f"  治疗列: {treatment_col}")

preop_exist = [v for v in PREOP_MANDATORY_VARS if v in df.columns]
postop_exist = [v for v in POSTOP_OPTIONAL_VARS if v in df.columns]
all_vars_exist = preop_exist + postop_exist

print(f"  术前变量可用: {len(preop_exist)}/{len(PREOP_MANDATORY_VARS)}")
print(f"  术后变量可用: {len(postop_exist)}/{len(POSTOP_OPTIONAL_VARS)}")
print(f"  总变量数: {len(all_vars_exist)}")

if len(preop_exist) < 3:
    print("  ❌ 可用变量太少")
    safe_exit()

print("\n  【术前变量零缺失筛选】")
preop_mask = df[preop_exist].notna().all(axis=1) & df[ltp_col].notna()
print(f"  术前变量完整样本: {preop_mask.sum()} 例")
print(f"  排除样本（术前变量有缺失）: {(~preop_mask).sum()} 例")

if preop_mask.sum() == 0:
    print("  ❌ 无样本满足术前变量完整性要求")
    safe_exit()

df_clean = df[preop_mask].copy()

def _numeric_feature_matrix(frame, columns):
    """Convert mixed clinical columns to a reproducible numeric matrix."""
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

X_preop = _numeric_feature_matrix(df_clean, preop_exist)
X_postop = _numeric_feature_matrix(df_clean, postop_exist)

postop_mask = (~np.isnan(X_postop)).astype(float) if len(postop_exist) > 0 else np.ones((len(df_clean), 0))
print(f"  术后变量缺失率: {1 - postop_mask.mean():.2%}" if len(postop_exist) > 0 else "  术后变量: 0个（术前模型）")

if np.any(np.isnan(X_preop)):
    print("  ⚠️ 术前变量存在缺失（不应发生），使用中位数填充")
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_preop = imputer.fit_transform(X_preop)

X_postop_filled = np.nan_to_num(X_postop, nan=0)

X_combined = np.concatenate([X_preop, X_postop_filled], axis=1)

y = pd.to_numeric(df_clean[ltp_col], errors='raise').astype(int).values

print(f"  最终样本数: {len(y)}")
print(f"  LTP事件数: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")

center_data = df_clean[center_col].astype(str) if center_col else pd.Series([''] * len(df_clean))
treatment_data = df_clean[treatment_col].astype(str) if treatment_col else pd.Series([''] * len(df_clean))

is_zheyi = center_data.str.contains('浙一|中心A|Zheyi', case=False, na=False).values
is_rfa = treatment_data.str.contains('RFA|射频', case=False, na=False).values
is_ire = treatment_data.str.contains('IRE|不可逆电穿孔', case=False, na=False).values

train_idx = is_zheyi & is_rfa
ext1_idx = ~is_zheyi & is_rfa
ext2_idx = is_ire

print(f"\n【数据分割】")
print(f"  训练集 (浙一+RFA): {train_idx.sum()} 例")
print(f"  外部验证1 (其他中心+RFA): {ext1_idx.sum()} 例")
print(f"  外部验证2 (所有中心+IRE): {ext2_idx.sum()} 例")

if train_idx.sum() == 0:
    print("  ❌ 错误: 训练集为空")
    safe_exit()

X_train = X_combined[train_idx]
y_train = y[train_idx]
mask_train = postop_mask[train_idx]

X_ext1 = X_combined[ext1_idx]
y_ext1 = y[ext1_idx] if len(X_ext1) > 0 else np.array([])
mask_ext1 = postop_mask[ext1_idx] if len(X_ext1) > 0 else np.array([])

X_ext2 = X_combined[ext2_idx]
y_ext2 = y[ext2_idx] if len(X_ext2) > 0 else np.array([])
mask_ext2 = postop_mask[ext2_idx] if len(X_ext2) > 0 else np.array([])

# ============================================================================
# 5. 数据标准化
# ============================================================================

print("\n【步骤3：数据标准化与分割】")

# 先划分内部训练/验证集，再仅在训练子集拟合 scaler。原实现先用整个
# 开发队列（含内部验证集）拟合 scaler，会把验证集分布泄漏给训练流程。
try:
    train_idx_all, val_idx_all = train_test_split(
        np.arange(len(X_train)),
        test_size=0.3,
        random_state=42,
        stratify=y_train,
    )
except ValueError:
    train_idx_all, val_idx_all = train_test_split(
        np.arange(len(X_train)), test_size=0.3, random_state=42
    )

scaler = StandardScaler()
scaler.fit(X_train[train_idx_all])
X_train_scaled = scaler.transform(X_train)

if len(X_ext1) > 0:
    X_ext1_scaled = scaler.transform(X_ext1)
else:
    X_ext1_scaled = None

if len(X_ext2) > 0:
    X_ext2_scaled = scaler.transform(X_ext2)
else:
    X_ext2_scaled = None

print(f"  训练子集: {len(train_idx_all)} 例")
print(f"  验证子集: {len(val_idx_all)} 例")

X_train_t = torch.FloatTensor(X_train_scaled[train_idx_all])
X_val_t = torch.FloatTensor(X_train_scaled[val_idx_all])
y_train_t = torch.FloatTensor(y_train[train_idx_all])
y_val_t = torch.FloatTensor(y_train[val_idx_all])

mask_train_t = torch.FloatTensor(mask_train[train_idx_all])
mask_val_t = torch.FloatTensor(mask_train[val_idx_all])

preop_dim = len(preop_exist)
postop_dim = len(postop_exist)

train_dataset = TensorDataset(X_train_t, mask_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, mask_val_t, y_val_t)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

if X_ext1_scaled is not None and len(y_ext1) > 0:
    X_ext1_t = torch.FloatTensor(X_ext1_scaled)
    y_ext1_t = torch.FloatTensor(y_ext1)
    mask_ext1_t = torch.FloatTensor(mask_ext1)
    ext1_dataset = TensorDataset(X_ext1_t, mask_ext1_t, y_ext1_t)
    ext1_loader = DataLoader(ext1_dataset, batch_size=64, shuffle=False)
else:
    ext1_loader = None

if X_ext2_scaled is not None and len(y_ext2) > 0:
    X_ext2_t = torch.FloatTensor(X_ext2_scaled)
    y_ext2_t = torch.FloatTensor(y_ext2)
    mask_ext2_t = torch.FloatTensor(mask_ext2)
    ext2_dataset = TensorDataset(X_ext2_t, mask_ext2_t, y_ext2_t)
    ext2_loader = DataLoader(ext2_dataset, batch_size=64, shuffle=False)
else:
    ext2_loader = None

# ============================================================================
# 6. 缺失自适应编码器 + 模型定义（方案5.2.1）
# ============================================================================

print("\n【步骤4：模型架构定义 - 含缺失自适应编码器】")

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


class LIGHTCURE_RFA(nn.Module):
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(LIGHTCURE_RFA, self).__init__()
        
        self.input_dim = input_dim
        self.preop_dim = preop_dim
        
        self.encoder = MissingAdaptiveEncoder(
            input_dim, preop_dim, hidden_dims, dropout
        )
    
    def forward(self, x, mask):
        return self.encoder(x, mask)
    
    def get_consistency_loss(self, x, mask_complete, mask_missing):
        return self.encoder.get_consistency_loss(x, mask_complete, mask_missing)


input_dim = len(all_vars_exist)
preop_dim = len(preop_exist)
model = LIGHTCURE_RFA(
    input_dim=input_dim, 
    preop_dim=preop_dim,
    hidden_dims=[192, 96, 48], 
    dropout=0.45
)

print(f"  模型输入维度: {input_dim}")
print(f"  术前变量维度: {preop_dim}")
print(f"  术后变量维度: {input_dim - preop_dim}")
print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 7. Focal Loss（方案5.2.2）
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
# 8. 训练（含一致性损失，方案5.4）
# ============================================================================

print("\n【步骤5：模型训练】")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"  使用设备: {device}")

criterion = FocalLoss(alpha=0.75, gamma=2.0)
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

epochs = 200
patience = 20
best_val_auc = 0
patience_counter = 0
best_model_state = None

train_losses = []
val_losses = []
val_aucs = []

mask_all_missing_template = torch.zeros(1, postop_dim)

print("  开始训练...")
for epoch in range(epochs):
    model.train()
    train_loss = 0
    train_focal_loss = 0
    train_consistency_loss = 0
    train_batch_count = 0
    
    for batch in train_loader:
        X_batch, mask_batch, y_batch = batch
        # BatchNorm 在训练模式下不能处理单样本批次。
        if X_batch.size(0) < 2:
            continue
        X_batch = X_batch.to(device)
        mask_batch = mask_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        
        pred = model(X_batch, mask_batch)
        focal_loss = criterion(pred, y_batch)
        
        batch_size = X_batch.size(0)
        mask_all_missing = mask_all_missing_template.expand(batch_size, -1).to(device)
        consistency_loss = model.get_consistency_loss(X_batch, mask_batch, mask_all_missing)
        
        loss = focal_loss + 0.1 * consistency_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
        train_focal_loss += focal_loss.item()
        train_consistency_loss += consistency_loss.item()
        train_batch_count += 1
    
    if train_batch_count == 0:
        raise RuntimeError("训练批次均不足 2 个样本，无法使用 BatchNorm 训练。")
    train_loss /= train_batch_count
    train_focal_loss /= train_batch_count
    train_consistency_loss /= train_batch_count
    train_losses.append(train_loss)
    
    model.eval()
    val_preds = []
    val_labels = []
    val_loss = 0
    
    with torch.no_grad():
        for batch in val_loader:
            X_batch, mask_batch, y_batch = batch
            X_batch = X_batch.to(device)
            mask_batch = mask_batch.to(device)
            y_batch = y_batch.to(device)
            
            pred = model(X_batch, mask_batch)
            loss = criterion(pred, y_batch)
            val_loss += loss.item()
            
            val_preds.extend(pred.cpu().numpy())
            val_labels.extend(y_batch.cpu().numpy())
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    
    val_auc = roc_auc_score(val_labels, val_preds)
    val_aucs.append(val_auc)
    scheduler.step(val_auc)
    
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        patience_counter = 0
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"  早停于 epoch {epoch+1}")
        break
    
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.4f}, "
              f"Focal: {train_focal_loss:.4f}, Consist: {train_consistency_loss:.4f}, "
              f"Val AUC: {val_auc:.4f}")

if best_model_state is not None:
    model.load_state_dict(best_model_state)
print(f"  训练完成，最佳验证AUC: {best_val_auc:.4f}")

# ============================================================================
# 9. 评估（方案5.5）
# ============================================================================

print("\n【步骤6：模型评估】")

def calculate_auc_ci(y_true, y_pred, alpha=0.05):
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    
    n1 = np.sum(y_true == 0)
    n2 = np.sum(y_true == 1)
    
    auc = roc_auc_score(y_true, y_pred)
    
    q1 = auc / (2 - auc)
    q2 = (2 * auc ** 2) / (1 + auc)
    
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    
    z = stats.norm.ppf(1 - alpha / 2)
    ci_lower = max(0, auc - z * se)
    ci_upper = min(1, auc + z * se)
    
    return auc, ci_lower, ci_upper, se

def evaluate_model(model, data_loader, dataset_name, device='cpu'):
    if data_loader is None:
        print(f"  ⚠️ {dataset_name} 无数据")
        return None
    
    model.eval()
    all_preds = []
    all_labels = []
    all_masks = []
    
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                X_batch, mask_batch, y_batch = batch
            else:
                X_batch, y_batch = batch
                mask_batch = torch.ones(X_batch.size(0), postop_dim)
            
            X_batch = X_batch.to(device)
            mask_batch = mask_batch.to(device)
            pred = model(X_batch, mask_batch)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_masks.extend(mask_batch.cpu().numpy())
    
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
    
    try:
        prob_true, prob_pred = calibration_curve(all_labels, all_preds, n_bins=10)
    except:
        prob_true, prob_pred = np.array([]), np.array([])
    
    thresholds = np.linspace(0.01, 0.99, 50)
    net_benefit, net_benefit_all = calculate_dca(all_labels, all_preds, thresholds)
    
    if all_masks.size > 0 and all_masks.shape[1] > 0:
        completeness = all_masks.mean(axis=1) * 100
        avg_completeness = np.mean(completeness)
    else:
        avg_completeness = 100.0
    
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

train_full_dataset = TensorDataset(X_train_t, mask_train_t, y_train_t)
train_full_loader = DataLoader(train_full_dataset, batch_size=64, shuffle=False)

results = {}
results['train'] = evaluate_model(model, train_full_loader, "Training Set", device)
results['val'] = evaluate_model(model, val_loader, "Validation Set", device)
results['ext1'] = evaluate_model(model, ext1_loader, "External Validation 1 (Other Center + RFA)", device)
results['ext2'] = evaluate_model(model, ext2_loader, "External Validation 2 (All Center + IRE)", device)

results = {k: v for k, v in results.items() if v is not None}

if len(results) == 0:
    print("  ❌ 没有有效结果")
    safe_exit()

# ============================================================================
# 9b. 校准（先验校正 + Isotonic Regression）
# ============================================================================

print("\n【步骤6b：概率校准】")

# 事件率
p_train_event = float(np.mean(y_train[train_idx_all]))
p_val_event = float(np.mean(y_train[val_idx_all]))
p_ext1_event = float(np.mean(y_ext1)) if len(y_ext1) > 0 else None
p_ext2_event = float(np.mean(y_ext2)) if len(y_ext2) > 0 else None

print(f"  训练集事件率: {p_train_event:.4f}")
print(f"  验证集事件率: {p_val_event:.4f}")
if p_ext1_event is not None:
    print(f"  外部验证1事件率: {p_ext1_event:.4f}")
if p_ext2_event is not None:
    print(f"  外部验证2事件率: {p_ext2_event:.4f}")

# 用验证集拟合 Isotonic Regression
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso.fit(
    np.asarray(results['val']['predictions'], float),
    np.asarray(results['val']['labels'], float)
)

# 禁止使用外部验证队列自身的结局率修正预测。原实现把 p_ext1_event /
# p_ext2_event（由验证标签计算）带入 prior_correction，属于目标泄漏。
# 若部署场景有预先给定、与本验证数据独立的目标患病率，可另行显式传入。
for key, r in results.items():
    raw_preds = np.asarray(r['predictions'], float)
    labels = np.asarray(r['labels'], float)

    preds_prior = raw_preds.copy()

    preds_cal = iso.predict(preds_prior)

    r['preds_prior'] = preds_prior
    r['preds_cal'] = preds_cal
    r['brier_raw'] = brier_score_loss(labels, raw_preds)
    r['brier_prior'] = brier_score_loss(labels, preds_prior)
    r['brier_cal'] = brier_score_loss(labels, preds_cal)

    print(f"\n  {r['dataset_name']}")
    print(f"    Brier raw     : {r['brier_raw']:.4f}")
    print(f"    Brier prior   : {r['brier_prior']:.4f}")
    print(f"    Brier isotonic: {r['brier_cal']:.4f}")

# ============================================================================
# 10. 保存结果
# ============================================================================

print("\n【步骤7：保存结果】")

output_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Results.xlsx')

if os.path.exists(output_path):
    try:
        os.remove(output_path)
        print(f"  ⚠️ 已删除旧文件: {output_path}")
    except:
        print(f"  ⚠️ 无法删除旧文件")

try:
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        summary_data = []
        for name, r in results.items():
            summary_data.append({
                'Dataset': r['dataset_name'],
                'AUC': r['auc'],
                'AUC_Lower_95CI': r['ci_lower'],
                'AUC_Upper_95CI': r['ci_upper'],
                'AUC_95CI_String': f"{r['ci_lower']:.3f} - {r['ci_upper']:.3f}",
                'Brier_Raw': r['brier_raw'],
                'Brier_Prior': r['brier_prior'],
                'Brier_Calibrated': r['brier_cal'],
                'Accuracy': r['accuracy'],
                'F1_Score': r['f1'],
                'Postop_Completeness(%)': r['completeness']
            })
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Performance_Summary', index=False)

        var_info = pd.DataFrame({
            'Variable': all_vars_exist,
            'Type': ['Preop_Mandatory' if v in preop_exist else 'Postop_Optional' for v in all_vars_exist]
        })
        var_info.to_excel(writer, sheet_name='Variables', index=False)

        log_df = pd.DataFrame({
            'Epoch': range(1, len(train_losses) + 1),
            'Train_Loss': train_losses,
            'Val_Loss': val_losses,
            'Val_AUC': val_aucs
        })
        log_df.to_excel(writer, sheet_name='Training_Log', index=False)

        for name, r in results.items():
            raw_name = r['dataset_name']
            sheet_name = raw_name[:25]
            sheet_name = re.sub(r'[:\/\\\?\*\[\]]', '_', sheet_name)
            sheet_name = sheet_name.strip()
            if not sheet_name:
                sheet_name = f"Dataset_{name}"
            sheet_name = sheet_name[:31]

            labels = r['labels'].tolist() if hasattr(r['labels'], 'tolist') else list(r['labels'])
            preds = r['predictions'].tolist() if hasattr(r['predictions'], 'tolist') else list(r['predictions'])
            preds_prior = r['preds_prior'].tolist() if hasattr(r['preds_prior'], 'tolist') else list(r['preds_prior'])
            preds_cal = r['preds_cal'].tolist() if hasattr(r['preds_cal'], 'tolist') else list(r['preds_cal'])
            masks = r['masks'].tolist() if hasattr(r['masks'], 'tolist') else list(r['masks'])

            pd.DataFrame({
                'True_Label': labels,
                'Predicted_Probability_Raw': preds,
                'Predicted_Probability_Prior': preds_prior,
                'Predicted_Probability_Calibrated': preds_cal,
                'Postop_Completeness': [np.mean(m) * 100 if len(m) > 0 else 100.0 for m in masks]
            }).to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"  ✅ 结果已保存: {output_path}")

except Exception as e:
    print(f"  ❌ 保存失败: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# 11. 绘制图表（原始图 + 校准后校准曲线）
# ============================================================================

print("\n【步骤8：绘制图表】")

plt.rcParams['font.family'] = 'Times New Roman'

fig = plt.figure(figsize=(15, 8))
datasets_plot = list(results.values())
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']

# 子图1: ROC曲线
# 子图1: ROC曲线
ax1 = plt.subplot(2, 3, 1)
for i, r in enumerate(datasets_plot):
    # 跳过 External Validation 2（IRE）
    if r['dataset_name'].startswith('External Validation 2'):
        continue
    if len(np.unique(r['labels'])) >= 2:
        fpr, tpr, _ = roc_curve(r['labels'], r['predictions'])
        ax1.plot(fpr, tpr, color=colors[i % len(colors)], lw=2.5,
                 label=f"{r['dataset_name'][:20]} (AUC={r['auc']:.3f})")
ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6)
ax1.set_xlabel('False Positive Rate', fontsize=11)
ax1.set_ylabel('True Positive Rate', fontsize=11)
ax1.set_title('ROC Curves', fontsize=13, fontweight='bold')
ax1.legend(loc='lower right', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim([0, 1])
ax1.set_ylim([0, 1])

# 子图2: Calibration Curves（校准后，仅 RFA 队列）
ax2 = plt.subplot(2, 3, 2)
for i, r in enumerate(datasets_plot):
    if r['dataset_name'].startswith('External Validation 2'):
        continue
    if len(r['preds_cal']) > 0 and len(np.unique(r['labels'])) >= 2:
        prob_true, prob_pred = calibration_curve(
            r['labels'], r['preds_cal'], n_bins=5, strategy='quantile'
        )
        ax2.plot(prob_pred, prob_true, marker='o', markersize=6,
                 color=colors[i % len(colors)], lw=2.5,
                 label=f"{r['dataset_name'][:22]} (Brier={r['brier_cal']:.3f})")
ax2.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6)
ax2.set_xlabel('Predicted Probability', fontsize=11)
ax2.set_ylabel('True Probability', fontsize=11)
ax2.set_title('Calibration Curves (After Calibration)', fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim([0, 1])
ax2.set_ylim([0, 1])

# 子图3: Decision Curve Analysis
ax3 = plt.subplot(2, 3, 3)
for i, r in enumerate(datasets_plot):
    if len(r['net_benefit']) > 0:
        ax3.plot(r['thresholds'], r['net_benefit'], color=colors[i % len(colors)],
                 lw=2.5, label=r['dataset_name'][:20])
if len(datasets_plot) > 0 and len(datasets_plot[0]['net_benefit_all']) > 0:
    ax3.plot(datasets_plot[0]['thresholds'], datasets_plot[0]['net_benefit_all'],
             'k--', lw=1.5, alpha=0.6, label='Treat All')
ax3.axhline(y=0, color='gray', lw=1, linestyle='-', alpha=0.5)
ax3.set_xlabel('Threshold Probability', fontsize=11)
ax3.set_ylabel('Net Benefit', fontsize=11)
ax3.set_title('Decision Curve Analysis', fontsize=13, fontweight='bold')
ax3.legend(loc='lower left', fontsize=9)
ax3.grid(True, alpha=0.3)
ax3.set_xlim([0, 1])

# 子图4: AUC Bar Chart
ax4 = plt.subplot(2, 3, 4)
names = [r['dataset_name'][:20] for r in datasets_plot]
aucs = [r['auc'] for r in datasets_plot]
bars = ax4.bar(names, aucs, color=colors[:len(datasets_plot)], 
               edgecolor='black', linewidth=1.2, width=0.6)
ax4.set_ylim(0.5, 1.0)
ax4.set_ylabel('AUC', fontsize=11)
ax4.set_title('AUC Comparison', fontsize=13, fontweight='bold')
for bar, val in zip(bars, aucs):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
             f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax4.axhline(y=0.8, color='red', linestyle='--', lw=1.5, alpha=0.5)
ax4.tick_params(axis='x', rotation=15, labelsize=9)

# 子图5: Confusion Matrix
ax5 = plt.subplot(2, 3, 5)
if 'ext1' in results:
    cm = results['ext1']['cm']
    im = ax5.imshow(cm, cmap='Blues', aspect='auto', vmin=0, vmax=cm.max()*1.2)
    ax5.set_title('Confusion Matrix (External Validation)', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax5, shrink=0.8)
    ax5.set_xticks([0, 1])
    ax5.set_yticks([0, 1])
    ax5.set_xticklabels(['Low Risk', 'High Risk'], fontsize=10)
    ax5.set_yticklabels(['Non-LTP', 'LTP'], fontsize=10)
    ax5.set_xlabel('Predicted', fontsize=11)
    ax5.set_ylabel('Actual', fontsize=11)
    for i in range(2):
        for j in range(2):
            ax5.text(j, i, f'{cm[i, j]}', ha='center', va='center', 
                     fontsize=16, fontweight='bold', color='black')

plt.tight_layout()
_eval_base = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Evaluation')
plt.savefig(_eval_base + '.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(_eval_base + '.pdf', bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Chart saved: {_eval_base}.png / .pdf")

# ---- 单独一张：校准前后对比（RFA 队列）----
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))

rfa_keys = ['train', 'val', 'ext1']
rfa_titles = {
    'train': 'Training Set',
    'val': 'Validation Set',
    'ext1': 'External Validation 1 (RFA)'
}

for ax, key in zip(axes2, rfa_keys):
    if key not in results:
        ax.axis('off')
        continue
    r = results[key]
    labels = np.asarray(r['labels'], float)
    raw = np.asarray(r['predictions'], float)
    cal = np.asarray(r['preds_cal'], float)

    if len(np.unique(labels)) >= 2:
        pt_raw, pp_raw = calibration_curve(labels, raw, n_bins=5, strategy='quantile')
        pt_cal, pp_cal = calibration_curve(labels, cal, n_bins=5, strategy='quantile')

        ax.plot(pp_raw, pt_raw, marker='o', color='#B0B0B0', lw=2.0,
                label=f"Raw (Brier={r['brier_raw']:.3f})")
        ax.plot(pp_cal, pt_cal, marker='s', color='#2E86AB', lw=2.5,
                label=f"Calibrated (Brier={r['brier_cal']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.6)
        ax.set_title(rfa_titles[key], fontsize=13, fontweight='bold')
        ax.set_xlabel('Predicted Probability', fontsize=11)
        ax.set_ylabel('True Probability', fontsize=11)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

plt.tight_layout()
_cal_base = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Calibration_After')
plt.savefig(_cal_base + '.png', dpi=600, bbox_inches='tight', facecolor='white')
plt.savefig(_cal_base + '.pdf', bbox_inches='tight', facecolor='white')
plt.close()
print(f"  ✅ Calibration (after) saved: {_cal_base}.png / .pdf")

# ============================================================================
# 12. 报告
# ============================================================================

print("\n" + "="*80)
print("                   主模型评估完成报告")
print("="*80)
print(f"\n【模型信息】")
print(f"  模型名称: LIGHTCURE-RFA ({len(preop_exist)}个术前变量 + 缺失自适应编码器)")
print(f"  术前必填变量: {len(preop_exist)}个")
print(f"  术后可选变量: {len(postop_exist)}个")
print(f"  输入特征数: {input_dim}")
print(f"  训练样本数: {len(train_idx_all)}")
print(f"  验证样本数: {len(val_idx_all)}")

print(f"\n【性能汇总（原始 / 先验校正 / Isotonic 校准）】")
for name, r in results.items():
    print(f"  {r['dataset_name']}")
    print(f"    AUC           = {r['auc']:.4f}")
    print(f"    Brier raw     = {r['brier_raw']:.4f}")
    print(f"    Brier prior   = {r['brier_prior']:.4f}")
    print(f"    Brier cal     = {r['brier_cal']:.4f}")

print("\n" + "="*80)
print("主模型构建与评估完成！")
print("="*80)

# ============================================================================
# 13. 保存模型
# ============================================================================

print("\n【步骤9：保存模型】")

model_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop.pth')
torch.save(best_model_state, model_path)
print(f"  ✅ 模型已保存: {model_path}")

complete_model_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth')
torch.save(model, complete_model_path)
print(f"  ✅ 完整模型已保存: LIGHTCURE_RFA_ClinicalPlusDD_Preop_Complete.pth")

scaler_path = os.path.join(MODEL_OUTPUT_DIR, 'scaler_rfa_clinical_plus_dd_preop.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"  ✅ 标准化器已保存: scaler_rfa_clinical_plus_dd_preop.pkl")

iso_path = os.path.join(MODEL_OUTPUT_DIR, 'iso_calibrator_rfa_clinical_plus_dd_preop.pkl')
with open(iso_path, 'wb') as f:
    pickle.dump(iso, f)
print(f"  ✅ Isotonic 校准器已保存: iso_calibrator_rfa_clinical_plus_dd_preop.pkl")

model_info = {
    'feature_config_version': FEATURE_CONFIG_VERSION,
    'input_dim': input_dim,
    'preop_dim': preop_dim,
    'postop_dim': input_dim - preop_dim,
    'hidden_dims': [192, 96, 48],
    'dropout': 0.45,
    'preop_vars': preop_exist,
    'postop_vars': postop_exist,
    'all_vars': all_vars_exist,
    'best_val_auc': best_val_auc,
    'p_train_event': p_train_event,
    'p_val_event': p_val_event,
    'p_ext1_event': p_ext1_event,
    'p_ext2_event': p_ext2_event
}
model_info_path = os.path.join(MODEL_OUTPUT_DIR, 'model_info_clinical_plus_dd_preop.json')
with open(model_info_path, 'w') as f:
    json.dump(model_info, f, indent=2)
print(f"  ✅ 模型信息已保存: model_info_clinical_plus_dd_preop.json")

# ============================================================================
# 14. 输出Risk Score（使用校准后的概率）
# ============================================================================

print("\n【步骤10：输出Risk Score和Risk Group（校准后）】")

try:
    df_original = pd.read_excel(FILE_NAME, sheet_name="Main_Imputed")
    print(f"  ✅ 原始数据加载成功: {df_original.shape[0]} 行")
except Exception as e:
    print(f"  ❌ 加载原始数据失败: {e}")
    df_original = df.copy()

model.eval()
all_preds_full = []

X_all_scaled = scaler.transform(X_combined)
X_all_t = torch.FloatTensor(X_all_scaled)
mask_all_t = torch.FloatTensor(postop_mask)

all_dataset = TensorDataset(X_all_t, mask_all_t, torch.FloatTensor(y))
all_loader = DataLoader(all_dataset, batch_size=64, shuffle=False)

with torch.no_grad():
    for batch in all_loader:
        X_batch, mask_batch, _ = batch
        X_batch = X_batch.to(device)
        mask_batch = mask_batch.to(device)
        pred = model(X_batch, mask_batch)
        all_preds_full.extend(pred.cpu().numpy())

all_preds_full = np.array(all_preds_full)

# 先验校正 + Isotonic
all_preds_prior = prior_correction(all_preds_full, p_val_event, p_val_event)  # 训练集自身先验，等价不变
all_preds_cal = iso.predict(all_preds_prior)

df_original.loc[preop_mask, 'Risk_Score_Raw'] = all_preds_full
df_original.loc[preop_mask, 'Risk_Score_Calibrated'] = all_preds_cal

# 用校准后的概率分风险组
def assign_risk_group(score):
    if pd.isna(score):
        return np.nan
    if score < 0.2:
        return 'Low'
    elif score < 0.5:
        return 'Intermediate'
    else:
        return 'High'

df_original['Risk_Group'] = df_original['Risk_Score_Calibrated'].apply(assign_risk_group)
df_original['Risk_Group_Binary'] = df_original['Risk_Score_Calibrated'].apply(
    lambda x: 'High' if (not pd.isna(x) and x >= 0.5) else ('Low' if not pd.isna(x) else np.nan)
)
df_original['Composite_Risk_Score'] = df_original['Risk_Score_Calibrated'] * 100

print(f"  Risk Score (校准后) 范围: {df_original['Risk_Score_Calibrated'].min():.4f} - {df_original['Risk_Score_Calibrated'].max():.4f}")
print(f"  三分类 Risk Group分布:")
print(f"    Low: {(df_original['Risk_Group'] == 'Low').sum()} 例")
print(f"    Intermediate: {(df_original['Risk_Group'] == 'Intermediate').sum()} 例")
print(f"    High: {(df_original['Risk_Group'] == 'High').sum()} 例")

output_excel_path = os.path.join(MODEL_OUTPUT_DIR, 'LIGHTCURE_ClinicalPlusDD_Preop_Predictions.xlsx')
try:
    df_original.to_excel(output_excel_path, index=False)
    print(f"\n  ✅ 数据已保存: {output_excel_path}")
except Exception as e:
    print(f"  ❌ 保存失败: {e}")

print("\n" + "="*80)
print("全部完成！")
print("="*80)


# ==============================================================================
#  LIGHTCURE — EXPORT PATCH
#  粘贴到建模脚本末尾（第10节 results 构建完成之后）
# ==============================================================================
import pickle
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

print("\n" + "=" * 78)
print("     EXPORT PATCH — building model_results_bundle.pkl")
print("=" * 78)

def _predict(model, X_np, mask_np, device):
    model.eval()
    out = []
    ds = torch.utils.data.TensorDataset(torch.FloatTensor(X_np),
                                        torch.FloatTensor(mask_np))
    dl = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False)
    with torch.no_grad():
        for xb, mb in dl:
            out.extend(model(xb.to(device), mb.to(device)).cpu().numpy())
    return np.asarray(out, dtype=float)


def _boot_auc(y, p, n_boot=200, seed=42):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        v.append(roc_auc_score(y[i], p[i]))
    return float(np.mean(v)), float(np.std(v))


# ------------------------------------------- 2. isotonic recalibration
# 使用前面已经训练好的 iso（第 9b 节）
for _k, _r in results.items():
    _p = np.asarray(_r["predictions"], float)
    _p_prior = np.asarray(_r.get("preds_prior", _p), float)
    _r["preds_cal"] = iso.predict(_p_prior)
    print(f"  {_r['dataset_name'][:44]:<44}")
    print(f"     Brier raw {brier_score_loss(_r['labels'], _p):.4f} "
          f"-> prior {brier_score_loss(_r['labels'], _p_prior):.4f} "
          f"-> recalibrated {brier_score_loss(_r['labels'], _r['preds_cal']):.4f}")

# ------------------------------------------- 3. assemble cohorts
cohorts = {}
for _k, _r in results.items():
    cohorts[_k] = {
        "name": _r["dataset_name"],
        "labels": np.asarray(_r["labels"], float),
        "preds": np.asarray(_r["predictions"], float),
        "preds_prior": np.asarray(_r.get("preds_prior", _r["predictions"]), float),
        "preds_cal": np.asarray(_r["preds_cal"], float),
        "masks": np.asarray(_r["masks"], float) if _r.get("masks") is not None else None,
        "cm": _r["cm"].tolist() if _r.get("cm") is not None else None,
    }

# ------------------------------------------- 4. MISSING-TOLERANCE SWEEP
print("\n  [missing-tolerance sweep]  masking post-op variables at inference")
missing_tolerance = []
_rates = [0.0, 0.1, 0.25, 0.50, 0.75, 1.00]
_eval_key = "ext1" if results.get("ext1") else ("val" if results.get("val") else list(results)[0])

if postop_dim > 0:
    _Xe = {"ext1": X_ext1_scaled if X_ext1_scaled is not None else X_train_scaled,
           "val": X_train_scaled[val_idx_all]}[_eval_key] if _eval_key in ("ext1", "val") \
        else X_train_scaled[val_idx_all]
    _ye = {"ext1": y_ext1, "val": y_train[val_idx_all]}[_eval_key] if _eval_key in ("ext1", "val") \
        else y_train[val_idx_all]
    _me = np.ones((len(_ye), postop_dim), dtype=float)

    for _r_ in _rates:
        _aucs = []
        for _rep in range(5):
            _rng = np.random.default_rng(42 + _rep)
            _drop = _rng.random(_me.shape) < _r_
            _mm = np.where(_drop, 0.0, _me)
            _pp = _predict(model, np.asarray(_Xe, float), _mm, device)
            _aucs.append(roc_auc_score(_ye, _pp))
        missing_tolerance.append({"rate": _r_,
                                  "auc_mean": float(np.mean(_aucs)),
                                  "auc_sd": float(np.std(_aucs))})
        print(f"     masked {_r_*100:5.0f}%  ->  AUC "
              f"{np.mean(_aucs):.4f} ± {np.std(_aucs):.4f}")
else:
    print("     postop_dim == 0, skipped")

# ------------------------------------------- 5. TIERED-INPUT SCENARIOS
print("\n  [tiered-input scenarios]")
scenarios = []
if postop_dim > 0:
    _sc_sets = {"ext1": (X_ext1_scaled if X_ext1_scaled is not None else X_train_scaled,
                         y_ext1 if len(y_ext1) else y_train[val_idx_all]),
                "val": (X_train_scaled[val_idx_all], y_train[val_idx_all])}
    _Xs, _ys = _sc_sets[_eval_key] if _eval_key in _sc_sets else _sc_sets["val"]
    _Xs, _ys = np.asarray(_Xs, float), np.asarray(_ys, float)

    _p_full = _predict(model, _Xs, np.ones((len(_ys), postop_dim), float), device)
    _p_preop = _predict(model, _Xs, np.zeros((len(_ys), postop_dim), float), device)

    for _lab, _pp in [("Pre-treatment\nonly", _p_preop),
                      ("Full model", _p_full)]:
        _m, _s = _boot_auc(_ys, _pp)
        scenarios.append({"name": _lab, "auc_mean": _m, "auc_sd": _s})
        print(f"     {_lab.replace(chr(10),' '):<32} AUC {_m:.4f} ± {_s:.4f}")

    consistency = {"pred_full": _p_full, "pred_preop": _p_preop}
    print(f"     Pearson r (full vs pre-op only) = "
          f"{np.corrcoef(_p_full, _p_preop)[0,1]:.4f}")
else:
    _sc_sets = {"ext1": (X_ext1_scaled if X_ext1_scaled is not None else X_train_scaled,
                         y_ext1 if len(y_ext1) else y_train[val_idx_all]),
                "val": (X_train_scaled[val_idx_all], y_train[val_idx_all])}
    _Xs, _ys = _sc_sets[_eval_key] if _eval_key in _sc_sets else _sc_sets["val"]
    _Xs, _ys = np.asarray(_Xs, float), np.asarray(_ys, float)
    _p_full = _predict(model, _Xs, np.zeros((len(_ys), 0), float), device)
    _m, _s = _boot_auc(_ys, _p_full)
    scenarios.append({"name": f"Pre-treatment\nonly ({len(preop_exist)} vars)", "auc_mean": _m, "auc_sd": _s})
    print(f"     {f'Pre-treatment only ({len(preop_exist)} vars)':<32} AUC {_m:.4f} ± {_s:.4f}")
    consistency = None

# ------------------------------------------- 6. training log + meta
training = {"train_loss": list(map(float, train_losses)),
            "val_loss": list(map(float, val_losses)),
            "val_auc": list(map(float, val_aucs))}

meta = {"feature_config_version": FEATURE_CONFIG_VERSION,
        "preop_dim": int(preop_dim), "postop_dim": int(input_dim - preop_dim),
        "preop_vars": list(preop_exist), "postop_vars": list(postop_exist),
        "n_train": int(len(train_idx_all)), "n_val": int(len(val_idx_all)),
        "p_train_event": float(p_train_event),
        "p_val_event": float(p_val_event),
        "p_ext1_event": float(p_ext1_event) if p_ext1_event is not None else None,
        "p_ext2_event": float(p_ext2_event) if p_ext2_event is not None else None}

# ------------------------------------------- 7. write bundle
bundle = {"cohorts": cohorts, "scenarios": scenarios,
          "missing_tolerance": missing_tolerance, "training": training,
          "meta": meta, "consistency": consistency}

bundle_path = os.path.join(MODEL_OUTPUT_DIR, "model_results_bundle.pkl")
with open(bundle_path, "wb") as fh:
    pickle.dump(bundle, fh)

print("\n  model_results_bundle.pkl written to:", os.path.abspath(bundle_path))
print("     Now run  LIGHTCURE_Figures_Model.py")
print("=" * 78)
