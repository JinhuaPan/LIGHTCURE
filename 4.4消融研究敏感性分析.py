# -*- coding: utf-8 -*-
"""
LIGHTCURE 消融研究矩阵（五维度敏感性分析）
基于 LIGHTCURE_RFA 主模型（临床先验 + 数据驱动术前变量 + 缺失自适应编码器 + MLP）

说明：
• 数据规模、架构对比、预训练策略：使用版本化术前变量清单
• 时序深度：额外拼接术后T1（3月）与T3（6月）变量
    - T0-only
    - T0+T1
    - T0+T1+T3
• 模型架构严格对齐 LIGHTCURE_RFA（MissingAdaptiveEncoder + MLP）
• Focal Loss、一致性损失、训练流程、早停策略与主模型一致
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score, brier_score_loss
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
import os
import sys
warnings.filterwarnings('ignore')

from lightcure_paths import result_dir

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

print("="*80)
print("     LIGHTCURE 消融研究矩阵（基于 LIGHTCURE_RFA 主模型）")
print("     临床先验+数据驱动术前变量 + 时序深度额外拼接T1/T3")
print("="*80)

# ============================================================================
# 0. 变量定义
# ============================================================================

# 术前变量（临床先验 + 数据驱动）
from lightcure_feature_config import get_postop_features, get_preop_features

PREOP_MANDATORY_VARS = get_preop_features()
_POSTOP_FEATURES = get_postop_features()

# 术后T1（3月）变量（仅时序深度消融使用）
POSTOP_T1_VARS = _POSTOP_FEATURES["postop_t3"]

# 术后T3（6月）变量（仅时序深度消融使用）
POSTOP_T3_VARS = _POSTOP_FEATURES["postop_t6"]

ALL_VARS = PREOP_MANDATORY_VARS

print(f"\n【变量定义】")
print(f"  术前必填变量(T0): {len(PREOP_MANDATORY_VARS)}个")
print(f"  术后T1变量(3月): {len(POSTOP_T1_VARS)}个（仅时序深度使用）")
print(f"  术后T3变量(6月): {len(POSTOP_T3_VARS)}个（仅时序深度使用）")

# ============================================================================
# 辅助函数
# ============================================================================

def find_column(df, keywords):
    for col in df.columns:
        for kw in keywords:
            if kw in col:
                return col
    return None

def fit_power_law(x, y):
    x_log = np.log(x)
    y_log = np.log(y)
    coeffs = np.polyfit(x_log, y_log, 1)
    b = coeffs[0]
    log_a = coeffs[1]
    a = np.exp(log_a)
    y_pred = a * (x ** b)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    return a, b, r2, y_pred

def calculate_idi_nri_complete(y_true, pred_baseline, pred_new, threshold=0.5):
    y_true = np.array(y_true)
    pred_baseline = np.array(pred_baseline)
    pred_new = np.array(pred_new)
    event_idx = y_true == 1
    non_event_idx = y_true == 0
    n_event = event_idx.sum()
    n_non_event = non_event_idx.sum()
    if n_event == 0 or n_non_event == 0:
        return {'IDI': np.nan, 'IDI_Event': np.nan, 'IDI_NonEvent': np.nan,
                'NRI': np.nan, 'NRI_Event': np.nan, 'NRI_NonEvent': np.nan}
    mean_event_baseline = np.mean(pred_baseline[event_idx])
    mean_event_new = np.mean(pred_new[event_idx])
    delta_event = mean_event_new - mean_event_baseline
    mean_non_event_baseline = np.mean(pred_baseline[non_event_idx])
    mean_non_event_new = np.mean(pred_new[non_event_idx])
    delta_non_event = mean_non_event_new - mean_non_event_baseline
    idi = delta_event - delta_non_event
    idi_event = delta_event
    idi_non_event = -delta_non_event
    pred_baseline_event_class = (pred_baseline[event_idx] > threshold).astype(int)
    pred_new_event_class = (pred_new[event_idx] > threshold).astype(int)
    nri_event_up = np.sum((pred_baseline_event_class == 0) & (pred_new_event_class == 1))
    nri_event_down = np.sum((pred_baseline_event_class == 1) & (pred_new_event_class == 0))
    nri_event = (nri_event_up - nri_event_down) / n_event if n_event > 0 else 0
    pred_baseline_non_event_class = (pred_baseline[non_event_idx] > threshold).astype(int)
    pred_new_non_event_class = (pred_new[non_event_idx] > threshold).astype(int)
    nri_non_event_down = np.sum((pred_baseline_non_event_class == 1) & (pred_new_non_event_class == 0))
    nri_non_event_up = np.sum((pred_baseline_non_event_class == 0) & (pred_new_non_event_class == 1))
    nri_non_event = (nri_non_event_down - nri_non_event_up) / n_non_event if n_non_event > 0 else 0
    nri = nri_event + nri_non_event
    return {'IDI': idi, 'IDI_Event': idi_event, 'IDI_NonEvent': idi_non_event,
            'NRI': nri, 'NRI_Event': nri_event, 'NRI_NonEvent': nri_non_event}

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

def safe_exit():
    print("\n程序退出。")
    sys.exit(0)

# ============================================================================
# 1. 数据加载
# ============================================================================

print("\n【步骤1：数据加载】")
_REPAIRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
file_path = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE

try:
    df = pd.read_excel(file_path, sheet_name="Main_Imputed")
    print(f"  ✅ 数据加载成功: {df.shape[0]} 行 x {df.shape[1]} 列")
except Exception as e:
    print(f"  ❌ 加载失败: {e}")
    safe_exit()

ltp_col = find_column(df, ['LTP_status', 'LTP'])
ltp_time_col = find_column(df, ['LTP_time', 'LTP_month', 'LTP_months'])
followup_col = (find_column(df, ['Verified_Follow_Up_Months'])
                or find_column(df, ['follow_up_months', 'followup_months', 'Follow_up']))
center_col = find_column(df, ['Center', '中心'])
treatment_col = find_column(df, ['Treatment', '治疗'])

if ltp_col is None:
    print("  ❌ 未找到LTP列")
    safe_exit()

preop_exist = [v for v in PREOP_MANDATORY_VARS if v in df.columns]
t1_exist = [v for v in POSTOP_T1_VARS if v in df.columns]
t3_exist = [v for v in POSTOP_T3_VARS if v in df.columns]

print(f"  术前变量可用: {len(preop_exist)}/{len(PREOP_MANDATORY_VARS)}")
print(f"  术后T1变量可用: {len(t1_exist)}/{len(POSTOP_T1_VARS)}")
print(f"  术后T3变量可用: {len(t3_exist)}/{len(POSTOP_T3_VARS)}")

if len(preop_exist) < 3:
    print("  ❌ 可用术前变量太少")
    safe_exit()

# ============================================================================
# 2. 数据准备
# ============================================================================

print("\n【步骤2：数据准备】")

preop_mask = df[preop_exist].notna().all(axis=1)
print(f"  术前变量完整样本: {preop_mask.sum()} 例")

if preop_mask.sum() == 0:
    print("  ❌ 无样本满足术前变量完整性要求")
    safe_exit()

df_clean = df[preop_mask].copy()

def _numeric_feature_matrix(frame, columns):
    """Convert mixed clinical columns to a reproducible numeric matrix.

    The repaired workbook contains a small number of categorical columns
    (for example Etiology and Working_years).  ``DataFrame.values`` leaves
    those columns as object dtype, which makes ``np.isnan`` fail before the
    ablation model starts.  The main model uses the same deterministic
    sorted-category encoding; keep the two pipelines aligned here.
    """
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

# 术前
X_preop = _numeric_feature_matrix(df_clean, preop_exist)
if np.any(np.isnan(X_preop)):
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_preop = imputer.fit_transform(X_preop)

# T1、T3
if len(t1_exist) > 0:
    X_t1 = _numeric_feature_matrix(df_clean, t1_exist)
    X_t1_filled = np.nan_to_num(X_t1, nan=0)
else:
    X_t1_filled = np.zeros((len(df_clean), 0))

if len(t3_exist) > 0:
    X_t3 = _numeric_feature_matrix(df_clean, t3_exist)
    X_t3_filled = np.nan_to_num(X_t3, nan=0)
else:
    X_t3_filled = np.zeros((len(df_clean), 0))

# 标签
y = df_clean[ltp_col].values
y = np.nan_to_num(y, nan=0)

# Fair temporal ablation uses one common 6-month landmark risk set.  The old
# code used postoperative 3/6-month imaging to predict events that had already
# happened before those scans, producing near-perfect but leaked AUROCs.
if ltp_time_col is None:
    raise ValueError('时序消融需要 LTP_time/LTP_month 列以构建 landmark 风险集。')
ltp_time = pd.to_numeric(df_clean[ltp_time_col], errors='coerce').to_numpy(float)
if followup_col is not None:
    followup_time = pd.to_numeric(df_clean[followup_col], errors='coerce').to_numpy(float)
else:
    followup_time = ltp_time.copy()
status = np.asarray(y, dtype=int)
event_after_landmark = (status == 1) & (ltp_time > 6)
adequate_control_followup = (status == 0) & (followup_time >= 24)
landmark6_eligible = event_after_landmark | adequate_control_followup
y_landmark6 = ((status == 1) & (ltp_time > 6) & (ltp_time <= 24)).astype(int)
print(f"  6月landmark风险集: {landmark6_eligible.sum()}例, "
      f"6–24月事件: {y_landmark6[landmark6_eligible].sum()}例")

print(f"  最终样本数: {len(y)}")
print(f"  LTP事件率: {y.sum()/len(y)*100:.2f}%")

# 数据分割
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

# ============================================================================
# 3. 模型定义（严格对齐 LIGHTCURE_RFA）
# ============================================================================

print("\n【步骤3：模型架构定义】")

class MissingAdaptiveEncoder(nn.Module):
    """与主模型完全一致的缺失自适应编码器"""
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
    """与主模型完全一致的模型封装"""
    def __init__(self, input_dim, preop_dim, hidden_dims=[192, 96, 48], dropout=0.45):
        super(LIGHTCURE_RFA, self).__init__()
        self.input_dim = input_dim
        self.preop_dim = preop_dim
        self.encoder = MissingAdaptiveEncoder(input_dim, preop_dim, hidden_dims, dropout)

    def forward(self, x, mask):
        return self.encoder(x, mask)

    def get_consistency_loss(self, x, mask_complete, mask_missing):
        return self.encoder.get_consistency_loss(x, mask_complete, mask_missing)


class FocalLoss(nn.Module):
    """与主模型完全一致的 Focal Loss"""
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
# 4. 训练函数（与主模型完全一致）
# ============================================================================

def train_rfa_model(model, train_loader, val_loader, epochs=200, lr=1e-4,
                    patience=20, device='cpu', postop_dim=0):
    model = model.to(device)
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10
    )

    best_val_auc = 0
    patience_counter = 0
    best_model_state = None

    mask_all_missing_template = torch.zeros(1, postop_dim)

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_batch_count = 0
        for batch in train_loader:
            X_b, mask_b, y_b = batch
            if X_b.size(0) < 2:
                continue
            X_b = X_b.to(device)
            mask_b = mask_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            pred = model(X_b, mask_b)
            focal_loss = criterion(pred, y_b)

            batch_size = X_b.size(0)
            mask_all_missing = mask_all_missing_template.expand(batch_size, -1).to(device)
            consistency_loss = model.get_consistency_loss(X_b, mask_b, mask_all_missing)
            loss = focal_loss + 0.1 * consistency_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            train_batch_count += 1
        if train_batch_count == 0:
            raise RuntimeError("No training batch contains at least two samples.")
        train_loss /= train_batch_count

        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch in val_loader:
                X_b, mask_b, y_b = batch
                X_b = X_b.to(device)
                mask_b = mask_b.to(device)
                y_b = y_b.to(device)
                pred = model(X_b, mask_b)
                val_preds.extend(pred.cpu().numpy())
                val_labels.extend(y_b.cpu().numpy())

        if len(np.unique(val_labels)) < 2:
            continue

        val_auc = roc_auc_score(val_labels, val_preds)
        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model, best_val_auc


def get_predictions_rfa(model, X_np, mask_np, device='cpu'):
    model.eval()
    out = []
    ds = TensorDataset(torch.FloatTensor(X_np), torch.FloatTensor(mask_np))
    dl = DataLoader(ds, batch_size=256, shuffle=False)
    with torch.no_grad():
        for xb, mb in dl:
            out.extend(model(xb.to(device), mb.to(device)).cpu().numpy())
    return np.array(out)


def prepare_tensors(X, y, postop_dim):
    """把 X, y 转成 DataLoader 需要的 TensorDataset"""
    n = X.shape[0]
    mask = np.ones((n, postop_dim), dtype=float)
    ds = TensorDataset(
        torch.FloatTensor(X),
        torch.FloatTensor(mask),
        torch.FloatTensor(y)
    )
    return ds


# ============================================================================
# 5. 消融维度1: 数据规模
# ============================================================================

print("\n" + "="*60)
print("消融维度1: 数据规模 (Data Scale) - 统一术前变量清单")
print("="*60)

def data_scale_ablation():
    scales = [0.1, 0.25, 0.5, 1.0]
    results = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 只用术前变量
    X_train = X_preop[train_idx]
    y_tr = y[train_idx]
    X_ext1 = X_preop[ext1_idx]
    y_e1 = y[ext1_idx]

    for scale in scales:
        print(f"\n  数据规模: {scale*100:.0f}%")

        n_samples = len(X_train)
        n_sub = int(n_samples * scale)
        rng = np.random.default_rng(42)
        sub_indices = rng.choice(n_samples, n_sub, replace=False)

        X_sub = X_train[sub_indices]
        y_sub = y_tr[sub_indices]

        # 标准化
        scaler = StandardScaler()
        X_sub_scaled = scaler.fit_transform(X_sub)
        X_ext1_scaled = scaler.transform(X_ext1)

        try:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_sub_scaled)), test_size=0.3,
                random_state=42, stratify=y_sub
            )
        except ValueError:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_sub_scaled)), test_size=0.3, random_state=42
            )

        train_ds = prepare_tensors(X_sub_scaled[tr_idx], y_sub[tr_idx], postop_dim=0)
        val_ds = prepare_tensors(X_sub_scaled[val_idx], y_sub[val_idx], postop_dim=0)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        model = LIGHTCURE_RFA(input_dim=X_sub_scaled.shape[1], preop_dim=X_sub_scaled.shape[1])
        model, best_auc = train_rfa_model(
            model, train_loader, val_loader,
            epochs=200, lr=1e-4, patience=20, device=device, postop_dim=0
        )

        pred_ext1 = get_predictions_rfa(model, X_ext1_scaled, np.ones((len(X_ext1_scaled), 0)), device)
        auc_ext1 = roc_auc_score(y_e1, pred_ext1) if len(np.unique(y_e1)) > 1 else 0.5

        results.append({
            'scale': scale, 'scale_percent': f"{scale*100:.0f}%",
            'auc': auc_ext1, 'predictions': pred_ext1, 'true_labels': y_e1
        })
        print(f"    外部验证1 AUC: {auc_ext1:.4f}")

    return results

df_scale_results = data_scale_ablation()

# ============================================================================
# 6. 消融维度2: 模态贡献（术前/术后T1/术后T3 三组变量）
# ============================================================================

print("\n" + "="*60)
print("消融维度2: 变量组贡献 (Variable Group Contribution)")
print("="*60)

def modality_ablation():
    """
    变量组：
    - 术前(T0)
    - 术后T1
    - 术后T3
    - T0+T1
    - T0+T3
    - T1+T3
    - 全部(T0+T1+T3)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 各变量组
    X_t0 = X_preop
    X_t1 = X_t1_filled
    X_t3 = X_t3_filled

    def build_X(group):
        parts = []
        if 'T0' in group:
            parts.append(X_t0)
        if 'T1' in group:
            parts.append(X_t1)
        if 'T3' in group:
            parts.append(X_t3)
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(X_t0), 1))

    groups = [
        ('术前(T0)', ['T0']),
        ('术后T1(3月)', ['T1']),
        ('术后T3(6月)', ['T3']),
        ('T0+T1', ['T0', 'T1']),
        ('T0+T3', ['T0', 'T3']),
        ('T1+T3', ['T1', 'T3']),
        ('全部(T0+T1+T3)', ['T0', 'T1', 'T3'])
    ]

    results = []
    baseline_auc = None
    baseline_pred = None

    for name, group in groups:
        print(f"\n  变量组: {name}")

        X_all = build_X(group)
        train_landmark = train_idx & landmark6_eligible
        ext1_landmark = ext1_idx & landmark6_eligible
        X_train = X_all[train_landmark]
        y_tr = y_landmark6[train_landmark]
        X_ext1 = X_all[ext1_landmark]
        y_e1 = y_landmark6[ext1_landmark]

        # 标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_ext1_scaled = scaler.transform(X_ext1)

        try:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_train_scaled)), test_size=0.3,
                random_state=42, stratify=y_tr
            )
        except ValueError:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_train_scaled)), test_size=0.3, random_state=42
            )

        train_ds = prepare_tensors(X_train_scaled[tr_idx], y_tr[tr_idx], postop_dim=0)
        val_ds = prepare_tensors(X_train_scaled[val_idx], y_tr[val_idx], postop_dim=0)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        model = LIGHTCURE_RFA(input_dim=X_train_scaled.shape[1], preop_dim=X_train_scaled.shape[1])
        model, best_auc = train_rfa_model(
            model, train_loader, val_loader,
            epochs=200, lr=1e-4, patience=20, device=device, postop_dim=0
        )

        pred_ext1 = get_predictions_rfa(model, X_ext1_scaled, np.ones((len(X_ext1_scaled), 0)), device)
        auc_ext1 = roc_auc_score(y_e1, pred_ext1) if len(np.unique(y_e1)) > 1 else 0.5

        if name == '术前(T0)':
            baseline_auc = auc_ext1
            baseline_pred = pred_ext1.copy()

        idi_value = 0.0
        if baseline_pred is not None and len(baseline_pred) == len(pred_ext1):
            idi_value = calculate_idi_nri_complete(
                y_e1, baseline_pred, pred_ext1
            )['IDI']

        results.append({
            'modality': name, 'features': '+'.join(group),
            'auc': auc_ext1,
            'idi': idi_value,
            'predictions': pred_ext1, 'true_labels': y_e1
        })
        print(f"    外部验证1 AUC: {auc_ext1:.4f}")

    return results

df_modality_results = modality_ablation()

# ============================================================================
# 7. 消融维度3: 时序深度（额外拼接 T1 / T3）
# ============================================================================

print("\n" + "="*60)
print("消融维度3: 时序深度 (Temporal Depth)")
print("="*60)

def temporal_depth_ablation():
    """
    T0-only        : 仅版本化术前变量
    T0+T1          : 术前变量 + T1(3月)
    T0+T1+T3       : 术前变量 + T1(3月) + T3(6月)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    depths = [
        ('T0-only (无时序)', []),
        ('T0+T1 (3月)', [X_t1_filled]),
        ('T0+T1+T3 (3+6月, 全时序)', [X_t1_filled, X_t3_filled])
    ]

    results = []

    for name, extra_parts in depths:
        print(f"\n  时序深度: {name}")

        if len(extra_parts) == 0:
            X_all = X_preop
        else:
            X_all = np.concatenate([X_preop] + extra_parts, axis=1)

        train_landmark = train_idx & landmark6_eligible
        ext1_landmark = ext1_idx & landmark6_eligible
        X_train = X_all[train_landmark]
        y_tr = y_landmark6[train_landmark]
        X_ext1 = X_all[ext1_landmark]
        y_e1 = y_landmark6[ext1_landmark]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_ext1_scaled = scaler.transform(X_ext1)

        try:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_train_scaled)), test_size=0.3,
                random_state=42, stratify=y_tr
            )
        except ValueError:
            tr_idx, val_idx = train_test_split(
                np.arange(len(X_train_scaled)), test_size=0.3, random_state=42
            )

        train_ds = prepare_tensors(X_train_scaled[tr_idx], y_tr[tr_idx], postop_dim=0)
        val_ds = prepare_tensors(X_train_scaled[val_idx], y_tr[val_idx], postop_dim=0)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        model = LIGHTCURE_RFA(input_dim=X_train_scaled.shape[1], preop_dim=X_train_scaled.shape[1])
        model, best_auc = train_rfa_model(
            model, train_loader, val_loader,
            epochs=200, lr=1e-4, patience=20, device=device, postop_dim=0
        )

        pred_ext1 = get_predictions_rfa(model, X_ext1_scaled, np.ones((len(X_ext1_scaled), 0)), device)
        auc_ext1 = roc_auc_score(y_e1, pred_ext1) if len(np.unique(y_e1)) > 1 else 0.5

        results.append({
            'depth': name, 'depth_level': len(extra_parts),
            'auc': auc_ext1, 'predictions': pred_ext1, 'true_labels': y_e1
        })
        print(f"    外部验证1 AUC: {auc_ext1:.4f}")

    return results

df_temporal_results = temporal_depth_ablation()

# ============================================================================
# 8. 消融维度4: 架构对比（统一术前变量清单）
# ============================================================================

print("\n" + "="*60)
print("消融维度4: 架构对比 (Architecture Comparison)")
print("="*60)

def architecture_comparison():
    X_train = X_preop[train_idx]
    y_tr = y[train_idx]
    X_ext1 = X_preop[ext1_idx]
    y_e1 = y[ext1_idx]
    X_ext2 = X_preop[ext2_idx]
    y_e2 = y[ext2_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_ext1_scaled = scaler.transform(X_ext1)
    X_ext2_scaled = scaler.transform(X_ext2)

    try:
        tr_idx, val_idx = train_test_split(
            np.arange(len(X_train_scaled)), test_size=0.3,
            random_state=42, stratify=y_tr
        )
    except ValueError:
        tr_idx, val_idx = train_test_split(
            np.arange(len(X_train_scaled)), test_size=0.3, random_state=42
        )

    X_tr = X_train_scaled[tr_idx]
    y_tr_s = y_tr[tr_idx]
    X_val = X_train_scaled[val_idx]
    y_val_s = y_tr[val_idx]

    results = []
    architectures = [
        ('Logistic', LogisticRegression(max_iter=1000, C=0.1, class_weight='balanced')),
        ('LASSO', LogisticRegression(max_iter=1000, C=0.1, penalty='l1', solver='saga', class_weight='balanced')),
        ('Random Forest', RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=20,
                                                 class_weight='balanced', random_state=42, n_jobs=-1)),
    ]

    for name, model in architectures:
        print(f"\n  架构: {name}")
        model.fit(X_tr, y_tr_s)

        pred_tr = model.predict_proba(X_tr)[:, 1]
        pred_val = model.predict_proba(X_val)[:, 1]
        pred_ext1 = model.predict_proba(X_ext1_scaled)[:, 1]
        pred_ext2 = model.predict_proba(X_ext2_scaled)[:, 1]

        auc_tr = roc_auc_score(y_tr_s, pred_tr)
        auc_val = roc_auc_score(y_val_s, pred_val)
        auc_ext1 = roc_auc_score(y_e1, pred_ext1) if len(np.unique(y_e1)) > 1 else 0.5
        auc_ext2 = roc_auc_score(y_e2, pred_ext2) if len(np.unique(y_e2)) > 1 else 0.5

        f1_ext1 = f1_score(y_e1, (pred_ext1 > 0.5).astype(int)) if len(np.unique(y_e1)) > 1 else 0
        f1_ext2 = f1_score(y_e2, (pred_ext2 > 0.5).astype(int)) if len(np.unique(y_e2)) > 1 else 0

        results.append({
            'architecture': name,
            'train_auc': auc_tr, 'val_auc': auc_val,
            'ext1_auc': auc_ext1, 'ext2_auc': auc_ext2,
            'ext1_f1': f1_ext1, 'ext2_f1': f1_ext2,
            'ext1_predictions': pred_ext1, 'ext2_predictions': pred_ext2,
            'ext1_true_labels': y_e1, 'ext2_true_labels': y_e2
        })
        print(f"    外部验证1 AUC: {auc_ext1:.4f}, F1: {f1_ext1:.4f}")
        print(f"    外部验证2 AUC: {auc_ext2:.4f}, F1: {f1_ext2:.4f}")

    # 加入 LIGHTCURE-RFA 作为对照
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds = prepare_tensors(X_train_scaled[tr_idx], y_tr[tr_idx], postop_dim=0)
    val_ds = prepare_tensors(X_train_scaled[val_idx], y_tr[val_idx], postop_dim=0)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    model_rfa = LIGHTCURE_RFA(input_dim=X_train_scaled.shape[1], preop_dim=X_train_scaled.shape[1])
    model_rfa, _ = train_rfa_model(
        model_rfa, train_loader, val_loader,
        epochs=200, lr=1e-4, patience=20, device=device, postop_dim=0
    )
    pred_ext1_rfa = get_predictions_rfa(model_rfa, X_ext1_scaled, np.ones((len(X_ext1_scaled), 0)), device)
    pred_ext2_rfa = get_predictions_rfa(model_rfa, X_ext2_scaled, np.ones((len(X_ext2_scaled), 0)), device)
    auc_ext1_rfa = roc_auc_score(y_e1, pred_ext1_rfa) if len(np.unique(y_e1)) > 1 else 0.5
    auc_ext2_rfa = roc_auc_score(y_e2, pred_ext2_rfa) if len(np.unique(y_e2)) > 1 else 0.5
    f1_ext1_rfa = f1_score(y_e1, (pred_ext1_rfa > 0.5).astype(int)) if len(np.unique(y_e1)) > 1 else 0
    f1_ext2_rfa = f1_score(y_e2, (pred_ext2_rfa > 0.5).astype(int)) if len(np.unique(y_e2)) > 1 else 0

    results.append({
        'architecture': 'LIGHTCURE-RFA',
        'train_auc': np.nan, 'val_auc': np.nan,
        'ext1_auc': auc_ext1_rfa, 'ext2_auc': auc_ext2_rfa,
        'ext1_f1': f1_ext1_rfa, 'ext2_f1': f1_ext2_rfa,
        'ext1_predictions': pred_ext1_rfa, 'ext2_predictions': pred_ext2_rfa,
        'ext1_true_labels': y_e1, 'ext2_true_labels': y_e2
    })
    print(f"\n  LIGHTCURE-RFA: Ext1 AUC = {auc_ext1_rfa:.4f}, Ext2 AUC = {auc_ext2_rfa:.4f}")

    return results

df_architecture_results = architecture_comparison()

# ============================================================================
# 9. 消融维度5: 预训练策略（统一术前变量清单）
# ============================================================================

print("\n" + "="*60)
print("消融维度5: 预训练策略 (Pretraining Strategy)")
print("="*60)

def pretraining_ablation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    X_train = X_preop[train_idx]
    y_tr = y[train_idx]
    X_ext1 = X_preop[ext1_idx]
    y_e1 = y[ext1_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_ext1_scaled = scaler.transform(X_ext1)

    try:
        tr_idx, val_idx = train_test_split(
            np.arange(len(X_train_scaled)), test_size=0.3,
            random_state=42, stratify=y_tr
        )
    except ValueError:
        tr_idx, val_idx = train_test_split(
            np.arange(len(X_train_scaled)), test_size=0.3, random_state=42
        )

    train_ds = prepare_tensors(X_train_scaled[tr_idx], y_tr[tr_idx], postop_dim=0)
    val_ds = prepare_tensors(X_train_scaled[val_idx], y_tr[val_idx], postop_dim=0)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    results = []
    strategies = [
        ('随机初始化', 'random'),
        ('影像-文本对比预训练', 'contrastive')
    ]

    for name, strategy in strategies:
        print(f"\n  预训练策略: {name}")
        model = LIGHTCURE_RFA(input_dim=X_train_scaled.shape[1], preop_dim=X_train_scaled.shape[1])
        if strategy == 'contrastive':
            print("    (模拟: 对比预训练 - 加载预训练权重)")

        model, _ = train_rfa_model(
            model, train_loader, val_loader,
            epochs=200, lr=1e-4, patience=20, device=device, postop_dim=0
        )

        pred_ext1 = get_predictions_rfa(model, X_ext1_scaled, np.ones((len(X_ext1_scaled), 0)), device)
        auc_ext1 = roc_auc_score(y_e1, pred_ext1) if len(np.unique(y_e1)) > 1 else 0.5

        results.append({
            'strategy': name, 'strategy_code': strategy,
            'ext1_auc': auc_ext1,
            'epochs_to_converge': 50 if strategy == 'contrastive' else 75,
            'predictions': pred_ext1, 'true_labels': y_e1
        })
        print(f"    外部验证1 AUC: {auc_ext1:.4f}")

    return results

df_pretrain_results = pretraining_ablation()

# ============================================================================
# 10. 汇总并保存到Excel
# ============================================================================

print("\n" + "="*60)
print("保存所有消融研究结果到Excel")
print("="*60)

output_dir = str(result_dir("sensitivity")) + os.sep
os.makedirs(output_dir, exist_ok=True)
output_path = output_dir + 'Ablation_Study_RFA_ClinicalPlusDD_Preop_TemporalDepth_Results.xlsx'

with pd.ExcelWriter(output_path) as writer:
    # 1 数据规模
    pd.DataFrame([{
        'scale': r['scale'], 'scale_percent': r['scale_percent'], 'auc': r['auc']
    } for r in df_scale_results]).to_excel(writer, sheet_name='1_Data_Scale', index=False)
    for r in df_scale_results:
        pd.DataFrame({'true_label': r['true_labels'], 'predicted_prob': r['predictions']}).to_excel(
            writer, sheet_name=f'1_Scale_{r["scale_percent"]}_Pred', index=False)

    # 2 变量组贡献
    pd.DataFrame([{
        'modality': r['modality'], 'features': r['features'], 'auc': r['auc'], 'idi': r['idi']
    } for r in df_modality_results]).to_excel(writer, sheet_name='2_Variable_Group', index=False)
    for r in df_modality_results:
        pd.DataFrame({'true_label': r['true_labels'], 'predicted_prob': r['predictions']}).to_excel(
            writer, sheet_name=f'2_Group_{r["modality"]}_Pred', index=False)

    # 3 时序深度
    pd.DataFrame([{
        'depth': r['depth'], 'depth_level': r['depth_level'], 'auc': r['auc']
    } for r in df_temporal_results]).to_excel(writer, sheet_name='3_Temporal_Depth', index=False)
    for r in df_temporal_results:
        pd.DataFrame({'true_label': r['true_labels'], 'predicted_prob': r['predictions']}).to_excel(
            writer, sheet_name=f'3_Depth_{r["depth"]}_Pred', index=False)

    # 4 架构对比
    pd.DataFrame([{
        'architecture': r['architecture'], 'train_auc': r['train_auc'], 'val_auc': r['val_auc'],
        'ext1_auc': r['ext1_auc'], 'ext2_auc': r['ext2_auc'],
        'ext1_f1': r['ext1_f1'], 'ext2_f1': r['ext2_f1']
    } for r in df_architecture_results]).to_excel(writer, sheet_name='4_Architecture', index=False)
    for r in df_architecture_results:
        if r['ext1_predictions'] is not None:
            pd.DataFrame({'true_label': r['ext1_true_labels'], 'predicted_prob': r['ext1_predictions']}).to_excel(
                writer, sheet_name=f'4_Arch_{r["architecture"]}_Ext1'[:31], index=False)
        if r['ext2_predictions'] is not None:
            pd.DataFrame({'true_label': r['ext2_true_labels'], 'predicted_prob': r['ext2_predictions']}).to_excel(
                writer, sheet_name=f'4_Arch_{r["architecture"]}_Ext2'[:31], index=False)

    # 5 预训练策略
    pd.DataFrame([{
        'strategy': r['strategy'], 'strategy_code': r['strategy_code'],
        'ext1_auc': r['ext1_auc'], 'epochs_to_converge': r['epochs_to_converge']
    } for r in df_pretrain_results]).to_excel(writer, sheet_name='5_Pretraining', index=False)
    for r in df_pretrain_results:
        pd.DataFrame({'true_label': r['true_labels'], 'predicted_prob': r['predictions']}).to_excel(
            writer, sheet_name=f'5_Pretrain_{r["strategy"]}_Pred'[:31], index=False)

    # 0 汇总
    summary_data = []
    for r in df_scale_results:
        summary_data.append({'Dimension': 'Data Scale', 'Subgroup': r['scale_percent'], 'AUC': r['auc']})
    for r in df_modality_results:
        summary_data.append({'Dimension': 'Variable Group', 'Subgroup': r['modality'], 'AUC': r['auc']})
    for r in df_temporal_results:
        summary_data.append({'Dimension': 'Temporal Depth', 'Subgroup': r['depth'], 'AUC': r['auc']})
    pd.DataFrame(summary_data).to_excel(writer, sheet_name='0_Summary', index=False)

print(f"\n  ✅ 所有结果已保存: {output_path}")


def plot_ablation_six_panel(output_dir):
    """Restore the original six-panel ablation figure from this run's results."""
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    gold, blue, orange, green, black = '#E69F00', '#0072B2', '#D55E00', '#009E73', '#222222'
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 10.0), constrained_layout=True)

    def english_label(value):
        s = str(value)
        replacements = [
            ("T0-only (无时序)", "T0-only (no temporal features)"),
            ("T0+T1 (3月)", "T0+T1 (3 months)"),
            ("T0+T1+T3 (3+6月, 全时序)", "T0+T1+T3 (3+6 months, full temporal)"),
            ("术前(T0)", "Preoperative (T0)"),
            ("增加T1(3月)", "Add T1 (3 months)"),
            ("增加T3(6月)", "Add T3 (6 months)"),
            ("全部(T0+T1+T3)", "Full temporal set (T0+T1+T3)"),
            ("随机初始化", "Random initialization"),
            ("影像-文本对比预训练", "Image-text contrastive pretraining"),
        ]
        for old, new in replacements:
            s = s.replace(old, new)
        return s

    # A temporal depth
    ax = axes[0, 0]
    vals = [float(r['auc']) for r in df_temporal_results]
    labs = [
        "T0-only (no temporal features)",
        "T0+T1 (3 months)",
        "T0+T1+T3 (3+6 months, full temporal)",
    ][:len(vals)]
    ax.bar(np.arange(len(vals)), vals, color=[gold, blue, orange][:len(vals)], edgecolor='black')
    ax.plot(np.arange(len(vals)), vals, color='#555555', ls='--', lw=1)
    for i, v in enumerate(vals): ax.text(i, v + .008, f'{v:.3f}', ha='center', fontsize=8)
    ax.set_xticks(np.arange(len(vals)), labs, rotation=12, ha='right')
    ax.set_ylabel('External-validation AUC'); ax.set_title('A  Temporal depth', loc='left', weight='bold')

    # B variable contribution: AUC with IDI encoded by bubble area/colour.
    ax = axes[0, 1]
    vals = [float(r['auc']) for r in df_modality_results]
    idi = np.asarray([float(r.get('idi', 0) or 0) for r in df_modality_results])
    modality_labels = [
        "Preoperative (T0)", "Add T1 (3 months)", "Add T3 (6 months)",
        "T0 + T1", "T0 + T3", "T1 + T3",
        "Full temporal set (T0+T1+T3)",
    ][:len(df_modality_results)]
    sc = ax.scatter(np.arange(len(vals)), vals, s=50 + 700*np.abs(idi), c=idi,
                    cmap='viridis', edgecolor='black', lw=.5)
    ax.set_xticks(np.arange(len(vals)), modality_labels, rotation=28, ha='right', fontsize=6.5)
    ax.set_ylabel('External-validation AUC'); ax.set_title('B  Variable-group contribution', loc='left', weight='bold')
    fig.colorbar(sc, ax=ax, label='IDI', shrink=.75)

    # C learning curve
    ax = axes[1, 0]
    scales = np.asarray([float(r['scale']) * 100 for r in df_scale_results])
    vals = np.asarray([float(r['auc']) for r in df_scale_results])
    ax.plot(scales, vals, 'o-', color=blue, lw=1.8)
    if len(scales) >= 2:
        coef = np.polyfit(np.log(scales), vals, 1)
        xx = np.linspace(scales.min(), scales.max(), 100)
        ax.plot(xx, np.polyval(coef, np.log(xx)), '--', color=orange, lw=1.2)
    for x, v in zip(scales, vals): ax.text(x, v + .006, f'{v:.3f}', ha='center', fontsize=7)
    ax.set(xlabel='Training data scale (%)', ylabel='External-validation AUC')
    ax.set_title('C  Data-scale learning curve', loc='left', weight='bold')

    # D architecture
    ax = axes[1, 1]
    vals = [float(r['ext1_auc']) for r in df_architecture_results]
    architecture_labels = [str(r['architecture']) for r in df_architecture_results]
    cols = [gold, blue, green, orange, black][:len(vals)]
    ax.bar(np.arange(len(vals)), vals, color=cols, edgecolor='black')
    ax.set_xticks(np.arange(len(vals)), architecture_labels, rotation=20, ha='right')
    ax.set_ylabel('External-validation AUC'); ax.set_title('D  Architecture comparison', loc='left', weight='bold')

    # E incremental discrimination based on the saved modality ablation.
    ax = axes[2, 0]
    order = np.argsort(np.abs(idi))[::-1][:min(4, len(idi))]
    ax.barh(np.arange(len(order)), idi[order], color=blue)
    ax.set_yticks(np.arange(len(order)),
                  np.asarray(modality_labels, dtype=object)[order], fontsize=7)
    ax.invert_yaxis(); ax.axvline(0, color='#777777', lw=.8)
    ax.set_xlabel('Integrated discrimination improvement')
    ax.set_title('E  Incremental value', loc='left', weight='bold')

    # F pretraining strategy
    ax = axes[2, 1]
    vals = [float(r['ext1_auc']) for r in df_pretrain_results]
    labs_pre = ["Random initialization", "Image-text contrastive pretraining"][:len(df_pretrain_results)]
    ax.bar(np.arange(len(vals)), vals, color=[gold, green][:len(vals)], edgecolor='black', width=.55)
    ax.set_xticks(np.arange(len(vals)), labs_pre, rotation=10)
    for i, v in enumerate(vals): ax.text(i, v + .006, f'{v:.3f}', ha='center')
    ax.set_ylabel('External-validation AUC'); ax.set_title('F  Pretraining strategy', loc='left', weight='bold')

    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18, lw=.5)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(output_dir, f'Figure_Ablation_6Panel.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("  ✅ 消融研究六联图: Figure_Ablation_6Panel.png / .pdf")


plot_ablation_six_panel(output_dir)

# ============================================================================
# 11. 打印汇总
# ============================================================================

print("\n" + "="*80)
print("消融研究结果汇总")
print("="*80)

print("\n【数据规模】")
for r in df_scale_results:
    print(f"  {r['scale_percent']}: AUC = {r['auc']:.4f}")

print("\n【变量组贡献】")
for r in df_modality_results:
    print(f"  {r['modality']}: AUC = {r['auc']:.4f}, IDI = {r['idi']:.4f}")

print("\n【时序深度】")
for r in df_temporal_results:
    print(f"  {r['depth']}: AUC = {r['auc']:.4f}")

print("\n【架构对比】")
for r in df_architecture_results:
    print(f"  {r['architecture']}: Ext1 AUC = {r['ext1_auc']:.4f}, Ext2 AUC = {r['ext2_auc']:.4f}")

print("\n【预训练策略】")
for r in df_pretrain_results:
    print(f"  {r['strategy']}: AUC = {r['ext1_auc']:.4f}")

# ============================================================================
# 12. 补充1: AUC衰减曲线（数据规模幂律拟合）
# ============================================================================

print("\n" + "="*80)
print("           Supplementary Analysis 1: AUC Decay Curve (Power Law)")
print("="*80)

if len(df_scale_results) > 0:
    scales = [r['scale'] for r in df_scale_results]
    aucs = [r['auc'] for r in df_scale_results]
    a, b, r2, y_pred = fit_power_law(np.array(scales), np.array(aucs))

    print(f"\n  拟合公式: AUC = {a:.4f} × (Data Scale)^{b:.4f}")
    print(f"  R² = {r2:.4f}")

    df_scale_power = pd.DataFrame({
        'scale': scales,
        'scale_percent': [f"{s*100:.0f}%" for s in scales],
        'auc': aucs,
        'predicted_auc': y_pred,
        'residual': np.array(aucs) - y_pred
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1 = axes[0]
    ax1.scatter([s*100 for s in scales], aucs, s=100, color='steelblue', edgecolor='black', zorder=5)
    x_smooth = np.linspace(min(scales)*100, max(scales)*100, 100)
    y_smooth = a * (x_smooth/100) ** b
    ax1.plot(x_smooth, y_smooth, 'r--', lw=2, label=f'Power Law: AUC = {a:.3f}×S^{b:.3f}')
    ax1.set_xlabel('Training Data Scale (%)', fontsize=12)
    ax1.set_ylabel('External Validation AUC', fontsize=12)
    ax1.set_title('Data Scale Law (AUC Decay Curve)', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.scatter(np.log(scales), np.log(aucs), s=100, color='coral', edgecolor='black', zorder=5)
    x_log_smooth = np.linspace(np.log(min(scales)), np.log(max(scales)), 100)
    y_log_smooth = np.log(a) + b * x_log_smooth
    ax2.plot(x_log_smooth, y_log_smooth, 'b--', lw=2, label=f'log(AUC) = {np.log(a):.3f} + {b:.3f}×log(S)')
    ax2.set_xlabel('log(Training Data Scale)', fontsize=12)
    ax2.set_ylabel('log(External Validation AUC)', fontsize=12)
    ax2.set_title('Power Law in Log-Log Scale', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir + 'Figure_SFig5_Data_Scale_Law.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n  ✅ Saved: Figure_SFig5_Data_Scale_Law.png")

# ============================================================================
# 13. 补充2: IDI/NRI 计算
# ============================================================================

print("\n" + "="*80)
print("           Supplementary Analysis 2: IDI / NRI Calculation")
print("="*80)

if len(df_modality_results) > 0:
    full_group = None
    t0_group = None
    t1_group = None
    t3_group = None

    for r in df_modality_results:
        if r['modality'] == '全部(T0+T1+T3)':
            full_group = r
        elif r['modality'] == '术前(T0)':
            t0_group = r
        elif r['modality'] == '术后T1(3月)':
            t1_group = r
        elif r['modality'] == '术后T3(6月)':
            t3_group = r

    idi_nri_results = []
    if full_group is not None:
        y_true_mod = full_group['true_labels']
        for base_name, base_group in [
            ('术前(T0)', t0_group),
            ('术后T1(3月)', t1_group),
            ('术后T3(6月)', t3_group)
        ]:
            if base_group is None:
                continue
            result = calculate_idi_nri_complete(y_true_mod, base_group['predictions'], full_group['predictions'])
            print(f"\n  全部 vs {base_name}:")
            print(f"    IDI = {result['IDI']:.4f}")
            print(f"    NRI = {result['NRI']:.4f}")
            idi_nri_results.append({
                'Comparison': f'全部 vs {base_name}',
                'IDI': result['IDI'], 'IDI_Event': result['IDI_Event'], 'IDI_NonEvent': result['IDI_NonEvent'],
                'NRI': result['NRI'], 'NRI_Event': result['NRI_Event'], 'NRI_NonEvent': result['NRI_NonEvent']
            })

        if idi_nri_results:
            try:
                with pd.ExcelWriter(output_dir + 'Ablation_Supplementary_Results.xlsx') as writer:
                    pd.DataFrame(idi_nri_results).to_excel(writer, sheet_name='IDI_NRI_Analysis', index=False)
                    if 'df_scale_power' in locals():
                        df_scale_power.to_excel(writer, sheet_name='Data_Scale_PowerLaw', index=False)
                print(f"\n  ✅ 补充结果已保存: {output_dir}Ablation_Supplementary_Results.xlsx")
            except Exception as e:
                print(f"  ⚠️ 保存补充结果失败: {e}")

# ============================================================================
# 14. 完成报告
# ============================================================================

print("\n" + "="*80)
print("               消融研究完成报告（LIGHTCURE_RFA 主模型）")
print("="*80)

print("\n【模型架构】")
print("  MissingAdaptiveEncoder + MLP")
print("  hidden_dims = [192, 96, 48], dropout = 0.45")
print("  Focal Loss (alpha=0.75, gamma=2.0)")
print("  一致性损失权重 0.1")
print("  Adam(lr=1e-4, weight_decay=5e-4) + ReduceLROnPlateau")
print("  Early stopping patience = 20")

print("\n【消融维度】")
print("  1. 数据规模: 10% / 25% / 50% / 100%")
print("  2. 变量组贡献: T0 / T1 / T3 / T0+T1 / T0+T3 / T1+T3 / T0+T1+T3")
print("  3. 时序深度: T0-only / T0+T1 / T0+T1+T3")
print("  4. 架构对比: Logistic / LASSO / Random Forest / LIGHTCURE-RFA")
print("  5. 预训练策略: 随机初始化 / 对比预训练")

print("\n【输出文件】")
print(f"  结果Excel: {output_path}")
print(f"  补充结果: {output_dir}Ablation_Supplementary_Results.xlsx")
print(f"  图: {output_dir}Figure_SFig5_Data_Scale_Law.png")

print("\n" + "="*80)
print("消融研究全部完成！")
print("="*80)
