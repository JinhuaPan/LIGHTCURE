# -*- coding: utf-8 -*-
"""
LIGHTCURE 特征筛选代码 v8.0（临床先验 + 数据驱动）
============================================================
两步筛选：
  Step 1: 术前模型（仅术前变量）→ V_preop
  Step 2: 术后动态监测模型（术前+全部术后变量合并）→ V_postop
  - CV选惩罚用AIC（不用C-index，避免tied survival times崩溃）
  - 共线性处理：收敛重试 + 退回ridge兜底
  - 核心变量强制保留
"""

import pandas as pd
import numpy as np
import gc
import os
import warnings
import sys
warnings.filterwarnings('ignore')

# Windows consoles may use a legacy code page that cannot render symbols in
# progress messages.  Keep the analysis unchanged while making the script
# robust for reproducible non-interactive runs.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from numpy.linalg import LinAlgError
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from lightcure_feature_config import (
    CLINICAL_CORE_PREOP_VARS,
    CLINICAL_CORE_POSTOP_T1M,
    CLINICAL_CORE_POSTOP_T3,
    CLINICAL_CORE_POSTOP_T6,
    CLINICAL_RATIONALE,
    build_manifest,
    ordered_union,
    save_feature_manifest,
)
from lightcure_paths import result_dir

# ============================================================================
# 0. 配置
# ============================================================================

_REPAIRED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Sensitivity_Complete_With_Derived_Repaired.xlsx")
_LEGACY_FILE = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Sensitivity_Complete_With_Derived.xlsx"
FILE_PATH = _REPAIRED_FILE if os.path.exists(_REPAIRED_FILE) else _LEGACY_FILE
SHEET_NAME = "Main_Imputed"
OUTPUT_DIR = str(result_dir("feature_selection")) + os.sep

MAX_MISSING_RATE    = 50.0
MIN_EFFECTIVE_RATIO = 0.5
UNIV_P_THRESHOLD    = 0.10
UNIV_P_BACKUP       = 0.15

MAX_PREOP_VARS      = 20
MAX_POSTOP_VARS     = 30

LASSO_L1_RATIO      = 1.0
N_FOLDS_PREOP       = 5
N_FOLDS_POSTOP      = 3
N_PEN_GRID          = 20
PEN_GRID_MIN        = 1e-2
PEN_GRID_MAX        = 1e1
MAX_LASSO_INPUT     = 50

RANDOM_SEED = 42

# ============================================================================
# 1. 变量池
# ============================================================================

baseline_preop_vars = [
    "Age", "Sex", "Risk_Factors", "Recurrence_or_Primary",
    "Ascites", "Etiology", "Portal_Hypertension",
    "Number_of_lesions", "Maximum_diameter",
    "Working_years", "subcapsular", "paravascular", "location"
]

lab_preop_vars = [
    "Preop_ALT", "Preop_AST", "Preop_Tbil", "Preop_Dbil", "Preop_Ibil",
    "Preop_Cr", "Preop_CEA", "Preop_CA_199", "Preop_CA_125",
    "Preop_D_Dimer", "PT", "Preop_INR", "Preop_Platelet_Count",
    "Preop_Albumin", "Preop_Ferritin", "Preop_WBC",
    "Preop_Neutrophil_Count", "Preop_Lymphocyte_Count",
    "Preop_Monocyte_Count", "Preop_RBC", "Preop_Hemoglobin",
    "Preop_Fibrinogen", "Preop_aPTT", "Preop_TT",
    "Preop_Total_Protein", "Preop_GGT", "Preop_AFP", "Preop_ALBI",
    "Hospital_Stay_Days"
]

mri_preop_vars = [
    "T2_Sig l_preop", "DWI_High_preop", "Restricted_Diffusion_preop",
    "Arterial_Enhancement_preop", "Enhancement_Pattern_preop",
    "Washout_preop", "Capsule_Enhancement_preop",
    "Margin_Ill_Defined_preop", "Shape_Irregular_preop",
    "Capsule_Intact_preop"
]

us_preop_vars = [
    "US_Echogenicity_Preop", "us_well_defined_margin_preop",
    "us_blood_flow_preop", "us_intact_capsule_preop",
    "us_gallbladder_invasion_preop", "us_gallbladder_mucosal_line_preop",
    "us_enlarged_lymph_nodes_preop", "CEUS_Pattern_preop",
    "Ultrasound_Echo_preop", "Ultrasound_BloodFlow_preop"
]

all_preop_vars = list(dict.fromkeys(
    baseline_preop_vars + lab_preop_vars + mri_preop_vars + us_preop_vars
))

core_preop_vars = list(CLINICAL_CORE_PREOP_VARS)
core_postop_vars = ordered_union(
    CLINICAL_CORE_POSTOP_T1M,
    CLINICAL_CORE_POSTOP_T3,
    CLINICAL_CORE_POSTOP_T6,
)

# 所有术后变量（全部时间点合并）
all_postop_vars_pool = [
    # POD1
    "POD1_ALT", "POD1_AST", "POD1_Tbil", "POD1_Dbil", "POD1_Ibil",
    "POD1_Cr", "POD1_D_Dimer", "POD1_INR", "POD1_Platelet_Count",
    "POD1_Albumin", "POD1_Total_Bilirubin", "POD1_WBC",
    "POD1_Neutrophil_Count", "POD1_Lymphocyte_Count",
    "POD1_Monocyte_Count", "POD1_RBC", "POD1_Hemoglobin",
    "POD1_Fibrinogen", "POD1_aPTT", "POD1_TT", "POD1_PT",
    "POD1_Total_Protein", "POD1_GGT",
    "POD1_US_Echogenicity", "POD1_US_Blood_Flow_Sig l",
    "POD1_CEUS_Pattern", "POD1_Ablation_Zone_Assessment",
    "POD1_Peripheral_Enhancement", "POD1_Gallbladder_Injury",
    "POD1_Adjacent_Organ_Injury", "POD1_Intraabdomil_Fluid",
    "POD1_Pleural_Effusion",
    # post1m
    "Complete_Ablation_post1m", "Margil_Enhancement_post1m",
    "Ablation_Zone_Trend_post1m", "New_Nodule_post1m",
    "New_Nodule_Count_post1m", "New_Nodule_Size_mm_post1m",
    "New_Nodule_Location_post1m", "New_Nodule_Enhancement_post1m",
    "PVTT_post1m", "Extrahepatic_Metastasis_post1m",
    "T2_Sig l_post1m", "DWI_High_post1m", "Restricted_Diffusion_post1m",
    "Arterial_Enhancement_post1m", "Enhancement_Pattern_post1m",
    "Washout_post1m", "Capsule_Enhancement_post1m",
    "Margin_Ill_Defined_post1m", "Shape_Irregular_post1m",
    "Capsule_Intact_post1m", "Ultrasound_Echo_post1m",
    "Ultrasound_BloodFlow_post1m", "CEUS_Pattern_post1m",
    "ALT_post1m", "AST_post1m", "Tbil_post1m", "Dbil _post1m",
    "Ibil_post1m", "Cr_post1m", "CEA_post1m", "CA_199_post1m",
    "CA_125_post1m", "D_Dimer_post1m", "INR_post1m",
    "Platelet_Count_post1m", "Albumin_post1m", "AFP_post1m",
    "Ferritin_post1m", "WBC_post1m", "Neutrophil_Count _post1m",
    "Lymphocyte_Count_post1m", "Monocyte_Count_post1m",
    "RBC_post1m", "Hemoglobin_post1m", "Fibrinogen_post1m",
    "aPTT_post1m", "TT_post1m", "PT _post1m",
    "Total_Protein_post1m", "GGT_post1m",
    # post3m
    "Complete_Ablation_post3m", "Margil_Enhancement_post3m",
    "Ablation_Zone_Trend_post3m", "New_Nodule_post3m",
    "New_Nodule_Count_post3m", "New_Nodule_Size_mm_post3m",
    "New_Nodule_Location_post3m", "New_Nodule_Enhancement_post3m",
    "PVTT_post3m", "Extrahepatic_Metastasis_post3m",
    "T2_Sig l_post3m", "DWI_High_post3m", "Restricted_Diffusion_post3m",
    "Arterial_Enhancement_post3m", "Enhancement_Pattern_post3m",
    "Washout_post3m", "Capsule_Enhancement_post3m",
    "Margin_Ill_Defined_post3m", "Shape_Irregular_post3m",
    "Capsule_Intact_post3m", "Ultrasound_Echo_post3m",
    "Ultrasound_BloodFlow_post3m", "CEUS_Pattern_post3m",
    "ALT_post3m", "AST_post3m", "Tbil_post3m", "Dbil _post3m",
    "Ibil_post3m", "Cr_post3m", "CEA_post3m", "CA_199_post3m",
    "CA_125_post3m", "D_Dimer_post3m", "INR_post3m",
    "Platelet_Count_post3m", "Albumin_post3m", "AFP_post3m",
    "Ferritin_post3m", "WBC_post3m", "Neutrophil_Count _post3m",
    "Lymphocyte_Count_post3m", "Monocyte_Count_post3m",
    "RBC_post3m", "Hemoglobin_post3m", "Fibrinogen_post3m",
    "aPTT_post3m", "TT_post3m", "PT _post3m",
    "Total_Protein_post3m", "GGT_post3m",
    # post6m
    "Complete_Ablation_post6m", "Margil_Enhancement_post6m",
    "Ablation_Zone_Trend_post6m", "New_Nodule_post6m",
    "New_Nodule_Count_post6m", "New_Nodule_Size_mm_post6m",
    "New_Nodule_Location_post6m", "New_Nodule_Enhancement_post6m",
    "PVTT_post6m", "Extrahepatic_Metastasis_post6m",
    "T2_Sig l_post6m", "DWI_High_post6m", "Restricted_Diffusion_post6m",
    "Arterial_Enhancement_post6m", "Enhancement_Pattern_post6m",
    "Washout_post6m", "Capsule_Enhancement_post6m",
    "Margin_Ill_Defined_post6m", "Shape_Irregular_post6m",
    "Capsule_Intact_post6m", "Ultrasound_Echo_post6m",
    "Ultrasound_BloodFlow_post6m", "CEUS_Pattern_post6m",
    "POD6M_ALT", "POD6M_AST", "POD6M_Tbil", "POD6M_Dbil",
    "POD6M_Ibil", "POD6M_Cr", "POD6M_CEA", "POD6M_CA_199",
    "POD6M_CA_125", "POD6M_D_Dimer", "POD6M_INR",
    "POD6M_Platelet_Count", "POD6M_Albumin", "POD6M_Total_Bilirubin",
    "POD6M_AFP", "POD6M_Ferritin", "POD6M_WBC",
    "POD6M_Neutrophil_Count", "POD6M_Lymphocyte_Count",
    "POD6M_Monocyte_Count", "POD6M_RBC", "POD6M_Hemoglobin",
    "POD6M_Fibrinogen", "POD6M_aPTT", "POD6M_TT", "POD6M_PT",
    "POD6M_Total_Protein", "POD6M_GGT"
]

print("=" * 80)
print("  LIGHTCURE 特征筛选 v7.0 (最终版 - 两步筛选)")
print("=" * 80)
print(f"  术前变量池: {len(all_preop_vars)} | 核心: {len(core_preop_vars)} | 术后变量池: {len(all_postop_vars_pool)}")
print(f"  L1={LASSO_L1_RATIO} | CV选惩罚用AIC")
print(f"  上限: 术前{MAX_PREOP_VARS} / 术后监测{MAX_POSTOP_VARS}")

# ============================================================================
# 2. 数据加载
# ============================================================================

print("\n" + "=" * 80)
print("  步骤1: 数据加载")
print("=" * 80)

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
print(f"  行数: {len(df)} | 列数: {len(df.columns)}")

def find_column(df, patterns, exclude_patterns=None):
    for col in df.columns:
        cu = col.upper().replace(" ", "").replace("_", "")
        if all(p.upper().replace(" ", "").replace("_", "") in cu for p in patterns):
            if exclude_patterns and any(e.upper().replace(" ", "").replace("_", "") in cu for e in exclude_patterns):
                continue
            return col
    return None

ltp_status_col = find_column(df, ["LTP", "status"]) or find_column(df, ["LTP"])
ltp_time_col   = find_column(df, ["LTP", "time"]) or find_column(df, ["LTP", "month"])
print(f"  LTP_status: {ltp_status_col} | LTP_time: {ltp_time_col}")

if ltp_status_col is None or ltp_time_col is None:
    raise ValueError("未找到 LTP 状态列或 LTP 时间列，不能进行特征筛选。")

# 特征筛选必须限制在开发队列。原实现使用全部中心及 IRE 队列筛选特征，
# 随后又把这些患者当作外部/迁移验证，会把验证集结局信息泄漏到模型设计中。
center_col = find_column(df, ["Center"])
treatment_col = find_column(df, ["Treatment"])
if center_col is None or treatment_col is None:
    raise ValueError("未找到 Center/Treatment 列，无法隔离开发队列。")

center_text = df[center_col].astype(str)
treatment_text = df[treatment_col].astype(str)
development_mask = (
    center_text.str.contains(r"浙一|中心A|Zheyi", case=False, na=False, regex=True)
    & treatment_text.str.contains(r"RFA|射频", case=False, na=False, regex=True)
)
if int(development_mask.sum()) < 100:
    raise ValueError(
        f"识别到的开发队列仅 {int(development_mask.sum())} 例；请核对中心和治疗编码。"
    )
df = df.loc[development_mask].copy()
print(f"  特征筛选开发队列（主要中心 + RFA）: {len(df)} 例")

df['LTP_status'] = pd.to_numeric(df[ltp_status_col], errors='coerce')
df['LTP_time']   = pd.to_numeric(df[ltp_time_col], errors='coerce')

m = (df['LTP_status'] == 1) & (df['LTP_time'] <= 0)
df.loc[m, 'LTP_time'] = 0.1

fuc = (find_column(df, ["verified", "follow", "months"])
       or find_column(df, ["follow", "months"])
       or find_column(df, ["duration", "follow"]))
if fuc and fuc in df.columns:
    df[fuc] = pd.to_numeric(df[fuc], errors='coerce')
    m2 = (df['LTP_status'] == 0) & ((df['LTP_time'] <= 0) | df['LTP_time'].isna())
    df.loc[m2, 'LTP_time'] = df.loc[m2, fuc]

df['LTP_time'] = df['LTP_time'].fillna(12).clip(lower=0.1)
df = df.dropna(subset=['LTP_status'])
df['LTP_status'] = df['LTP_status'].astype(int)

N = len(df)
print(f"  有效病例: {N} | LTP事件: {df['LTP_status'].sum()} | 事件率: {df['LTP_status'].mean()*100:.2f}%")

duration = df['LTP_time'].reset_index(drop=True)
event    = df['LTP_status'].reset_index(drop=True)
df = df.reset_index(drop=True)

gc.collect()

# ============================================================================
# 3. 缺失率筛选
# ============================================================================

print("\n" + "=" * 80)
print("  步骤2: 缺失率筛选")
print("=" * 80)

def calc_missing(df, var_list, cat=""):
    rows = []
    for v in var_list:
        if v not in df.columns:
            continue
        rows.append({'Variable': v, 'Missing_Rate': df[v].isna().mean()*100, 'Category': cat})
    return pd.DataFrame(rows)

missing_preop_df  = calc_missing(df, all_preop_vars, "Preop")
missing_postop_df = calc_missing(df, all_postop_vars_pool, "Postop")
missing_postop_idx = missing_postop_df.set_index('Variable')

preop_available = [v for v in all_preop_vars
                   if v in df.columns
                   and v in set(missing_preop_df['Variable'])
                   and missing_preop_df.loc[missing_preop_df['Variable'] == v, 'Missing_Rate'].values[0] <= MAX_MISSING_RATE]

postop_available = [v for v in all_postop_vars_pool
                    if v in df.columns
                    and v in missing_postop_idx.index
                    and missing_postop_idx.loc[v, 'Missing_Rate'] <= MAX_MISSING_RATE]

print(f"  术前可用(缺失率≤{MAX_MISSING_RATE}%): {len(preop_available)} 个")
print(f"  术后可用(缺失率≤{MAX_MISSING_RATE}%): {len(postop_available)} 个")

# ============================================================================
# 4. 工具函数
# ============================================================================

def encode_numeric(frame):
    out = frame.copy()
    for c in out.columns:
        if out[c].dtype == 'object' or str(out[c].dtype).startswith('category'):
            out[c] = pd.Categorical(out[c]).codes
    return out.apply(pd.to_numeric, errors='coerce')

def build_matrix(var_list):
    sub = encode_numeric(df[var_list])
    sub = sub.fillna(sub.median())
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(sub), columns=var_list, index=df.index)
    return X

def univ_cox(var_list):
    """单变量Cox，返回按P值排序的DataFrame"""
    res = []
    for v in var_list:
        try:
            t = df[['LTP_time', 'LTP_status', v]].copy()
            if t[v].dtype == 'object' or str(t[v].dtype).startswith('category'):
                t[v] = pd.Categorical(t[v]).codes
            t = t.dropna()
            if len(t) < MIN_EFFECTIVE_RATIO * N or t[v].nunique() < 2:
                continue
            cph = CoxPHFitter(penalizer=0.001)
            cph.fit(t, duration_col='LTP_time', event_col='LTP_status', formula=v)
            s = cph.summary
            res.append({'Variable': v,
                        'HR': s.loc[v, 'exp(coef)'],
                        'HR_CI_Lower': s.loc[v, 'exp(coef) lower 95%'],
                        'HR_CI_Upper': s.loc[v, 'exp(coef) upper 95%'],
                        'P_value': float(s.loc[v, 'p'])})
        except Exception:
            pass
    out = pd.DataFrame(res).sort_values('P_value')
    if len(out):
        out['NegLog10P'] = -np.log10(out['P_value'].clip(lower=1e-300))
    return out

def cv_aic(X, penalizer, n_splits, l1_ratio=LASSO_L1_RATIO):
    """K折CV，返回验证折 AIC-like loss 的均值和标准误。"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    aics = []
    for tr, te in kf.split(X):
        Xtr = X.iloc[tr]
        Xte = X.iloc[te]
        dtr = duration.iloc[tr]
        etr = event.iloc[tr]
        dte = duration.iloc[te]
        ete = event.iloc[te]
        try:
            trdf = Xtr.copy(); trdf['_t'] = dtr.values; trdf['_e'] = etr.values
            cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
            cph.fit(trdf, duration_col='_t', event_col='_e')
            nz = np.sum(np.abs(cph.params_) > 1e-8)
            tedf = Xte.copy(); tedf['_t'] = dte.values; tedf['_e'] = ete.values
            # lifelines 返回验证集“平均”部分对数似然，因此复杂度惩罚也按
            # 验证折样本量归一化。原实现只计算训练折似然，te 从未参与评分。
            val_log_likelihood = cph.score(tedf, scoring_method='log_likelihood')
            aic = -2 * val_log_likelihood + 2 * nz / max(len(te), 1)
            aics.append(aic)
        except Exception:
            aics.append(np.nan)
        finally:
            del Xtr, Xte, trdf
            gc.collect()
    arr = np.array(aics, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    return float(arr.mean()), float(arr.std() / np.sqrt(len(arr)))

def lasso_select(var_list, n_splits, label=""):
    """
    L1惩罚 + 1-SE规则选惩罚系数（基于AIC）
    共线性处理 + 收敛重试 + ridge兜底
    """
    X = build_matrix(var_list)
    pens = np.logspace(np.log10(PEN_GRID_MIN), np.log10(PEN_GRID_MAX), N_PEN_GRID)

    means, ses = [], []
    for p in pens:
        m_, s_ = cv_aic(X, p, n_splits)
        means.append(m_); ses.append(s_)
        gc.collect()

    means = np.array(means); ses = np.array(ses)

    valid = ~np.isnan(means)
    if valid.sum() == 0:
        print(f"    [{label}] CV全部失败，退回ridge")
        fulldf = X.copy(); fulldf['_t'] = duration.values; fulldf['_e'] = event.values
        cph = CoxPHFitter(penalizer=0.01, l1_ratio=0.0)
        cph.fit(fulldf, duration_col='_t', event_col='_e')
        coefs = cph.params_.reindex(var_list).dropna()
        nz = coefs[np.abs(coefs) > 1e-6]
        return list(nz.index), pd.DataFrame(), 0.01, nz

    best_i = int(np.nanargmin(means))
    best_m = means[best_i]; best_se = ses[best_i] if not np.isnan(ses[best_i]) else 0.0
    thresh = best_m + best_se

    cand = np.where(valid & (means <= thresh))[0]
    sel_i = int(cand.max()) if len(cand) else best_i
    pen_1se = pens[sel_i]

    # ---- 最终拟合：加重试 ----
    fulldf = X.copy(); fulldf['_t'] = duration.values; fulldf['_e'] = event.values
    
    fit_ok = False
    for retry_pen in [pen_1se, pen_1se * 2, pen_1se * 5, 0.1, 1.0]:
        try:
            cph = CoxPHFitter(penalizer=retry_pen, l1_ratio=LASSO_L1_RATIO)
            cph.fit(fulldf, duration_col='_t', event_col='_e')
            fit_ok = True
            break
        except (ConvergenceError, LinAlgError, Exception):
            continue
    
    # L1 全失败 → ridge
    if not fit_ok:
        try:
            cph = CoxPHFitter(penalizer=0.01, l1_ratio=0.0)
            cph.fit(fulldf, duration_col='_t', event_col='_e')
            fit_ok = True
        except Exception:
            pass
    
    if not fit_ok:
        print(f"    [{label}] 全部拟合失败，退回单变量top")
        detail = pd.DataFrame({'penalizer': pens, 'cv_aic': means, 'se': ses})
        return var_list[:MAX_LASSO_INPUT], detail, pen_1se, None
    
    coefs = cph.params_.reindex(var_list).dropna()
    nz = coefs[np.abs(coefs) > 1e-6]
    
    # L1 选出 0 个 → ridge 补
    if len(nz) == 0:
        cph2 = CoxPHFitter(penalizer=0.01, l1_ratio=0.0)
        cph2.fit(fulldf, duration_col='_t', event_col='_e')
        coefs = cph2.params_.reindex(var_list).dropna()
        nz = coefs[np.abs(coefs) > 1e-6]

    detail = pd.DataFrame({'penalizer': pens, 'cv_aic': means, 'se': ses})
    print(f"    [{label}] 最优pen={pens[best_i]:.4g} (AIC={best_m:.1f}) → "
          f"1-SE pen={pen_1se:.4g} 非零系数={len(nz)}")
    del X, fulldf, cph
    gc.collect()
    return list(nz.index), detail, pen_1se, nz

def apply_cap(selected, coefs, core_list, cap):
    """无条件保留临床核心，其余按 |coef| 排序填充至总变量上限。

    旧实现只从 ``coefs.index`` 中寻找核心变量，因此被 LASSO 压成零的
    Age/Sex/AFP 等变量会在此处再次被删除。这里先按预设顺序放入所有已经
    追加到 ``selected`` 的核心变量，再用数据驱动变量填满剩余名额。
    """
    selected = ordered_union(selected)
    core_keep = [v for v in core_list if v in selected]
    ranked = [] if coefs is None else list(
        coefs.abs().sort_values(ascending=False).index
    )
    non_core = [v for v in ranked if v in selected and v not in core_keep]
    non_core = ordered_union(
        non_core,
        [v for v in selected if v not in core_keep],
    )
    if len(core_keep) > cap:
        raise ValueError(f"临床核心变量数 {len(core_keep)} 超过总上限 {cap}")
    return core_keep + non_core[: cap - len(core_keep)]


def make_selection_figure(output_prefix):
    """输出投稿级特征筛选四联图；所有数值均来自本次真实筛选。"""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7.5,
        'axes.linewidth': 0.7,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    blue, red, grey = '#00468B', '#ED0000', '#B8B8B8'
    fig, axes = plt.subplots(2, 2, figsize=(7.48, 7.2), constrained_layout=True)

    # A: 术前最终变量的 LASSO 绝对系数与来源。
    ax = axes[0, 0]
    coef_map = {} if coefs_preop is None else coefs_preop.to_dict()
    plot_vars = sorted(
        V_preop_final,
        key=lambda v: abs(float(coef_map.get(v, 0.0))),
    )
    values = [abs(float(coef_map.get(v, 0.0))) for v in plot_vars]
    colors = [red if v in core_preop_vars else blue for v in plot_vars]
    ax.barh(range(len(plot_vars)), values, color=colors, edgecolor='none')
    ax.set_yticks(range(len(plot_vars)))
    ax.set_yticklabels(plot_vars, fontsize=6.3)
    ax.set_xlabel('|LASSO coefficient| (0 = forced core)')
    ax.set_title('A  Clinical core and data-driven increments', loc='left', weight='bold')

    # B/C: 惩罚参数选择曲线。
    for ax, detail, chosen, letter, title in [
        (axes[0, 1], detail_preop, pen_preop, 'B', 'Preoperative CV selection'),
        (axes[1, 0], detail_postop, pen_postop, 'C', 'Dynamic CV selection'),
    ]:
        if detail is not None and len(detail):
            xx = detail['penalizer'].to_numpy(float)
            yy = detail['cv_aic'].to_numpy(float)
            ee = detail['se'].to_numpy(float)
            ax.plot(xx, yy, color=blue, marker='o', ms=3)
            ax.fill_between(xx, yy-ee, yy+ee, color=blue, alpha=0.15, linewidth=0)
            ax.axvline(chosen, color=red, ls='--', lw=1.2, label='1-SE penalty')
            ax.set_xscale('log')
            ax.legend(frameon=False, fontsize=6.5)
        ax.set_xlabel('L1 penalty')
        ax.set_ylabel('Held-out partial AIC')
        ax.set_title(f'{letter}  {title}', loc='left', weight='bold')

    # D: 变量来源/模型归属矩阵。
    ax = axes[1, 1]
    rows = ordered_union(V_preop_final, V_postop_final)
    mat = np.zeros((len(rows), 2), dtype=int)
    for i, var in enumerate(rows):
        if var in V_preop_final:
            mat[i, 0] = 2 if var in core_preop_vars else 1
        if var in V_postop_final:
            mat[i, 1] = 2 if var in core_dynamic_available else 1
    ax.imshow(mat, aspect='auto', interpolation='nearest',
              cmap=ListedColormap(['#F2F2F2', blue, red]), vmin=0, vmax=2)
    ax.set_xticks([0, 1], ['Preoperative', 'Dynamic'])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=5.4)
    ax.set_title('D  Feature provenance across models', loc='left', weight='bold')
    ax.text(0.0, -0.13, 'Blue: data-driven   Red: prespecified clinical core',
            transform=ax.transAxes, fontsize=6.3)

    for ax in axes.ravel():
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{output_prefix}.{ext}', dpi=600 if ext == 'png' else None,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)


def make_legacy_selection_figures(output_dir):
    """Recreate the three original figures using this run's actual results."""
    blue, orange, red, grey = '#2E86A7', '#D96A2B', '#ED0000', '#B7BEC5'

    def _selected_effects(univ, selected):
        out = univ[univ['Variable'].isin(selected)].copy()
        missing = [v for v in selected if v not in set(out['Variable'])]
        if missing:
            out = pd.concat([out, pd.DataFrame({
                'Variable': missing, 'HR': np.nan, 'P_value': np.nan,
                'NegLog10P': np.nan,
            })], ignore_index=True)
        out['abs_log_hr'] = np.abs(np.log(np.clip(pd.to_numeric(out['HR'], errors='coerce'), 1e-9, None)))
        return out.sort_values('abs_log_hr', na_position='first').reset_index(drop=True)

    pre = _selected_effects(univ_preop_df, V_preop_final)
    post_only = [v for v in V_postop_final if v not in V_preop_final]
    post = _selected_effects(univ_postop_df, post_only)
    fig = plt.figure(figsize=(15.2, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 0.9])
    for ax, data, color, title, letter in [
        (fig.add_subplot(gs[0, 0]), pre, blue, 'Preoperative model', 'A'),
        (fig.add_subplot(gs[0, 1]), post, orange, 'Postoperative increments', 'B'),
    ]:
        y = np.arange(len(data))
        hr = pd.to_numeric(data['HR'], errors='coerce').to_numpy(float)
        lo = pd.to_numeric(data.get('HR_CI_Lower', np.nan), errors='coerce').to_numpy(float)
        hi = pd.to_numeric(data.get('HR_CI_Upper', np.nan), errors='coerce').to_numpy(float)
        finite = np.isfinite(hr) & (hr > 0)
        if np.any(finite):
            xerr = None
            if np.size(lo) == len(hr) and np.any(np.isfinite(lo) & np.isfinite(hi)):
                xerr = [np.maximum(hr[finite] - lo[finite], 0),
                        np.maximum(hi[finite] - hr[finite], 0)]
            ax.errorbar(hr[finite], y[finite], xerr=xerr, fmt='o', color=color,
                        ecolor=color, capsize=2, ms=5)
        forced = ~finite
        if np.any(forced):
            ax.scatter(np.ones(np.sum(forced)), y[forced], marker='D', s=26,
                       facecolor='white', edgecolor=red, label='Forced clinical core')
        ax.axvline(1, color='#777777', ls='--', lw=1)
        ax.set_xscale('log')
        ax.set_yticks(y, data['Variable'], fontsize=6.3)
        ax.set_xlabel('Univariable hazard ratio (95% CI)')
        ax.set_title(f'{letter}  {title} (n={len(data)})', loc='left', weight='bold')
        ax.grid(axis='x', alpha=.18)
    ax = fig.add_subplot(gs[0, 2])
    rows = ordered_union(V_preop_final, post_only)
    availability = np.zeros((len(rows), 4), dtype=float)
    for i, var in enumerate(rows):
        if var in V_preop_final:
            availability[i, :] = 1
        elif '1m' in var or 'POD1' in var:
            availability[i, 1:] = 2
        elif '3m' in var:
            availability[i, 2:] = 2
        else:
            availability[i, 3:] = 2
    ax.imshow(availability, aspect='auto', cmap=ListedColormap(['#F2F2F2', blue, orange]), vmin=0, vmax=2)
    ax.set_xticks(range(4), ['T0', '1 month', '3 months', '6 months'])
    ax.set_yticks(range(len(rows)), rows, fontsize=5.7)
    ax.set_title('C  Temporal availability', loc='left', weight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(output_dir, f'Figure1_Univariable_and_Temporal.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)
    for ax, detail, chosen, color, title in [
        (axes[0], detail_preop, pen_preop, blue, 'Preoperative LASSO-Cox'),
        (axes[1], detail_postop, pen_postop, orange, 'Postoperative LASSO-Cox'),
    ]:
        x = detail['penalizer'].to_numpy(float)
        y = detail['cv_aic'].to_numpy(float)
        se = detail['se'].to_numpy(float)
        ax.errorbar(x, y, yerr=se, marker='o', ms=3, color=color, capsize=2)
        ax.axvline(chosen, color='#333333', ls='--', label=f'1-SE = {chosen:.4g}')
        ax.set_xscale('log'); ax.set_xlabel('Penalty (lambda)'); ax.set_ylabel('Held-out partial AIC')
        ax.set_title(title, loc='left', weight='bold'); ax.legend(frameon=False)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(output_dir, f'Figure2_LASSO_AIC.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), constrained_layout=True)
    counts = [len(preop_available), len(univ_preop_sel), len(V_preop_data_driven), len(V_preop_final)]
    labels = ['Eligible candidates', 'Univariable P<0.10', 'LASSO non-zero', 'Final union']
    axes[0].barh(np.arange(4), counts, color=[grey, '#8EC5D8', blue, red])
    axes[0].set_yticks(np.arange(4), labels); axes[0].invert_yaxis()
    for i, n in enumerate(counts): axes[0].text(n, i, f'  n={n}', va='center')
    axes[0].set_title('A  Candidate-to-model flow', loc='left', weight='bold')
    provenance = [
        len([v for v in V_preop_final if v in core_preop_vars]),
        len([v for v in V_preop_final if v not in core_preop_vars]),
    ]
    axes[1].bar(['Prespecified\nclinical core', 'Data-driven\nincrements'], provenance,
                color=[red, blue])
    axes[1].set_ylabel('Number of retained variables')
    axes[1].set_title('B  Evidence provenance', loc='left', weight='bold')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(output_dir, f'Figure3_Selection_Flow.{ext}'),
                    dpi=600 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ============================================================================
# 5. STEP 1: 术前模型筛选（仅术前变量）
# ============================================================================

print("\n" + "=" * 80)
print("  STEP 1: 术前模型筛选（仅术前变量）")
print("=" * 80)

print(f"\n  --- 单变量 Cox (P<{UNIV_P_THRESHOLD}) ---")
univ_preop_df = univ_cox(preop_available)
univ_preop_sel = univ_preop_df[univ_preop_df['P_value'] < UNIV_P_THRESHOLD].copy()
if len(univ_preop_sel) < 5:
    univ_preop_sel = univ_preop_df[univ_preop_df['P_value'] < UNIV_P_BACKUP].copy()
print(f"  选中: {len(univ_preop_sel)} 个")

lasso_input_preop = list(univ_preop_sel['Variable'])
if len(lasso_input_preop) > MAX_LASSO_INPUT:
    lasso_input_preop = list(univ_preop_sel.sort_values('NegLog10P', ascending=False)['Variable'])[:MAX_LASSO_INPUT]
    print(f"  截断至 -log10(p) 前 {MAX_LASSO_INPUT} 个进 LASSO")

print(f"\n  --- LASSO-Cox (L1, AIC选惩罚, {N_FOLDS_PREOP}折) ---")
sel_preop, detail_preop, pen_preop, coefs_preop = lasso_select(
    lasso_input_preop, N_FOLDS_PREOP, "Preop")

V_preop_data_driven = list(sel_preop)

# 核心变量强制保留
for cv in core_preop_vars:
    if cv in preop_available and cv not in sel_preop:
        sel_preop.append(cv)

sel_preop = apply_cap(sel_preop, coefs_preop, core_preop_vars, MAX_PREOP_VARS)

print(f"\n  ✅ 术前模型最终变量 ({len(sel_preop)} 个):")
for i, v in enumerate(sel_preop, 1):
    tag = " [核心]" if v in core_preop_vars else ""
    cv_ = coefs_preop.get(v, np.nan) if coefs_preop is not None else np.nan
    cs = f"coef={cv_:+.3f}" if not np.isnan(cv_) else "coef=强制"
    print(f"   {i:2d}. {v:<42s} {cs}{tag}")

V_preop_final = sel_preop

# ============================================================================
# 6. STEP 2: 术后动态监测模型筛选（术前+全部术后变量合并）
# ============================================================================

print("\n" + "=" * 80)
print("  STEP 2: 术后动态监测模型筛选（术前 + 全部术后变量合并）")
print("=" * 80)

# 合并候选池：术前可用 + 全部术后可用
cand_postop = list(dict.fromkeys(preop_available + postop_available))
print(f"  候选池: 术前{len(preop_available)} + 术后{len(postop_available)} = {len(cand_postop)}")

# 单变量粗筛
print(f"\n  --- 单变量 Cox (P<{UNIV_P_THRESHOLD}) ---")
univ_postop_df = univ_cox(cand_postop)
univ_postop_sel = univ_postop_df[univ_postop_df['P_value'] < UNIV_P_THRESHOLD].copy()
if len(univ_postop_sel) < 5:
    univ_postop_sel = univ_postop_df[univ_postop_df['P_value'] < UNIV_P_BACKUP].copy()

n_pre_u  = int(univ_postop_sel['Variable'].isin(preop_available).sum())
n_post_u = int(univ_postop_sel['Variable'].isin(postop_available).sum())
print(f"  单变量选中: {len(univ_postop_sel)} 个 (术前{n_pre_u} / 术后{n_post_u})")

# 截断进 LASSO
lasso_input_postop = list(univ_postop_sel['Variable'])
if len(lasso_input_postop) > MAX_LASSO_INPUT:
    lasso_input_postop = list(univ_postop_sel.sort_values('NegLog10P', ascending=False)['Variable'])[:MAX_LASSO_INPUT]
    print(f"  截断至 -log10(p) 前 {MAX_LASSO_INPUT} 个进 LASSO")

print(f"\n  --- LASSO-Cox (L1, AIC选惩罚, {N_FOLDS_POSTOP}折) ---")
sel_postop, detail_postop, pen_postop, coefs_postop = lasso_select(
    lasso_input_postop, N_FOLDS_POSTOP, "Postop_Dynamic")

V_postop_data_driven = list(sel_postop)

# 核心术前变量与术后疗效/AFP动态变量均强制保留
core_dynamic_available = ordered_union(
    [v for v in core_preop_vars if v in preop_available],
    [v for v in core_postop_vars if v in postop_available],
)
for cv in core_dynamic_available:
    if cv not in sel_postop:
        sel_postop.append(cv)

sel_postop = apply_cap(
    sel_postop, coefs_postop, core_dynamic_available, MAX_POSTOP_VARS
)

# 分类统计
pre_in_final  = [v for v in sel_postop if v in preop_available]
post_in_final = [v for v in sel_postop if v in postop_available]

print(f"\n  ✅ 术后动态监测模型最终变量 ({len(sel_postop)} 个):")
print(f"     术前变量: {len(pre_in_final)} 个")
print(f"     术后变量: {len(post_in_final)} 个")
print()
for i, v in enumerate(sel_postop, 1):
    if v in postop_available:
        tag = " [术后]"
    elif v in core_preop_vars:
        tag = " [核心-术前]"
    else:
        tag = " [术前]"
    cv_ = coefs_postop.get(v, np.nan) if coefs_postop is not None else np.nan
    cs = f"coef={cv_:+.3f}" if not np.isnan(cv_) else "coef=强制"
    print(f"   {i:2d}. {v:<42s} {cs}{tag}")

V_postop_final = sel_postop

# ============================================================================
# 7. 多变量 Cox 验证
# ============================================================================

print("\n" + "=" * 80)
print("  步骤7: 多变量 Cox 验证")
print("=" * 80)

multiv_results = {}
for model_name, var_list in [("术前模型", V_preop_final), ("术后动态监测模型", V_postop_final)]:
    print(f"\n  --- {model_name} ({len(var_list)} 个变量) ---")
    if len(var_list) < 2:
        print("  变量不足2个，跳过")
        continue
    try:
        cox_df = encode_numeric(df[var_list].copy())
        cox_df['_t'] = duration.values
        cox_df['_e'] = event.values
        cox_df = cox_df.dropna()
        print(f"  有效样本: {len(cox_df)}/{N}")

        cph = CoxPHFitter(penalizer=0.001)
        cph.fit(cox_df, duration_col='_t', event_col='_e')
        sm = cph.summary[['exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%', 'p']].sort_values('p')
        multiv_results[model_name] = sm.reset_index().rename(columns={
            'covariate': 'Variable',
            'exp(coef)': 'HR',
            'exp(coef) lower 95%': 'HR_CI_Lower',
            'exp(coef) upper 95%': 'HR_CI_Upper',
            'p': 'P_value',
        })
        multiv_results[model_name]['Effective_N'] = len(cox_df)
        multiv_results[model_name]['C_index'] = cph.concordance_index_

        print(f"\n  {'变量':<42s} {'HR':>8s} {'95%CI低':>9s} {'95%CI高':>9s} {'P':>9s}")
        print("  " + "-" * 79)
        for v in sm.index:
            print(f"  {v[:42]:<42s} {sm.loc[v,'exp(coef)']:8.3f} "
                  f"{sm.loc[v,'exp(coef) lower 95%']:9.3f} "
                  f"{sm.loc[v,'exp(coef) upper 95%']:9.3f} {sm.loc[v,'p']:9.4f}")

        print(f"\n  表观 C-index : {cph.concordance_index_:.4f}")
    except Exception as e:
        print(f"  失败: {e}")

# ============================================================================
# 8. 保存
# ============================================================================

print("\n" + "=" * 80)
print("  步骤8: 保存结果")
print("=" * 80)

out = OUTPUT_DIR + "Feature_Selection_v8_ClinicalPlusDD.xlsx"
try:
    with pd.ExcelWriter(out, engine='openpyxl') as w:
        pd.DataFrame({
            'Variable': [v for v in core_preop_vars if v in preop_available],
            'Rationale': [CLINICAL_RATIONALE.get(v, '') for v in core_preop_vars
                          if v in preop_available],
        }).to_excel(w, sheet_name='Clinical_Core_Preop', index=False)
        pd.DataFrame({
            'Variable': [v for v in core_postop_vars if v in postop_available],
            'Rationale': [CLINICAL_RATIONALE.get(v, '') for v in core_postop_vars
                          if v in postop_available],
        }).to_excel(w, sheet_name='Clinical_Core_Postop', index=False)
        pd.DataFrame({'Variable': V_preop_data_driven}).to_excel(
            w, sheet_name='DataDriven_Preop', index=False)
        pd.DataFrame({'Variable': V_postop_data_driven}).to_excel(
            w, sheet_name='DataDriven_Postop', index=False)
        pd.DataFrame({'Variable': V_preop_final}).to_excel(w, sheet_name='V_Preop_Final', index=False)
        pd.DataFrame({'Variable': V_postop_final}).to_excel(w, sheet_name='V_Postop_Dynamic', index=False)
        missing_all = pd.concat([missing_preop_df, missing_postop_df], ignore_index=True)
        missing_all.to_excel(w, sheet_name='Missing_Rate', index=False)
        univ_preop_df.to_excel(w, sheet_name='Univ_Cox_Preop', index=False)
        univ_postop_df.to_excel(w, sheet_name='Univ_Cox_Postop', index=False)
        if len(detail_preop):
            detail_preop.to_excel(w, sheet_name='LASSO_CV_Preop', index=False)
        if len(detail_postop):
            detail_postop.to_excel(w, sheet_name='LASSO_CV_Postop', index=False)
        if '术前模型' in multiv_results:
            multiv_results['术前模型'].to_excel(w, sheet_name='Cox_Multiv_Preop', index=False)
        if '术后动态监测模型' in multiv_results:
            multiv_results['术后动态监测模型'].to_excel(w, sheet_name='Cox_Multiv_Postop', index=False)
        rows = [
            ('总样本数', N), ('LTP事件数', int(event.sum())),
            ('LTP事件率(%)', round(event.mean()*100, 2)),
            ('术前候选变量数', len(preop_available)),
            ('术后候选变量数', len(postop_available)),
            ('术前最终变量数', len(V_preop_final)),
            ('术后动态最终变量数', len(V_postop_final)),
            ('单变量阈值', UNIV_P_THRESHOLD),
            ('LASSO_L1', LASSO_L1_RATIO),
            ('术前LASSO_惩罚(1SE)', round(float(pen_preop), 5) if pen_preop else 'NA'),
            ('术后LASSO_惩罚(1SE)', round(float(pen_postop), 5) if pen_postop else 'NA'),
        ]
        pd.DataFrame(rows, columns=['Parameter', 'Value']).to_excel(w, sheet_name='Summary', index=False)
    print(f"  ✅ 保存: {out}")

    manifest = build_manifest(
        data_driven_preop=V_preop_data_driven,
        final_preop=V_preop_final,
        data_driven_postop=V_postop_data_driven,
        final_postop=V_postop_final,
        metadata={
            'development_sample_size': int(N),
            'development_event_count': int(event.sum()),
            'preop_total_cap': int(MAX_PREOP_VARS),
            'postop_total_cap': int(MAX_POSTOP_VARS),
            'selection_script': os.path.basename(__file__),
        },
    )
    manifest_paths = [save_feature_manifest(manifest, OUTPUT_DIR)]
    if '__file__' in globals():
        manifest_paths.append(
            save_feature_manifest(manifest, os.path.dirname(os.path.abspath(__file__)))
        )
    print("  ✅ 特征清单: " + " | ".join(str(p) for p in manifest_paths))
    figure_prefix = os.path.join(OUTPUT_DIR, 'Figure_FeatureSelection_4Panel')
    make_selection_figure(figure_prefix)
    print(f"  ✅ 投稿级四联图: {figure_prefix}.png / .pdf")
    make_legacy_selection_figures(OUTPUT_DIR)
    print("  ✅ 原始三套图已恢复: Figure1 / Figure2 / Figure3 (PNG + PDF)")
except Exception as e:
    print(f"  ❌ 保存失败: {e}")

print("\n" + "=" * 80)
print("  完成！")
print("=" * 80)
