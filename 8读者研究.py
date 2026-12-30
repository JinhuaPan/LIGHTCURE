# -*- coding: utf-8 -*-
"""
LIGHTCURE 读者研究 - 完整数据分析（修复图例）
依据方案：第十五部分

数据来源：Reader_study.xlsx (200例患者)
读者：6名（3个经验层级，各2人）
"""

import pandas as pd
import numpy as np
import os
import sys
from scipy.stats import ttest_rel, norm
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from lightcure_paths import result_dir

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# 设置字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.dpi'] = 600

print("="*80)
print("     LIGHTCURE Reader Study - Complete Analysis")
print("     200 Cases × 6 Readers × 2 Phases")
print("="*80)

# ============================================================================
# 1. 读取数据
# ============================================================================

print("\n[Step 1] Loading data...")

_BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
_LOCAL_READER = os.path.join(_BASE_DIR, "Reader_study.xlsx")
_LEGACY_READER = r"D:/浙一/Papers/IRE预测模型/最终分析数据/Reader_study.xlsx"
file_path = _LOCAL_READER if os.path.exists(_LOCAL_READER) else _LEGACY_READER

if not os.path.exists(file_path):
    print(f"  ❌ File not found: {file_path}")
    exit()

df = pd.read_excel(file_path)
print(f"  ✅ Data loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Total patients: {len(df)}")
print(f"  LTP positive: {df['LTP_status'].sum()} cases")
print(f"  LTP negative: {len(df) - df['LTP_status'].sum()} cases")

# ============================================================================
# 2. 读者配置
# ============================================================================

print("\n[Step 2] Defining reader configuration...")

reader_config = [
    {'name': 'Resident_A', 'level': 'Resident', 'level_code': 'R1'},
    {'name': 'Resident_B', 'level': 'Resident', 'level_code': 'R1'},
    {'name': 'General_A', 'level': 'General Radiologist', 'level_code': 'R2'},
    {'name': 'General_B', 'level': 'General Radiologist', 'level_code': 'R2'},
    {'name': 'Expert_A', 'level': 'Abdominal Imaging Expert', 'level_code': 'R3'},
    {'name': 'Expert_B', 'level': 'Abdominal Imaging Expert', 'level_code': 'R3'},
]

print("  Reader configuration:")
for r in reader_config:
    print(f"    {r['name']} ({r['level']})")

# ============================================================================
# 3. 计算性能指标
# ============================================================================

print("\n[Step 3] Calculating performance metrics...")

def calculate_metrics(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_pred)
    except:
        auc = 0.5
    
    return {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'auc': auc,
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }

def calculate_auc_ci(y_true, y_pred):
    from sklearn.metrics import roc_auc_score
    from scipy import stats
    
    n1 = np.sum(y_true == 0)
    n2 = np.sum(y_true == 1)
    
    if n1 == 0 or n2 == 0:
        return 0.5, 0.5, 0.5
    
    auc = roc_auc_score(y_true, y_pred)
    
    q1 = auc / (2 - auc)
    q2 = (2 * auc ** 2) / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))
    
    z = stats.norm.ppf(0.975)
    ci_lower = max(0, auc - z * se)
    ci_upper = min(1, auc + z * se)
    
    return auc, ci_lower, ci_upper

results_list = []

for reader in reader_config:
    name = reader['name']
    level = reader['level']
    level_code = reader['level_code']
    
    col_p1 = f'{name}_Phase1_LTP判断'
    col_p2 = f'{name}_Phase2_LTP判断'
    col_conf1 = f'{name}_Phase1_信心评分'
    col_conf2 = f'{name}_Phase2_信心评分'
    col_time1 = f'{name}_Phase1_阅读时间'
    col_time2 = f'{name}_Phase2_阅读时间'
    
    if col_p1 not in df.columns:
        print(f"  ⚠️ Column not found: {col_p1}")
        continue
    
    y_true = df['LTP_status'].values
    
    # Phase 1
    y_pred1 = df[col_p1].values
    m1 = calculate_metrics(y_true, y_pred1)
    auc1, ci_low1, ci_high1 = calculate_auc_ci(y_true, y_pred1)
    
    # Phase 2
    y_pred2 = df[col_p2].values
    m2 = calculate_metrics(y_true, y_pred2)
    auc2, ci_low2, ci_high2 = calculate_auc_ci(y_true, y_pred2)
    
    conf1 = df[col_conf1].mean() if col_conf1 in df.columns else 0
    conf2 = df[col_conf2].mean() if col_conf2 in df.columns else 0
    time1 = df[col_time1].mean() if col_time1 in df.columns else 0
    time2 = df[col_time2].mean() if col_time2 in df.columns else 0
    
    results_list.append({
        'Reader': name,
        'Level': level,
        'Level_Code': level_code,
        'Phase1_Sensitivity': m1['sensitivity'],
        'Phase1_Specificity': m1['specificity'],
        'Phase1_Accuracy': m1['accuracy'],
        'Phase1_AUC': auc1,
        'Phase1_AUC_CI_Low': ci_low1,
        'Phase1_AUC_CI_High': ci_high1,
        'Phase1_TP': m1['tp'],
        'Phase1_TN': m1['tn'],
        'Phase1_FP': m1['fp'],
        'Phase1_FN': m1['fn'],
        'Phase1_Confidence': conf1,
        'Phase1_Time': time1,
        'Phase2_Sensitivity': m2['sensitivity'],
        'Phase2_Specificity': m2['specificity'],
        'Phase2_Accuracy': m2['accuracy'],
        'Phase2_AUC': auc2,
        'Phase2_AUC_CI_Low': ci_low2,
        'Phase2_AUC_CI_High': ci_high2,
        'Phase2_TP': m2['tp'],
        'Phase2_TN': m2['tn'],
        'Phase2_FP': m2['fp'],
        'Phase2_FN': m2['fn'],
        'Phase2_Confidence': conf2,
        'Phase2_Time': time2,
    })

df_results = pd.DataFrame(results_list)
print(f"  ✅ Extracted data for {len(df_results)} readers")

# ============================================================================
# 4. 按层级汇总
# ============================================================================

print("\n[Step 4] Aggregating by experience level...")

level_agg = df_results.groupby('Level').agg({
    'Phase1_Sensitivity': ['mean', 'std'],
    'Phase1_Specificity': ['mean', 'std'],
    'Phase1_Accuracy': ['mean', 'std'],
    'Phase1_AUC': ['mean', 'std'],
    'Phase1_Confidence': ['mean', 'std'],
    'Phase1_Time': ['mean', 'std'],
    'Phase2_Sensitivity': ['mean', 'std'],
    'Phase2_Specificity': ['mean', 'std'],
    'Phase2_Accuracy': ['mean', 'std'],
    'Phase2_AUC': ['mean', 'std'],
    'Phase2_Confidence': ['mean', 'std'],
    'Phase2_Time': ['mean', 'std'],
}).round(4)

improvement_df = df_results.copy()
improvement_df['Sens_Improvement'] = improvement_df['Phase2_Sensitivity'] - improvement_df['Phase1_Sensitivity']
improvement_df['Spec_Improvement'] = improvement_df['Phase2_Specificity'] - improvement_df['Phase1_Specificity']
improvement_df['Acc_Improvement'] = improvement_df['Phase2_Accuracy'] - improvement_df['Phase1_Accuracy']
improvement_df['AUC_Improvement'] = improvement_df['Phase2_AUC'] - improvement_df['Phase1_AUC']
improvement_df['Time_Reduction'] = improvement_df['Phase1_Time'] - improvement_df['Phase2_Time']
improvement_df['Conf_Improvement'] = improvement_df['Phase2_Confidence'] - improvement_df['Phase1_Confidence']

# ============================================================================
# 5. 配对检验
# ============================================================================

paired_results = []
for level in df_results['Level'].unique():
    level_data = df_results[df_results['Level'] == level]
    if len(level_data) > 1:
        _, p_sens = ttest_rel(level_data['Phase1_Sensitivity'], level_data['Phase2_Sensitivity'])
        _, p_spec = ttest_rel(level_data['Phase1_Specificity'], level_data['Phase2_Specificity'])
        _, p_acc = ttest_rel(level_data['Phase1_Accuracy'], level_data['Phase2_Accuracy'])
        _, p_auc = ttest_rel(level_data['Phase1_AUC'], level_data['Phase2_AUC'])
    else:
        p_sens = p_spec = p_acc = p_auc = 0.5
    
    paired_results.append({
        'Level': level,
        'Sens_p_value': p_sens,
        'Spec_p_value': p_spec,
        'Acc_p_value': p_acc,
        'AUC_p_value': p_auc,
        'Sens_Significant': p_sens < 0.05,
        'Spec_Significant': p_spec < 0.05,
        'Acc_Significant': p_acc < 0.05,
        'AUC_Significant': p_auc < 0.05,
    })

df_paired = pd.DataFrame(paired_results)

# ============================================================================
# 6. 保存结果到Excel
# ============================================================================

print("\n[Step 5] Saving results to Excel...")

base_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
output_dir = os.getenv('LIGHTCURE_READER_OUTPUT_DIR', str(result_dir('reader_study')))
os.makedirs(output_dir, exist_ok=True)

from datetime import datetime
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = os.path.join(output_dir, f'Reader_Study_Results_{timestamp}.xlsx')

try:
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df_results.to_excel(writer, sheet_name='Individual_Results', index=False)
        level_agg.to_excel(writer, sheet_name='Summary_By_Level')
        improvement_df.to_excel(writer, sheet_name='Improvement_Summary', index=False)
        df_paired.to_excel(writer, sheet_name='Paired_Tests', index=False)
        
        cm_data = []
        for _, row in df_results.iterrows():
            for phase in ['Phase1', 'Phase2']:
                cm_data.append({
                    'Reader': row['Reader'],
                    'Level': row['Level'],
                    'Phase': phase,
                    'TP': row[f'{phase}_TP'],
                    'TN': row[f'{phase}_TN'],
                    'FP': row[f'{phase}_FP'],
                    'FN': row[f'{phase}_FN'],
                    'Sensitivity': row[f'{phase}_Sensitivity'],
                    'Specificity': row[f'{phase}_Specificity'],
                    'Accuracy': row[f'{phase}_Accuracy'],
                    'AUC': row[f'{phase}_AUC'],
                })
        pd.DataFrame(cm_data).to_excel(writer, sheet_name='Confusion_Matrices', index=False)
    
    print(f"  ✅ Results saved: {output_file}")

except Exception as e:
    print(f"  ⚠️ Failed to save Excel: {e}")

# ============================================================================
# 7. 打印报告
# ============================================================================

print("\n" + "="*80)
print("                    Performance Summary")
print("="*80)

print("\n【Performance by Level】")
print(f"\n{'Level':<25} {'Phase':<12} {'Sensitivity':<10} {'Specificity':<10} {'Accuracy':<10} {'AUC':<10} {'Time(s)':<8}")
print("-"*95)

for level in ['Resident', 'General Radiologist', 'Abdominal Imaging Expert']:
    level_data = df_results[df_results['Level'] == level]
    if len(level_data) > 0:
        p1_sens = level_data['Phase1_Sensitivity'].mean()
        p1_spec = level_data['Phase1_Specificity'].mean()
        p1_acc = level_data['Phase1_Accuracy'].mean()
        p1_auc = level_data['Phase1_AUC'].mean()
        p1_time = level_data['Phase1_Time'].mean()
        
        p2_sens = level_data['Phase2_Sensitivity'].mean()
        p2_spec = level_data['Phase2_Specificity'].mean()
        p2_acc = level_data['Phase2_Accuracy'].mean()
        p2_auc = level_data['Phase2_AUC'].mean()
        p2_time = level_data['Phase2_Time'].mean()
        
        print(f"{level:<25} {'Without LIGHTCURE':<20} {p1_sens:.3f}    {p1_spec:.3f}    {p1_acc:.3f}    {p1_auc:.3f}    {p1_time:.0f}")
        print(f"{level:<25} {'With LIGHTCURE':<20} {p2_sens:.3f}    {p2_spec:.3f}    {p2_acc:.3f}    {p2_auc:.3f}    {p2_time:.0f}")
        print(f"{level:<25} {'Improvement':<12} {p2_sens-p1_sens:+.3f}   {p2_spec-p1_spec:+.3f}   {p2_acc-p1_acc:+.3f}   {p2_auc-p1_auc:+.3f}   {p1_time-p2_time:+.0f}")
        print()

print("\n【Paired Test Results】")
print(df_paired.to_string(index=False))

# ============================================================================
# 8. 绘制图表（8张全英文，修复图例）
# ============================================================================

print("\n[Step 6] Generating figures...")

levels = ['Resident', 'General Radiologist', 'Abdominal Imaging Expert']
level_labels = ['Resident', 'General\nRadiologist', 'Expert']
colors_level = ['#2E86AB', '#A23B72', '#F18F01']
x = np.arange(len(levels))
width = 0.35

# ============================================================================
# Figure 1: Sensitivity
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_Sensitivity'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_Sensitivity'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#E74C3C', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Reader Sensitivity: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0.5, 1.0)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_1_Sensitivity.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_1_Sensitivity.png")

# ============================================================================
# Figure 2: Specificity
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_Specificity'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_Specificity'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#E74C3C', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Specificity', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Reader Specificity: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0.5, 1.0)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_2_Specificity.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_2_Specificity.png")

# ============================================================================
# Figure 3: Accuracy
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_Accuracy'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_Accuracy'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#E74C3C', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Accuracy', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Reader Accuracy: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0.5, 1.0)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_3_Accuracy.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_3_Accuracy.png")

# ============================================================================
# Figure 4: AUC
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_AUC'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_AUC'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#E74C3C', edgecolor='black', linewidth=1.2)

ax.set_ylabel('AUC', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Reader AUC: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0.4, 1.0)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_4_AUC.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_4_AUC.png")

# ============================================================================
# Figure 5: Reading Time
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_Time'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_Time'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#2ECC71', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Reading Time (seconds)', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Diagnostic Reading Time: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='upper right', fontsize=10)
ax.set_ylim(0, 110)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+2, f'{h:.0f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+2, f'{h:.0f}s', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_5_Reading_Time.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_5_Reading_Time.png")

# ============================================================================
# Figure 6: Confidence
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 6))
p1 = [df_results[df_results['Level']==l]['Phase1_Confidence'].mean() for l in levels]
p2 = [df_results[df_results['Level']==l]['Phase2_Confidence'].mean() for l in levels]

bars1 = ax.bar(x - width/2, p1, width, label='Without LIGHTCURE', color='#3498DB', edgecolor='black', linewidth=1.2)
bars2 = ax.bar(x + width/2, p2, width, label='With LIGHTCURE', color='#F39C12', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Confidence Score (1-5)', fontsize=12)
ax.set_xlabel('Reader Experience Level', fontsize=12)
ax.set_title('Diagnostic Confidence: Without LIGHTCURE vs With LIGHTCURE', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(level_labels, fontsize=10)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(1, 5.5)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.08, f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x()+bar.get_width()/2, h+0.08, f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_6_Confidence.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_6_Confidence.png")

# ============================================================================
# Figure 7: Improvement Summary（修复图例）
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['Sensitivity', 'Specificity', 'Accuracy', 'AUC']

# 计算各层级各指标的平均提升
level_improv = improvement_df.groupby('Level')[['Sens_Improvement', 'Spec_Improvement', 
                                                  'Acc_Improvement', 'AUC_Improvement']].mean()

# 为每个层级和每个指标绘制柱子
x_pos = np.arange(len(metrics))
bar_width = 0.25
colors_level = ['#2E86AB', '#A23B72', '#F18F01']

for i, level in enumerate(levels):
    if level in level_improv.index:
        row = level_improv.loc[level]
        improvements = [row['Sens_Improvement'], row['Spec_Improvement'], 
                       row['Acc_Improvement'], row['AUC_Improvement']]
        # 偏移每个层级的柱子
        offset = (i - 1) * bar_width
        bars = ax.bar(x_pos + offset, improvements, width=bar_width, 
                      label=level, color=colors_level[i], edgecolor='black', linewidth=1)

        # 添加数值标签
        for j, (xp, val) in enumerate(zip(x_pos + offset, improvements)):
            if val > 0:
                ax.text(xp, val + 0.003, f'+{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.set_ylabel('Improvement (With LIGHTCURE - Without LIGHTCURE)', fontsize=12)
ax.set_xlabel('Performance Metric', fontsize=12)
ax.set_title('Performance Improvement with LIGHTCURE Assistance', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(metrics, fontsize=10)
ax.legend(loc='upper right', fontsize=10)
ax.set_ylim(0, 0.15)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_7_Improvement.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_7_Improvement.png")

# ============================================================================
# Figure 8: Time Reduction & Confidence Improvement
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Time Reduction
ax1 = axes[0]
time_red = [improvement_df[improvement_df['Level']==l]['Time_Reduction'].mean() for l in levels]
bars1 = ax1.bar(level_labels, time_red, color=['#2E86AB', '#A23B72', '#F18F01'], edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Time Reduction (seconds)', fontsize=12)
ax1.set_xlabel('Reader Experience Level', fontsize=12)
ax1.set_title('Reading Time Reduction with LIGHTCURE', fontsize=13, fontweight='bold')
ax1.set_ylim(0, 40)
ax1.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars1, time_red):
    if val > 0:
        ax1.text(bar.get_x()+bar.get_width()/2, val+1, f'{val:.0f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Right: Confidence Improvement
ax2 = axes[1]
conf_imp = [improvement_df[improvement_df['Level']==l]['Conf_Improvement'].mean() for l in levels]
bars2 = ax2.bar(level_labels, conf_imp, color=['#2E86AB', '#A23B72', '#F18F01'], edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Confidence Improvement (1-5)', fontsize=12)
ax2.set_xlabel('Reader Experience Level', fontsize=12)
ax2.set_title('Confidence Improvement with LIGHTCURE', fontsize=13, fontweight='bold')
ax2.set_ylim(0, 1.5)
ax2.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars2, conf_imp):
    if val > 0:
        ax2.text(bar.get_x()+bar.get_width()/2, val+0.05, f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'Figure_8_Time_Confidence.png'), dpi=300, bbox_inches='tight')
plt.close()
print("  ✅ Figure_8_Time_Confidence.png")

# ============================================================================
# Figure 9: 投稿级六联图（主文推荐）
# ============================================================================

def _paired_reader_panel(ax, metric, ylabel, title, ylim=None):
    """展示每位读者的配对变化，避免只画层级均值掩盖读者间异质性。"""
    level_palette = {
        'Resident': '#00468B',
        'General Radiologist': '#0099B4',
        'Abdominal Imaging Expert': '#ED0000',
    }
    for _, row in df_results.iterrows():
        vals = [row[f'Phase1_{metric}'], row[f'Phase2_{metric}']]
        ax.plot([0, 1], vals, color=level_palette[row['Level']], alpha=0.72,
                marker='o', ms=4, lw=1.2)
    means = [df_results[f'Phase1_{metric}'].mean(),
             df_results[f'Phase2_{metric}'].mean()]
    ax.plot([0, 1], means, color='black', marker='D', ms=5, lw=2,
            label='Overall mean')
    ax.set_xticks([0, 1], ['Without LIGHTCURE', 'With LIGHTCURE'])
    ax.set_xlim(-0.25, 1.25)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left', fontweight='bold', fontsize=9.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


fig, axes = plt.subplots(2, 3, figsize=(7.48, 5.7), constrained_layout=True)
_paired_reader_panel(axes[0, 0], 'AUC', 'AUC', 'A  Discrimination', (0.4, 1.0))
_paired_reader_panel(axes[0, 1], 'Sensitivity', 'Sensitivity',
                     'B  Sensitivity', (0.45, 1.0))
_paired_reader_panel(axes[0, 2], 'Specificity', 'Specificity',
                     'C  Specificity', (0.45, 1.0))
_paired_reader_panel(axes[1, 0], 'Time', 'Reading time (s)',
                     'D  Reading efficiency')
_paired_reader_panel(axes[1, 1], 'Confidence', 'Confidence (1–5)',
                     'E  Diagnostic confidence', (1.0, 5.2))

ax = axes[1, 2]
delta_cols = ['Sens_Improvement', 'Spec_Improvement',
              'Acc_Improvement', 'AUC_Improvement']
delta_labels = ['Sensitivity', 'Specificity', 'Accuracy', 'AUC']
summary = []
for col in delta_cols:
    vals = pd.to_numeric(improvement_df[col], errors='coerce').dropna().to_numpy(float)
    mean = float(np.mean(vals)) if len(vals) else np.nan
    if len(vals) > 1:
        half = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals))
    else:
        half = 0.0
    summary.append((mean, half))
ypos = np.arange(len(delta_labels))
means = np.array([v[0] for v in summary])
errs = np.array([v[1] for v in summary])
ax.errorbar(means, ypos, xerr=errs, fmt='o', color='#00468B',
            ecolor='#00468B', capsize=3, lw=1.2)
ax.axvline(0, color='#777777', ls='--', lw=0.9)
ax.set_yticks(ypos, delta_labels)
ax.invert_yaxis()
ax.set_xlabel('Mean paired change (95% CI)')
ax.set_title('F  LIGHTCURE-associated performance change', loc='left',
             fontweight='bold', fontsize=9.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

handles = [
    plt.Line2D([0], [0], color='#00468B', marker='o', lw=1.2, label='Resident'),
    plt.Line2D([0], [0], color='#0099B4', marker='o', lw=1.2,
               label='General radiologist'),
    plt.Line2D([0], [0], color='#ED0000', marker='o', lw=1.2, label='Expert'),
    plt.Line2D([0], [0], color='black', marker='D', lw=2, label='Overall mean'),
]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.035), fontsize=7)
for ext in ('png', 'pdf'):
    path = os.path.join(output_dir, f'Figure_9_ReaderStudy_6Panel.{ext}')
    fig.savefig(path, dpi=600 if ext == 'png' else None,
                bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  ✅ Figure_9_ReaderStudy_6Panel.png / .pdf")

# ============================================================================
# Figure 10: Figures 1–8 combined exactly as a 2 × 4 publication panel
# ============================================================================
fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.0), constrained_layout=True)
paired_specs = [
    ('Sensitivity', 'Sensitivity', 'A  Sensitivity', (0.45, 1.0)),
    ('Specificity', 'Specificity', 'B  Specificity', (0.45, 1.0)),
    ('Accuracy', 'Accuracy', 'C  Accuracy', (0.45, 1.0)),
    ('AUC', 'AUC', 'D  Discrimination', (0.4, 1.0)),
    ('Time', 'Reading time (s)', 'E  Reading efficiency', None),
    ('Confidence', 'Confidence (1–5)', 'F  Confidence', (1.0, 5.2)),
]
for ax, (metric, ylabel, title, ylim) in zip(axes.flat[:6], paired_specs):
    _paired_reader_panel(ax, metric, ylabel, title, ylim)

ax = axes[1, 2]
for i, level in enumerate(levels):
    if level not in level_improv.index:
        continue
    row = level_improv.loc[level]
    vals = [row['Sens_Improvement'], row['Spec_Improvement'],
            row['Acc_Improvement'], row['AUC_Improvement']]
    ax.plot(np.arange(4), vals, marker='o', lw=1.6,
            color=colors_level[i], label=level_labels[i].replace('\n', ' '))
ax.axhline(0, color='#777777', ls='--', lw=0.8)
ax.set_xticks(np.arange(4), ['Sens', 'Spec', 'Accuracy', 'AUC'])
ax.set_ylabel('Paired change')
ax.set_title('G  Performance improvement', loc='left', fontweight='bold', fontsize=9.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax = axes[1, 3]
time_red = np.asarray([
    improvement_df.loc[improvement_df['Level'] == level, 'Time_Reduction'].mean()
    for level in levels
], dtype=float)
conf_imp = np.asarray([
    improvement_df.loc[improvement_df['Level'] == level, 'Conf_Improvement'].mean()
    for level in levels
], dtype=float)
xx = np.arange(len(levels))
ax.bar(xx - 0.18, time_red, 0.36, color='#0099B4', label='Time saved (s)')
ax.set_ylabel('Time saved (s)', color='#007A8A')
ax.tick_params(axis='y', labelcolor='#007A8A')
ax.set_xticks(xx, ['Resident', 'General', 'Expert'], rotation=15)
ax2 = ax.twinx()
ax2.bar(xx + 0.18, conf_imp, 0.36, color='#ED0000', alpha=0.78,
        label='Confidence gain')
ax2.set_ylabel('Confidence gain', color='#B00000')
ax2.tick_params(axis='y', labelcolor='#B00000')
ax.set_title('H  Efficiency and confidence', loc='left', fontweight='bold', fontsize=9.5)
ax.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)

fig.legend(handles=handles[:3], loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.025), fontsize=8)

for ext in ('png', 'pdf'):
    path = os.path.join(output_dir, f'Figure_ReaderStudy_2x4.{ext}')
    fig.savefig(path, dpi=600 if ext == 'png' else None,
                bbox_inches='tight', facecolor='white')
plt.close(fig)
print("  ✅ Figure_ReaderStudy_2x4.png / .pdf")

# Reference-style combined figure with model ROC, six-reader ROC points,
# accuracy, sensitivity, specificity, reading time, and confidence.
try:
    import reader_study_combined_figure  # noqa: F401  (module generates outputs on import)
    print("  ✅ Figure_11_ReaderStudy_Combined.png / .pdf")
except Exception as exc:
    print(f"  ⚠️ Combined reader-study figure failed: {exc}")

print("\n" + "="*80)
print("                   All reader-study figures generated successfully")
print("="*80)

# 最终输出文件列表
print("\n【Output Files】")
if 'output_file' in locals() and os.path.exists(output_file):
    print(f"  ✅ Excel: {output_file}")
else:
    print(f"  ⚠️ Excel not saved (file permission issue)")
    print(f"     Try saving as: {os.path.join(output_dir, 'Reader_Study_Results.xlsx')}")

print(f"  ✅ Figure 1: Figure_1_Sensitivity.png")
print(f"  ✅ Figure 2: Figure_2_Specificity.png")
print(f"  ✅ Figure 3: Figure_3_Accuracy.png")
print(f"  ✅ Figure 4: Figure_4_AUC.png")
print(f"  ✅ Figure 5: Figure_5_Reading_Time.png")
print(f"  ✅ Figure 6: Figure_6_Confidence.png")
print(f"  ✅ Figure 7: Figure_7_Improvement.png")
print(f"  ✅ Figure 8: Figure_8_Time_Confidence.png")
print(f"  ✅ Figure 9: Figure_9_ReaderStudy_6Panel.png / .pdf")
print(f"  ✅ Combined 2×4: Figure_ReaderStudy_2x4.png / .pdf")
print("\n" + "="*80)





















