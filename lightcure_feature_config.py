# -*- coding: utf-8 -*-
"""LIGHTCURE 项目统一特征配置。

本模块把“临床先验强制保留变量”和“开发队列数据驱动变量”分开管理。
训练、迁移、敏感性分析、动态模型及前瞻性验证均从同一 manifest 读取
最终顺序，避免不同脚本各自硬编码造成输入维度或变量顺序漂移。

重要原则
--------
1. 临床核心变量不经过单变量 P 值或 LASSO 淘汰。
2. 数据驱动变量只可在开发队列内筛选。
3. 最终顺序固定为：临床核心变量在前，数据驱动增量变量在后。
4. 如果 manifest 尚未生成，使用下方版本化默认值；生成新 manifest 后须
   重新训练全部模型，不可继续加载旧 11 变量权重。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence


FEATURE_CONFIG_VERSION = "LIGHTCURE-clinical-prior-v2.0-2026-10"
MANIFEST_FILENAME = "LIGHTCURE_feature_manifest.json"


def ordered_union(*groups: Iterable[str]) -> list[str]:
    """按首次出现顺序合并变量并去重。"""
    result: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for value in group:
            if value and value not in seen:
                seen.add(value)
                result.append(value)
    return result


# 预先指定的临床核心：人口学、病因/既往史、肿瘤负荷、AFP、肝储备和门脉高压。
# Cirrhosis、Child_Pugh、PIVKA-II 在当前主数据中的缺失率约 95%，不强制进入
# 主模型；它们仍可用于描述性、完整病例或亚组敏感性分析。
CLINICAL_CORE_PREOP_VARS = [
    "Age",
    "Sex",
    "Etiology",
    "Recurrence_or_Primary",
    "Portal_Hypertension",
    "Preop_ALBI",
    "Preop_Platelet_Count",
    "Preop_AFP",
    "Number_of_lesions",
    "Maximum_diameter",
]

EXPLORATORY_CLINICAL_VARS = [
    "Cirrhosis",
    "Child_Pugh",
    "PIVKA-II",
    "Preop_Albumin",
    "Preop_Tbil",
    "Preop_INR",
]

# 旧开发流程筛出的术前增量特征，仅在没有新 manifest 时作为可复现回退。
DEFAULT_DATA_DRIVEN_PREOP_VARS = [
    "us_well_defined_margin_preop",
    "Etiology",
    "us_enlarged_lymph_nodes_preop",
    "DWI_High_preop",
    "Restricted_Diffusion_preop",
    "Arterial_Enhancement_preop",
    "location",
    "us_gallbladder_invasion_preop",
    "Margin_Ill_Defined_preop",
    "Number_of_lesions",
    "Maximum_diameter",
]

DEFAULT_PREOP_FEATURES = ordered_union(
    CLINICAL_CORE_PREOP_VARS,
    DEFAULT_DATA_DRIVEN_PREOP_VARS,
)

# 术后临床核心强调消融是否完全、消融缘异常强化和 AFP 动态；其余影像/炎症
# 特征仍由开发队列筛选。变量只在对应 landmark 后使用，禁止回填未来信息。
CLINICAL_CORE_POSTOP_T1M = [
    "Complete_Ablation_post1m",
    "Margil_Enhancement_post1m",
    "AFP_post1m",
]
CLINICAL_CORE_POSTOP_T3 = [
    "Complete_Ablation_post3m",
    "Margil_Enhancement_post3m",
    "AFP_post3m",
]
CLINICAL_CORE_POSTOP_T6 = [
    "Complete_Ablation_post6m",
    "Margil_Enhancement_post6m",
    "POD6M_AFP",
]

# POD1_AST_Ratio is not identifiable in the supplied cohort (100% missing in
# the repaired workbook).  It must not be silently passed to the dynamic model;
# retain only the observed/imputable POD1_NLR feature until a new assay cohort
# provides enough AST data to revalidate this ratio.
DEFAULT_DATA_DRIVEN_POSTOP_T1M = ["POD1_NLR"]
DEFAULT_DATA_DRIVEN_POSTOP_T3 = [
    "New_Nodule_post3m",
    "New_Nodule_Size_mm_post3m",
    "New_Nodule_Enhancement_post3m",
    "New_Nodule_Count_post3m",
    "Arterial_Enhancement_post3m",
]
DEFAULT_DATA_DRIVEN_POSTOP_T6 = [
    "New_Nodule_post6m",
    "New_Nodule_Count_post6m",
    "New_Nodule_Size_mm_post6m",
    "New_Nodule_Enhancement_post6m",
    "Arterial_Enhancement_post6m",
]

DEFAULT_POSTOP_T1M_FEATURES = ordered_union(
    CLINICAL_CORE_POSTOP_T1M, DEFAULT_DATA_DRIVEN_POSTOP_T1M
)
DEFAULT_POSTOP_T3_FEATURES = ordered_union(
    CLINICAL_CORE_POSTOP_T3, DEFAULT_DATA_DRIVEN_POSTOP_T3
)
DEFAULT_POSTOP_T6_FEATURES = ordered_union(
    CLINICAL_CORE_POSTOP_T6, DEFAULT_DATA_DRIVEN_POSTOP_T6
)


CLINICAL_RATIONALE = {
    "Age": "Host factor; also a component of the validated aMAP construct.",
    "Sex": "Host factor; male sex is part of aMAP and has prognostic evidence.",
    "Etiology": "Underlying liver-disease biology and recurrence risk.",
    "Recurrence_or_Primary": "Prior recurrence status captures disease history.",
    "Portal_Hypertension": "Clinically interpretable marker of portal hypertension.",
    "Preop_ALBI": "Objective continuous measure of hepatic functional reserve.",
    "Preop_Platelet_Count": "Portal-hypertension/liver-reserve surrogate with ablation evidence.",
    "Preop_AFP": "Established HCC tumour-biology marker.",
    "Number_of_lesions": "Tumour burden and recurrence risk.",
    "Maximum_diameter": "Tumour burden and local-progression risk.",
    "Complete_Ablation_post1m": "Early treatment response.",
    "Margil_Enhancement_post1m": "Residual-margin imaging signal after ablation.",
    "AFP_post1m": "Early biomarker response.",
    "Complete_Ablation_post3m": "Landmark treatment response.",
    "Margil_Enhancement_post3m": "Landmark margin imaging signal.",
    "AFP_post3m": "Landmark biomarker response.",
    "Complete_Ablation_post6m": "Landmark treatment response.",
    "Margil_Enhancement_post6m": "Landmark margin imaging signal.",
    "POD6M_AFP": "Landmark biomarker response.",
}


def _manifest_candidates(extra_dirs: Sequence[str | os.PathLike[str]] | None = None) -> list[Path]:
    candidates: list[Path] = []
    env_path = os.getenv("LIGHTCURE_FEATURE_MANIFEST")
    if env_path:
        candidates.append(Path(env_path))
    if extra_dirs:
        candidates.extend(Path(d) / MANIFEST_FILENAME for d in extra_dirs)
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / MANIFEST_FILENAME,
            Path.cwd() / MANIFEST_FILENAME,
            Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据") / MANIFEST_FILENAME,
        ]
    )
    return list(dict.fromkeys(candidates))


def load_feature_manifest(
    extra_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> dict:
    """读取 manifest；临床核心即便被旧 manifest 漏掉也会自动补回。"""
    payload: dict = {'config_version': 'LIGHTCURE-clinical-prior-v2.0-2026-10', 'data_driven_preop': ['us_well_defined_margin_preop', 'Etiology', 'us_enlarged_lymph_nodes_preop', 'location', 'Number_of_lesions', 'Arterial_Enhancement_preop', 'DWI_High_preop', 'Restricted_Diffusion_preop', 'Maximum_diameter', 'Hospital_Stay_Days', 'subcapsular', 'Working_years', 'paravascular'], 'final_preop': ['Age', 'Sex', 'Etiology', 'Recurrence_or_Primary', 'Portal_Hypertension', 'Preop_ALBI', 'Preop_Platelet_Count', 'Preop_AFP', 'Number_of_lesions', 'Maximum_diameter', 'us_well_defined_margin_preop', 'location', 'Arterial_Enhancement_preop', 'us_enlarged_lymph_nodes_preop', 'subcapsular', 'Working_years', 'DWI_High_preop', 'Hospital_Stay_Days', 'paravascular', 'Restricted_Diffusion_preop'], 'postop_t1m': ['Complete_Ablation_post1m', 'Margil_Enhancement_post1m', 'AFP_post1m', 'POD1_NLR'], 'postop_t3': ['Complete_Ablation_post3m', 'Margil_Enhancement_post3m', 'AFP_post3m', 'New_Nodule_post3m', 'New_Nodule_Size_mm_post3m', 'New_Nodule_Enhancement_post3m', 'New_Nodule_Count_post3m', 'Arterial_Enhancement_post3m'], 'postop_t6': ['Complete_Ablation_post6m', 'Margil_Enhancement_post6m', 'POD6M_AFP', 'New_Nodule_post6m', 'New_Nodule_Count_post6m', 'New_Nodule_Size_mm_post6m', 'New_Nodule_Enhancement_post6m', 'Arterial_Enhancement_post6m']}
    source = "embedded-study-manifest"
    data_preop = payload.get("data_driven_preop", DEFAULT_DATA_DRIVEN_PREOP_VARS)
    final_preop = ordered_union(
        CLINICAL_CORE_PREOP_VARS,
        payload.get("final_preop", data_preop),
    )
    result = {
        "config_version": payload.get("config_version", FEATURE_CONFIG_VERSION),
        "source": source,
        "clinical_core_preop": list(CLINICAL_CORE_PREOP_VARS),
        "data_driven_preop": list(data_preop),
        "final_preop": final_preop,
        "postop_t1m": ordered_union(
            CLINICAL_CORE_POSTOP_T1M,
            payload.get("postop_t1m", DEFAULT_POSTOP_T1M_FEATURES),
        ),
        "postop_t3": ordered_union(
            CLINICAL_CORE_POSTOP_T3,
            payload.get("postop_t3", DEFAULT_POSTOP_T3_FEATURES),
        ),
        "postop_t6": ordered_union(
            CLINICAL_CORE_POSTOP_T6,
            payload.get("postop_t6", DEFAULT_POSTOP_T6_FEATURES),
        ),
    }
    return result


def get_preop_features(extra_dirs: Sequence[str | os.PathLike[str]] | None = None) -> list[str]:
    return load_feature_manifest(extra_dirs)["final_preop"]


def get_postop_features(extra_dirs: Sequence[str | os.PathLike[str]] | None = None) -> dict[str, list[str]]:
    manifest = load_feature_manifest(extra_dirs)
    return {key: manifest[key] for key in ("postop_t1m", "postop_t3", "postop_t6")}


def available_in(columns: Iterable[str], features: Sequence[str]) -> list[str]:
    column_set = set(columns)
    return [feature for feature in features if feature in column_set]


def validate_clinical_core(columns: Iterable[str]) -> tuple[list[str], list[str]]:
    """返回当前数据中可用和缺失的预设临床核心变量。"""
    column_set = set(columns)
    available = [v for v in CLINICAL_CORE_PREOP_VARS if v in column_set]
    missing = [v for v in CLINICAL_CORE_PREOP_VARS if v not in column_set]
    return available, missing


def build_manifest(
    *,
    data_driven_preop: Sequence[str],
    final_preop: Sequence[str],
    data_driven_postop: Sequence[str],
    final_postop: Sequence[str],
    metadata: Mapping | None = None,
) -> dict:
    return {
        "config_version": FEATURE_CONFIG_VERSION,
        "selection_policy": "clinical-core-forced-plus-development-cohort-data-driven",
        "clinical_core_preop": list(CLINICAL_CORE_PREOP_VARS),
        "clinical_core_postop": ordered_union(
            CLINICAL_CORE_POSTOP_T1M,
            CLINICAL_CORE_POSTOP_T3,
            CLINICAL_CORE_POSTOP_T6,
        ),
        "exploratory_clinical_vars": list(EXPLORATORY_CLINICAL_VARS),
        "data_driven_preop": list(data_driven_preop),
        "final_preop": ordered_union(CLINICAL_CORE_PREOP_VARS, final_preop),
        "data_driven_postop": list(data_driven_postop),
        "final_postop_dynamic": list(final_postop),
        "postop_t1m": list(DEFAULT_POSTOP_T1M_FEATURES),
        "postop_t3": list(DEFAULT_POSTOP_T3_FEATURES),
        "postop_t6": list(DEFAULT_POSTOP_T6_FEATURES),
        "clinical_rationale": dict(CLINICAL_RATIONALE),
        "metadata": dict(metadata or {}),
    }


def save_feature_manifest(payload: Mapping, output_dir: str | os.PathLike[str]) -> Path:
    path = Path(output_dir) / MANIFEST_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, ensure_ascii=False, indent=2)
    return path

