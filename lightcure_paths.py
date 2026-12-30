# -*- coding: utf-8 -*-
"""Centralised, overridable paths for every LIGHTCURE analysis script.

All publication artefacts are written below ``LIGHTCURE_RESULT_ROOT``.  The
environment variable is useful when running on another workstation or during
tests; the study's requested result directory remains the default.
"""

from __future__ import annotations

import os
from pathlib import Path


RESULT_ROOT = Path(
    os.getenv(
        "LIGHTCURE_RESULT_ROOT",
        str(Path(__file__).resolve().parent / "output" / "LIGHTCURE_results"),
    )
)

OUTPUT_DIRS = {
    "descriptive": RESULT_ROOT / "01_描述性分析",
    "feature_selection": RESULT_ROOT / "02_特征筛选",
    "model_development": RESULT_ROOT / "03_模型构建与迁移",
    "sensitivity": RESULT_ROOT / "04_消融与敏感性分析",
    "counterfactual": RESULT_ROOT / "05_反事实与治疗推荐",
    "dynamic": RESULT_ROOT / "06_动态模型",
    "reader_study": RESULT_ROOT / "07_读者研究",
    "prospective": RESULT_ROOT / "08_前瞻性验证",
    "tables": RESULT_ROOT / "09_论文表格",
}


def result_dir(section: str, create: bool = True) -> Path:
    """Return the canonical directory for an analysis section."""
    if section not in OUTPUT_DIRS:
        valid = ", ".join(sorted(OUTPUT_DIRS))
        raise KeyError(f"Unknown result section {section!r}; choose one of: {valid}")
    path = OUTPUT_DIRS[section]
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def result_file(section: str, filename: str, create: bool = True) -> Path:
    return result_dir(section, create=create) / filename


def candidate_result_files(section: str, filename: str) -> list[Path]:
    """Canonical location followed by the legacy flat result location."""
    return [result_file(section, filename, create=False), RESULT_ROOT / filename]

