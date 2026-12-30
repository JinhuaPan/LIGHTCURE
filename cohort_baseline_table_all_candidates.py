"""Build the LIGHTCURE cohort table from the complete feature-screening pools.

This is deliberately separate from the model-result tables.  It reads the
candidate lists in ``1特征筛选.py`` and reproduces the same development-cohort
missingness gate (50%) used before univariable screening.  Thus the output
contains every variable that entered feature screening, including variables
that were subsequently removed by univariable Cox, LASSO, or the final cap.

Outputs (all based on the supplied workbooks; no values are simulated):
  * CSV files for the baseline table, centre composition, candidate inventory,
    and provenance;
  * an Excel workbook with the same sheets;
  * a publication-style Word table with grouped headers and repeated headers.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_DATA_DIR = Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据")
DEFAULT_CODE_DIR = Path(r"D:\Python代码\IRE预测模型")
DEFAULT_OUTPUT_DIR = Path(r"D:\Python代码\IRE预测模型\output\LIGHTCURE_Cohort_Baseline_Table_AllCandidates")
SCREENING_SCRIPT = DEFAULT_CODE_DIR / "1特征筛选.py"


def _main_workbook(data_dir: Path) -> Path:
    """Use the repaired final workbook when it is present, otherwise legacy."""
    repaired = data_dir / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
    legacy = data_dir / "Sensitivity_Complete_With_Derived.xlsx"
    return repaired if repaired.is_file() else legacy

GROUP_ORDER = [
    "IRE main cohort",
    "RFA main cohort",
    "Reader study",
    "Prospective shadow validation",
]

GROUP_HEADERS = {
    "IRE main cohort": "IRE main cohort",
    "RFA main cohort": "RFA main cohort",
    "Reader study": "Reader study",
    "Prospective shadow validation": "Prospective shadow validation",
}

BINARY_LABELS = {
    "Sex": {"0": "Female", "1": "Male"},
    "Cirrhosis": {"0": "Absent", "1": "Present"},
    "Ascites": {"0": "Absent", "1": "Present"},
    "Portal_Hypertension": {"0": "Absent", "1": "Present"},
    "Recurrence_or_Primary": {"0": "Primary", "1": "Recurrent"},
    "Prior_Treatment": {"0": "No", "1": "Yes"},
    "subcapsular": {"0": "No", "1": "Yes"},
    "paravascular": {"0": "No", "1": "Yes"},
}
# A few source sheets encode aetiology as numeric codes, whereas the reader
# and prospective sheets contain free-text labels (including combinations such
# as ``HBV,脂肪肝``).  Collapse both representations to the compact categories
# used in the reference baseline table rather than printing every raw spelling
# as a separate level.
ETIOLOGY_LABELS = {"0": "Undetermined", "1": "HBV", "2": "HCV", "3": "NAFLD", "4": "ALC", "5": "PBC"}
LOCATION_LABELS = {"0": "Left lobe", "1": "Right lobe", "2": "Other"}

# Variables for which a compact numeric summary is clinically meaningful even
# when the observed values happen to be few in one cohort.
CONTINUOUS_HINTS = (
    "Age", "ALT", "AST", "Tbil", "Dbil", "Ibil", "Cr", "CEA", "CA_",
    "D_Dimer", "INR", "Platelet", "Albumin", "Ferritin", "WBC", "Neutrophil",
    "Lymphocyte", "Monocyte", "RBC", "Hemoglobin", "Fibrinogen", "aPTT", "TT",
    "PT", "Total_Protein", "GGT", "AFP", "ALBI", "PIVKA", "Maximum_diameter",
    "Working_years", "Stay_Days", "Size_mm", "Ratio", "NLR",
)


def _text(value: object) -> str:
    if pd.isna(value):
        return "Missing"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    return text if text else "Missing"


def _missing_mask(series: pd.Series) -> pd.Series:
    """Treat both spreadsheet blanks and true NaN cells as missing."""
    return series.isna() | series.astype(str).str.strip().eq("")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def _normalise_treatment(value: object) -> str | None:
    text = _text(value).upper()
    if text == "MISSING":
        return None
    if "IRE" in text or "不可逆" in text:
        return "IRE"
    if "RFA" in text or "射频" in text:
        return "RFA"
    return None


def _read_sources(data_dir: Path) -> dict[str, pd.DataFrame]:
    main_path = _main_workbook(data_dir)
    main = _clean_columns(pd.read_excel(main_path, sheet_name="Main_Imputed"))
    main["_Treatment_normalized"] = main["Treatment"].map(_normalise_treatment)
    reader = _clean_columns(pd.read_excel(data_dir / "Reader_study.xlsx", sheet_name="Sheet1"))
    reader["_Treatment_normalized"] = reader["Treatment"].map(_normalise_treatment)
    prospective = _clean_columns(pd.read_excel(data_dir / "Prospective_Validation.xlsx", sheet_name="Sheet2"))
    prospective["_Treatment_normalized"] = prospective["Treatment"].map(_normalise_treatment)
    return {
        "IRE main cohort": main[main["_Treatment_normalized"] == "IRE"].copy(),
        "RFA main cohort": main[main["_Treatment_normalized"] == "RFA"].copy(),
        "Reader study": reader.copy(),
        "Prospective shadow validation": prospective.copy(),
    }


def _literal_assignments(path: Path) -> dict[str, Any]:
    """Read literal list/scalar assignments without executing the screening script."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    out: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        try:
            out[target.id] = ast.literal_eval(node.value)
        except Exception:
            continue
    return out


def _ordered_union(*groups: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        for value in group:
            if value and value not in seen:
                out.append(value)
                seen.add(value)
    return out


def load_screening_candidates(code_dir: Path = DEFAULT_CODE_DIR) -> dict[str, Any]:
    """Extract the exact hard-coded screening pools from the user's script."""
    script = code_dir / "1特征筛选.py"
    literals = _literal_assignments(script)
    preop = _ordered_union(
        literals.get("baseline_preop_vars", []),
        literals.get("lab_preop_vars", []),
        literals.get("mri_preop_vars", []),
        literals.get("us_preop_vars", []),
    )
    postop = list(dict.fromkeys(literals.get("all_postop_vars_pool", [])))
    return {
        "preop": preop,
        "postop": postop,
        "all": _ordered_union(preop, postop),
        "max_missing_rate": float(literals.get("MAX_MISSING_RATE", 50.0)),
    }


def eligible_candidates(main: pd.DataFrame, candidates: dict[str, Any]) -> dict[str, Any]:
    """Reproduce the development mask and missingness gate in 1特征筛选.py."""
    center = main["Center"].astype(str)
    treatment = main["Treatment"].astype(str)
    development_mask = (
        center.str.contains(r"浙一|中心A|Zheyi", case=False, na=False, regex=True)
        & treatment.str.contains(r"RFA|射频", case=False, na=False, regex=True)
    )
    development = main.loc[development_mask].copy()
    max_missing = candidates["max_missing_rate"]

    def gate(pool: list[str]) -> tuple[list[str], pd.DataFrame]:
        rows = []
        available = []
        for var in pool:
            if var not in development.columns:
                continue
            rate = float(development[var].isna().mean() * 100)
            rows.append({"Variable": var, "Missing_Rate_development_%": rate, "Eligible": rate <= max_missing})
            if rate <= max_missing:
                available.append(var)
        return available, pd.DataFrame(rows)

    preop, preop_qc = gate(candidates["preop"])
    postop, postop_qc = gate(candidates["postop"])
    return {
        "development_n": len(development),
        "preop": preop,
        "postop": postop,
        "preop_qc": preop_qc,
        "postop_qc": postop_qc,
        "max_missing_rate": max_missing,
    }


def _timepoint(var: str) -> str:
    if "post1m" in var or var.startswith("POD1_"):
        return "Postoperative day 1 / month 1"
    if "post3m" in var:
        return "Postoperative month 3"
    if "post6m" in var or var.startswith("POD6M_"):
        return "Postoperative month 6"
    return "Preoperative"


def _pool(var: str, candidates: dict[str, Any]) -> str:
    return "Preoperative candidate pool" if var in candidates["preop"] else "Postoperative candidate pool"


def _pretty_name(var: str) -> str:
    exact = {
        "Age": "Age (years)", "Sex": "Sex", "Risk_Factors": "Risk factors",
        "Recurrence_or_Primary": "Disease presentation", "Number_of_lesions": "Number of tumours",
        "Maximum_diameter": "Maximum tumour diameter", "subcapsular": "Subcapsular",
        "paravascular": "Perivascular", "location": "Tumour location",
        "Preop_AFP": "AFP (preoperative)", "Preop_ALBI": "ALBI (preoperative)",
        "Preop_Platelet_Count": "Platelet count (preoperative)",
        "Complete_Ablation_post1m": "Complete ablation (1 month)",
        "Margil_Enhancement_post1m": "Margin enhancement (1 month)",
        "Complete_Ablation_post3m": "Complete ablation (3 months)",
        "Margil_Enhancement_post3m": "Margin enhancement (3 months)",
        "Complete_Ablation_post6m": "Complete ablation (6 months)",
        "Margil_Enhancement_post6m": "Margin enhancement (6 months)",
    }
    if var in exact:
        return exact[var]
    label = var.replace("_", " ").replace(" l", "l").replace("Dbil ", "Dbil ")
    label = re.sub(r"\bPOD1\b", "Postoperative day 1", label)
    label = re.sub(r"\bPOD6M\b", "Postoperative month 6", label)
    label = re.sub(r"\bpost1m\b", "1 month", label)
    label = re.sub(r"\bpost3m\b", "3 months", label)
    label = re.sub(r"\bpost6m\b", "6 months", label)
    return label


def _map_level(var: str, raw: object) -> str:
    key = _text(raw)
    if var == "Etiology":
        if key in ETIOLOGY_LABELS:
            return ETIOLOGY_LABELS[key]
        low = key.casefold()
        if any(token in low for token in ("hbv", "乙肝", "乙型肝炎")):
            return "HBV"
        if any(token in low for token in ("hcv", "丙肝", "丙型肝炎")):
            return "HCV"
        if any(token in low for token in ("nafld", "脂肪", "fatty")):
            return "NAFLD"
        if any(token in low for token in ("alc", "ald", "alcohol", "酒精")):
            return "ALC"
        if any(token in low for token in ("pbc", "胆汁", "biliary")):
            return "PBC"
        return "Undetermined"
    if var == "location":
        return LOCATION_LABELS.get(key, key)
    if var in BINARY_LABELS:
        return BINARY_LABELS[var].get(key, key)
    return key


def _numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _infer_kind(var: str, groups: dict[str, pd.DataFrame]) -> str:
    pooled = pd.concat([df[var] for df in groups.values() if var in df.columns], ignore_index=True) if any(var in df.columns for df in groups.values()) else pd.Series(dtype=object)
    if var in BINARY_LABELS or var in {"Etiology", "location", "Risk_Factors", "Child_Pugh", "Number_of_lesions"}:
        return "categorical"
    if any(h.lower() in var.lower() for h in CONTINUOUS_HINTS):
        return "continuous"
    numeric = _numeric_series(pooled).dropna()
    if not numeric.empty and numeric.nunique() <= 6 and numeric.min() >= 0:
        return "categorical"
    return "continuous" if pd.api.types.is_numeric_dtype(pooled) else "categorical"


def _fmt_number(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return f"{value:.2f}"


def _fmt_n_pct(n: int, denominator: int) -> str:
    return "NA" if denominator == 0 else f"{n} ({100.0*n/denominator:.1f})"


def _fmt_cont(series: pd.Series) -> str:
    x = _numeric_series(series).dropna()
    if x.empty:
        return "NA"
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return f"{_fmt_number(med)} [{_fmt_number(q1)}, {_fmt_number(q3)}]"


def _levels(var: str, groups: dict[str, pd.DataFrame]) -> list[str]:
    pieces = [df.loc[~_missing_mask(df[var]), var] for df in groups.values() if var in df.columns]
    if not pieces:
        return []
    pooled = pd.concat(pieces, ignore_index=True).map(lambda x: _map_level(var, x))
    present = set(pooled)
    if var in BINARY_LABELS:
        pref = list(BINARY_LABELS[var].values())
        return [x for x in pref if x in present] + sorted(present - set(pref))
    if var == "Etiology":
        pref = list(ETIOLOGY_LABELS.values())
        return [x for x in pref if x in present] + sorted(present - set(pref))
    if var == "location":
        pref = list(LOCATION_LABELS.values())
        return [x for x in pref if x in present] + sorted(present - set(pref))
    def _sort_key(value: object) -> tuple[int, object]:
        text = str(value)
        try:
            return (0, float(text))
        except (TypeError, ValueError):
            return (1, text)
    return sorted(present, key=_sort_key)


def _section_for(var: str) -> str:
    if _timepoint(var) == "Preoperative":
        return "Preoperative candidate variables"
    return f"{_timepoint(var)} candidate variables"


def build_baseline_table(groups: dict[str, pd.DataFrame], candidates: dict[str, Any]) -> pd.DataFrame:
    """Build all eligible candidate variables, not the final selected subset."""
    rows: list[dict[str, str]] = []
    last_section = None
    for var in candidates["preop"] + candidates["postop"]:
        section = _section_for(var)
        if section != last_section:
            section_row = {"Characteristic": section, "Level": ""}
            section_row.update({name: "" for name in GROUP_ORDER})
            rows.append(section_row)
            last_section = section
        label = _pretty_name(var)
        kind = _infer_kind(var, groups)
        available_any = any(var in df.columns for df in groups.values())
        if not available_any:
            row = {"Characteristic": label, "Level": "Not available in supplied cohort"}
            row.update({name: "NA" for name in GROUP_ORDER})
            rows.append(row)
            continue
        if kind == "continuous":
            row = {"Characteristic": label, "Level": "Median [IQR]"}
            for name, df in groups.items():
                row[name] = _fmt_cont(df[var]) if var in df.columns else "NA"
            rows.append(row)
        else:
            levels = _levels(var, groups)
            first = True
            for level in levels:
                row = {"Characteristic": label if first else "", "Level": level}
                for name, df in groups.items():
                    if var not in df.columns:
                        row[name] = "NA"
                    else:
                        mapped = df[var].map(lambda x: _map_level(var, x) if pd.notna(x) else "Missing")
                        row[name] = _fmt_n_pct(int((mapped == level).sum()), len(df))
                rows.append(row)
                first = False
        # Keep missingness visible, as in the supplied reference table.
        if any(var in df.columns and _missing_mask(df[var]).any() for df in groups.values()):
            missing = {"Characteristic": "", "Level": "Missing"}
            for name, df in groups.items():
                missing[name] = _fmt_n_pct(int(_missing_mask(df[var]).sum()), len(df)) if var in df.columns else "NA"
            rows.append(missing)
    return pd.DataFrame(rows, columns=["Characteristic", "Level", *GROUP_ORDER])


def build_center_composition(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    centers: set[str] = set()
    for df in groups.values():
        if "Center" in df.columns:
            centers.update(_text(x) for x in df["Center"].dropna().unique())
    total = {c: sum(int(df.get("Center", pd.Series(dtype=object)).map(_text).eq(c).sum()) for df in groups.values()) for c in centers}
    rows: list[dict[str, str]] = []
    for center in sorted(centers, key=lambda c: (-total[c], c)):
        row = {"Center (source label)": center}
        for name, df in groups.items():
            row[name] = _fmt_n_pct(int(df["Center"].map(_text).eq(center).sum()), len(df)) if "Center" in df.columns else "NA"
        rows.append(row)
    return pd.DataFrame(rows, columns=["Center (source label)", *GROUP_ORDER])


def build_inventory(groups: dict[str, pd.DataFrame], candidates: dict[str, Any], eligibility: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for var in candidates["all"]:
        pool = "Preoperative" if var in candidates["preop"] else "Postoperative"
        eligible = var in eligibility["preop"] or var in eligibility["postop"]
        dev_qc = eligibility["preop_qc"] if pool == "Preoperative" else eligibility["postop_qc"]
        q = dev_qc.loc[dev_qc["Variable"] == var]
        dev_missing = float(q["Missing_Rate_development_%"].iloc[0]) if not q.empty else np.nan
        present = [name for name, df in groups.items() if var in df.columns]
        rows.append({
            "Candidate variable": var,
            "Display label": _pretty_name(var),
            "Pool": pool,
            "Timepoint": _timepoint(var),
            "Data type": _infer_kind(var, groups),
            "Eligible after development missingness gate": "Yes" if eligible else "No",
            "Development missingness (%)": round(dev_missing, 2) if np.isfinite(dev_missing) else "Not present in development sheet",
            "Present in cohorts": "; ".join(present) if present else "None",
        })
    return pd.DataFrame(rows)


def build_provenance(groups: dict[str, pd.DataFrame], data_dir: Path, code_dir: Path, candidates: dict[str, Any], eligibility: dict[str, Any]) -> pd.DataFrame:
    reader = groups["Reader study"]
    prospective = groups["Prospective shadow validation"]
    reader_counts = reader.get("_Treatment_normalized", pd.Series(dtype="object")).value_counts()
    reader_ire = int(reader_counts.get("IRE", 0))
    reader_rfa = int(reader_counts.get("RFA", 0))
    reader_centres = int(reader["Center"].nunique(dropna=True)) if "Center" in reader.columns else 0
    prospective_centres = int(prospective["Center"].nunique(dropna=True)) if "Center" in prospective.columns else 0
    return pd.DataFrame([
        {"Item": "Source main workbook", "Value": str(_main_workbook(data_dir))},
        {"Item": "Main sheet", "Value": "Main_Imputed; normalized Treatment split into IRE and RFA"},
        {"Item": "Reader workbook/sheet", "Value": str(data_dir / "Reader_study.xlsx") + f" | Sheet1 ({len(reader)} cases; IRE={reader_ire}, RFA={reader_rfa}; centres={reader_centres})"},
        {"Item": "Reader Sheet2", "Value": "Not used; the canonical reader cohort is read from Sheet1"},
        {"Item": "Prospective workbook/sheet", "Value": str(data_dir / "Prospective_Validation.xlsx") + f" | Sheet2 ({len(prospective)} cases; centres={prospective_centres})"},
        {"Item": "Screening script", "Value": str(code_dir / "1特征筛选.py")},
        {"Item": "Candidate definition", "Value": "All variables in baseline_preop_vars + lab_preop_vars + mri_preop_vars + us_preop_vars + all_postop_vars_pool"},
        {"Item": "Eligibility definition", "Value": f"Same development mask as screening script; missingness ≤ {eligibility['max_missing_rate']:.1f}%"},
        {"Item": "Development cohort", "Value": f"Center contains 浙一/中心A/Zheyi and Treatment contains RFA; n={eligibility['development_n']}"},
        {"Item": "Table denominator", "Value": "All rows in each displayed cohort; missingness is reported and not re-imputed"},
        {"Item": "Preoperative hard-coded candidates", "Value": str(len(candidates['preop']))},
        {"Item": "Postoperative hard-coded candidates", "Value": str(len(candidates['postop']))},
        {"Item": "Eligible preoperative candidates", "Value": str(len(eligibility['preop']))},
        {"Item": "Eligible postoperative candidates", "Value": str(len(eligibility['postop']))},
        *({"Item": f"{name} N", "Value": str(len(groups[name]))} for name in GROUP_ORDER),
    ])


def _set_cell_shading(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def _set_cell_border(cell, color: str = "000000", sz: str = "6") -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:color"), color)


def _repeat_header(row) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tr_pr = row._tr.get_or_add_trPr()
    tag = OxmlElement("w:tblHeader")
    tag.set(qn("w:val"), "true")
    tr_pr.append(tag)


def _cell_text(cell, text: str, bold: bool = False, size: float = 7.1, color: str = "000000") -> None:
    from docx.shared import Pt, RGBColor
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.line_spacing = 0.95
    run = p.add_run(str(text))
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def _style_table(table, header_rows: int = 1) -> None:
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.shared import Pt
    for idx, row in enumerate(table.rows):
        if idx < header_rows:
            _repeat_header(row)
        for cell in row.cells:
            _set_cell_border(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if idx < header_rows:
                _set_cell_shading(cell, "D9D9C7")
            elif idx % 2 == 0:
                _set_cell_shading(cell, "F3F2EA")
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)


def _add_reference_header(table, groups: dict[str, pd.DataFrame]) -> None:
    """Three-level header inspired by the supplied Nature-style table."""
    hdr = table.rows[0].cells
    hdr[0].merge(hdr[0])
    hdr[0].text = "Characteristics"
    hdr[1].merge(hdr[4])
    hdr[1].text = "LIGHTCURE datasets"
    row1 = table.add_row().cells
    row1[0].text = ""
    for j, name in enumerate(GROUP_ORDER, 1):
        row1[j].text = GROUP_HEADERS[name]
    row2 = table.add_row().cells
    row2[0].text = ""
    centre_counts = {
        name: (int(df["Center"].nunique(dropna=True)) if "Center" in df.columns else 0)
        for name, df in groups.items()
    }
    reader_counts = groups["Reader study"].get("_Treatment_normalized", pd.Series(dtype="object")).value_counts()
    reader_ire = int(reader_counts.get("IRE", 0))
    reader_rfa = int(reader_counts.get("RFA", 0))
    details = {
        "IRE main cohort": f"Main cohort\nN={len(groups['IRE main cohort'])}\n{centre_counts['IRE main cohort']} centres",
        "RFA main cohort": f"Main cohort\nN={len(groups['RFA main cohort'])}\n{centre_counts['RFA main cohort']} centres",
        "Reader study": f"Reader cohort\nN={len(groups['Reader study'])}\nIRE={reader_ire}; RFA={reader_rfa}; {centre_counts['Reader study']} centres",
        "Prospective shadow validation": f"Shadow validation\nN={len(groups['Prospective shadow validation'])}\n{centre_counts['Prospective shadow validation']} centres",
    }
    for j, name in enumerate(GROUP_ORDER, 1):
        row2[j].text = details[name]
    for row in table.rows[:3]:
        for cell in row.cells:
            _cell_text(cell, cell.text, bold=True, size=7.2)


def _add_df_table(doc, df: pd.DataFrame, groups: dict[str, pd.DataFrame], title: str, include_header: bool = True) -> None:
    from docx.shared import Inches, Pt
    if title:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(title)
        r.font.name = "Arial"
        r.font.size = Pt(8.5)
        r.bold = True
    table = doc.add_table(rows=1, cols=5)
    table.autofit = False
    _add_reference_header(table, groups) if include_header else None
    # Remove the unused Level column from the visual table by combining it with
    # the characteristic column; the CSV/XLSX retain both machine-readable fields.
    for row_values in df.itertuples(index=False, name=None):
        characteristic, level = row_values[0], row_values[1]
        values = list(row_values[2:])
        cells = table.add_row().cells
        label = str(characteristic or "")
        if level:
            label = f"{label}\n  {level}" if label else f"  {level}"
        _cell_text(cells[0], label, bold=bool(label and not level), size=6.9)
        for j, value in enumerate(values, 1):
            _cell_text(cells[j], str(value), size=6.8)
        if label and not level and all(str(x) == "" for x in values):
            for cell in cells:
                _set_cell_shading(cell, "E6E4D6")
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.bold = True
    _style_table(table, 3 if include_header else 1)
    widths = [Inches(2.35), Inches(1.72), Inches(1.72), Inches(1.72), Inches(1.72)]
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = width


def make_docx(center_table: pd.DataFrame, baseline_table: pd.DataFrame, inventory: pd.DataFrame, groups: dict[str, pd.DataFrame], provenance: pd.DataFrame, output: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    sec.top_margin = Inches(0.35); sec.bottom_margin = Inches(0.35)
    sec.left_margin = Inches(0.35); sec.right_margin = Inches(0.35)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = title.add_run("Table 1 | Baseline characteristics of patients with HCC in the IRE, RFA, reader-study, and prospective shadow-validation cohorts")
    r.font.name = "Arial"; r.font.size = Pt(11); r.bold = True
    intro = doc.add_paragraph("All displayed rows are variables in the hard-coded feature-screening candidate pools; variables removed later by the missingness gate, univariable Cox, LASSO, or the final variable cap are retained. Data are presented as n (%) or median [IQR].")
    for r in intro.runs:
        r.font.name = "Arial"; r.font.size = Pt(7.4)

    _add_df_table(doc, baseline_table, groups, "Baseline characteristics and all eligible feature-screening candidates")
    doc.add_page_break()
    center_for_doc = center_table.rename(columns={"Center (source label)": "Characteristic"}).copy()
    center_for_doc.insert(1, "Level", "")
    center_for_doc = center_for_doc[["Characteristic", "Level", *GROUP_ORDER]]
    _add_df_table(doc, center_for_doc, groups, "Cohort centre composition")
    doc.add_page_break()
    p = doc.add_paragraph(); r = p.add_run("Supplementary inventory of candidate variables"); r.bold = True; r.font.name = "Arial"; r.font.size = Pt(9)
    inv = doc.add_table(rows=1, cols=len(inventory.columns)); inv.autofit = False
    for j, col in enumerate(inventory.columns):
        _cell_text(inv.rows[0].cells[j], col, bold=True, size=6.8)
    for values in inventory.itertuples(index=False, name=None):
        cells = inv.add_row().cells
        for j, value in enumerate(values):
            _cell_text(cells[j], str(value), size=6.3)
    _style_table(inv, 1)
    for row in inv.rows:
        for cell in row.cells: cell.width = Inches(1.35)
    foot = doc.add_paragraph()
    foot.paragraph_format.space_before = Pt(4)
    foot.add_run("Source and cohort notes. ").bold = True
    foot.add_run("The development missingness gate and candidate lists were read from 1特征筛选.py. Reader Sheet1 and prospective Sheet2 were used as the canonical source sheets. Centre labels are retained exactly as recorded; no artificial centre A/B/C labels were created.")
    for r in foot.runs:
        r.font.name = "Arial"; r.font.size = Pt(7)
    doc.save(output)


def write_xlsx(center_table: pd.DataFrame, baseline_table: pd.DataFrame, inventory: pd.DataFrame, provenance: pd.DataFrame, output: Path, groups: dict[str, pd.DataFrame]) -> None:
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    ws = wb.active; ws.title = "Table 1 all candidates"
    ws.append(["Table 1 | Baseline characteristics — all feature-screening candidates"])
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(baseline_table.columns))
    ws.append(list(baseline_table.columns))
    for row in baseline_table.itertuples(index=False, name=None): ws.append(list(row))
    wc = wb.create_sheet("Center composition")
    wc.append(["Cohort centre composition"]); wc.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(center_table.columns))
    wc.append(list(center_table.columns))
    for row in center_table.itertuples(index=False, name=None): wc.append(list(row))
    wi = wb.create_sheet("Candidate inventory")
    wi.append(list(inventory.columns))
    for row in inventory.itertuples(index=False, name=None): wi.append(list(row))
    wp = wb.create_sheet("Data provenance")
    wp.append(list(provenance.columns))
    for row in provenance.itertuples(index=False, name=None): wp.append(list(row))
    wb.save(output)
    # Reference-like pale khaki header and black rules.
    wb = load_workbook(output)
    header_fill = PatternFill("solid", fgColor="D9D9C7")
    section_fill = PatternFill("solid", fgColor="E6E4D6")
    alt_fill = PatternFill("solid", fgColor="F3F2EA")
    thin = Side(style="thin", color="000000")
    border = Border(top=thin, bottom=thin)
    for ws in wb.worksheets:
        ws.freeze_panes = "A3" if ws.title.startswith("Table") else "A2"
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                cell.border = border
                cell.font = Font(name="Arial", size=8)
        header_row = 2 if ws.title.startswith("Table") else 1
        for cell in ws[header_row]:
            cell.fill = header_fill; cell.font = Font(name="Arial", size=8, bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r in range(header_row + 1, ws.max_row + 1):
            if r % 2 == 0:
                for cell in ws[r]: cell.fill = alt_fill
            if ws.title.startswith("Table") and str(ws.cell(r, 1).value or "").endswith("candidate variables") and not ws.cell(r, 2).value:
                for cell in ws[r]: cell.fill = section_fill; cell.font = Font(name="Arial", size=8, bold=True)
        for i, col in enumerate(ws.iter_cols(1, ws.max_column), 1):
            max_len = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(36, max(12, max_len + 2))
    wb.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--code-dir", type=Path, default=DEFAULT_CODE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups = _read_sources(args.data_dir)
    empty_groups = [name for name, frame in groups.items() if frame.empty]
    if empty_groups:
        raise ValueError(f"以下队列为空，请检查工作簿、工作表或 Treatment 标签：{empty_groups}")
    candidates = load_screening_candidates(args.code_dir)
    # Display the complete hard-coded candidate pools.  The inventory records
    # which candidates passed the script's development missingness gate; this
    # keeps the table faithful to the user's request for every variable
    # considered during screening rather than only the final eligible subset.
    main = _clean_columns(pd.read_excel(args.data_dir / "Sensitivity_Complete_With_Derived.xlsx", sheet_name="Main_Imputed"))
    eligibility = eligible_candidates(main, candidates)
    baseline = build_baseline_table(groups, candidates)
    centers = build_center_composition(groups)
    inventory = build_inventory(groups, candidates, eligibility)
    provenance = build_provenance(groups, args.data_dir, args.code_dir, candidates, eligibility)
    baseline.to_csv(args.output_dir / "cohort_baseline_table_all_screening_candidates.csv", index=False, encoding="utf-8-sig")
    centers.to_csv(args.output_dir / "cohort_center_composition.csv", index=False, encoding="utf-8-sig")
    inventory.to_csv(args.output_dir / "candidate_variable_inventory.csv", index=False, encoding="utf-8-sig")
    provenance.to_csv(args.output_dir / "data_provenance.csv", index=False, encoding="utf-8-sig")
    write_xlsx(centers, baseline, inventory, provenance, args.output_dir / "LIGHTCURE_Cohort_Baseline_Table_AllCandidates.xlsx", groups)
    make_docx(centers, baseline, inventory, groups, provenance, args.output_dir / "LIGHTCURE_Cohort_Baseline_Table_AllCandidates.docx")
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "development_n": eligibility["development_n"],
        "hard_coded_preop": len(candidates["preop"]),
        "hard_coded_postop": len(candidates["postop"]),
        "eligible_preop": len(eligibility["preop"]),
        "eligible_postop": len(eligibility["postop"]),
        "baseline_rows": len(baseline),
        "center_rows": len(centers),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
