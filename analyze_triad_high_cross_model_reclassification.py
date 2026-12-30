"""Reproduce the exploratory all-three-markers-high cross-model analysis.

The analysis selects patients at high risk under the model for the treatment
they actually received and with all three observed heat-tolerance markers above
their treatment-arm-specific medians. It then compares the two locked
treatment-specific model scores. The Kaplan-Meier panels show outcomes under
the treatment actually received; they do not estimate a post-switch outcome.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(r"D:\Python代码\IRE预测模型")
OUT = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐"
PRED = OUT / "IHC_Model_Risk_Export" / "IHC_Model_Predictions_RawComplete.csv"
META = OUT / "IHC_Model_Risk_Export" / "IHC_Model_Risk_Export_Metadata.json"
RAW_BOOK = Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据\Sensitivity_Complete_With_Derived.xlsx")
REPAIRED_BOOK = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
SHEET = "Main_Imputed"
RFA_CUTOFF = 0.0869873723246038
IRE_CUTOFF = 0.0118193124873024
BOOTSTRAPS = 10_000
SEED = 20261104

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
TAG = "{" + NS + "}"


def _column_index(cell_ref: str) -> int:
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter) - 64
    return value


def _read_xlsx_targets(path: Path, sheet_name: str, targets: set[str]) -> dict[int, dict[str, object]]:
    """Read selected fields from sheet1 without loading the large workbook."""
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.findall(".//" + TAG + "t"))
                      for si in root.findall(TAG + "si")]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        sheet_path = None
        for sheet in workbook.findall(".//" + TAG + "sheet"):
            if sheet.attrib["name"] == sheet_name:
                rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                target = rel_map[rel_id].replace("\\", "/")
                if target.startswith("/"):
                    sheet_path = target.lstrip("/")
                elif target.startswith("xl/"):
                    sheet_path = target
                else:
                    sheet_path = "xl/" + target
                break
        if sheet_path is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {path}")
        result: dict[int, dict[str, object]] = {}
        positions: dict[str, int] | None = None
        with archive.open(sheet_path) as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != TAG + "row":
                    continue
                row_number = int(row.attrib.get("r", "0"))
                cells: dict[int, object] = {}
                for cell in row.findall(TAG + "c"):
                    col = _column_index(cell.attrib.get("r", "A1"))
                    cell_type = cell.attrib.get("t")
                    if cell_type == "inlineStr":
                        value = "".join(t.text or "" for t in cell.findall(".//" + TAG + "t"))
                    else:
                        node = cell.find(TAG + "v")
                        value = node.text if node is not None else None
                        if value is not None and cell_type == "s":
                            value = shared[int(value)]
                    cells[col] = value
                if row_number == 1:
                    positions = {str(v): col for col, v in cells.items() if str(v) in targets}
                    missing = targets - positions.keys()
                    if missing:
                        raise KeyError(f"Missing columns in {path}: {sorted(missing)}")
                elif row_number > 1:
                    if positions is None:
                        raise RuntimeError("Header row was not read before data rows")
                    result[row_number - 1] = {name: cells.get(col) for name, col in positions.items()}
                row.clear()
        return result


def _to_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _wilson_binomial_ci(successes: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _bootstrap_median_ci(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True)
    medians = np.median(draws, axis=1)
    return tuple(np.quantile(medians, [0.025, 0.975]).astype(float))


def _km_summary(time: np.ndarray, event: np.ndarray, horizon: float = 24.0) -> dict[str, object]:
    valid = np.isfinite(time) & (time > 0) & np.isfinite(event)
    time, event = time[valid], event[valid].astype(int)
    if len(time) == 0:
        return {"km": None, "n": 0, "events": 0, "ltp": float("nan"), "lo": float("nan"), "hi": float("nan")}
    unique_times = np.unique(time)
    timeline = np.concatenate(([0.0], unique_times))
    survival = [1.0]
    lower = [1.0]
    upper = [1.0]
    at_risk = len(time)
    current_survival = 1.0
    greenwood = 0.0
    for t in unique_times:
        deaths = int(((time == t) & (event == 1)).sum())
        censored = int(((time == t) & (event == 0)).sum())
        if deaths:
            current_survival *= 1.0 - deaths / at_risk
            if at_risk > deaths:
                greenwood += deaths / (at_risk * (at_risk - deaths))
            elif current_survival == 0:
                greenwood = float("inf")
        survival.append(current_survival)
        if current_survival <= 0:
            lower.append(0.0); upper.append(0.0)
        elif current_survival >= 1:
            lower.append(1.0); upper.append(1.0)
        else:
            loglog = math.log(-math.log(current_survival))
            se = math.sqrt(greenwood) / abs(math.log(current_survival))
            lower.append(math.exp(-math.exp(loglog + 1.959963984540054 * se)))
            upper.append(math.exp(-math.exp(loglog - 1.959963984540054 * se)))
        at_risk -= deaths + censored
    timeline_arr = np.asarray(timeline, dtype=float)
    surv_arr = np.asarray(survival, dtype=float)
    lower_arr, upper_arr = np.asarray(lower), np.asarray(upper)
    pos = max(0, min(int(np.searchsorted(timeline_arr, horizon, side="right") - 1), len(surv_arr) - 1))
    s24, low_s, high_s = float(surv_arr[pos]), float(lower_arr[pos]), float(upper_arr[pos])
    curve = {"timeline": timeline_arr, "survival": surv_arr, "lower": lower_arr, "upper": upper_arr,
             "durations": time}
    return {"km": curve, "n": len(time), "events": int(event.sum()), "ltp": 1 - s24,
            "lo": 1 - high_s, "hi": 1 - low_s}


def _paired_panel(ax: plt.Axes, group: pd.DataFrame, own_col: str, alt_col: str,
                  alt_cutoff: float, title: str, color: str) -> None:
    own = group[own_col].to_numpy(float)
    alt = group[alt_col].to_numpy(float)
    rng = np.random.default_rng(SEED + len(group))
    jitter = rng.uniform(-0.06, 0.06, size=len(group))
    for i, (left, right) in enumerate(zip(own, alt)):
        ax.plot([1 + jitter[i], 2 + jitter[i]], [left, right], color="#AAB2B9", alpha=0.32, lw=0.65, zorder=1)
    ax.scatter(1 + jitter, own, s=17, color=color, alpha=0.66, edgecolor="white", linewidth=0.25, zorder=2)
    ax.scatter(2 + jitter, alt, s=17, color="#3B82A0", alpha=0.68, edgecolor="white", linewidth=0.25, zorder=2)
    for x, values in [(1, own), (2, alt)]:
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.vlines(x, q1, q3, color="#1D2935", lw=3.0, zorder=3)
        ax.hlines(median, x - 0.12, x + 0.12, color="#101820", lw=1.8, zorder=4)
    ax.axhline(alt_cutoff, color="#3B82A0", linestyle=(0, (4, 2)), lw=1.0,
               label=f"Alternate-model high-risk threshold ({alt_cutoff:.3f})")
    ax.set_xticks([1, 2], [f"Model for received treatment\nmedian {np.median(own):.3f}",
                            f"Other-treatment model\nmedian {np.median(alt):.3f}"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Calibrated model-assigned LTP probability")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=8.4, pad=7)
    ax.grid(axis="y", color="#DDE2E6", lw=.7, alpha=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)


def _km_panel(ax: plt.Axes, summary: dict[str, object], arm: str, color: str) -> None:
    km = summary["km"]
    if km is None:
        ax.text(.5, .5, "No classifiable follow-up", transform=ax.transAxes, ha="center", va="center")
        return
    ax.step(km["timeline"], km["survival"], where="post", color=color, linewidth=1.9)
    ax.fill_between(km["timeline"], km["lower"], km["upper"], step="post", color=color, alpha=.18, linewidth=0)
    ax.axvline(24, color="#6B7280", linestyle=(0, (4, 2)), lw=1.0)
    ax.scatter([24], [1 - summary["ltp"]], s=26, color=color, zorder=4)
    label = (f"24-month LTP: {100*summary['ltp']:.1f}% "
             f"(95% CI {100*summary['lo']:.1f}–{100*summary['hi']:.1f}%)\n"
             f"n={summary['n']}; events={summary['events']}\nObserved treatment: {arm}")
    ax.text(.03, .04, label, transform=ax.transAxes, fontsize=7.5, va="bottom", color="#333333")
    ax.set_xlim(0, max(36, min(90, float(np.max(km["durations"])) * 1.02)))
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Follow-up (months)")
    ax.set_ylabel("LTP-free survival")
    ax.set_title(f"Observed survival in selected {arm} recipients", loc="left", fontweight="bold", fontsize=9.5)
    ax.grid(color="#E2E5E8", lw=.6, alpha=.75)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(META.read_text(encoding="utf-8"))
    assert metadata["raw_complete_n"] == 1150
    assert metadata["raw_complete_by_arm"] == {"RFA": 900, "IRE": 250}
    assert math.isclose(metadata["thresholds"]["RFA"], RFA_CUTOFF, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(metadata["thresholds"]["IRE"], IRE_CUTOFF, rel_tol=0, abs_tol=1e-12)

    pred = pd.read_csv(PRED, encoding="utf-8-sig")
    assert len(pred) == 1150
    assert int((pred["Treatment"] == "RFA").sum()) == 900
    assert int((pred["Treatment"] == "IRE").sum()) == 250
    assert pred[["HSP70", "HIF_1A", "BCL_2"]].notna().all().all(), "IHC markers must be observed, not imputed"
    assert (pred["row_index"].to_numpy(dtype=int) == pred["score_row_index"].to_numpy(dtype=int)).all()

    raw_fields = {"Treatment", "Center", "LTP_status", "LTP_time_months", "Duration_of_follow_up_(months)"}
    verified_fields = {"Treatment", "Center", "LTP_status", "Verified_Follow_Up_Months"}
    raw = _read_xlsx_targets(RAW_BOOK, SHEET, raw_fields)
    verified = _read_xlsx_targets(REPAIRED_BOOK, SHEET, verified_fields)
    assert len(raw) == 5228 and len(verified) == 5228
    for idx in range(1, 5229):
        for key in ("Treatment", "Center", "LTP_status"):
            assert str(raw[idx][key]).strip() == str(verified[idx][key]).strip(), (idx, key)

    # Existing arm-specific median-positive flags make “all three high” explicit
    # without replacing the separately reported composite triad analysis.
    all_three_high = pred[["HSP70_positive", "HIF_1A_positive", "BCL_2_positive"]].astype(bool).all(axis=1)
    pred["all_three_markers_high"] = all_three_high
    configs = {
        "RFA": {"own": "P_RFA_calibrated", "alt": "P_IRE_calibrated", "own_cutoff": RFA_CUTOFF,
                "alt_cutoff": IRE_CUTOFF, "color": "#C95745"},
        "IRE": {"own": "P_IRE_calibrated", "alt": "P_RFA_calibrated", "own_cutoff": IRE_CUTOFF,
                "alt_cutoff": RFA_CUTOFF, "color": "#428BB7"},
    }

    cases: dict[str, pd.DataFrame] = {}
    centers_by_arm: dict[str, set[str]] = {}
    km_summaries: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    detailed: list[dict[str, object]] = []
    for arm, config in configs.items():
        arm_mask = pred["Treatment"].eq(arm)
        high_mask = pred[config["own"]].ge(config["own_cutoff"])
        selected = pred.loc[arm_mask & high_mask & all_three_high].copy()
        assert len(selected) > 0, f"No selected patients for {arm}"
        own = selected[config["own"]].to_numpy(float)
        alt = selected[config["alt"]].to_numpy(float)
        delta = alt - own
        lower_n = int((delta < 0).sum())
        lower_ci = _wilson_binomial_ci(lower_n, len(delta))
        below_alt_n = int((alt < config["alt_cutoff"]).sum())
        boot_lo, boot_hi = _bootstrap_median_ci(delta)

        rows.append({
            "actual_treatment": arm,
            "selection": "locked own-model high risk AND all three observed markers above arm-specific median",
            "raw_complete_arm_n": int(arm_mask.sum()),
            "own_model_high_n": int((arm_mask & high_mask).sum()),
            "all_three_markers_high_n": int((arm_mask & all_three_high).sum()),
            "selected_n": len(selected),
            "own_model_median": float(np.median(own)),
            "own_model_q1": float(np.quantile(own, .25)),
            "own_model_q3": float(np.quantile(own, .75)),
            "alternate_model_median": float(np.median(alt)),
            "alternate_model_q1": float(np.quantile(alt, .25)),
            "alternate_model_q3": float(np.quantile(alt, .75)),
            "median_alternate_minus_own": float(np.median(delta)),
            "median_difference_bootstrap_95ci_low": boot_lo,
            "median_difference_bootstrap_95ci_high": boot_hi,
            "alternate_score_lower_n": lower_n,
            "alternate_score_lower_pct": 100 * lower_n / len(delta),
            "alternate_score_lower_wilson95ci_low_pct": 100 * lower_ci[0],
            "alternate_score_lower_wilson95ci_high_pct": 100 * lower_ci[1],
            "below_alternate_locked_threshold_n": below_alt_n,
            "below_alternate_locked_threshold_pct": 100 * below_alt_n / len(alt),
            "alternate_locked_threshold": config["alt_cutoff"],
            "interpretation": "cross-model score contrast; not an observed post-switch outcome or causal treatment effect",
        })

        selected["selected_arm"] = arm
        selected["own_score"] = own
        selected["alternate_score"] = alt
        selected["score_difference_alternate_minus_own"] = delta
        cases[arm] = selected
        centers_by_arm[arm] = set(selected["Center"].dropna().astype(str))

        outcomes: list[dict[str, object]] = []
        event_time_excluded_n = 0
        for row in selected.itertuples(index=False):
            ordinal = int(row.row_index) + 1
            src = raw[ordinal]
            ver = verified[ordinal]
            assert str(src["Treatment"]).strip() == arm
            assert str(src["Center"]).strip() == str(row.Center).strip()
            assert int(float(src["LTP_status"])) == int(row.LTP_status)
            event = int(float(src["LTP_status"]))
            follow = _to_float(ver["Verified_Follow_Up_Months"])
            event_time = _to_float(src["LTP_time_months"])
            if event == 1:
                if not math.isfinite(follow) or follow <= 0 or not math.isfinite(event_time) or event_time <= 0:
                    # Do not invent an event time. The subject remains in the
                    # paired-score analysis but is excluded from the survival
                    # curve because its event timing is unavailable.
                    event_time_excluded_n += 1
                    continue
                if event_time <= follow:
                    time = event_time
                else:
                    raise ValueError(f"Event time exceeds verified follow-up for row_index={row.row_index}: {event_time}, verified={follow}")
            else:
                time = follow
            if not math.isfinite(time) or time <= 0:
                raise ValueError(f"Invalid follow-up for row_index={row.row_index}: {time}")
            outcomes.append({"time": time, "event": event})
            detailed.append({
                "arm": arm,
                "row_index": int(row.row_index),
                "all_three_markers_high": True,
                "own_model_score": float(row.own_score),
                "alternate_model_score": float(row.alternate_score),
                "alternate_minus_own": float(row.score_difference_alternate_minus_own),
                "actual_LTP_status": event,
                "actual_follow_up_months": time if event == 0 or (math.isfinite(event_time) and event_time > 0) else float("nan"),
                "outcome_interpretation": "factual treatment received; not post-switch outcome",
            })
        outcome_frame = pd.DataFrame(outcomes)
        km_summaries[arm] = _km_summary(outcome_frame["time"].to_numpy(), outcome_frame["event"].to_numpy())
        rows[-1].update({
            "actual_treatment_events": km_summaries[arm]["events"],
            "actual_treatment_followup_n": km_summaries[arm]["n"],
            "survival_event_time_unclassifiable_n": event_time_excluded_n,
            "observed_24m_LTP_KM_pct": 100 * km_summaries[arm]["ltp"],
            "observed_24m_LTP_KM_95ci_low_pct": 100 * km_summaries[arm]["lo"],
            "observed_24m_LTP_KM_95ci_high_pct": 100 * km_summaries[arm]["hi"],
        })

    shared_centers = centers_by_arm["RFA"] & centers_by_arm["IRE"]
    for row in rows:
        arm = row["actual_treatment"]
        row["selected_centres_n"] = len(centers_by_arm[arm])
        row["shared_centres_n"] = len(shared_centers)
        row["selected_n_at_shared_centres"] = int(cases[arm]["Center"].astype(str).isin(shared_centers).sum())

    summary_path = OUT / "TriadHigh_CrossModel_Reclassification_Summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    detail_path = OUT / "TriadHigh_CrossModel_Reclassification_CaseData.csv"
    pd.DataFrame(detailed).to_csv(detail_path, index=False, encoding="utf-8-sig")

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 10,
        "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    # Main-text panel j: paired scores for the two treatment-specific models.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), constrained_layout=True)
    panels = [
        ("RFA", cases["RFA"], "P_RFA_calibrated", "P_IRE_calibrated", IRE_CUTOFF,
         f"RFA received (n={len(cases['RFA'])})\nHigh RFA-model risk; all markers above median", "#C95745"),
        ("IRE", cases["IRE"], "P_IRE_calibrated", "P_RFA_calibrated", RFA_CUTOFF,
         f"IRE received (n={len(cases['IRE'])})\nHigh IRE-model risk; all markers above median", "#428BB7"),
    ]
    for ax, (_, group, own_col, alt_col, cutoff, title, color) in zip(axes, panels):
        _paired_panel(ax, group, own_col, alt_col, cutoff, title, color)
    fig.suptitle("Cross-model scores in high-risk, three-marker-high subgroups", fontsize=10.5, fontweight="bold")
    fig.text(.5, -.015,
             "Each line links the two model scores for one patient. Marker-high status means above the treatment-arm-specific median. "
             "Scores are model estimates, not observed outcomes after switching treatment.",
             ha="center", va="top", fontsize=7.5, color="#4B5563", wrap=True)
    fig.savefig(OUT / "Figure5j_TriadHigh_CrossModelScores.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "Figure5j_TriadHigh_CrossModelScores.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Supplementary panel j: score contrasts plus factual-treatment survival.
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), constrained_layout=True)
    for ax, (_, group, own_col, alt_col, cutoff, title, color) in zip(axes[0], panels):
        _paired_panel(ax, group, own_col, alt_col, cutoff, title, color)
    _km_panel(axes[1, 0], km_summaries["RFA"], "RFA", "#C95745")
    _km_panel(axes[1, 1], km_summaries["IRE"], "IRE", "#428BB7")
    fig.suptitle("Cross-model risk scores and observed LTP-free survival in the all-three-marker-high subgroups",
                 fontsize=12, fontweight="bold")
    fig.text(.5, -.012,
             "Top: paired estimates from the locked RFA- and IRE-specific models. Bottom: Kaplan–Meier outcomes under the treatment actually received. "
             "Neither score contrasts nor these observational curves estimate the outcome after a treatment switch.",
             ha="center", va="top", fontsize=7.5, color="#4B5563", wrap=True)
    fig.savefig(OUT / "SupplementaryFigureS47j_TriadHigh_CrossModelAndObservedLTP.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "SupplementaryFigureS47j_TriadHigh_CrossModelAndObservedLTP.pdf",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(pd.DataFrame(rows).to_string(index=False))
    print("Shared centre set:", sorted(shared_centers))
    print("Saved:", summary_path)
    print("Saved:", detail_path)
    print("Saved:", OUT / "Figure5j_TriadHigh_CrossModelScores.png")
    print("Saved:", OUT / "SupplementaryFigureS47j_TriadHigh_CrossModelAndObservedLTP.png")


if __name__ == "__main__":
    main()
