"""Reproduce the exploratory 24-month LTP contrast in the heat-tolerance profile.

The analysis is descriptive. Patients are grouped by treatment actually received;
it does not estimate the outcome that an individual would have had after switching.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import openpyxl
import pandas as pd


ROOT = Path(r"D:\Python代码\IRE预测模型")
OUT = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐"
PREDICTIONS = (
    OUT / "IHC_Model_Risk_Export" / "IHC_Model_Predictions_RawComplete.csv"
)
RAW_BOOK = Path(r"D:\浙一\Papers\IRE预测模型\最终分析数据\Sensitivity_Complete_With_Derived.xlsx")
REPAIRED_BOOK = ROOT / "Sensitivity_Complete_With_Derived_Repaired.xlsx"
RAW_SHEET = "Main_Imputed"

RFA_CUTOFF = 0.08698737232460386
IRE_CUTOFF = 0.01181931248730246
ALPHA = 0.05


def clopper_pearson(x: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Two-sided exact binomial interval, using binomial-tail inversion."""
    if n <= 0:
        return (float("nan"), float("nan"))

    def cdf(k: int, p: float) -> float:
        if k < 0:
            return 0.0
        if k >= n:
            return 1.0
        return sum(
            math.comb(n, j) * (p**j) * ((1.0 - p) ** (n - j))
            for j in range(k + 1)
        )

    def bisect(fn, target: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = (lo + hi) / 2.0
            if fn(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    if x == 0:
        lower = 0.0
    else:
        # P(X >= x | p) = alpha/2, equivalently CDF(x-1) = 1-alpha/2.
        lower = bisect(lambda p: 1.0 - cdf(x - 1, p), alpha / 2.0)
    if x == n:
        upper = 1.0
    else:
        # P(X <= x | p) = alpha/2.
        lo, hi = 0.0, 1.0
        for _ in range(90):
            mid = (lo + hi) / 2.0
            if cdf(x, mid) > alpha / 2.0:
                lo = mid
            else:
                hi = mid
        upper = (lo + hi) / 2.0
    return lower, upper


def worksheet_rows(path: Path, sheet: str, wanted: set[str]):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    positions = {name: header.index(name) for name in wanted}
    for row_idx, row in enumerate(rows, start=1):  # patient row index, 1-based
        yield row_idx, {name: row[pos] for name, pos in positions.items()}
    wb.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(PREDICTIONS, encoding="utf-8-sig")
    assert len(pred) == 1150, f"Expected raw-complete IHC cohort n=1150, got {len(pred)}"
    assert int((pred["Treatment"] == "RFA").sum()) == 900
    assert int((pred["Treatment"] == "IRE").sum()) == 250

    raw_wanted = {
        "登记号_2", "Treatment", "Center", "LTP_status", "LTP_time_months",
        "Duration_of_follow_up_(months)",
    }
    raw = dict(worksheet_rows(RAW_BOOK, RAW_SHEET, raw_wanted))
    repaired_wanted = {
        "Treatment", "Center", "LTP_status", "Verified_Follow_Up_Months"
    }
    repaired = dict(worksheet_rows(REPAIRED_BOOK, RAW_SHEET, repaired_wanted))
    assert len(raw) == 5228 and len(repaired) == 5228

    # Require row-for-row agreement of non-imputed source fields before using the
    # repaired workbook solely to establish the verified follow-up duration.
    for idx in range(1, 5229):
        a, b = raw[idx], repaired[idx]
        for key in ("Treatment", "Center", "LTP_status"):
            assert str(a[key]).strip() == str(b[key]).strip(), (
                f"Row-order audit failed at patient row {idx}, field {key}: "
                f"{a[key]!r} != {b[key]!r}"
            )

    # Locked preoperative cut-offs and the existing observed-marker heat-tolerance
    # group are applied without re-fitting or imputing any marker.
    mask = (
        (pred["P_RFA_calibrated"] >= RFA_CUTOFF)
        & (pred["P_IRE_calibrated"] < IRE_CUTOFF)
        & (pred["heat_tolerance_group"].astype(str) == "High")
    )
    selected = pred.loc[mask].copy()
    assert len(selected) == 80, f"Expected 80 profile-positive cases, got {len(selected)}"

    records = []
    for row in selected.itertuples(index=False):
        idx = int(row.row_index)
        # In the prediction export, row_index is the zero-based pandas index of
        # the original patient table after its first row; the corresponding
        # 1-based patient ordinal in these workbooks is therefore row_index + 1.
        source_ordinal = idx + 1
        source = raw[source_ordinal]
        repaired_row = repaired[source_ordinal]
        assert int(float(source["登记号_2"])) == int(float(row[0])), (
            f"Prediction-to-source row alignment failed at exported row_index {idx}"
        )
        assert str(source["Treatment"]).strip() == str(row.Treatment).strip()
        assert str(source["Center"]).strip() == str(row.Center).strip()
        assert int(source["LTP_status"]) == int(row.LTP_status)
        verified = repaired_row["Verified_Follow_Up_Months"]
        status = int(source["LTP_status"])
        event_time = source["LTP_time_months"]
        verified = float(verified) if verified is not None else float("nan")
        event_time = float(event_time) if event_time is not None else float("nan")

        # At 24 months, known cases are events with a valid event time <=24,
        # valid later events, or event-free cases observed for >=24 months.
        outcome24 = None
        if status == 1:
            if math.isfinite(event_time) and event_time > 0 and event_time <= verified:
                outcome24 = int(event_time <= 24.0)
        elif status == 0 and math.isfinite(verified) and verified >= 24.0:
            outcome24 = 0

        records.append(
            {
                "row_index": idx,
                "Treatment_received": str(row.Treatment),
                "Center": str(row.Center),
                "P_RFA_calibrated": float(row.P_RFA_calibrated),
                "P_IRE_calibrated": float(row.P_IRE_calibrated),
                "heat_tolerance_group": str(row.heat_tolerance_group),
                "LTP_status": status,
                "LTP_time_months_source": event_time,
                "Verified_Follow_Up_Months": verified,
                "LTP_by_24_months_known": outcome24,
            }
        )

    case_path = OUT / "HeatTolerance_Discordant_Profile_CaseStatus.csv"
    with case_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = []
    center_counts = []
    for arm in ("RFA", "IRE"):
        cases = [r for r in records if r["Treatment_received"] == arm]
        evaluable = [r for r in cases if r["LTP_by_24_months_known"] is not None]
        events = sum(r["LTP_by_24_months_known"] == 1 for r in evaluable)
        n = len(evaluable)
        lo, hi = clopper_pearson(events, n)
        summary.append(
            {
                "profile": "RFA-model high; IRE-model low; heat-tolerance high",
                "treatment_received": arm,
                "profile_n": len(cases),
                "24_month_status_known_n": n,
                "status_unresolved_n": len(cases) - n,
                "LTP_by_24_months_n": events,
                "LTP_by_24_months_percent": 100.0 * events / n if n else float("nan"),
                "exact_95CI_lower_percent": 100.0 * lo,
                "exact_95CI_upper_percent": 100.0 * hi,
                "interpretation": "Observed under treatment received; descriptive, not a switch effect",
            }
        )
        for center, count in sorted(
            pd.Series([r["Center"] for r in cases]).value_counts().items(),
            key=lambda x: (-x[1], x[0]),
        ):
            center_counts.append(
                {"treatment_received": arm, "center": center, "profile_n": int(count)}
            )

    summary_path = OUT / "HeatTolerance_Discordant_Profile_24m_Summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    centers_path = OUT / "HeatTolerance_Discordant_Profile_CentreCounts.csv"
    with centers_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(center_counts[0].keys()))
        writer.writeheader()
        writer.writerows(center_counts)

    # Publication-ready, vector-friendly chart; labels distinguish the profile
    # denominator from the evaluable 24-month denominator.
    colors = {"RFA": "#C95745", "IRE": "#428BB7"}
    fig, ax = plt.subplots(figsize=(7.0, 2.85), constrained_layout=True)
    y_pos = {"RFA": 1, "IRE": 0}
    for item in summary:
        arm = item["treatment_received"]
        estimate = item["LTP_by_24_months_percent"]
        lower = item["exact_95CI_lower_percent"]
        upper = item["exact_95CI_upper_percent"]
        ax.errorbar(
            estimate,
            y_pos[arm],
            xerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            markersize=9,
            color=colors[arm],
            ecolor=colors[arm],
            elinewidth=2.2,
            capsize=5,
            capthick=1.8,
            zorder=3,
        )
        label = (
            f"{item['LTP_by_24_months_n']}/{item['24_month_status_known_n']}; "
            f"{estimate:.1f}% ({lower:.1f}–{upper:.1f})"
        )
        x_text = max(upper + 1.2, 14.0)
        ax.text(x_text, y_pos[arm] + 0.10, label, color=colors[arm], fontsize=8.5, va="center")

    ax.set_yticks([1, 0], ["RFA received", "IRE received"])
    ax.set_xlim(0, 82)
    ax.set_ylim(-0.43, 1.43)
    ax.set_xlabel("Observed LTP by 24 months among classifiable cases (%)", fontsize=8.5)
    ax.set_title(
        "Observed 24-month LTP in the high-risk, heat-tolerance, risk-discordant profile",
        fontsize=10.5,
        weight="bold",
        pad=14,
    )
    ax.grid(axis="x", color="#D9DEE3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.text(0.005, 0.97, "i", transform=ax.transAxes, ha="left", va="top", fontsize=10, weight="bold")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.text(
        0.0,
        -0.30,
        "Profile n: 47 RFA and 33 IRE; 24-month status unclassifiable in 11 and 8, respectively. "
        "Exact binomial 95% CIs are shown. Outcomes are grouped by treatment received; centre overlap was limited.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color="#4B5563",
        wrap=True,
    )

    png_path = OUT / "Figure5i_SuppFigureS47i_HeatTolerance_Discordant_Profile_24m.png"
    pdf_path = OUT / "Figure5i_SuppFigureS47i_HeatTolerance_Discordant_Profile_24m.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Profile size:", len(records))
    for item in summary:
        print(item)
    print("Centre counts:", center_counts)
    print("Saved:", png_path)
    print("Saved:", pdf_path)
    print("Saved:", summary_path)
    print("Saved:", centers_path)
    print("Saved:", case_path)


if __name__ == "__main__":
    main()
