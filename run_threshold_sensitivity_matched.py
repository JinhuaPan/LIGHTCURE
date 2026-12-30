# -*- coding: utf-8 -*-
"""Threshold sensitivity on the current calibrated scores and PSM cohort.

This file deliberately reuses the current module-5/6 score export and the
same PSM recipe used by ``run_module5_6_current_and_extra_figures.py``.  It
does not fabricate values or refit a threshold on the matched subset.  For
each treatment arm, the own-treatment model defines the original high-risk
group and the alternative-treatment model is used only to identify a
high-to-low switch candidate.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from lightcure_paths import result_dir
from run_module5_6_current_and_extra_figures import load_data_and_scores, psm_match


ROOT = Path(__file__).resolve().parent
OUT = Path(result_dir("sensitivity"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.unicode_minus": False,
})


def savefig_sensitivity(fig, stem: str):
    """Save threshold figures under the sensitivity output section."""
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def qscore(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else np.nan


def pct(n: int, d: int) -> float:
    return 100.0 * float(n) / float(d) if d else np.nan


def fisher_ltp(y: np.ndarray, switch: np.ndarray, remaining: np.ndarray) -> float:
    if switch.sum() == 0 or remaining.sum() == 0:
        return np.nan
    table = np.array([
        [int(y[switch].sum()), int(switch.sum() - y[switch].sum())],
        [int(y[remaining].sum()), int(remaining.sum() - y[remaining].sum())],
    ])
    try:
        return float(fisher_exact(table)[1])
    except Exception:
        return np.nan


def build_row(group, scenario, idx, own, alt, own_threshold, alt_threshold,
              original_high, switched, y, extra=None):
    original_high = np.asarray(original_high, dtype=bool)
    switched = np.asarray(switched, dtype=bool)
    remaining = original_high & ~switched
    n_high = int(original_high.sum())
    n_sw = int(switched.sum())
    n_rem = int(remaining.sum())
    row = {
        "Group": group,
        "Threshold_scenario": scenario,
        "Own_model": "RFA" if group == "Matched RFA" else "IRE",
        "Alternative_model": "IRE" if group == "Matched RFA" else "RFA",
        "Matched_arm_N": int(len(idx)),
        "Own_high_risk_cutoff": float(own_threshold),
        "Alternative_low_risk_cutoff": float(alt_threshold),
        "Overall_high_risk_N": n_high,
        "Downgraded_high_to_low_N": n_sw,
        "Downgraded_pct_of_high_risk": pct(n_sw, n_high),
        "Remaining_high_risk_N": n_rem,
        "Remaining_pct_of_high_risk": pct(n_rem, n_high),
        "Risk_conversion_pct": pct(n_sw, n_high),
        "LTP_downgraded_pct": pct(int(y[switched].sum()), n_sw),
        "LTP_remaining_high_pct": pct(int(y[remaining].sum()), n_rem),
        "Fisher_P_LTP": fisher_ltp(y, switched, remaining),
    }
    if extra:
        row.update(extra)
    return row


def main():
    print("[threshold] loading current calibrated scores and PSM cohort")
    df, rfa, ire, y, p_rfa, p_ire = load_data_and_scores()
    mi, mr, smd_df, chosen = psm_match(df, rfa, ire)
    print(f"[threshold] matched pairs={len(mi)}, exact strata={chosen}")

    groups = [
        ("Matched RFA", np.asarray(mr, int), p_rfa, p_ire, rfa, ire),
        ("Matched IRE", np.asarray(mi, int), p_ire, p_rfa, ire, rfa),
    ]

    # Main analysis is the same treatment-specific median cutoff used in the
    # current re-stratification figures.  The additional percentile scenarios
    # are sensitivity analyses and are calculated on the full corresponding
    # treatment arm, never on the matched subgroup itself.
    percentile_scenarios = [
        ("Main median", 0.50),
        ("70th percentile", 0.70),
        ("75th percentile", 0.75),
        ("80th percentile", 0.80),
    ]
    high_rows = []
    high_masks = {}
    for group, idx, own, alt, own_arm, alt_arm in groups:
        own_population = own[own_arm]
        alt_population = alt[alt_arm]
        for scenario, q in percentile_scenarios:
            own_thr = qscore(own_population, q)
            alt_thr = qscore(alt_population, q)
            orig_hi = own[idx] >= own_thr
            sw = orig_hi & (alt[idx] < alt_thr)
            high_rows.append(build_row(
                group, scenario, idx, own, alt, own_thr, alt_thr,
                orig_hi, sw, y[idx],
                extra={"Percentile": q, "DeltaP_threshold": np.nan},
            ))
            high_masks[(group, scenario)] = orig_hi

    df_high = pd.DataFrame(high_rows)

    # Delta-P sensitivity: keep the main median risk cutoffs fixed and require
    # both a high-to-low re-stratification and an own-minus-alternative score
    # improvement above the stated delta threshold.
    delta_rows = []
    for group, idx, own, alt, own_arm, alt_arm in groups:
        own_thr = qscore(own[own_arm], 0.50)
        alt_thr = qscore(alt[alt_arm], 0.50)
        orig_hi = own[idx] >= own_thr
        own_minus_alt = own[idx] - alt[idx]
        for dthr in (0.00, 0.05, 0.10):
            sw = orig_hi & (alt[idx] < alt_thr) & (own_minus_alt > dthr)
            delta_rows.append(build_row(
                group, f"ΔP > {dthr:.2f}", idx, own, alt, own_thr, alt_thr,
                orig_hi, sw, y[idx],
                extra={"Percentile": 0.50, "DeltaP_threshold": dthr},
            ))
    df_delta = pd.DataFrame(delta_rows)

    # PSM pair-level source table makes every count auditable.
    matched_detail = []
    for group, idx, own, alt, own_arm, alt_arm in groups:
        own_thr = qscore(own[own_arm], 0.50)
        alt_thr = qscore(alt[alt_arm], 0.50)
        orig_hi = own[idx] >= own_thr
        alt_low = alt[idx] < alt_thr
        for row_i, oh, al in zip(idx, orig_hi, alt_low):
            matched_detail.append({
                "Group": group, "row_index": int(row_i),
                "Treatment_actual": str(df.iloc[row_i]["Treatment"]),
                "P_RFA_calibrated": float(p_rfa[row_i]),
                "P_IRE_calibrated": float(p_ire[row_i]),
                "LTP_status": int(y[row_i]),
                "Own_high_at_main_median": int(oh),
                "Alternative_low_at_main_median": int(al),
                "Own_minus_alternative": float(own[row_i] - alt[row_i]),
            })
    df_detail = pd.DataFrame(matched_detail)

    # Save source tables as CSV for direct reuse by the manuscript workflow.
    df_high.to_csv(OUT / "ThresholdSensitivity_MatchedRiskConversion.csv", index=False, encoding="utf-8-sig")
    df_delta.to_csv(OUT / "DeltaPSensitivity_MatchedRiskConversion.csv", index=False, encoding="utf-8-sig")
    df_detail.to_csv(OUT / "ThresholdSensitivity_MatchedPairScores.csv", index=False, encoding="utf-8-sig")
    smd_df.to_csv(OUT / "ThresholdSensitivity_PSM_SMD.csv", index=False, encoding="utf-8-sig")

    # Main sensitivity figure: risk conversion changes, not fabricated patient
    # counts.  It mirrors the reference figure's paired-group comparison.
    colors = {"Matched RFA": "#2b8cbe", "Matched IRE": "#e76f2f"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    for col, group in enumerate(["Matched RFA", "Matched IRE"]):
        sub = df_high[df_high.Group == group]
        ax = axes[0, col]
        bars = ax.bar(sub.Threshold_scenario, sub.Risk_conversion_pct,
                      color=colors[group], edgecolor="#333", linewidth=.8)
        ax.set_title(group, fontweight="bold")
        ax.set_ylabel("High→low conversion (%)" if col == 0 else "")
        ax.set_ylim(0, max(5, float(sub.Risk_conversion_pct.max()) * 1.25))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.22)
        for b, v, n in zip(bars, sub.Risk_conversion_pct, sub.Downgraded_high_to_low_N):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + .6,
                    f"{v:.1f}%\n(n={int(n)})", ha="center", va="bottom", fontsize=8)

        sub2 = df_delta[df_delta.Group == group]
        ax = axes[1, col]
        bars = ax.bar(sub2.DeltaP_threshold, sub2.Downgraded_high_to_low_N,
                      color=colors[group], edgecolor="#333", linewidth=.8, width=.035)
        ax.set_title(f"{group}: ΔP sensitivity", fontweight="bold")
        ax.set_xlabel("Required own−alternative score gain (ΔP)")
        ax.set_ylabel("Downgraded high→low (N)" if col == 0 else "")
        ax.set_xticks([0, .05, .10], ["0.00", "0.05", "0.10"])
        ax.set_ylim(0, max(5, float(sub2.Downgraded_high_to_low_N.max()) * 1.22))
        ax.grid(axis="y", alpha=.22)
        for b, v in zip(bars, sub2.Downgraded_high_to_low_N):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + .8,
                    f"{int(v)}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Threshold sensitivity of high-risk→low-risk treatment switching",
                 fontsize=14, fontweight="bold")
    fig.text(.5, .012,
             "Cutoffs are estimated from the full corresponding treatment arm; "
             "switching is restricted to originally high-risk matched patients.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, .04, 1, .96])
    savefig_sensitivity(fig, "Figure_ThresholdSensitivity_MatchedRiskConversion")

    # A compact conclusion table is useful for the manuscript review.  It is
    # descriptive only; no claim of counterfactual outcome benefit is made.
    conclusion_rows = []
    for group in ["Matched RFA", "Matched IRE"]:
        s = df_high[(df_high.Group == group) & (df_high.Threshold_scenario != "Main median")]
        conversion = s.Risk_conversion_pct.to_numpy(float)
        conclusion_rows.append({
            "Group": group,
            "Percentile_conversion_min_pct": float(np.nanmin(conversion)),
            "Percentile_conversion_max_pct": float(np.nanmax(conversion)),
            "Percentile_conversion_range_pct": float(np.nanmax(conversion) - np.nanmin(conversion)),
            "Direction_of_conversion": "stable" if np.all(np.diff(conversion) <= 1e-9) or np.all(np.diff(conversion) >= -1e-9) else "non-monotonic",
            "Main_median_switch_N": int(df_high[(df_high.Group == group) & (df_high.Threshold_scenario == "Main median")].Downgraded_high_to_low_N.iloc[0]),
        })
    df_concl = pd.DataFrame(conclusion_rows)
    df_concl.to_csv(OUT / "ThresholdSensitivity_Conclusions.csv", index=False, encoding="utf-8-sig")

    print("\n[threshold] high-risk threshold table")
    print(df_high[["Group", "Threshold_scenario", "Overall_high_risk_N",
                   "Downgraded_high_to_low_N", "Risk_conversion_pct",
                   "Remaining_high_risk_N", "Fisher_P_LTP"]].to_string(index=False))
    print("\n[threshold] delta-P table")
    print(df_delta[["Group", "Threshold_scenario", "Overall_high_risk_N",
                    "Downgraded_high_to_low_N", "Risk_conversion_pct",
                    "Remaining_high_risk_N", "Fisher_P_LTP"]].to_string(index=False))
    print(f"\n[threshold] outputs: {OUT}")


if __name__ == "__main__":
    main()
