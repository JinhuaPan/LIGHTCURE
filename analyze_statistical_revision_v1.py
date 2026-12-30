from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(r"D:\Python代码\IRE预测模型")
CACHE = ROOT / "Sensitivity_Complete_With_Derived_Repaired__Main_Imputed__cache.pkl"
DECISION = ROOT / "output" / "LIGHTCURE_results" / "05_反事实与治疗推荐" / "LIGHTCURE_ReStratification_DecisionTable.xlsx"
TRANSFER = ROOT / "output" / "LIGHTCURE_results要" / "03_模型构建与迁移" / "LIGHTCURE_IRE_Transfer_Predictions.pkl"
READER = ROOT / "Reader_study.xlsx"
OUT = ROOT / "output" / "LIGHTCURE_results" / "04_消融与敏感性分析" / "Statistical_Revision"
OUT.mkdir(parents=True, exist_ok=True)


def ci_bootstrap(y: np.ndarray, pred: np.ndarray, seed: int = 42, n_boot: int = 2000) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(float)
    keep = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[keep], pred[keep]
    out = {
        "N": int(len(y)),
        "Events": int(y.sum()),
        "AUROC": np.nan,
        "AUROC_95CI_Lower": np.nan,
        "AUROC_95CI_Upper": np.nan,
        "AUPRC": np.nan,
        "AUPRC_95CI_Lower": np.nan,
        "AUPRC_95CI_Upper": np.nan,
        "Brier": np.nan,
        "Brier_95CI_Lower": np.nan,
        "Brier_95CI_Upper": np.nan,
    }
    if len(np.unique(y)) < 2:
        return out
    out["AUROC"] = float(roc_auc_score(y, pred))
    out["AUPRC"] = float(average_precision_score(y, pred))
    out["Brier"] = float(brier_score_loss(y, pred))
    rng = np.random.default_rng(seed)
    aucs, auprcs, briers = [], [], []
    for _ in range(n_boot):
        ix = rng.integers(0, len(y), len(y))
        yy, pp = y[ix], pred[ix]
        if len(np.unique(yy)) < 2:
            continue
        aucs.append(roc_auc_score(yy, pp))
        auprcs.append(average_precision_score(yy, pp))
        briers.append(brier_score_loss(yy, pp))
    for key, vals in [("AUROC", aucs), ("AUPRC", auprcs), ("Brier", briers)]:
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[f"{key}_95CI_Lower"] = float(lo)
            out[f"{key}_95CI_Upper"] = float(hi)
    return out


def dca_ci(y: np.ndarray, pred: np.ndarray, thresholds=(0.05, 0.10, 0.20, 0.30), seed: int = 42, n_boot: int = 2000) -> pd.DataFrame:
    """Bootstrap net benefit for the fixed-horizon audit.

    Net benefit is reported at prespecified clinically interpretable thresholds;
    this is a descriptive uncertainty summary, not a treatment-effect estimate.
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(float)
    keep = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[keep], pred[keep]

    def nb(yy, pp, pt):
        positive = pp >= pt
        tp = np.sum(positive & (yy == 1))
        fp = np.sum(positive & (yy == 0))
        n = max(len(yy), 1)
        return (tp / n) - (fp / n) * (pt / (1.0 - pt))

    rng = np.random.default_rng(seed)
    rows = []
    for pt in thresholds:
        point = nb(y, pred, pt)
        vals = []
        all_vals = []
        for _ in range(n_boot):
            ix = rng.integers(0, len(y), len(y))
            yy, pp = y[ix], pred[ix]
            vals.append(nb(yy, pp, pt))
            all_vals.append(float(np.mean(yy) - (1.0 - np.mean(yy)) * pt / (1.0 - pt)))
        lo, hi = np.percentile(vals, [2.5, 97.5])
        alo, ahi = np.percentile(all_vals, [2.5, 97.5])
        rows.append({
            "Threshold_probability": float(pt),
            "Model_net_benefit": float(point),
            "Model_net_benefit_95CI_Lower": float(lo),
            "Model_net_benefit_95CI_Upper": float(hi),
            "Treat_all_net_benefit": float(np.mean(y) - (1.0 - np.mean(y)) * pt / (1.0 - pt)),
            "Treat_all_95CI_Lower": float(alo),
            "Treat_all_95CI_Upper": float(ahi),
            "N": int(len(y)),
            "Events": int(y.sum()),
        })
    return pd.DataFrame(rows)


def weighted_mean(x, w):
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(x) & np.isfinite(w)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok]))


def smd(x, a, w=None):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    a = np.asarray(a).astype(int)
    if w is None:
        w = np.ones(len(x), dtype=float)
    w = np.asarray(w, dtype=float)
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    m1 = weighted_mean(x[a == 1], w[a == 1])
    m0 = weighted_mean(x[a == 0], w[a == 0])
    v1 = weighted_mean((x[a == 1] - m1) ** 2, w[a == 1])
    v0 = weighted_mean((x[a == 0] - m0) ** 2, w[a == 0])
    den = np.sqrt((v1 + v0) / 2.0)
    return float((m1 - m0) / den) if den > 0 else 0.0


def balance_categorical(s, a, w=None):
    s = pd.Series(s).astype(str).fillna("<missing>")
    a = np.asarray(a).astype(int)
    if w is None:
        w = np.ones(len(s), dtype=float)
    w = np.asarray(w, dtype=float)
    rows = []
    for level in sorted(s.unique()):
        x = (s.to_numpy() == level).astype(float)
        rows.append((level, smd(x, a, w)))
    return rows


def make_horizon_label(df: pd.DataFrame, horizon: float = 12.0):
    ltp = pd.to_numeric(df["LTP_status"], errors="coerce").fillna(0).astype(int).to_numpy()
    ltp_time = pd.to_numeric(df["LTP_time_months"], errors="coerce").to_numpy(dtype=float)
    follow = pd.to_numeric(df["Verified_Follow_Up_Months"], errors="coerce").to_numpy(dtype=float)
    eligible = (ltp == 1) & np.isfinite(ltp_time) & (ltp_time <= horizon)
    eligible |= (ltp == 0) & np.isfinite(follow) & (follow >= horizon)
    y = ((ltp == 1) & np.isfinite(ltp_time) & (ltp_time <= horizon)).astype(int)
    return y, eligible


def reader_cluster_bootstrap():
    d = pd.read_excel(READER, sheet_name="Sheet1")
    y = pd.to_numeric(d["LTP_status"], errors="coerce").fillna(0).astype(int).to_numpy()
    specs = [
        ("Resident_A", "Resident"), ("Resident_B", "Resident"),
        ("General_A", "General radiologist"), ("General_B", "General radiologist"),
        ("Expert_A", "Expert"), ("Expert_B", "Expert"),
    ]
    rows = []
    for pref, level in specs:
        for phase, label in [("Phase1", "Without LIGHTCURE"), ("Phase2", "With LIGHTCURE")]:
            pred_col = f"{pref}_{phase}_LTP\ufffd\u5224\u5b9a"
            time_col = f"{pref}_{phase}_\ufffd\u8bfb\u9605\u65f6\u95f4"
            # The source workbook is encoded with replacement glyphs in headers; use prefixes and suffixes.
            candidates = [c for c in d.columns if str(c).startswith(f"{pref}_{phase}_")]
            pred_col = next(c for c in candidates if "LTP" in str(c))
            time_col = next(c for c in candidates if "\u65f6\u95f4" in str(c) or "\ufffd\u9605" in str(c))
            pred = pd.to_numeric(d[pred_col], errors="coerce").fillna(0).astype(int).to_numpy()
            tm = pd.to_numeric(d[time_col], errors="coerce").to_numpy(dtype=float)
            rows.append(pd.DataFrame({"case": np.arange(len(d)), "reader": pref, "level": level, "phase": label, "y": y, "pred": pred, "time": tm}))
    long = pd.concat(rows, ignore_index=True)
    rng = np.random.default_rng(42)
    summary = []
    for level, g in long.groupby("level", sort=False):
        phases = {ph: g[g.phase == ph] for ph in ["Without LIGHTCURE", "With LIGHTCURE"]}
        for metric in ["AUROC", "Sensitivity", "Specificity", "Accuracy", "Reading time"]:
            def metric_value(z):
                if metric == "AUROC":
                    return roc_auc_score(z.y, z.pred) if len(np.unique(z.y)) > 1 else np.nan
                if metric == "Sensitivity":
                    return float(((z.pred == 1) & (z.y == 1)).sum() / max((z.y == 1).sum(), 1))
                if metric == "Specificity":
                    return float(((z.pred == 0) & (z.y == 0)).sum() / max((z.y == 0).sum(), 1))
                if metric == "Accuracy":
                    return float((z.pred == z.y).mean())
                return float(np.nanmean(z.time))
            vals = {ph: metric_value(phases[ph]) for ph in phases}
            diffs = []
            for _ in range(2000):
                ix = rng.integers(0, len(d), len(d))
                # Sample cases once and retain every reader for each sampled case.
                # Each phase contains one contiguous len(d)-row block per reader.
                take = np.concatenate([ix + j * len(d) for j in range(g.reader.nunique())])
                b1 = phases["Without LIGHTCURE"].iloc[take]
                b2 = phases["With LIGHTCURE"].iloc[take]
                v1, v2 = metric_value(b1), metric_value(b2)
                if np.isfinite(v1) and np.isfinite(v2):
                    diffs.append(v2 - v1)
            lo, hi = (np.percentile(diffs, [2.5, 97.5]) if diffs else (np.nan, np.nan))
            summary.append({"Level": level, "Metric": metric, "Without": vals["Without LIGHTCURE"], "With": vals["With LIGHTCURE"], "Change": vals["With LIGHTCURE"] - vals["Without LIGHTCURE"], "Change_95CI_Lower": lo, "Change_95CI_Upper": hi, "N_cases": len(d), "N_readers": g.reader.nunique()})
    out = pd.DataFrame(summary)
    out.to_csv(OUT / "Reader_ClusterBootstrap_CI.csv", index=False)
    return out


def main():
    df = pickle.load(open(CACHE, "rb"))
    decision = pd.read_excel(DECISION)
    analysis = df.iloc[decision["idx_in_main"].astype(int).to_numpy()].copy().reset_index(drop=True)
    analysis["Treatment_actual"] = decision["Treatment_actual"].to_numpy()
    analysis["P_RFA"] = pd.to_numeric(decision["P_RFA_counterfactual"], errors="coerce").to_numpy()
    analysis["P_IRE"] = pd.to_numeric(decision["P_IRE_counterfactual"], errors="coerce").to_numpy()
    for c in ["dP", "Risk_by_RFA_model", "Risk_by_IRE_model", "Model_recommendation", "Final_recommendation"]:
        analysis[c] = decision[c].to_numpy()

    # Center-by-treatment overlap audit.
    ct = pd.crosstab(analysis["Center"].astype(str), analysis["Treatment_actual"])
    ct = ct.reindex(columns=["RFA", "IRE"], fill_value=0)
    ct.reset_index().rename(columns={"Center": "Center_code"}).to_csv(OUT / "Center_Treatment_Overlap.csv", index=False)
    overlap_centers = ct[(ct["RFA"] > 0) & (ct["IRE"] > 0)].index.tolist()
    if not overlap_centers:
        raise RuntimeError("No center has observed overlap; center-adjusted treatment contrast is not estimable.")
    primary_center = max(overlap_centers, key=lambda x: int(ct.loc[x].sum()))
    sub = analysis[analysis["Center"].astype(str) == str(primary_center)].copy().reset_index(drop=True)
    sub["A"] = (sub["Treatment_actual"] == "IRE").astype(int)

    num = ["Age", "Maximum_diameter", "Number_of_lesions", "Preop_AFP", "Sex", "subcapsular", "Portal_Hypertension"]
    cat = ["Etiology"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    ps_pipe = Pipeline([("pre", pre), ("lr", LogisticRegression(C=1.0, max_iter=5000, solver="liblinear"))])
    ps_pipe.fit(sub[num + cat], sub["A"])
    sub["propensity_IRE"] = ps_pipe.predict_proba(sub[num + cat])[:, 1]
    sub["overlap_weight"] = np.where(sub["A"].to_numpy() == 1, 1 - sub["propensity_IRE"], sub["propensity_IRE"])
    sub["LTP_12m"], sub["eligible_12m"] = make_horizon_label(sub)

    bal_rows = []
    for c in num:
        bal_rows.append({"Variable": c, "Level": "continuous/binary", "SMD_before": smd(sub[c], sub["A"]), "SMD_after_overlap_weight": smd(sub[c], sub["A"], sub["overlap_weight"])})
    for c in cat:
        before = balance_categorical(sub[c], sub["A"])
        after = balance_categorical(sub[c], sub["A"], sub["overlap_weight"])
        amap = dict(after)
        for level, val in before:
            bal_rows.append({"Variable": c, "Level": level, "SMD_before": val, "SMD_after_overlap_weight": amap.get(level, np.nan)})
    bal = pd.DataFrame(bal_rows)
    bal.to_csv(OUT / "CenterA_OverlapWeight_Balance.csv", index=False)

    # Risk re-stratification is explicitly descriptive, not causal.
    conv = []
    for tr, high_col, switch_col in [("RFA", "Risk_by_RFA_model", "IRE"), ("IRE", "Risk_by_IRE_model", "RFA")]:
        z = sub[sub["Treatment_actual"] == tr]
        high = z[high_col].astype(str).eq("High")
        sw = high & z["Model_recommendation"].astype(str).eq(switch_col)
        denom = float(z.loc[high, "overlap_weight"].sum())
        num_sw = float(z.loc[sw, "overlap_weight"].sum())
        conv.append({"Factual_treatment": tr, "Center": "A (only observed-overlap centre)", "N_total": int(len(z)), "N_high_raw": int(high.sum()), "N_switch_only_raw": int(sw.sum()), "Switch_pct_among_high_raw": 100 * float(sw.sum()) / max(int(high.sum()), 1), "Overlap_weight_high": denom, "Overlap_weight_switch_only": num_sw, "Switch_pct_among_high_overlap_weight": 100 * num_sw / max(denom, 1e-12)})
    conv_df = pd.DataFrame(conv)
    conv_df.to_csv(OUT / "CenterA_OverlapWeighted_RiskRestratification.csv", index=False)

    # Fixed 12-month horizon audit using the locked patient-level scores.
    horizon_rows = []
    for tr, score_col in [("RFA", "P_RFA"), ("IRE", "P_IRE")]:
        z = analysis[analysis["Treatment_actual"] == tr].copy()
        z["LTP_12m"], z["eligible_12m"] = make_horizon_label(z)
        z = z[z["eligible_12m"]].copy()
        res = ci_bootstrap(z["LTP_12m"].to_numpy(), z[score_col].to_numpy())
        res.update({"Factual_treatment": tr, "Endpoint": "LTP within 12 months", "Eligible_N": int(len(z))})
        horizon_rows.append(res)
    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df.to_csv(OUT / "Fixed_12Month_ModelPerformance.csv", index=False)

    dca_rows = []
    for tr, score_col in [("RFA", "P_RFA"), ("IRE", "P_IRE")]:
        z = analysis[analysis["Treatment_actual"] == tr].copy()
        z["LTP_12m"], z["eligible_12m"] = make_horizon_label(z)
        z = z[z["eligible_12m"]].copy()
        d = dca_ci(z["LTP_12m"].to_numpy(), z[score_col].to_numpy())
        d.insert(0, "Factual_treatment", tr)
        d.insert(1, "Endpoint", "LTP within 12 months")
        dca_rows.append(d)
    pd.concat(dca_rows, ignore_index=True).to_csv(OUT / "Fixed_12Month_DCA_CI.csv", index=False)

    # Locked IRE held-out-centre evaluation. Strategy is selected in development,
    # then evaluated once in the held-out centre; no held-out value enters selection.
    held_rows = []
    if TRANSFER.exists():
        bundle = pickle.load(open(TRANSFER, "rb"))
        allire = bundle["all_ire"]
        centers = np.asarray(allire["centers"], dtype=str)
        labels = np.asarray(allire["labels"], dtype=int)
        counts = pd.Series(centers).value_counts()
        held_center = counts.index[0]
        held_ix = np.flatnonzero(centers == held_center)
        for strategy, pred in allire["raw_predictions"].items():
            z = ci_bootstrap(labels[held_ix], np.asarray(pred)[held_ix])
            z.update({"Strategy": strategy, "Locked_for_holdout": strategy == allire.get("best_strategy"), "Held_out_centre_code": held_center})
            held_rows.append(z)
        held_df = pd.DataFrame(held_rows)
        held_df.to_csv(OUT / "IRE_Locked_HeldOut_Centre_Performance.csv", index=False)
    else:
        held_df = pd.DataFrame()

    reader_df = reader_cluster_bootstrap()

    # One publication-style supplementary figure documenting the revised safeguards.
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10, "figure.dpi": 150})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    ax = axes[0, 0]
    show = ct.copy()
    im = ax.imshow(show.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(2), ["RFA", "IRE"])
    ax.set_yticks(range(len(show.index)), ["Centre A" if i == primary_center else "Other centre" for i in show.index])
    ax.set_title("A  Treatment overlap by centre")
    for i in range(show.shape[0]):
        for j in range(show.shape[1]):
            ax.text(j, i, f"{int(show.iloc[i, j])}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("Factual treatment")

    ax = axes[0, 1]
    bshow = bal.copy()
    bshow["Label"] = bshow["Variable"] + bshow["Level"].where(bshow["Level"] == "continuous/binary", ": " + bshow["Level"])
    bshow = bshow.iloc[: min(len(bshow), 14)]
    yloc = np.arange(len(bshow))
    ax.axvline(0.1, color="#9E9E9E", ls="--", lw=1)
    ax.axvline(-0.1, color="#9E9E9E", ls="--", lw=1)
    ax.scatter(bshow["SMD_before"], yloc, color="#D95F02", label="Unweighted")
    ax.scatter(bshow["SMD_after_overlap_weight"], yloc, color="#1B9E77", label="Overlap weighted")
    ax.set_yticks(yloc, bshow["Label"])
    ax.set_xlabel("Standardized mean difference")
    ax.set_title("B  Centre-A covariate balance")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    x = np.arange(len(conv_df))
    ax.bar(x - 0.18, conv_df["Switch_pct_among_high_raw"], 0.36, label="Raw", color="#4C78A8")
    ax.bar(x + 0.18, conv_df["Switch_pct_among_high_overlap_weight"], 0.36, label="Overlap weighted", color="#59A14F")
    ax.set_xticks(x, ["RFA factual", "IRE factual"])
    ax.set_ylabel("Switch-only risk re-stratification among high-risk (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylim(0, 100)
    ax.set_title("C  Model-based risk re-stratification")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    if not horizon_df.empty:
        x = np.arange(len(horizon_df))
        y = horizon_df["AUROC"].to_numpy(dtype=float)
        lo = y - horizon_df["AUROC_95CI_Lower"].to_numpy(dtype=float)
        hi = horizon_df["AUROC_95CI_Upper"].to_numpy(dtype=float) - y
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", capsize=4, color="#2C7FB8", lw=1.5)
        ax.set_xticks(x, horizon_df["Factual_treatment"])
    ax.set_ylabel("AUROC (12-month LTP)")
    ax.set_ylim(0, 1)
    ax.set_title("D  Fixed-horizon discrimination")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Revised centre-overlap and fixed-horizon sensitivity analyses", fontsize=14, fontweight="bold")
    fig.savefig(OUT / "Figure_CentreAdjusted_RiskRestratification.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / "Figure_CentreAdjusted_RiskRestratification.pdf", bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "analysis_version": "LIGHTCURE statistical revision v1",
        "source_workbook": str(CACHE),
        "decision_table": str(DECISION),
        "center_adjustment": "Centre-stratified propensity model in the only centre with observed RFA/IRE overlap; overlap weights were used for covariate balance and descriptive risk re-stratification.",
        "overlap_centres": [str(x) for x in overlap_centers],
        "primary_overlap_centre_code": str(primary_center),
        "positivity_conclusion": "All other centres were treatment-pure in the supplied decision table and were not used for a centre-adjusted cross-treatment contrast.",
        "fixed_horizon": "LTP within 12 months; non-events required at least 12 months of verified follow-up.",
        "ire_transfer_locking": "Strategy selected using the development/validation partition; performance reported once in the largest held-out IRE centre.",
        "reader_uncertainty": "Case-cluster bootstrap 95% CIs for before-versus-after changes; phase order remained fixed.",
        "report_extraction_reproducibility": "No independent double-review file or reader-level report-extraction audit was present in the supplied data; no kappa/ICC was invented.",
        "dynamic_model": "Current production artifact includes IHC inputs at T0; manuscript revision separates this as IHC-enhanced exploratory T0 and defines a clinical-deployment T0 without IHC as a required follow-up analysis.",
    }
    (OUT / "Statistical_Revision_Manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(OUT), "primary_center_code": str(primary_center), "overlap_centres": [str(x) for x in overlap_centers], "horizon": horizon_df.to_dict(orient="records"), "heldout": held_df.to_dict(orient="records"), "reader": reader_df.to_dict(orient="records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
