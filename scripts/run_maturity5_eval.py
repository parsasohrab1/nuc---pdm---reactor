#!/usr/bin/env python3
"""One-command maturity level 5 evaluation on public NRC/EIA reactor status series.

Usage (from repo root):
  python scripts/run_maturity5_eval.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.services.pdm_eval import (  # noqa: E402
    IsolationForestDetector,
    WindowAutoencoder,
    conformal_threshold,
    evaluate_split,
    score_all_units,
)
from backend.app.services.public_status_data import (  # noqa: E402
    ensure_public_datasets,
    label_derate_onsets,
    load_eia_out_pct,
    load_nrc_365,
)

LEAD_DAYS = 3
WINDOW = 14
TARGET_FAR = 0.02
HIGH = 90.0
LOW = 50.0
RANDOM_STATE = 42


def _save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> int:
    prov = ensure_public_datasets(ROOT)
    eia_txt = ROOT / "data" / "raw" / "eia" / "NUC_STATUS.txt"
    nrc_txt = ROOT / "data" / "raw" / "nrc" / "PowerReactorStatusForLast365Days.txt"

    print("Loading EIA NUC_STATUS OUT_PCT …")
    eia = load_eia_out_pct(eia_txt, min_points=500)
    print(f"  EIA rows={len(eia):,} units={eia['unit'].nunique()}")

    print("Loading NRC 365-day status …")
    nrc = load_nrc_365(nrc_txt)
    print(f"  NRC rows={len(nrc):,} units={nrc['unit'].nunique()}")

    eia_l = label_derate_onsets(eia, high_power=HIGH, low_power=LOW, lead_days=LEAD_DAYS)
    nrc_l = label_derate_onsets(nrc, high_power=HIGH, low_power=LOW, lead_days=LEAD_DAYS)

    # Temporal split on EIA
    train_end = pd.Timestamp("2022-12-31")
    cal_start = pd.Timestamp("2023-01-01")
    cal_end = pd.Timestamp("2023-12-31")
    test_start = pd.Timestamp("2024-01-01")

    train_mask = eia_l["date"] <= train_end
    cal_mask = (eia_l["date"] >= cal_start) & (eia_l["date"] <= cal_end)
    test_mask = eia_l["date"] >= test_start

    # Fit detectors on normal train windows
    X_train = []
    for unit, g in eia_l.loc[train_mask].groupby("unit"):
        g = g.sort_values("date")
        power = g["power_pct"].to_numpy(dtype=float)
        from backend.app.services.public_status_data import window_feature_matrix

        X, ends = window_feature_matrix(power, window=WINDOW)
        normal = g["is_normal"].to_numpy().astype(bool)
        for row, end_i in zip(X, ends):
            if normal[end_i]:
                X_train.append(row)
    X_train = np.vstack(X_train) if X_train else np.zeros((0, 10))
    print(f"Train normal windows: {len(X_train):,}")
    if len(X_train) < 100:
        raise RuntimeError("Insufficient training windows")

    rng = np.random.default_rng(RANDOM_STATE)
    if len(X_train) > 80000:
        sel = rng.choice(len(X_train), size=80000, replace=False)
        X_fit = X_train[sel]
    else:
        X_fit = X_train

    print("Fitting IsolationForest …")
    iforest = IsolationForestDetector(random_state=RANDOM_STATE).fit(X_fit)
    print("Fitting window autoencoder …")
    ae = WindowAutoencoder(hidden=(32, 16), max_iter=120, random_state=RANDOM_STATE).fit(X_fit)

    print("Scoring EIA panel …")
    scored = score_all_units(eia_l, iforest, ae, window=WINDOW)

    # Conformal thresholds from calibration normal days
    thresholds = {}
    for method, col in {
        "threshold_below_100": "score_threshold",
        "ewma_residual": "score_ewma",
        "isolation_forest": "score_iforest",
        "window_autoencoder": "score_autoencoder",
    }.items():
        cal_normal = scored.loc[cal_mask & (scored["is_normal"] == 1), col].dropna().to_numpy()
        thresholds[method] = conformal_threshold(cal_normal, target_far=TARGET_FAR)
        print(f"  threshold[{method}] = {thresholds[method]:.6g} (n_cal={len(cal_normal):,})")

    print("Evaluating temporal held-out test …")
    temporal = evaluate_split(scored, test_mask, thresholds, lead_days=LEAD_DAYS)

    # Leave-one-unit-out on a fixed set of units (test-period scoring with global model
    # trained excluding those units' train windows — approximate LOUO via held-out units)
    units = sorted(eia_l["unit"].unique())
    rng.shuffle(units)
    held_units = set(units[:15])
    print(f"External-style held-out units (n={len(held_units)}): {sorted(held_units)[:5]} …")

    # Refit excluding held units
    X_lo = []
    for unit, g in eia_l.loc[train_mask].groupby("unit"):
        if unit in held_units:
            continue
        g = g.sort_values("date")
        power = g["power_pct"].to_numpy(dtype=float)
        from backend.app.services.public_status_data import window_feature_matrix

        X, ends = window_feature_matrix(power, window=WINDOW)
        normal = g["is_normal"].to_numpy().astype(bool)
        for row, end_i in zip(X, ends):
            if normal[end_i]:
                X_lo.append(row)
    X_lo = np.vstack(X_lo)
    if len(X_lo) > 80000:
        X_lo = X_lo[rng.choice(len(X_lo), size=80000, replace=False)]
    iforest_lo = IsolationForestDetector(random_state=RANDOM_STATE).fit(X_lo)
    ae_lo = WindowAutoencoder(hidden=(32, 16), max_iter=120, random_state=RANDOM_STATE).fit(X_lo)
    scored_lo = score_all_units(eia_l, iforest_lo, ae_lo, window=WINDOW)
    # thresholds from cal on non-held units
    thr_lo = {}
    for method, col in {
        "threshold_below_100": "score_threshold",
        "ewma_residual": "score_ewma",
        "isolation_forest": "score_iforest",
        "window_autoencoder": "score_autoencoder",
    }.items():
        m = cal_mask & (scored_lo["is_normal"] == 1) & (~scored_lo["unit"].isin(held_units))
        thr_lo[method] = conformal_threshold(scored_lo.loc[m, col].dropna().to_numpy(), TARGET_FAR)

    held_mask = test_mask & scored_lo["unit"].isin(held_units)
    louo = evaluate_split(scored_lo, held_mask, thr_lo, lead_days=LEAD_DAYS)

    # NRC-365 validation with EIA-trained model (name fuzzy match optional: score NRC alone
    # with model trained on EIA — feature space is power-only so transferable)
    print("Scoring NRC 365 with EIA-trained detectors …")
    nrc_scored = score_all_units(nrc_l, iforest, ae, window=WINDOW)
    # Use EIA calibration thresholds
    nrc_all = pd.Series(True, index=nrc_scored.index)
    nrc_eval = evaluate_split(nrc_scored, nrc_all, thresholds, lead_days=LEAD_DAYS)

    # Dataset summary stats
    def _summary(df: pd.DataFrame, name: str) -> dict:
        return {
            "name": name,
            "n_rows": int(len(df)),
            "n_units": int(df["unit"].nunique()),
            "date_min": str(df["date"].min().date()),
            "date_max": str(df["date"].max().date()),
            "n_onsets": int(df["onset"].sum()),
            "pre_event_rate": float(df["pre_event"].mean()),
            "mean_power_pct": float(df["power_pct"].mean()),
        }

    # Figures
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig1: example unit power + alerts (autoencoder)
    example_units = [
        u
        for u in scored.loc[test_mask]
        .groupby("unit")["onset"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
        if u
    ][:1]
    if example_units:
        u = example_units[0]
        g = scored[(scored["unit"] == u) & test_mask].sort_values("date")
        thr = thresholds["window_autoencoder"]
        alert = (g["score_autoencoder"].fillna(-1e9) >= thr).to_numpy()
        plt.figure(figsize=(10, 4))
        plt.plot(g["date"], g["power_pct"], color="#1f4e79", lw=1.2, label="Power %")
        on = g["onset"].astype(bool).to_numpy()
        plt.scatter(g.loc[on, "date"], g.loc[on, "power_pct"], c="#c0392b", s=40, zorder=3, label="Derate onset")
        plt.scatter(
            g.loc[alert, "date"],
            g.loc[alert, "power_pct"],
            facecolors="none",
            edgecolors="#e67e22",
            s=36,
            label="AE alert",
        )
        plt.ylim(-5, 105)
        plt.ylabel("Reported power (%)")
        plt.title(f"Public status series — {u} (held-out test window)")
        plt.legend(loc="lower left", frameon=False)
        _save_fig(fig_dir / "fig1_example_unit_alerts.png")

    # Fig2: method comparison event recall
    methods = list(temporal.keys())
    means = [temporal[m]["event_recall"]["mean"] for m in methods]
    los = [temporal[m]["event_recall"]["ci95"][0] for m in methods]
    his = [temporal[m]["event_recall"]["ci95"][1] for m in methods]
    x = np.arange(len(methods))
    plt.figure(figsize=(9, 4))
    plt.bar(x, [m if m is not None else 0 for m in means], color="#2c5f2d", alpha=0.85)
    for i, (lo, hi, m) in enumerate(zip(los, his, means)):
        if m is None or lo is None:
            continue
        plt.plot([i, i], [lo, hi], color="black", lw=1.5)
    plt.xticks(x, [m.replace("_", "\n") for m in methods], fontsize=8)
    plt.ylabel("Event recall (lead≤3d)")
    plt.title("Temporal held-out (EIA NUC_STATUS, 2024+): event recall ±95% bootstrap CI")
    plt.ylim(0, 1.05)
    _save_fig(fig_dir / "fig2_temporal_event_recall.png")

    # Fig3: FAR vs recall scatter
    plt.figure(figsize=(6, 5))
    for m, color in zip(
        methods,
        ["#7f8c8d", "#2980b9", "#8e44ad", "#27ae60"],
    ):
        r = temporal[m]["event_recall"]["mean"]
        f = temporal[m]["day_false_alarm_rate"]["mean"]
        if r is None or f is None:
            continue
        plt.scatter([f], [r], s=80, c=color, label=m)
    plt.xlabel("Day-level false-alarm rate (non-event days)")
    plt.ylabel("Event recall")
    plt.title("Recall–FAR trade-off (conformal ~2% FAR target on calibration)")
    plt.legend(fontsize=7, frameon=False)
    plt.xlim(left=0)
    plt.ylim(0, 1.05)
    _save_fig(fig_dir / "fig3_recall_far_tradeoff.png")

    # Fig4: NRC external PR-AUC bars
    plt.figure(figsize=(9, 4))
    pr = [nrc_eval[m]["ranking"].get("pr_auc") for m in methods]
    plt.bar(x, [p if p is not None else 0 for p in pr], color="#1f4e79", alpha=0.85)
    plt.xticks(x, [m.replace("_", "\n") for m in methods], fontsize=8)
    plt.ylabel("PR-AUC (pre-event vs normal)")
    plt.title("NRC last-365-days status: day-ranking PR-AUC (EIA-trained detectors)")
    plt.ylim(0, 1.05)
    _save_fig(fig_dir / "fig4_nrc_pr_auc.png")

    # Fig5: fleet power distribution
    plt.figure(figsize=(8, 4))
    sample = scored.loc[test_mask, "power_pct"].dropna()
    plt.hist(sample, bins=51, color="#1f4e79", alpha=0.85)
    plt.xlabel("Power (%)")
    plt.ylabel("Unit-days (test)")
    plt.title("EIA-derived power status distribution (held-out test years)")
    _save_fig(fig_dir / "fig5_power_distribution.png")

    results = {
        "product": "nuc-pdm",
        "maturity_level": 5,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "framing": (
            "Open-data anomaly / early-warning study on public US reactor daily "
            "power-status time series. Methods paper only — not plant deployment, "
            "not closed-loop control, no export-controlled design content."
        ),
        "datasets": {
            "eia_nuc_status": _summary(eia_l, "EIA NUC_STATUS OUT_PCT→power%"),
            "nrc_365": _summary(nrc_l, "NRC Power Reactor Status last ~365 days"),
            "provenance": prov,
        },
        "task": {
            "onset_rule": f"power drops from >={HIGH}% prior day to <={LOW}%",
            "lead_days": LEAD_DAYS,
            "window": WINDOW,
            "target_calibration_far": TARGET_FAR,
            "train_end": str(train_end.date()),
            "calibration_year": "2023",
            "test_start": str(test_start.date()),
        },
        "thresholds": thresholds,
        "temporal_heldout_eia": temporal,
        "heldout_units_eia": {
            "units": sorted(held_units),
            "metrics": louo,
        },
        "nrc_365_transfer": nrc_eval,
        "headline": {
            "best_temporal_method": max(
                methods,
                key=lambda m: (temporal[m]["event_recall"]["mean"] or -1),
            ),
            "temporal_event_recall": {
                m: temporal[m]["event_recall"] for m in methods
            },
            "temporal_pr_auc": {m: temporal[m]["ranking"].get("pr_auc") for m in methods},
            "nrc_pr_auc": {m: nrc_eval[m]["ranking"].get("pr_auc") for m in methods},
        },
        "figures": [
            "results/figures/fig1_example_unit_alerts.png",
            "results/figures/fig2_temporal_event_recall.png",
            "results/figures/fig3_recall_far_tradeoff.png",
            "results/figures/fig4_nrc_pr_auc.png",
            "results/figures/fig5_power_distribution.png",
        ],
        "limits": [
            "Labels are derived from the same public power-status series (derate/outage onsets), not independent work-order tickets.",
            "EIA NUC_STATUS is derived from NRC status; NRC-365 transfer is a format/freshness check, not a fully independent sensor modality.",
            "Daily resolution cannot support sub-hour early warning claimed in the original synthetic SRS.",
            "No claim of plant deployment, operator decision support certification, or closed-loop control.",
            "Export-control-safe framing: public % power / % outage only; no reactor physics, control-rod, or design details.",
        ],
    }

    out = ROOT / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")
    # Processed panel sample for inspection (not required for paper numbers)
    sample_path = ROOT / "data" / "processed" / "eia_power_sample.csv"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    eia_l.head(5000).to_csv(sample_path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
