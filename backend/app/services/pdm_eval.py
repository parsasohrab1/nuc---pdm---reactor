"""PdM / anomaly early-warning evaluation on public reactor status series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from backend.app.services.public_status_data import window_feature_matrix


def _ewma_scores(power: np.ndarray, span: int = 14) -> np.ndarray:
    s = pd.Series(power).ewm(span=span, adjust=False).mean().to_numpy()
    resid = s - power
    # Positive resid when power falls below ewma → anomaly direction for derates
    return resid


class WindowAutoencoder:
    """Dense autoencoder on window features (sklearn MLP; TF-free, reproducible)."""

    def __init__(self, hidden=(32, 16), max_iter: int = 200, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
        )

    def fit(self, X: np.ndarray) -> "WindowAutoencoder":
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, Xs)
        return self

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        pred = self.model.predict(Xs)
        return np.mean((Xs - pred) ** 2, axis=1)


class IsolationForestDetector:
    def __init__(self, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        # decision_function: higher = more normal → invert
        return -self.model.decision_function(Xs)


def conformal_threshold(normal_scores: np.ndarray, target_far: float = 0.01) -> float:
    """Distribution-free threshold: (1 - target_far) quantile of normal-day scores."""
    if len(normal_scores) == 0:
        return float("inf")
    q = np.clip(1.0 - target_far, 0.0, 1.0)
    return float(np.quantile(normal_scores, q))


def event_detection_metrics(
    dates: pd.Series,
    onset: np.ndarray,
    alert: np.ndarray,
    lead_days: int = 3,
) -> dict:
    """Event-level recall, mean lead time, and day-level FAR on non-event days."""
    onset_arr = np.asarray(onset).astype(bool)
    alert_arr = np.asarray(alert).astype(bool)
    onset_idx = np.flatnonzero(onset_arr)
    hits = 0
    lead_times = []
    for i in onset_idx:
        start = max(0, i - lead_days)
        window = alert_arr[start:i]  # before onset
        if np.any(window):
            hits += 1
            # lead = days from first alert to onset
            first = int(np.flatnonzero(window)[0])
            lead_times.append(i - (start + first))
    n_events = len(onset_idx)
    recall = hits / n_events if n_events else float("nan")
    # false alerts: alerts on days that are not onset and not in pre-window of any onset
    pre = np.zeros_like(onset_arr, dtype=bool)
    for i in onset_idx:
        start = max(0, i - lead_days)
        pre[start:i] = True
    eligible_far = (~onset_arr) & (~pre)
    far = float(alert_arr[eligible_far].mean()) if eligible_far.any() else float("nan")
    return {
        "n_events": int(n_events),
        "event_recall": float(recall) if n_events else None,
        "mean_lead_days": float(np.mean(lead_times)) if lead_times else None,
        "median_lead_days": float(np.median(lead_times)) if lead_times else None,
        "day_false_alarm_rate": far,
        "n_alert_days": int(alert_arr.sum()),
    }


def day_ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """y_true: 1 = pre-event day, 0 = normal day (exclude outage/other)."""
    if len(np.unique(y_true)) < 2:
        return {"pr_auc": None, "roc_auc": None, "n_pos": int(y_true.sum()), "n_neg": int((1 - y_true).sum())}
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((1 - y_true).sum()),
    }


def bootstrap_ci(values: list[float], n_boot: int = 500, seed: int = 0) -> dict:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(sample)))
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(np.mean(arr)), "ci95": [float(lo), float(hi)], "n": int(len(arr))}


def gather_train_matrices(
    labeled: pd.DataFrame,
    train_mask: pd.Series,
    window: int = 14,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Fit features on normal train days; also return per-unit arrays for scoring."""
    X_train = []
    unit_payload = []
    for unit, g in labeled.groupby("unit"):
        g = g.sort_values("date")
        mask = train_mask.loc[g.index].to_numpy()
        power = g["power_pct"].to_numpy(dtype=float)
        X, ends = window_feature_matrix(power, window=window)
        if len(ends) == 0:
            continue
        # normal windows ending on normal train days
        normal = g["is_normal"].to_numpy().astype(bool)
        for row, end_i in zip(X, ends):
            if mask[end_i] and normal[end_i]:
                X_train.append(row)
        unit_payload.append((unit, power, g.index.to_numpy()))
    if not X_train:
        return np.zeros((0, 10)), unit_payload
    return np.vstack(X_train), unit_payload


def score_all_units(
    labeled: pd.DataFrame,
    iforest: IsolationForestDetector,
    ae: WindowAutoencoder,
    window: int = 14,
) -> pd.DataFrame:
    """Attach model scores to each day (NaN where window incomplete)."""
    out_rows = []
    for unit, g in labeled.groupby("unit"):
        g = g.sort_values("date").copy()
        power = g["power_pct"].to_numpy(dtype=float)
        X, ends = window_feature_matrix(power, window=window)
        score_if = np.full(len(g), np.nan)
        score_ae = np.full(len(g), np.nan)
        score_ewma = _ewma_scores(power)
        score_thr = 100.0 - power
        if len(ends):
            score_if[ends] = iforest.score(X)
            score_ae[ends] = ae.reconstruction_error(X)
        g["score_threshold"] = score_thr
        g["score_ewma"] = score_ewma
        g["score_iforest"] = score_if
        g["score_autoencoder"] = score_ae
        out_rows.append(g)
    return pd.concat(out_rows, ignore_index=False)


def evaluate_split(
    scored: pd.DataFrame,
    eval_mask: pd.Series,
    thresholds: dict[str, float],
    lead_days: int = 3,
) -> dict:
    """Aggregate event and ranking metrics over units in eval_mask days."""
    methods = {
        "threshold_below_100": "score_threshold",
        "ewma_residual": "score_ewma",
        "isolation_forest": "score_iforest",
        "window_autoencoder": "score_autoencoder",
    }
    results = {}
    for method, col in methods.items():
        event_recs = []
        leads = []
        fars = []
        y_all = []
        s_all = []
        for unit, g in scored.groupby("unit"):
            g = g.sort_values("date")
            m = eval_mask.loc[g.index].to_numpy()
            if m.sum() < 30:
                continue
            sub = g.loc[m]
            scores = sub[col].to_numpy(dtype=float)
            # fill NaN scores with -inf so they never alert
            scores_filled = np.where(np.isfinite(scores), scores, -1e18)
            thr = thresholds[method]
            alert = scores_filled >= thr
            em = event_detection_metrics(
                sub["date"],
                sub["onset"].to_numpy(),
                alert,
                lead_days=lead_days,
            )
            event_recs.append(em["event_recall"])
            if em["mean_lead_days"] is not None:
                leads.append(em["mean_lead_days"])
            if em["day_false_alarm_rate"] is not None and np.isfinite(em["day_false_alarm_rate"]):
                fars.append(em["day_false_alarm_rate"])
            # ranking: pre-event vs normal within eval
            rank_mask = (sub["pre_event"] == 1) | (sub["is_normal"] == 1)
            y = sub.loc[rank_mask, "pre_event"].to_numpy()
            s = sub.loc[rank_mask, col].to_numpy()
            ok = np.isfinite(s)
            if ok.sum() and len(np.unique(y[ok])) > 1:
                y_all.append(y[ok])
                s_all.append(s[ok])
        y_cat = np.concatenate(y_all) if y_all else np.array([])
        s_cat = np.concatenate(s_all) if s_all else np.array([])
        results[method] = {
            "event_recall": bootstrap_ci([r for r in event_recs if r is not None]),
            "mean_lead_days": bootstrap_ci(leads),
            "day_false_alarm_rate": bootstrap_ci(fars),
            "ranking": day_ranking_metrics(y_cat, s_cat) if len(y_cat) else {"pr_auc": None, "roc_auc": None},
            "n_units_scored": int(sum(1 for r in event_recs if r is not None or True)),
        }
    return results
