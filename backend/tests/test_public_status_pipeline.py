from pathlib import Path

import pandas as pd

from backend.app.services.pdm_eval import (
    IsolationForestDetector,
    WindowAutoencoder,
    conformal_threshold,
    event_detection_metrics,
)
from backend.app.services.public_status_data import (
    label_derate_onsets,
    load_nrc_365,
    window_feature_matrix,
)


def test_window_feature_matrix_shape():
    power = pd.Series(range(30)).astype(float).to_numpy()
    X, ends = window_feature_matrix(power, window=14)
    assert X.shape[0] == len(ends)
    assert X.shape[1] == 10
    assert ends[-1] == 29


def test_label_derate_onsets_detects_drop():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    power = [100, 100, 100, 100, 100, 0, 0, 100, 100, 100]
    df = pd.DataFrame({"date": dates, "unit": "Test Unit", "power_pct": power, "source": "test"})
    lab = label_derate_onsets(df, high_power=90, low_power=50, lead_days=3)
    assert lab["onset"].sum() == 1
    assert lab["pre_event"].sum() == 3


def test_conformal_threshold_far():
    scores = pd.Series(range(100)).astype(float).to_numpy()
    thr = conformal_threshold(scores, target_far=0.05)
    assert thr == 94.05 or abs(thr - 94.05) < 1e-6 or 93 <= thr <= 95


def test_event_metrics_and_detectors():
    onset = [0, 0, 0, 0, 1, 0]
    alert = [0, 0, 1, 0, 0, 0]
    m = event_detection_metrics(pd.Series(range(6)), onset, alert, lead_days=3)
    assert m["n_events"] == 1
    assert m["event_recall"] == 1.0

    X = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 40).to_numpy()
    X = X + pd.Series(range(40)).to_numpy().reshape(-1, 1) * 0.01
    ae = WindowAutoencoder(hidden=(8,), max_iter=50, random_state=0).fit(X)
    err = ae.reconstruction_error(X)
    assert len(err) == len(X)
    iso = IsolationForestDetector(random_state=0).fit(X)
    s = iso.score(X)
    assert len(s) == len(X)


def test_load_nrc_if_present():
    path = Path("data/raw/nrc/PowerReactorStatusForLast365Days.txt")
    if not path.exists():
        return
    df = load_nrc_365(path)
    assert {"date", "unit", "power_pct", "source"} <= set(df.columns)
    assert len(df) > 1000
