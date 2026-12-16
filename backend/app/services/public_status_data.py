"""Public US nuclear plant status time-series loaders (export-control-safe).

Sources (US government public data; no plant design / control / physics content):
- US NRC Power Reactor Status Reports (daily % power by unit)
- EIA NUC_STATUS bulk (daily % outage by generator; derived from NRC status)

Licence: US federal government public information / EIA open data terms.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NRC_365_URL = (
    "https://www.nrc.gov/reading-rm/doc-collections/event-status/"
    "reactor-status/PowerReactorStatusForLast365Days.txt"
)
EIA_NUC_STATUS_ZIP_URL = "https://www.eia.gov/opendata/bulk/NUC_STATUS.zip"


@dataclass
class ProvenanceRecord:
    name: str
    url: str
    local_path: str
    sha256: str
    downloaded_utc: str
    licence_note: str
    bytes: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 120) -> ProvenanceRecord:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)  # noqa: S310 — public gov data URLs
    return ProvenanceRecord(
        name=dest.name,
        url=url,
        local_path=str(dest),
        sha256=sha256_file(dest),
        downloaded_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        licence_note=(
            "US federal public data (NRC status reports / EIA open data). "
            "No redistribution restrictions identified for research use; "
            "cite NRC and EIA as sources."
        ),
        bytes=dest.stat().st_size,
    )


def ensure_public_datasets(project_root: Path) -> dict:
    """Download NRC 365-day file and EIA NUC_STATUS zip if missing; write provenance."""
    nrc_path = project_root / "data" / "raw" / "nrc" / "PowerReactorStatusForLast365Days.txt"
    eia_zip = project_root / "data" / "raw" / "eia" / "NUC_STATUS.zip"
    records = [
        download_file(NRC_365_URL, nrc_path),
        download_file(EIA_NUC_STATUS_ZIP_URL, eia_zip),
    ]
    # Extract zip if needed
    extract_dir = project_root / "data" / "raw" / "eia"
    txt = extract_dir / "NUC_STATUS.txt"
    if not txt.exists():
        import zipfile

        with zipfile.ZipFile(eia_zip, "r") as zf:
            zf.extractall(extract_dir)
    prov = {
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": [asdict(r) for r in records],
        "eia_extracted_txt_sha256": sha256_file(txt) if txt.exists() else None,
    }
    out = project_root / "data" / "provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prov, indent=2))
    return prov


def load_nrc_365(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(
        df["ReportDt"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"
    ).dt.normalize()
    if df["date"].isna().any():
        df.loc[df["date"].isna(), "date"] = pd.to_datetime(
            df.loc[df["date"].isna(), "ReportDt"], errors="coerce"
        ).dt.normalize()
    df["unit"] = df["Unit"].astype(str).str.strip()
    df["power_pct"] = pd.to_numeric(df["Power"], errors="coerce")
    df = df.dropna(subset=["date", "unit", "power_pct"])
    df["source"] = "nrc_365"
    return df[["date", "unit", "power_pct", "source"]].sort_values(["unit", "date"])


def _parse_eia_unit_name(name: str) -> str:
    """Turn EIA series name into a readable unit label."""
    # e.g. "Nuclear generating capacity percent outage for generator 2 at Limerick, daily"
    low = name.lower()
    if " at " in low:
        plant = name.split(" at ", 1)[1]
        plant = plant.replace(", daily", "").strip()
    else:
        plant = name
    # extract generator number if present
    gen = None
    for token in name.replace(",", " ").split():
        if token.isdigit():
            gen = token
            break
    if gen and gen not in plant:
        return f"{plant} {gen}".strip()
    return plant


def load_eia_out_pct(path: Path, min_points: int = 365) -> pd.DataFrame:
    """Load plant-generator daily power % from EIA OUT_PCT series (power = 100 - outage%)."""
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = obj.get("series_id") or ""
            if not (sid.startswith("NUC_STATUS.OUT_PCT.") and sid.endswith(".D")):
                continue
            if ".US." in sid:
                continue
            data = obj.get("data") or []
            if len(data) < min_points:
                continue
            unit = _parse_eia_unit_name(obj.get("name") or sid)
            for item in data:
                if not item or len(item) < 2:
                    continue
                d, v = item[0], item[1]
                if v is None:
                    continue
                try:
                    out_pct = float(v)
                except (TypeError, ValueError):
                    continue
                # Clamp; treat as percent outage → percent power
                power = float(np.clip(100.0 - out_pct, 0.0, 100.0))
                rows.append(
                    {
                        "date": pd.to_datetime(str(d), format="%Y%m%d", errors="coerce"),
                        "unit": unit,
                        "power_pct": power,
                        "series_id": sid,
                        "source": "eia_nuc_status",
                    }
                )
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df["date"] = df["date"].dt.normalize()
    # Deduplicate same unit-date (keep mean if collisions)
    df = (
        df.groupby(["date", "unit", "source"], as_index=False)["power_pct"]
        .mean()
        .sort_values(["unit", "date"])
    )
    return df


def label_derate_onsets(
    df: pd.DataFrame,
    high_power: float = 90.0,
    low_power: float = 50.0,
    lead_days: int = 3,
) -> pd.DataFrame:
    """Label derate/outage onsets and early-warning windows from public power %.

    Onset: power drops from >= high_power (prior day) to <= low_power.
    Pre-event positives: lead_days before onset (exclusive of onset day).
    Outage/derate days (power <= low_power) are marked in_outage and excluded
    from normal-day false-alarm denominators.
    """
    pieces = []
    for unit, g in df.groupby("unit", sort=False):
        g = g.sort_values("date").copy()
        g["prev_power"] = g["power_pct"].shift(1)
        g["onset"] = (
            (g["power_pct"] <= low_power)
            & (g["prev_power"] >= high_power)
            & g["prev_power"].notna()
        ).astype(int)
        g["in_outage"] = (g["power_pct"] <= low_power).astype(int)
        g["pre_event"] = 0
        onset_idx = np.flatnonzero(g["onset"].to_numpy())
        pre = g["pre_event"].to_numpy().copy()
        for i in onset_idx:
            start = max(0, i - lead_days)
            pre[start:i] = 1
        g["pre_event"] = pre
        # normal operating days for training / FAR: high power, not pre-event
        g["is_normal"] = (
            (g["power_pct"] >= high_power) & (g["pre_event"] == 0) & (g["in_outage"] == 0)
        ).astype(int)
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def window_feature_matrix(
    power: np.ndarray,
    window: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Build simple window features; returns (X, end_indices)."""
    xs = []
    ends = []
    for i in range(window - 1, len(power)):
        w = power[i - window + 1 : i + 1]
        if np.any(~np.isfinite(w)):
            continue
        delta = np.diff(w)
        feats = np.array(
            [
                float(np.mean(w)),
                float(np.std(w)),
                float(np.min(w)),
                float(np.max(w)),
                float(w[-1]),
                float(w[-1] - w[0]),
                float(np.mean(delta)) if len(delta) else 0.0,
                float(np.sum(w < 98.0)),
                float(np.sum(w < 95.0)),
                float(np.min(delta)) if len(delta) else 0.0,
            ],
            dtype=np.float64,
        )
        xs.append(feats)
        ends.append(i)
    if not xs:
        return np.zeros((0, 10)), np.zeros((0,), dtype=int)
    return np.vstack(xs), np.asarray(ends, dtype=int)
