"""Reading, writing and summarising benchmark results (CSV via pandas) plus run metadata."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Sequence
from dataclasses import asdict, fields
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from qce.benchmarking.harness import BenchmarkRecord

__all__ = [
    "COLUMNS",
    "records_to_dataframe",
    "save_records_csv",
    "load_records_csv",
    "summarise",
    "environment_info",
    "save_metadata",
]

COLUMNS: list[str] = [f.name for f in fields(BenchmarkRecord)]
_BOOL_COLUMNS = ("success", "correct")


def records_to_dataframe(records: Sequence[BenchmarkRecord]) -> pd.DataFrame:
    """One row per record, columns in the fixed schema order."""
    return pd.DataFrame([asdict(r) for r in records], columns=COLUMNS)


def save_records_csv(records: Sequence[BenchmarkRecord], path: str | os.PathLike) -> Path:
    """Write records to CSV (parent directories are created) and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records_to_dataframe(records).to_csv(out, index=False)
    return out


def load_records_csv(path: str | os.PathLike) -> pd.DataFrame:
    """Load a CSV written by save_records_csv, validating the schema."""
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    for col in _BOOL_COLUMNS:
        df[col] = df[col].astype(bool)
    return df[COLUMNS]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated trials per (algorithm, kind, n, bits).

    Columns: runs, success_rate, correct_rate, time_median_s, time_mean_s, time_std_s
    (sample std, 0 for a single run), work_median, work_mean, attempts_mean, qubits.
    """
    keys = ["algorithm", "kind", "n", "bits"]
    grouped = df.groupby(keys, sort=True)
    out = grouped.agg(
        runs=("repeat", "count"),
        success_rate=("success", "mean"),
        correct_rate=("correct", "mean"),
        time_median_s=("wall_time_s", "median"),
        time_mean_s=("wall_time_s", "mean"),
        time_std_s=("wall_time_s", "std"),
        work_median=("work_units", "median"),
        work_mean=("work_units", "mean"),
        attempts_mean=("attempts", "mean"),
        qubits=("qubits", "max"),
    )
    out["time_std_s"] = out["time_std_s"].fillna(0.0)
    return out.reset_index()


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def environment_info() -> dict[str, object]:
    """Software and hardware context needed to interpret wall-clock times."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "qiskit": _version("qiskit"),
        "qiskit_aer": _version("qiskit-aer"),
        "numpy": _version("numpy"),
        "pandas": _version("pandas"),
        "simulator": "Qiskit Aer statevector (ideal, noiseless); classical simulation of the quantum step",
    }


def save_metadata(path: str | os.PathLike, config: dict[str, object]) -> Path:
    """Write the benchmark configuration and environment next to the results."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "environment": environment_info(),
    }
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out