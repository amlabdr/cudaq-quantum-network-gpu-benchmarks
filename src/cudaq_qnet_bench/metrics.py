"""Metrics helpers for benchmark dataframes and CSV output."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "timestamp",
    "circuit",
    "num_qubits",
    "shots",
    "requested_target",
    "selected_target",
    "using_gpu",
    "cpu_fallback_used",
    "runtime_seconds",
    "status",
    "error",
}


def validate_results(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Benchmark results missing columns: {missing_str}")


def save_results_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    validate_results(df)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    validate_results(df)
    return (
        df.groupby(["circuit", "selected_target", "num_qubits", "shots"], as_index=False)
        .agg(
            mean_runtime_seconds=("runtime_seconds", "mean"),
            std_runtime_seconds=("runtime_seconds", "std"),
            runs=("runtime_seconds", "count"),
        )
        .fillna(0.0)
    )
