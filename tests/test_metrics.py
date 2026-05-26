"""Tests for metrics helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from cudaq_qnet_bench import metrics


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": "2026-01-01T00:00:00+00:00",
                "circuit": "ghz",
                "num_qubits": 4,
                "shots": 256,
                "requested_target": "qpp-cpu",
                "selected_target": "qpp-cpu",
                "using_gpu": False,
                "cpu_fallback_used": True,
                "runtime_seconds": 0.1,
                "status": "ok",
                "error": "",
            }
        ]
    )


def test_validate_results_passes() -> None:
    df = _sample_df()
    metrics.validate_results(df)


def test_validate_results_missing_columns_raises() -> None:
    df = _sample_df().drop(columns=["status"])
    with pytest.raises(ValueError):
        metrics.validate_results(df)


def test_summarize_results_shape() -> None:
    df = pd.concat([_sample_df(), _sample_df()], ignore_index=True)
    summary = metrics.summarize_results(df)
    assert len(summary) == 1
    assert float(summary.loc[0, "mean_runtime_seconds"]) > 0.0
