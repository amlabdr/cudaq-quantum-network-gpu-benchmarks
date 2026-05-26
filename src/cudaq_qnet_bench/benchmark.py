"""Benchmark runtime/scalability for CUDA-Q network circuits."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Iterable

import pandas as pd

from . import backends, circuits, kernels, metrics

try:
    import cudaq
except Exception:  # pragma: no cover - environment-dependent
    cudaq = None  # type: ignore[assignment]


DEFAULT_CIRCUITS = ["bell", "ghz", "teleportation", "entanglement_swapping"]


def _sample_kernel(circuit_name: str, num_qubits: int, shots: int) -> None:
    if cudaq is None:
        raise RuntimeError("CUDA-Q not installed.")

    if circuit_name == "ghz":
        cudaq.sample(kernels.ghz_state_kernel, num_qubits, shots_count=shots)
        return

    if circuit_name == "bell":
        cudaq.sample(kernels.bell_state_kernel, shots_count=shots)
        return

    if circuit_name == "teleportation":
        cudaq.sample(kernels.teleportation_kernel, shots_count=shots)
        return

    if circuit_name == "entanglement_swapping":
        cudaq.sample(kernels.entanglement_swapping_kernel, shots_count=shots)
        return

    raise ValueError(f"Unsupported circuit '{circuit_name}'.")


def run_benchmark(
    circuits_to_run: Iterable[str],
    qubit_values: Iterable[int],
    shots_values: Iterable[int],
    repeats: int = 3,
    preferred_target: str | None = None,
) -> pd.DataFrame:
    """Run runtime benchmark and return row-wise measurements."""
    info = backends.select_backend(preferred_target=preferred_target)
    rows: list[dict[str, object]] = []

    for circuit_name in circuits_to_run:
        for num_qubits in qubit_values:
            if circuit_name != "ghz":
                # Keep primitive qubit count fixed where circuit topology is fixed.
                num_qubits = {"bell": 2, "teleportation": 3, "entanglement_swapping": 4}[circuit_name]
            for shots in shots_values:
                for _ in range(repeats):
                    row = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "circuit": circuit_name,
                        "num_qubits": num_qubits,
                        "shots": shots,
                        **asdict(info),
                        "runtime_seconds": float("nan"),
                        "status": "ok",
                        "error": "",
                    }
                    start = perf_counter()
                    try:
                        _sample_kernel(circuit_name, num_qubits, shots)
                        row["runtime_seconds"] = perf_counter() - start
                    except Exception as exc:  # pragma: no cover - env-dependent
                        row["runtime_seconds"] = perf_counter() - start
                        row["status"] = "skipped" if not kernels.has_cudaq() else "error"
                        row["error"] = str(exc)
                    rows.append(row)

    df = pd.DataFrame(rows)
    metrics.validate_results(df)
    return df


def run_and_save_benchmark(
    output_csv: str | Path,
    circuits_to_run: Iterable[str] = DEFAULT_CIRCUITS,
    qubit_values: Iterable[int] = (2, 4, 8, 12),
    shots_values: Iterable[int] = (128, 512, 2048),
    repeats: int = 3,
    preferred_target: str | None = None,
) -> tuple[pd.DataFrame, Path]:
    df = run_benchmark(
        circuits_to_run=circuits_to_run,
        qubit_values=qubit_values,
        shots_values=shots_values,
        repeats=repeats,
        preferred_target=preferred_target,
    )
    path = metrics.save_results_csv(df, output_csv)
    return df, path
