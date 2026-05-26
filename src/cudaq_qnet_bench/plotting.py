"""Plot benchmark outputs from CSV files."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import validate_results


def plot_runtime_vs_qubits(df: pd.DataFrame, output_path: str | Path) -> Path:
    validate_results(df)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    grouped = (
        df[df["status"] == "ok"]
        .groupby(["circuit", "selected_target", "num_qubits"], as_index=False)
        .agg(runtime_seconds=("runtime_seconds", "mean"))
    )

    for (circuit, target), sub in grouped.groupby(["circuit", "selected_target"]):
        sub_sorted = sub.sort_values("num_qubits")
        ax.plot(sub_sorted["num_qubits"], sub_sorted["runtime_seconds"], marker="o", label=f"{circuit} [{target}]")

    ax.set_title("CUDA-Q Runtime vs Qubits")
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Runtime (seconds)")
    ax.grid(alpha=0.3)
    if grouped.empty:
        ax.text(0.5, 0.5, "No successful benchmark rows to plot.", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_runtime_vs_shots(df: pd.DataFrame, output_path: str | Path) -> Path:
    validate_results(df)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    grouped = (
        df[df["status"] == "ok"]
        .groupby(["circuit", "selected_target", "shots"], as_index=False)
        .agg(runtime_seconds=("runtime_seconds", "mean"))
    )

    for (circuit, target), sub in grouped.groupby(["circuit", "selected_target"]):
        sub_sorted = sub.sort_values("shots")
        ax.plot(sub_sorted["shots"], sub_sorted["runtime_seconds"], marker="o", label=f"{circuit} [{target}]")

    ax.set_title("CUDA-Q Runtime vs Shots")
    ax.set_xlabel("Shots")
    ax.set_ylabel("Runtime (seconds)")
    ax.grid(alpha=0.3)
    if grouped.empty:
        ax.text(0.5, 0.5, "No successful benchmark rows to plot.", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_plots_from_csv(input_csv: str | Path, output_dir: str | Path = "results") -> list[Path]:
    df = pd.read_csv(input_csv)
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        plot_runtime_vs_qubits(df, outdir / "runtime_vs_qubits.png"),
        plot_runtime_vs_shots(df, outdir / "runtime_vs_shots.png"),
    ]
