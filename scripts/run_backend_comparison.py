from __future__ import annotations

from cudaq_qnet_bench.benchmark import run_and_save_benchmark
from cudaq_qnet_bench.metrics import summarize_results


def run_target(target: str | None, output_csv: str) -> None:
    df, path = run_and_save_benchmark(
        output_csv=output_csv,
        circuits_to_run=("ghz", "bell"),
        qubit_values=(2, 4, 8, 12),
        shots_values=(256, 2048),
        repeats=3,
        preferred_target=target,
    )
    label = target or "auto"
    print(f"[{label}] rows={len(df)} path={path}")
    print(summarize_results(df).to_string(index=False))


def main() -> None:
    run_target("qpp-cpu", "results/backend_cpu.csv")
    run_target("nvidia", "results/backend_nvidia.csv")


if __name__ == "__main__":
    main()
