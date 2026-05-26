from __future__ import annotations

from cudaq_qnet_bench import backends
from cudaq_qnet_bench.benchmark import run_and_save_benchmark
from cudaq_qnet_bench.metrics import summarize_results


def main() -> None:
    info = backends.select_backend()
    print("Backend:", backends.backend_summary(info))
    df, path = run_and_save_benchmark(
        output_csv="results/scaling_benchmark.csv",
        circuits_to_run=("ghz",),
        qubit_values=(2, 4, 8, 12, 16, 20),
        shots_values=(128, 512, 2048),
        repeats=3,
    )
    print(f"Saved {len(df)} rows to {path}")
    print(summarize_results(df).to_string(index=False))


if __name__ == "__main__":
    main()
