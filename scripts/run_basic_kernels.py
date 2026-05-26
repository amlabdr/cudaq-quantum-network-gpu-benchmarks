from __future__ import annotations

from cudaq_qnet_bench import backends
from cudaq_qnet_bench.benchmark import run_and_save_benchmark


def main() -> None:
    info = backends.select_backend()
    print("Backend:", backends.backend_summary(info))
    df, path = run_and_save_benchmark(
        output_csv="results/basic_kernels.csv",
        circuits_to_run=("bell", "ghz", "teleportation", "entanglement_swapping"),
        qubit_values=(2, 4, 8),
        shots_values=(256,),
        repeats=2,
    )
    print(f"Saved {len(df)} rows to {path}")
    print(df[["circuit", "num_qubits", "shots", "selected_target", "runtime_seconds", "status"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
