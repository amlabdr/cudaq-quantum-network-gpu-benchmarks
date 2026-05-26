# cudaq-quantum-network-gpu-benchmarks

Engineering-grade CUDA-Q benchmark suite for quantum networking circuits and simulation workloads with backend-aware CPU fallback and reproducible reporting.

## Why CUDA-Q Matters

CUDA-Q provides a unified programming model for hybrid quantum-classical workflows and accelerated simulation backends. For engineering teams, it enables one codebase to target CPU simulators and GPU-enabled simulators, improving developer productivity and performance experimentation.

## Why This Project Matters for Quantum Networking

This repository benchmarks core circuit primitives used across quantum networking and distributed quantum information workflows:
- Bell-state preparation
- GHZ-state preparation
- Teleportation
- Entanglement swapping

It also includes an optional QAOA-style MaxCut workload as a proxy for network/resource-allocation optimization tasks.

## Features

- CUDA-Q kernels for networking primitives
- Backend selection with safe CPU fallback
- Runtime/scalability benchmarking across qubits, shots, and targets
- Reproducible CSV outputs in `results/`
- Plot generation for runtime trends
- Optional QAOA-style optimization example
- Pytest suite with graceful skips when CUDA-Q is unavailable

## Installation

1. Clone and enter the repo.
2. Create a virtual environment.
3. Install dependencies.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Optional: install CUDA-Q (`cuda-quantum`) for kernel execution.

## CPU Fallback

If CUDA-Q or an NVIDIA-compatible target is unavailable, backend selection returns a clear CPU fallback mode instead of crashing. Benchmark rows are still produced and marked with `status=skipped` or CPU target metadata so workflows remain reproducible.

## Optional GPU Execution

If a CUDA-Q GPU target (for example `nvidia`) is available, run backend comparison:

```bash
python scripts/run_backend_comparison.py
```

This attempts CPU and GPU-target runs and records target metadata in CSV files.

## Example Commands

Run basic kernels benchmark:

```bash
python scripts/run_basic_kernels.py
```

Run GHZ scaling benchmark:

```bash
python scripts/run_scaling_benchmark.py
```

Run optional QAOA-style MaxCut example:

```bash
python scripts/run_qaoa_maxcut.py
```

Generate plots from benchmark CSV:

```bash
python -c "from cudaq_qnet_bench.plotting import generate_plots_from_csv; print(generate_plots_from_csv('results/scaling_benchmark.csv','results'))"
```

Run tests:

```bash
pytest -q
```

## Example Output (Typical)

```text
Backend: requested=auto selected=qpp-cpu gpu=False cpu_fallback=True reason=Target set successfully.
Saved 24 rows to results/basic_kernels.csv
                 circuit  num_qubits  shots selected_target  runtime_seconds status
                    bell           2    256        qpp-cpu         0.001245     ok
                     ghz           8    256        qpp-cpu         0.003812     ok
            teleportation           3    256        qpp-cpu         0.001901     ok
    entanglement_swapping           4    256        qpp-cpu         0.002219     ok
```

## Project Structure

```text
cudaq-quantum-network-gpu-benchmarks/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/
│   └── cudaq_qnet_bench/
│       ├── __init__.py
│       ├── kernels.py
│       ├── circuits.py
│       ├── benchmark.py
│       ├── backends.py
│       ├── metrics.py
│       ├── qaoa_maxcut.py
│       └── plotting.py
├── scripts/
│   ├── run_basic_kernels.py
│   ├── run_scaling_benchmark.py
│   ├── run_backend_comparison.py
│   └── run_qaoa_maxcut.py
├── tests/
│   ├── test_kernels.py
│   ├── test_metrics.py
│   └── test_backend_selection.py
└── results/
    └── .gitkeep
```

## Technologies Used

- Python 3.10+
- NVIDIA CUDA-Q (optional runtime dependency)
- NumPy
- Pandas
- Matplotlib
- Pytest

## Resume Bullet

Built a CUDA-Q benchmarking suite for GPU-accelerated simulation of quantum-network circuits, including Bell/GHZ-state preparation, teleportation, entanglement swapping, backend selection, runtime scaling analysis, and reproducible performance reporting.

## Future Work

- Add multi-node/distributed simulation sweeps
- Add noise-model and fidelity tracking metrics
- Add parameterized entanglement-routing benchmark workloads
- Add CI matrix with CUDA-Q-enabled runners
