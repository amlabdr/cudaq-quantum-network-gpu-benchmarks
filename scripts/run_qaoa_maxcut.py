from __future__ import annotations

from cudaq_qnet_bench.qaoa_maxcut import run_qaoa_maxcut_example


def main() -> None:
    result = run_qaoa_maxcut_example(num_nodes=6, shots=2000)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
