"""Core CUDA-Q kernels for quantum networking primitives."""

from __future__ import annotations

from typing import Any

try:
    import cudaq
except Exception:  # pragma: no cover - environment-dependent
    cudaq = None  # type: ignore[assignment]


def has_cudaq() -> bool:
    """Return True when CUDA-Q is importable."""
    return cudaq is not None


if cudaq is not None:

    @cudaq.kernel
    def bell_state_kernel() -> None:
        q = cudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])


    @cudaq.kernel
    def ghz_state_kernel(num_qubits: int) -> None:
        q = cudaq.qvector(num_qubits)
        h(q[0])
        for i in range(1, num_qubits):
            x.ctrl(q[0], q[i])


    @cudaq.kernel
    def teleportation_kernel() -> None:
        q = cudaq.qvector(3)
        h(q[1])
        x.ctrl(q[1], q[2])

        h(q[0])
        x.ctrl(q[0], q[1])
        h(q[0])

        mz0 = mz(q[0])
        mz1 = mz(q[1])

        x.ctrl(mz1, q[2])
        z.ctrl(mz0, q[2])


    @cudaq.kernel
    def entanglement_swapping_kernel() -> None:
        q = cudaq.qvector(4)

        h(q[0])
        x.ctrl(q[0], q[1])

        h(q[2])
        x.ctrl(q[2], q[3])

        x.ctrl(q[1], q[2])
        h(q[1])

        mz(q[1])
        mz(q[2])


else:

    def _missing_cudaq(*_: Any, **__: Any) -> None:
        raise RuntimeError("CUDA-Q is not installed. Install cuda-quantum to execute kernels.")

    bell_state_kernel = _missing_cudaq
    ghz_state_kernel = _missing_cudaq
    teleportation_kernel = _missing_cudaq
    entanglement_swapping_kernel = _missing_cudaq
