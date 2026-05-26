"""Circuit builders and sampling wrappers for benchmark execution."""

from __future__ import annotations

from typing import Callable

from . import kernels

KernelFactory = Callable[..., object]


CIRCUIT_REGISTRY: dict[str, KernelFactory] = {
    "bell": kernels.bell_state_kernel,
    "ghz": kernels.ghz_state_kernel,
    "teleportation": kernels.teleportation_kernel,
    "entanglement_swapping": kernels.entanglement_swapping_kernel,
}


def list_circuits() -> list[str]:
    """Return supported circuit names."""
    return sorted(CIRCUIT_REGISTRY)


def build_kernel(circuit_name: str, num_qubits: int | None = None) -> object:
    """Build kernel object for a named circuit.

    The GHZ kernel requires ``num_qubits``.
    """
    if circuit_name not in CIRCUIT_REGISTRY:
        raise ValueError(f"Unsupported circuit '{circuit_name}'.")

    if circuit_name == "ghz":
        if num_qubits is None:
            raise ValueError("num_qubits is required for GHZ circuit.")
        return CIRCUIT_REGISTRY[circuit_name](num_qubits)

    return CIRCUIT_REGISTRY[circuit_name]()
