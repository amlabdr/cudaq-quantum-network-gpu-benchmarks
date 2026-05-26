"""Unit tests for kernel and circuit definitions."""

from __future__ import annotations

import pytest

from cudaq_qnet_bench import circuits, kernels


@pytest.mark.parametrize("name", ["bell", "ghz", "teleportation", "entanglement_swapping"])
def test_circuit_registry_contains_expected_names(name: str) -> None:
    assert name in circuits.CIRCUIT_REGISTRY


def test_list_circuits_sorted() -> None:
    names = circuits.list_circuits()
    assert names == sorted(names)


def test_unknown_circuit_raises() -> None:
    with pytest.raises(ValueError):
        circuits.build_kernel("does_not_exist")


def test_ghz_requires_num_qubits() -> None:
    with pytest.raises(ValueError):
        circuits.build_kernel("ghz")


def test_cudaq_presence_flag_is_boolean() -> None:
    assert isinstance(kernels.has_cudaq(), bool)


@pytest.mark.skipif(not kernels.has_cudaq(), reason="CUDA-Q not installed; skipping kernel construction test.")
def test_kernels_can_be_constructed_when_cudaq_available() -> None:
    circuits.build_kernel("bell")
    circuits.build_kernel("ghz", num_qubits=4)
    circuits.build_kernel("teleportation")
    circuits.build_kernel("entanglement_swapping")
