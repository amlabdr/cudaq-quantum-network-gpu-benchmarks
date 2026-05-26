"""Optional QAOA-style MaxCut example workload.

This module provides a small, documented optimization benchmark inspired by
network resource-allocation objectives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .backends import backend_summary, select_backend

try:
    import cudaq
except Exception:  # pragma: no cover - environment-dependent
    cudaq = None  # type: ignore[assignment]


@dataclass(frozen=True)
class MaxCutProblem:
    num_qubits: int
    edges: tuple[tuple[int, int], ...]


def build_ring_graph(num_nodes: int) -> MaxCutProblem:
    if num_nodes < 2:
        raise ValueError("num_nodes must be >= 2")
    edges = tuple((i, (i + 1) % num_nodes) for i in range(num_nodes))
    return MaxCutProblem(num_qubits=num_nodes, edges=edges)


if cudaq is not None:

    @cudaq.kernel
    def qaoa_layer(num_qubits: int, edges: list[list[int]], gamma: float, beta: float) -> None:
        q = cudaq.qvector(num_qubits)
        for i in range(num_qubits):
            h(q[i])

        for edge in edges:
            i, j = edge[0], edge[1]
            x.ctrl(q[i], q[j])
            rz(2.0 * gamma, q[j])
            x.ctrl(q[i], q[j])

        for i in range(num_qubits):
            rx(2.0 * beta, q[i])


else:

    def qaoa_layer(*_: object, **__: object) -> None:
        raise RuntimeError("CUDA-Q not installed.")


def estimate_cut_value(bitstring: str, edges: Iterable[tuple[int, int]]) -> int:
    return sum(1 for i, j in edges if bitstring[i] != bitstring[j])


def run_qaoa_maxcut_example(num_nodes: int = 6, shots: int = 2000) -> dict[str, object]:
    problem = build_ring_graph(num_nodes)
    backend = select_backend()

    if cudaq is None:
        return {
            "backend": backend_summary(backend),
            "status": "skipped",
            "reason": "CUDA-Q not installed.",
            "num_nodes": num_nodes,
            "shots": shots,
        }

    gamma_values = np.linspace(0.1, 1.2, num=6)
    beta_values = np.linspace(0.1, 1.2, num=6)

    best = {"score": -1.0, "gamma": None, "beta": None, "top_bitstring": ""}
    edges_list = [[i, j] for i, j in problem.edges]

    for gamma in gamma_values:
        for beta in beta_values:
            counts = cudaq.sample(qaoa_layer, problem.num_qubits, edges_list, float(gamma), float(beta), shots_count=shots)
            top_bitstring = max(counts, key=counts.get)
            cut_value = estimate_cut_value(top_bitstring, problem.edges)
            score = cut_value / len(problem.edges)
            if score > best["score"]:
                best = {
                    "score": float(score),
                    "gamma": float(gamma),
                    "beta": float(beta),
                    "top_bitstring": top_bitstring,
                }

    return {
        "backend": backend_summary(backend),
        "status": "ok",
        "num_nodes": num_nodes,
        "shots": shots,
        **best,
    }
