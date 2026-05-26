"""Backend detection and safe target selection for CUDA-Q execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BackendInfo:
    requested_target: str | None
    selected_target: str
    using_gpu: bool
    cpu_fallback_used: bool
    reason: str


try:
    import cudaq
except Exception:  # pragma: no cover - environment-dependent
    cudaq = None  # type: ignore[assignment]


def has_cudaq() -> bool:
    return cudaq is not None


def available_targets() -> list[str]:
    """Return best-effort list of known CUDA-Q targets."""
    if cudaq is None:
        return []

    names: list[str] = []
    for attr in ("get_targets", "list_targets"):
        fn = getattr(cudaq, attr, None)
        if fn is None:
            continue
        try:
            raw = fn()
            for item in raw:
                text = str(item)
                if text and text not in names:
                    names.append(text)
        except Exception:
            continue

    # Include common targets when discovery API is absent or incomplete.
    common = ["qpp-cpu", "density-matrix-cpu", "nvidia"]
    for target in common:
        if target not in names:
            names.append(target)
    return names


def select_backend(preferred_target: str | None = None) -> BackendInfo:
    """Select CUDA-Q execution target with CPU fallback.

    If CUDA-Q is unavailable, report a virtual CPU fallback without raising.
    """
    if cudaq is None:
        return BackendInfo(
            requested_target=preferred_target,
            selected_target="cpu-fallback-no-cudaq",
            using_gpu=False,
            cpu_fallback_used=True,
            reason="CUDA-Q not installed; execution modules should skip runtime sampling.",
        )

    targets = available_targets()
    gpu_candidates = ["nvidia", "nvidia-fp64"]
    cpu_candidates = ["qpp-cpu", "density-matrix-cpu"]

    requested = preferred_target
    trial_order: list[str] = []
    if requested:
        trial_order.append(requested)
    trial_order.extend([t for t in gpu_candidates if t not in trial_order])
    trial_order.extend([t for t in cpu_candidates if t not in trial_order])

    for target in trial_order:
        if target not in targets and target not in gpu_candidates + cpu_candidates:
            continue
        try:
            cudaq.set_target(target)
            return BackendInfo(
                requested_target=requested,
                selected_target=target,
                using_gpu=target in gpu_candidates,
                cpu_fallback_used=target in cpu_candidates,
                reason="Target set successfully.",
            )
        except Exception:
            continue

    return BackendInfo(
        requested_target=requested,
        selected_target="qpp-cpu",
        using_gpu=False,
        cpu_fallback_used=True,
        reason="Unable to set requested/GPU target; CPU fallback selected.",
    )


def backend_summary(info: BackendInfo) -> str:
    """Create a concise backend status line for logs/CLI."""
    return (
        f"requested={info.requested_target or 'auto'} selected={info.selected_target} "
        f"gpu={info.using_gpu} cpu_fallback={info.cpu_fallback_used} reason={info.reason}"
    )
