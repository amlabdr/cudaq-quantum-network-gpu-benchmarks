"""Tests for backend selection and fallback behavior."""

from __future__ import annotations

from cudaq_qnet_bench import backends


def test_select_backend_never_crashes() -> None:
    info = backends.select_backend()
    assert isinstance(info.selected_target, str)
    assert isinstance(info.using_gpu, bool)
    assert isinstance(info.cpu_fallback_used, bool)


def test_backend_summary_contains_fields() -> None:
    info = backends.select_backend(preferred_target="nvidia")
    summary = backends.backend_summary(info)
    assert "selected=" in summary
    assert "gpu=" in summary


def test_no_cudaq_path_has_clear_reason() -> None:
    if backends.has_cudaq():
        return
    info = backends.select_backend()
    assert info.cpu_fallback_used
    assert "CUDA-Q not installed" in info.reason
