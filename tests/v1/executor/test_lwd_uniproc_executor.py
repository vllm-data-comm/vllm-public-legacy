# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LWD host uniproc executor DOWN-carrier harvest wiring."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from vllm.v1.lwd_control.control_scheduler import lwd_uniproc_executor
from vllm.v1.lwd_control.control_scheduler.lwd_uniproc_executor import (
    LwdHostUniProcExecutor,
)


@pytest.mark.parametrize("non_block", [False, True])
def test_collective_rpc_harvests_lwd_down_carriers(
    monkeypatch, non_block: bool
) -> None:
    output = SimpleNamespace(lwd_down_carriers=["carrier"], lwd_meta_ready_events={})
    seen: list[tuple[Any, Any]] = []
    executor = LwdHostUniProcExecutor.__new__(LwdHostUniProcExecutor)
    executor.driver_worker = object()
    executor._rpc_thread = None
    monkeypatch.setattr(
        lwd_uniproc_executor, "run_method", lambda *args, **kwargs: output
    )
    monkeypatch.setattr(
        lwd_uniproc_executor,
        "lwd_harvest_output",
        lambda owner, value: seen.append((owner, value)),
    )

    if non_block:
        future = executor.collective_rpc(
            "sample_tokens", args=(None,), non_block=True, single_value=True
        )
        try:
            assert future.result(timeout=2) is output
        finally:
            assert executor._rpc_thread is not None
            executor._rpc_thread.shutdown(wait=True)
    else:
        assert (
            executor.collective_rpc("sample_tokens", args=(None,), single_value=True)
            is output
        )
    assert seen == [(executor, output)]
