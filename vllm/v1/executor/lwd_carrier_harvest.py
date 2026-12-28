# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Harvest LWD DOWN carrier metadata for all executor backends."""

from __future__ import annotations

from typing import Any

import torch

from vllm.config.lwd import LwdConnectionId
from vllm.v1.outputs import AsyncModelRunnerOutput


def lwd_harvest_output(owner: Any, output: Any) -> None:
    """Harvest an output's LWD DOWN carriers in place."""
    inner: Any = (
        output.get_model_runner_output()
        if isinstance(output, AsyncModelRunnerOutput)
        else output
    )
    ready_events = getattr(inner, "lwd_meta_ready_events", None)
    if ready_events is not None:
        delattr(inner, "lwd_meta_ready_events")
    carriers = getattr(inner, "lwd_down_carriers", None)
    if carriers:
        inner.lwd_down_carriers = lwd_harvest_connection_carriers(
            owner, carriers, ready_events
        )


def lwd_harvest_connection_carriers(
    owner: Any, carriers: Any, ready_events: Any
) -> list:
    """Harvest all device-side DOWN carriers behind one host synchronization.

    Each connection keeps its own ready event and pinned buffer. D2H copies
    are submitted sequentially on one harvest stream, and the final event
    covers every copy in this output generation.
    """
    harvested: list[Any] = []
    copies: list[tuple] = []
    for carrier in carriers:
        if len(carrier) != 6:
            harvested.append(carrier)
            continue
        meta_dev, seg_lens_host, req_ids, hidden_numel, seqno, connection = carrier
        ready_event = ready_events.get(connection) if ready_events else None
        if ready_event is None:
            raise RuntimeError("LWD DOWN carrier is missing its ready event")
        n_dev = meta_dev.numel()
        n_seg = len(seg_lens_host) if seg_lens_host is not None else 0
        n_meta = n_dev + n_seg
        buffers: dict[LwdConnectionId, torch.Tensor] | None = getattr(
            owner, "_lwd_harvest_pinned_by_connection", None
        )
        if buffers is None:
            owner._lwd_harvest_pinned_by_connection: dict[
                LwdConnectionId, torch.Tensor
            ] = {}
            buffers = owner._lwd_harvest_pinned_by_connection
        buf = buffers.get(connection)
        if buf is None or buf.numel() < n_meta:
            buf = buffers[connection] = torch.empty(
                max(n_meta, 4096), dtype=torch.int32, pin_memory=True
            )
        copies.append(
            (
                len(harvested),
                buf,
                meta_dev,
                seg_lens_host,
                req_ids,
                hidden_numel,
                seqno,
                connection,
                ready_event,
            )
        )
        harvested.append(None)
    if not copies:
        return harvested

    stream = getattr(owner, "_lwd_harvest_stream", None)
    if stream is None:
        stream = owner._lwd_harvest_stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _, buf, meta_dev, _, _, _, _, _, ready_event in copies:
            stream.wait_event(ready_event)
            buf[: meta_dev.numel()].copy_(meta_dev, non_blocking=True)
        done = torch.npu.Event()
        done.record()
    done.synchronize()

    for (
        output_index,
        buf,
        meta_dev,
        seg_lens_host,
        req_ids,
        hidden_numel,
        seqno,
        connection,
        _,
    ) in copies:
        n_dev = meta_dev.numel()
        n_seg = len(seg_lens_host) if seg_lens_host is not None else 0
        n_meta = n_dev + n_seg
        if n_seg:
            buf.numpy()[n_dev:n_meta] = seg_lens_host
        harvested[output_index] = (
            buf[:n_meta],
            req_ids,
            hidden_numel,
            seqno,
            connection,
        )
    return harvested
