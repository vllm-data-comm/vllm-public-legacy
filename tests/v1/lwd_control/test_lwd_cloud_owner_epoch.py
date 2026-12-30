# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cloud adopts the edge's owner epoch from Range notifications."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from vllm.config.lwd.topology import LwdConnectionId
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_engine import (
    LwdCloudEngineCore,
)
from vllm.v1.lwd_control.control_cloud_scheduler.lwd_cloud_ledger import (
    LwdCloudLedger,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import LwdPeer
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LwdExtra,
    LwdRangeItem,
    LwdRangeNotify,
)

CONNECTION_A = LwdConnectionId(0, 0, 0)
PEER_A = LwdPeer(0, 0)


class _Queue:
    def __init__(self) -> None:
        self.items: list[Any] = []

    def put_nowait(self, item: Any) -> None:
        self.items.append(item)


def _engine() -> LwdCloudEngineCore:
    scheduler = SimpleNamespace(
        requests={"e0-r1": object()},
        lwd_recv_rows={},
        pending_c2e=[],
    )
    ledger = LwdCloudLedger(scheduler)
    ledger.request_routes["e0-r1"] = PEER_A
    ledger.request_epochs["e0-r1"] = 2

    engine: Any = object.__new__(LwdCloudEngineCore)
    engine.lwd_config = SimpleNamespace(
        instance_id=0,
        topology=SimpleNamespace(dynamic_membership=False),
    )
    engine.scheduler = scheduler
    engine._lwd_ledger = ledger
    engine._lwd_connection_epochs = {CONNECTION_A: 2}
    engine._lwd_awaiting_edge_epoch = {CONNECTION_A}
    engine._lwd_request_deadlines = {"e0-r1": (100.0, 7, 2)}
    engine._lwd_negotiation_waiters = {}
    engine._lwd_draining_connections = set()
    engine._lwd_membership_runtime = None
    engine._lwd_up_recovery = SimpleNamespace(accept=lambda *_args: ())
    engine.input_queue = _Queue()
    return engine


def _range(*, request_id: str = "r1", owner_epoch: int = 0) -> LwdRangeNotify:
    return LwdRangeNotify(
        seqno=0,
        items=[LwdRangeItem(request_id=request_id, offset=0, num_tokens=1)],
        owner_epoch=owner_epoch,
    )


def test_first_range_after_registration_adopts_edge_owner_epoch(
    monkeypatch: Any,
) -> None:
    engine = _engine()
    synced: list[LwdConnectionId] = []
    restarted: list[tuple[str, int]] = []
    monkeypatch.setattr(
        engine,
        "_lwd_sync_connection_owner_epoch",
        lambda connection: synced.append(connection) or True,
    )
    monkeypatch.setattr(
        engine,
        "_lwd_start_negotiation_waiter",
        lambda request_id, nonce: restarted.append((request_id, nonce)),
    )
    engine._lwd_negotiation_waiters["e0-r1"] = SimpleNamespace(
        prefix_nonce=7, connection=CONNECTION_A, owner_epoch=2
    )

    engine._lwd_handle_edge_message(PEER_A, _range(), LwdExtra())

    assert engine._lwd_connection_epochs[CONNECTION_A] == 0
    assert engine._lwd_ledger.request_epochs["e0-r1"] == 0
    assert engine._lwd_request_deadlines["e0-r1"][2] == 0
    assert CONNECTION_A not in engine._lwd_awaiting_edge_epoch
    assert synced == [CONNECTION_A]
    assert restarted == [("e0-r1", 7)]


def test_stale_range_before_latest_registration_does_not_calibrate(
    monkeypatch: Any,
) -> None:
    engine = _engine()
    engine._lwd_ledger.request_routes["e0-old"] = PEER_A
    engine._lwd_ledger.request_epochs["e0-old"] = 1
    engine._lwd_ledger.retired_req_ids.add("e0-old")
    synced: list[LwdConnectionId] = []
    monkeypatch.setattr(
        engine,
        "_lwd_sync_connection_owner_epoch",
        lambda connection: synced.append(connection) or True,
    )

    engine._lwd_handle_edge_message(
        PEER_A, _range(request_id="old", owner_epoch=0), LwdExtra()
    )

    assert engine._lwd_connection_epochs[CONNECTION_A] == 2
    assert engine._lwd_ledger.request_epochs["e0-old"] == 1
    assert CONNECTION_A in engine._lwd_awaiting_edge_epoch
    assert synced == []


def test_epoch_calibration_allows_monotonic_upgrade_without_registration(
    monkeypatch: Any,
) -> None:
    engine = _engine()
    synced: list[LwdConnectionId] = []
    restarted: list[tuple[str, int]] = []
    monkeypatch.setattr(
        engine,
        "_lwd_sync_connection_owner_epoch",
        lambda connection: synced.append(connection) or True,
    )
    monkeypatch.setattr(
        engine,
        "_lwd_start_negotiation_waiter",
        lambda request_id, nonce: restarted.append((request_id, nonce)),
    )
    engine._lwd_handle_edge_message(PEER_A, _range(), LwdExtra())
    assert engine._lwd_connection_epochs[CONNECTION_A] == 0

    # A local edge epoch reset does not emit a new registration.
    engine._lwd_ledger.request_routes["e0-r2"] = PEER_A
    engine._lwd_ledger.request_epochs["e0-r2"] = 0
    engine._lwd_request_deadlines["e0-r2"] = (200.0, 9, 0)
    engine._lwd_negotiation_waiters["e0-r2"] = SimpleNamespace(
        prefix_nonce=9, connection=CONNECTION_A, owner_epoch=0
    )
    engine._lwd_handle_edge_message(
        PEER_A, _range(request_id="r2", owner_epoch=1), LwdExtra()
    )

    assert engine._lwd_connection_epochs[CONNECTION_A] == 1
    assert engine._lwd_ledger.request_epochs["e0-r2"] == 1
    assert engine._lwd_request_deadlines["e0-r2"][2] == 1
    assert CONNECTION_A not in engine._lwd_awaiting_edge_epoch
    assert synced == [CONNECTION_A, CONNECTION_A]
    assert restarted == [("e0-r2", 9)]


def test_higher_epoch_with_a_stale_request_does_not_calibrate(
    monkeypatch: Any,
) -> None:
    engine = _engine()
    monkeypatch.setattr(engine, "_lwd_sync_connection_owner_epoch", lambda _: True)
    engine._lwd_handle_edge_message(PEER_A, _range(), LwdExtra())
    assert engine._lwd_connection_epochs[CONNECTION_A] == 0

    engine._lwd_ledger.request_routes["e0-old"] = PEER_A
    engine._lwd_ledger.request_epochs["e0-old"] = 1
    engine._lwd_handle_edge_message(
        PEER_A, _range(request_id="old", owner_epoch=1), LwdExtra()
    )

    assert engine._lwd_connection_epochs[CONNECTION_A] == 0
    assert engine._lwd_ledger.request_epochs["e0-old"] == 1


def test_lower_epoch_is_rejected_after_registration_calibration(
    monkeypatch: Any,
) -> None:
    engine = _engine()
    synced: list[LwdConnectionId] = []
    monkeypatch.setattr(
        engine,
        "_lwd_sync_connection_owner_epoch",
        lambda connection: synced.append(connection) or True,
    )
    engine._lwd_handle_edge_message(PEER_A, _range(owner_epoch=2), LwdExtra())
    assert CONNECTION_A not in engine._lwd_awaiting_edge_epoch

    engine._lwd_ledger.request_routes["e0-r2"] = PEER_A
    engine._lwd_ledger.request_epochs["e0-r2"] = 2
    engine._lwd_handle_edge_message(
        PEER_A, _range(request_id="r2", owner_epoch=1), LwdExtra()
    )

    assert engine._lwd_connection_epochs[CONNECTION_A] == 2
    assert engine._lwd_ledger.request_epochs["e0-r2"] == 2
    assert synced == []
