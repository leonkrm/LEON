import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time

import httpx
import pytest

from apps.desktop.api_client import (
    LeonAPIClient,
    LeonRequestCancelledError,
)
from apps.desktop.main import create_application
from apps.desktop.workers import AsyncTaskRunner, CancellationToken


@pytest.fixture(scope="module")
def qt_app():
    return create_application([])


def test_worker_executes_off_main_gui_thread_and_delivers_on_main_thread(
    qt_app,
) -> None:
    runner = AsyncTaskRunner()
    main_tid = threading.get_ident()
    observed: dict[str, int | str] = {}

    def _work(_: CancellationToken) -> str:
        observed["worker_tid"] = threading.get_ident()
        return "ok-result"

    def _on_success(val: str) -> None:
        observed["callback_tid"] = threading.get_ident()
        observed["value"] = val

    try:
        handle = runner.submit(
            _work,
            label="Test off-thread work",
            on_success=_on_success,
        )
        assert runner.wait_for_handle(handle, timeout_ms=5000) is True
        assert observed["worker_tid"] != main_tid
        assert observed["callback_tid"] == main_tid
        assert observed["value"] == "ok-result"
    finally:
        runner.shutdown()


def test_busy_changed_signals_track_active_tasks(qt_app) -> None:
    runner = AsyncTaskRunner()
    events: list[tuple[bool, str]] = []
    runner.busy_changed.connect(lambda busy, label: events.append((busy, label)))

    try:
        handle = runner.submit(
            lambda _: (time.sleep(0.05), "done")[1],
            label="Loading dashboard...",
        )
        assert events[0] == (True, "Loading dashboard...")
        assert runner.wait_for_handle(handle, timeout_ms=5000) is True
        assert events[-1] == (False, "")
        assert runner.active_count == 0
    finally:
        runner.shutdown()


def test_key_superseding_discards_stale_out_of_order_response(qt_app) -> None:
    runner = AsyncTaskRunner()
    delivered: list[str] = []
    gate = threading.Event()

    def _slow_first(token: CancellationToken) -> str:
        gate.wait(timeout=0.3)
        return "stale-first"

    def _fast_second(_: CancellationToken) -> str:
        return "fresh-second"

    try:
        h1 = runner.submit(
            _slow_first,
            key="session_load",
            on_success=delivered.append,
        )
        h2 = runner.submit(
            _fast_second,
            key="session_load",
            on_success=delivered.append,
        )
        assert h1.cancel_token.is_cancelled is True
        assert runner.wait_for_handle(h2, timeout_ms=5000) is True
        gate.set()
        assert runner.wait_for_all(timeout_ms=5000) is True
        assert delivered == ["fresh-second"]
        assert h1.was_cancelled is True
    finally:
        runner.shutdown()


def test_cancellation_runs_abort_hooks_on_cancelled_and_on_finally(qt_app) -> None:
    runner = AsyncTaskRunner()
    started = threading.Event()
    aborted = threading.Event()
    flags = {"success": False, "error": False, "cancelled": False, "finally": False}

    def _cancellable_work(token: CancellationToken) -> str:
        token.register_abort(aborted.set)
        started.set()
        aborted.wait(timeout=2.0)
        if token.is_cancelled:
            raise LeonRequestCancelledError("aborted")
        return "should-not-deliver"

    try:
        handle = runner.submit(
            _cancellable_work,
            label="Long request",
            on_success=lambda _: flags.__setitem__("success", True),
            on_error=lambda _: flags.__setitem__("error", True),
            on_cancelled=lambda: flags.__setitem__("cancelled", True),
            on_finally=lambda: flags.__setitem__("finally", True),
        )
        assert started.wait(timeout=2.0) is True
        assert runner.cancel_handle(handle) is True
        assert aborted.wait(timeout=2.0) is True
        assert runner.wait_for_handle(handle, timeout_ms=5000) is True
        assert handle.was_cancelled is True
        assert flags == {
            "success": False,
            "error": False,
            "cancelled": True,
            "finally": True,
        }
    finally:
        runner.shutdown()


def test_worker_error_propagates_to_on_error_and_always_runs_finally(qt_app) -> None:
    runner = AsyncTaskRunner()
    captured: list[str] = []
    finally_called = {"value": False}

    def _failing_work(_: CancellationToken) -> None:
        raise ValueError("simulated worker boom")

    try:
        handle = runner.submit(
            _failing_work,
            on_error=lambda err: captured.append(str(err)),
            on_finally=lambda: finally_called.__setitem__("value", True),
        )
        assert runner.wait_for_handle(handle, timeout_ms=5000) is True
        assert captured == ["simulated worker boom"]
        assert finally_called["value"] is True
        assert isinstance(handle.error, ValueError)
    finally:
        runner.shutdown()


def test_api_client_cancellation_pre_cancelled_and_ephemeral_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Pre-cancelled token never even hits the transport
    called = {"count": 0}

    def _transport(_: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(200, json={"status": "ok"})

    injected_client = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(_transport),
        ),
    )
    token = CancellationToken()
    token.cancel()
    with pytest.raises(LeonRequestCancelledError):
        injected_client.get_health(cancel_token=token)
    assert called["count"] == 0

    # 2. Owned client registers abort hook closing its ephemeral client on cancel
    closed_flag = {"closed": False}
    started = threading.Event()
    unblock = threading.Event()

    class _FakeEphemeralClient:
        def __init__(self, *args, **kwargs) -> None:
            self.is_closed = False

        def close(self) -> None:
            self.is_closed = True
            closed_flag["closed"] = True
            unblock.set()

        def request(self, method: str, path: str, **kwargs):
            started.set()
            unblock.wait(timeout=2.0)
            raise RuntimeError("Client closed mid-request")

    monkeypatch.setattr("apps.desktop.api_client.httpx.Client", _FakeEphemeralClient)
    owned_api = LeonAPIClient(base_url="http://127.0.0.1:8000")
    live_token = CancellationToken()

    def _cancel_when_started() -> None:
        if started.wait(timeout=2.0):
            live_token.cancel()

    canceller = threading.Thread(target=_cancel_when_started, daemon=True)
    canceller.start()
    with pytest.raises(LeonRequestCancelledError):
        owned_api.chat("hello", cancel_token=live_token)
    canceller.join(timeout=2.0)
    assert closed_flag["closed"] is True


def test_runner_shutdown_cancels_inflight_and_blocks_callbacks(qt_app) -> None:
    runner = AsyncTaskRunner()
    started = threading.Event()
    aborted = threading.Event()
    callback_called = {"value": False}

    def _blocking(token: CancellationToken) -> str:
        token.register_abort(aborted.set)
        started.set()
        aborted.wait(timeout=2.0)
        return "late"

    runner.submit(
        _blocking,
        on_success=lambda _: callback_called.__setitem__("value", True),
        on_error=lambda _: callback_called.__setitem__("value", True),
        on_cancelled=lambda: callback_called.__setitem__("value", True),
    )
    assert started.wait(timeout=2.0) is True
    runner.shutdown(timeout_ms=2000)
    assert aborted.is_set() is True
    assert runner.active_count == 0
    assert callback_called["value"] is False
