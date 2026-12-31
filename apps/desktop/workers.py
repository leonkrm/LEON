from collections.abc import Callable
import threading
import time
from typing import Any

from PySide6.QtCore import (
    QCoreApplication,
    QObject,
    QRunnable,
    QThreadPool,
    Signal,
)


class CancellationToken:
    """Thread-safe cooperative and abort-hook cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._abort_hooks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def register_abort(self, callback: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._event.is_set():
                run_now = True
            else:
                self._abort_hooks.append(callback)
        if run_now:
            try:
                callback()
            except Exception:
                pass

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            hooks = list(self._abort_hooks)
            self._abort_hooks.clear()
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass


class TaskHandle:
    """Handle returned by AsyncTaskRunner.submit() for cancellation and inspection."""

    def __init__(
        self,
        *,
        task_id: int,
        label: str,
        key: str | None,
        cancel_token: CancellationToken,
    ) -> None:
        self.task_id = task_id
        self.label = label
        self.key = key
        self.cancel_token = cancel_token
        self.done_event = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None
        self.was_cancelled: bool = False

    @property
    def is_done(self) -> bool:
        return self.done_event.is_set()

    def cancel(self) -> None:
        self.cancel_token.cancel()


class _WorkerSignals(QObject):
    succeeded = Signal(int, object)
    failed = Signal(int, object)
    cancelled = Signal(int)
    finished = Signal(int)


class _FunctionWorker(QRunnable):
    """QRunnable executing a blocking callable off the Qt main thread."""

    def __init__(
        self,
        *,
        task_id: int,
        fn: Callable[[CancellationToken], Any],
        cancel_token: CancellationToken,
        signals: _WorkerSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.task_id = task_id
        self.fn = fn
        self.cancel_token = cancel_token
        self.signals = signals

    def _safe_emit(self, signal: Any, *args: Any) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            # Qt receiver already destroyed during shutdown
            pass

    def run(self) -> None:
        try:
            if self.cancel_token.is_cancelled:
                self._safe_emit(self.signals.cancelled, self.task_id)
                return
            result = self.fn(self.cancel_token)
            if self.cancel_token.is_cancelled:
                self._safe_emit(self.signals.cancelled, self.task_id)
            else:
                self._safe_emit(self.signals.succeeded, self.task_id, result)
        except Exception as error:
            if self.cancel_token.is_cancelled or (
                type(error).__name__ == "LeonRequestCancelledError"
            ):
                self._safe_emit(self.signals.cancelled, self.task_id)
            else:
                self._safe_emit(self.signals.failed, self.task_id, error)
        finally:
            self._safe_emit(self.signals.finished, self.task_id)


class AsyncTaskRunner(QObject):
    """Coordinates QThreadPool workers with safe UI-thread callbacks and cancellation."""

    busy_changed = Signal(bool, str)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        max_threads: int = 4,
    ) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, max_threads))
        self._signals = _WorkerSignals(self)
        self._signals.succeeded.connect(self._on_worker_succeeded)
        self._signals.failed.connect(self._on_worker_failed)
        self._signals.cancelled.connect(self._on_worker_cancelled)
        self._signals.finished.connect(self._on_worker_finished)

        self._next_id = 1
        self._shutting_down = False
        self._active: dict[int, dict[str, Any]] = {}
        self._latest_by_key: dict[str, int] = {}

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit(
        self,
        fn: Callable[[CancellationToken], Any],
        *,
        label: str = "Working...",
        key: str | None = None,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_cancelled: Callable[[], None] | None = None,
        on_finally: Callable[[], None] | None = None,
    ) -> TaskHandle:
        task_id = self._next_id
        self._next_id += 1
        token = CancellationToken()
        handle = TaskHandle(
            task_id=task_id,
            label=label,
            key=key,
            cancel_token=token,
        )

        if self._shutting_down:
            handle.was_cancelled = True
            handle.done_event.set()
            return handle

        # Supersede any older in-flight task sharing the same logical key
        if key is not None and key in self._latest_by_key:
            prev_id = self._latest_by_key[key]
            prev_entry = self._active.get(prev_id)
            if prev_entry is not None:
                prev_entry["handle"].cancel()
                prev_entry["superseded"] = True
        if key is not None:
            self._latest_by_key[key] = task_id

        self._active[task_id] = {
            "handle": handle,
            "on_success": on_success,
            "on_error": on_error,
            "on_cancelled": on_cancelled,
            "on_finally": on_finally,
            "superseded": False,
        }
        self._emit_busy()

        worker = _FunctionWorker(
            task_id=task_id,
            fn=fn,
            cancel_token=token,
            signals=self._signals,
        )
        self._pool.start(worker)
        return handle

    def _is_stale(self, task_id: int, entry: dict[str, Any]) -> bool:
        if self._shutting_down or entry.get("superseded"):
            return True
        handle: TaskHandle = entry["handle"]
        if handle.key is not None and self._latest_by_key.get(handle.key) != task_id:
            return True
        return handle.cancel_token.is_cancelled

    def _on_worker_succeeded(self, task_id: int, result: Any) -> None:
        entry = self._active.get(task_id)
        if entry is None:
            return
        handle: TaskHandle = entry["handle"]
        if self._is_stale(task_id, entry):
            handle.was_cancelled = True
            return
        handle.result = result
        cb = entry.get("on_success")
        if cb is not None:
            cb(result)

    def _on_worker_failed(self, task_id: int, error: Exception) -> None:
        entry = self._active.get(task_id)
        if entry is None:
            return
        handle: TaskHandle = entry["handle"]
        if self._is_stale(task_id, entry):
            handle.was_cancelled = True
            return
        handle.error = error
        cb = entry.get("on_error")
        if cb is not None:
            cb(error)

    def _on_worker_cancelled(self, task_id: int) -> None:
        entry = self._active.get(task_id)
        if entry is None:
            return
        handle: TaskHandle = entry["handle"]
        handle.was_cancelled = True
        if not self._shutting_down and not entry.get("superseded"):
            cb = entry.get("on_cancelled")
            if cb is not None:
                cb()

    def _on_worker_finished(self, task_id: int) -> None:
        entry = self._active.pop(task_id, None)
        if entry is None:
            return
        handle: TaskHandle = entry["handle"]
        if handle.key is not None and self._latest_by_key.get(handle.key) == task_id:
            self._latest_by_key.pop(handle.key, None)

        if not self._shutting_down:
            cb = entry.get("on_finally")
            if cb is not None:
                cb()

        handle.done_event.set()
        self._emit_busy()

    def _emit_busy(self) -> None:
        if self._shutting_down:
            return
        if self._active:
            latest_id = max(self._active)
            label = self._active[latest_id]["handle"].label
            self.busy_changed.emit(True, label)
        else:
            self.busy_changed.emit(False, "")

    def cancel_handle(self, handle: TaskHandle | None) -> bool:
        if handle is None or handle.is_done:
            return False
        handle.cancel()
        return True

    def cancel_by_key(self, key: str) -> bool:
        task_id = self._latest_by_key.get(key)
        if task_id is None:
            return False
        entry = self._active.get(task_id)
        if entry is None:
            return False
        entry["handle"].cancel()
        return True

    def cancel_all(self) -> int:
        count = 0
        for entry in list(self._active.values()):
            handle: TaskHandle = entry["handle"]
            if not handle.is_done:
                handle.cancel()
                count += 1
        return count

    def wait_for_handle(
        self,
        handle: TaskHandle,
        *,
        timeout_ms: int = 10000,
    ) -> bool:
        """Pump the Qt event loop until handle finishes (safe for tests & sync wrappers)."""
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while not handle.is_done and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.005)
        QCoreApplication.processEvents()
        return handle.is_done

    def wait_for_all(self, *, timeout_ms: int = 10000) -> bool:
        """Pump the Qt event loop until all queued and active tasks finish."""
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while self._active and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.005)
        QCoreApplication.processEvents()
        return not self._active

    def shutdown(self, *, timeout_ms: int = 3000) -> None:
        self._shutting_down = True
        self.cancel_all()
        for entry in list(self._active.values()):
            entry["handle"].was_cancelled = True
            entry["handle"].done_event.set()
        self._active.clear()
        self._latest_by_key.clear()
        self._pool.waitForDone(timeout_ms)
