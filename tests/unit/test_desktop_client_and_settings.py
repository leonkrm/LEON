import ast
import os
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from apps.desktop.api_client import (
    LeonAPIClient,
    LeonAPIError,
    LeonConnectionError,
)
from apps.desktop.settings_store import DesktopSettings, DesktopSettingsStore
from apps.desktop.theme import (
    THEME_DARK,
    THEME_LIGHT,
    get_stylesheet,
    get_theme_tokens,
)


def test_desktop_settings_store_defaults_save_and_recovery(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "desktop_settings.json"
    store = DesktopSettingsStore(path)

    # 1. Missing file returns safe defaults
    defaults = store.load()
    assert defaults.api_base_url == "http://127.0.0.1:8000"
    assert defaults.theme == "dark"
    assert defaults.last_session_id is None

    # 2. Save & reload roundtrip
    custom = DesktopSettings(
        api_base_url="http://127.0.0.1:8123",
        theme="light",
        window_width=1440,
        window_height=900,
        last_session_id="sess-1234",
        auto_speak_responses=True,
        require_wake_word=True,
        request_timeout=45.0,
    )
    store.save(custom)
    loaded = store.load()
    assert loaded == custom

    # 3. Corrupted JSON falls back cleanly to defaults
    path.write_text("{corrupted json", encoding="utf-8")
    recovered = store.load()
    assert recovered.theme == "dark"
    assert recovered.api_base_url == "http://127.0.0.1:8000"

    # 4. Unknown theme & tiny dimensions sanitized
    path.write_text(
        '{"theme": "neon", "window_width": 100, "window_height": 100, "request_timeout": 1}',
        encoding="utf-8",
    )
    sanitized = store.load()
    assert sanitized.theme == "dark"
    assert sanitized.window_width == 900
    assert sanitized.window_height == 620
    assert sanitized.request_timeout == 5.0


def test_api_client_connection_timeout_and_http_error_mapping() -> None:
    def failing_connect(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    offline_client = LeonAPIClient(
        base_url="http://127.0.0.1:9999",
        client=httpx.Client(
            base_url="http://127.0.0.1:9999",
            transport=httpx.MockTransport(failing_connect),
        ),
    )
    with pytest.raises(LeonConnectionError, match="Could not connect"):
        offline_client.get_health()

    def failing_timeout(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    slow_client = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(failing_timeout),
        ),
    )
    with pytest.raises(LeonConnectionError, match="timed out"):
        slow_client.chat("Hello")

    def http_errors(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/sessions/missing/messages":
            return httpx.Response(
                404,
                json={"detail": "Conversation session not found"},
            )
        if request.url.path == "/health":
            return httpx.Response(200, text="not-json")
        return httpx.Response(503, json={"detail": "Storage offline"})

    err_client = LeonAPIClient(
        base_url="http://127.0.0.1:8000",
        client=httpx.Client(
            base_url="http://127.0.0.1:8000",
            transport=httpx.MockTransport(http_errors),
        ),
    )
    with pytest.raises(LeonAPIError) as exc_404:
        err_client.get_session_messages("missing")
    assert exc_404.value.status_code == 404
    assert "Conversation session not found" in str(exc_404.value)

    with pytest.raises(LeonAPIError, match="Invalid JSON"):
        err_client.get_health()

    with pytest.raises(ValueError, match="cannot be empty"):
        err_client.set_base_url("   ")


def test_theme_stylesheets_provide_distinct_dark_and_light_identities() -> None:
    dark_css = get_stylesheet(THEME_DARK)
    light_css = get_stylesheet(THEME_LIGHT)
    assert dark_css != light_css

    dark_tokens = get_theme_tokens(THEME_DARK)
    light_tokens = get_theme_tokens(THEME_LIGHT)
    assert dark_tokens["bg_canvas"] != light_tokens["bg_canvas"]
    assert dark_tokens["accent"] in dark_css
    assert light_tokens["accent"] in light_css
    assert "QFrame#NavRail" in dark_css
    assert "QFrame#SourceCard" in light_css


def test_desktop_contains_zero_ai_business_logic_imports() -> None:
    """Architectural guard: Desktop GUI must talk to LEON Core strictly over API."""
    desktop_root = Path(__file__).resolve().parents[2] / "apps" / "desktop"
    py_files = sorted(desktop_root.rglob("*.py"))
    assert len(py_files) >= 8

    forbidden_roots = {
        "core",
        "modules",
        "sqlite3",
        "ollama",
        "pypdf",
        "lingua",
    }

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in forbidden_roots:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in forbidden_roots:
                    violations.append(f"{path.name}: from {node.module} import ...")

    assert violations == [], (
        f"Desktop must not import backend/AI modules directly: {violations}"
    )


def test_run_desktop_launcher_adds_project_root_and_imports_main(
    tmp_path: Path,
) -> None:
    """Direct script launch must resolve repo root even outside cwd and without PYTHONPATH."""
    repo_root = Path(__file__).resolve().parents[2]
    launcher_path = repo_root / "scripts" / "run_desktop.py"
    assert launcher_path.is_file()

    clean_env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH"
    }
    clean_env["HOME"] = str(tmp_path)
    clean_env["QT_QPA_PLATFORM"] = "offscreen"

    # 1. Simulate direct script execution (`python scripts/run_desktop.py`) from an external cwd
    probe = (
        "import importlib.util, sys; "
        f"repo_root = {str(repo_root)!r}; "
        f"scripts_dir = {str(launcher_path.parent)!r}; "
        "sys.path = [scripts_dir] + [p for p in sys.path if p not in ('', repo_root)]; "
        f"spec = importlib.util.spec_from_file_location('run_desktop', {str(launcher_path)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "from apps.desktop import main as desktop_main; "
        "assert repo_root in sys.path; "
        "assert mod.main is desktop_main.main; "
        "count_before = sys.path.count(repo_root); "
        "mod._ensure_project_root_on_path(); "
        "assert sys.path.count(repo_root) == count_before"
    )
    res_script = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_script.returncode == 0, res_script.stderr

    # 2. Module entry point (`python -m apps.desktop.main`) stays import-compatible
    res_module = subprocess.run(
        [
            sys.executable,
            "-c",
            "from apps.desktop.main import main; assert callable(main)",
        ],
        cwd=repo_root,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_module.returncode == 0, res_module.stderr
