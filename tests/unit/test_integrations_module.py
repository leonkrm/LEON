import asyncio

import httpx
import pytest

from modules.integrations import (
    DeviceIntegration,
    ExternalServiceIntegration,
    HTTPAPIIntegration,
    IntegrationConfigError,
    IntegrationKind,
    IntegrationManager,
    IntegrationNotFoundError,
    IntegrationPermissionError,
    IntegrationPermissions,
    IntegrationRequest,
    IntegrationResourceError,
    IntegrationResourceLimits,
    IntegrationResponseError,
    IntegrationSettings,
    IntegrationStatus,
    IntegrationTimeoutError,
    IntegrationUnavailableError,
    LocalAppIntegration,
    build_default_integration_manager,
)


@pytest.mark.asyncio
async def test_http_api_integration_success_errors_invalid_responses_and_limits() -> None:
    mode = {"behavior": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            if mode["behavior"] == "down":
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, json={"ok": True})
        if mode["behavior"] == "ok":
            return httpx.Response(200, json={"status": "ok", "items": [1, 2]})
        if mode["behavior"] == "bad_json":
            return httpx.Response(200, text="<<<not-json>>>")
        if mode["behavior"] == "non_dict_json":
            return httpx.Response(200, json=["list", "instead", "of", "object"])
        if mode["behavior"] == "missing_key":
            return httpx.Response(200, json={"other": 1})
        if mode["behavior"] == "oversized":
            return httpx.Response(200, json={"blob": "x" * 2048})
        if mode["behavior"] == "server_503":
            return httpx.Response(503, json={"error": "upstream unavailable"})
        if mode["behavior"] == "timeout":
            raise httpx.ReadTimeout("read timed out")
        if mode["behavior"] == "down":
            raise httpx.ConnectError("host unreachable")
        return httpx.Response(404)

    http_client = httpx.AsyncClient(
        base_url="https://api.example.test",
        transport=httpx.MockTransport(handler),
    )

    api_integration = HTTPAPIIntegration(
        display_name="Test API",
        description="Mock REST API",
        settings=IntegrationSettings(
            integration_id="test_api",
            enabled=True,
            endpoint="https://api.example.test",
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"fetch", "write_item"}),
                allow_read=True,
                allow_write=False,
                allow_network=True,
                allowed_hosts=frozenset({"api.example.test"}),
            ),
            limits=IntegrationResourceLimits(
                timeout_seconds=5.0,
                max_response_bytes=512,
                max_calls_per_minute=20,
            ),
        ),
        required_response_keys=("status",),
        client=http_client,
    )

    manager = IntegrationManager()
    manager.register(api_integration)

    # 1. Healthy & valid call
    health_list = await manager.health_check_all()
    assert health_list[0].status == IntegrationStatus.HEALTHY

    res = await manager.execute(
        "test_api",
        IntegrationRequest(operation="fetch", payload={"path": "/data"}),
    )
    assert res.success is True
    assert res.data["items"] == [1, 2]

    # 2. Disallowed write operation blocked by permission policy
    with pytest.raises(IntegrationPermissionError, match="Write"):
        await manager.execute(
            "test_api",
            IntegrationRequest(
                operation="write_item",
                payload={"method": "POST", "path": "/data"},
                is_write=True,
            ),
        )

    # 3. Unlisted operation blocked
    with pytest.raises(IntegrationPermissionError, match="not permitted"):
        await manager.execute(
            "test_api",
            IntegrationRequest(operation="delete_everything"),
        )

    # 4. Invalid API responses -> IntegrationResponseError
    for bad_mode in ("bad_json", "non_dict_json", "missing_key"):
        mode["behavior"] = bad_mode
        with pytest.raises(IntegrationResponseError):
            await manager.execute(
                "test_api",
                IntegrationRequest(operation="fetch", payload={"path": "/data"}),
            )

    # 5. Oversized API response -> IntegrationResourceError
    mode["behavior"] = "oversized"
    with pytest.raises(IntegrationResourceError, match="exceeded limit"):
        await manager.execute(
            "test_api",
            IntegrationRequest(operation="fetch", payload={"path": "/data"}),
        )

    # 6. Unavailable upstream & timeout
    mode["behavior"] = "server_503"
    with pytest.raises(IntegrationUnavailableError):
        await manager.execute(
            "test_api",
            IntegrationRequest(operation="fetch", payload={"path": "/data"}),
        )

    mode["behavior"] = "down"
    with pytest.raises(IntegrationUnavailableError):
        await manager.execute(
            "test_api",
            IntegrationRequest(operation="fetch", payload={"path": "/data"}),
        )
    assert (await api_integration.health_check()).status == IntegrationStatus.UNAVAILABLE

    mode["behavior"] = "timeout"
    with pytest.raises(IntegrationTimeoutError):
        await manager.execute(
            "test_api",
            IntegrationRequest(operation="fetch", payload={"path": "/data"}),
        )


@pytest.mark.asyncio
async def test_external_service_env_secret_and_host_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        return httpx.Response(200, json={"service": "ok"})

    svc = ExternalServiceIntegration(
        display_name="Cloud Service",
        description="Env-backed external service",
        settings=IntegrationSettings(
            integration_id="cloud_svc",
            enabled=True,
            endpoint="https://cloud.example.test",
            secret_env_var="TEST_LEON_EXT_KEY",
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"ping"}),
                allow_read=True,
                allow_network=True,
                allowed_hosts=frozenset({"cloud.example.test"}),
            ),
        ),
        client=httpx.AsyncClient(
            base_url="https://cloud.example.test",
            transport=httpx.MockTransport(handler),
        ),
    )

    manager = IntegrationManager()
    manager.register(svc)

    # Missing secret env var -> IntegrationConfigError
    monkeypatch.delenv("TEST_LEON_EXT_KEY", raising=False)
    with pytest.raises(IntegrationConfigError, match="TEST_LEON_EXT_KEY"):
        await manager.execute("cloud_svc", IntegrationRequest(operation="ping"))

    # Present secret env var -> Authorization header injected, never exposed in describe_public()
    monkeypatch.setenv("TEST_LEON_EXT_KEY", "super-secret-value")
    public_desc = svc.describe_public()
    assert "super-secret-value" not in str(public_desc)
    assert public_desc["uses_secret_env_var"] is True

    result = await manager.execute(
        "cloud_svc",
        IntegrationRequest(operation="ping", payload={"path": "/ping"}),
    )
    assert result.data == {"service": "ok"}
    assert seen_auth == ["Bearer super-secret-value"]


@pytest.mark.asyncio
async def test_local_app_device_permissions_rate_concurrency_and_timeout() -> None:
    fake_clock = {"t": 100.0}
    manager = IntegrationManager(clock=lambda: fake_clock["t"])

    # 1. Local app integration with strict rate limit (2 calls/min) & timeout
    async def slow_action(_payload: dict) -> dict:
        await asyncio.sleep(0.3)
        return {"done": True}

    local_app = LocalAppIntegration(
        display_name="Local Tool",
        description="Whitelisted local app",
        settings=IntegrationSettings(
            integration_id="local_tool",
            enabled=True,
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"fast", "slow"}),
                allow_read=True,
                allow_local_exec=True,
            ),
            limits=IntegrationResourceLimits(
                timeout_seconds=0.08,
                max_calls_per_minute=2,
                max_concurrent_calls=1,
            ),
        ),
        actions={
            "fast": lambda payload: {"echo": payload.get("x", 1)},
            "slow": slow_action,
        },
    )
    manager.register(local_app)

    r1 = await manager.execute("local_tool", IntegrationRequest(operation="fast"))
    r2 = await manager.execute("local_tool", IntegrationRequest(operation="fast"))
    assert r1.data == {"echo": 1} and r2.data == {"echo": 1}

    # 3rd call within same minute hits rate limit -> IntegrationResourceError
    with pytest.raises(IntegrationResourceError, match="rate limit"):
        await manager.execute("local_tool", IntegrationRequest(operation="fast"))

    # Advance clock past 60s window -> concurrency limit & timeout checks work
    fake_clock["t"] += 61.0

    started_evt = asyncio.Event()
    release_evt = asyncio.Event()

    async def blocking_action(_payload: dict) -> dict:
        started_evt.set()
        await release_evt.wait()
        return {"ok": True}

    concurrent_app = LocalAppIntegration(
        display_name="Concurrency Tool",
        description="Tests max_concurrent_calls=1",
        settings=IntegrationSettings(
            integration_id="conc_tool",
            enabled=True,
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"hold"}),
                allow_read=True,
                allow_local_exec=True,
            ),
            limits=IntegrationResourceLimits(
                timeout_seconds=2.0,
                max_calls_per_minute=10,
                max_concurrent_calls=1,
            ),
        ),
        actions={"hold": blocking_action},
    )
    manager.register(concurrent_app)

    in_flight = asyncio.create_task(
        manager.execute("conc_tool", IntegrationRequest(operation="hold"))
    )
    await started_evt.wait()
    with pytest.raises(IntegrationResourceError, match="concurrency limit"):
        await manager.execute("conc_tool", IntegrationRequest(operation="hold"))
    release_evt.set()
    assert (await in_flight).data == {"ok": True}

    with pytest.raises(IntegrationTimeoutError):
        await manager.execute("local_tool", IntegrationRequest(operation="slow"))

    # 2. Device integration requires allow_device_access AND explicit approval
    denied_device = DeviceIntegration(
        display_name="Camera Device",
        description="Hardware camera",
        settings=IntegrationSettings(
            integration_id="cam_dev",
            enabled=True,
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"capture"}),
                allow_read=True,
                allow_device_access=False,
                require_explicit_approval=True,
            ),
        ),
        device_handler=lambda op, payload: {"op": op},
    )
    manager.register(denied_device)
    assert (await denied_device.health_check()).status == IntegrationStatus.DENIED
    with pytest.raises(IntegrationPermissionError, match="Device access"):
        await manager.execute(
            "cam_dev",
            IntegrationRequest(operation="capture", approved=True),
        )

    approved_device = DeviceIntegration(
        display_name="Sensor Device",
        description="Approved temperature sensor",
        settings=IntegrationSettings(
            integration_id="sensor_dev",
            enabled=True,
            permissions=IntegrationPermissions(
                allowed_operations=frozenset({"read_temp"}),
                allow_read=True,
                allow_device_access=True,
                require_explicit_approval=True,
            ),
        ),
        device_handler=lambda op, payload: {"temp_c": 22.5},
    )
    manager.register(approved_device)

    # Missing explicit approval denied
    with pytest.raises(IntegrationPermissionError, match="explicit approval"):
        await manager.execute(
            "sensor_dev",
            IntegrationRequest(operation="read_temp", approved=False),
        )

    # With explicit approval succeeds
    sensor_res = await manager.execute(
        "sensor_dev",
        IntegrationRequest(operation="read_temp", approved=True),
    )
    assert sensor_res.kind == IntegrationKind.DEVICE
    assert sensor_res.data["temp_c"] == 22.5

    # Unknown integration raises IntegrationNotFoundError
    with pytest.raises(IntegrationNotFoundError):
        await manager.execute("unknown_id", IntegrationRequest(operation="ping"))


@pytest.mark.asyncio
async def test_default_integration_manager_disables_cameras_and_external_by_default() -> None:
    manager = build_default_integration_manager()
    listed = {item["integration_id"]: item for item in manager.list_integrations()}
    assert set(listed) == {
        "local_desktop",
        "custom_http_api",
        "external_service_template",
        "local_camera_device",
    }
    assert listed["local_camera_device"]["enabled"] is False
    assert listed["local_camera_device"]["permissions"]["allow_device_access"] is False
    assert listed["custom_http_api"]["enabled"] is False
    assert listed["external_service_template"]["enabled"] is False

    # Disabled camera returns IntegrationUnavailableError
    with pytest.raises(IntegrationUnavailableError, match="disabled"):
        await manager.execute(
            "local_camera_device",
            IntegrationRequest(operation="capture_frame", approved=True),
        )

    # Read-only local_desktop succeeds
    info = await manager.execute(
        "local_desktop",
        IntegrationRequest(operation="system_info"),
    )
    assert "os" in info.data
