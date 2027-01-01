import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest

from core.hardware import HardwareMemorySnapshot
from core.model_router.config import (
    HardwareLimitsConfig,
    ModelRouterConfig,
    ProviderConfig,
    load_router_config,
)
from core.model_router.errors import (
    ModelNotFoundError,
    ProviderAPIError,
    ProviderConnectionError,
    ProviderTimeoutError,
    ResourceBudgetError,
)
from core.model_router.ollama_client import OllamaClient
from core.model_router.providers import OllamaProvider, OpenAICompatibleProvider
from core.model_router.retry import (
    RetryPolicy,
    build_httpx_timeout,
    compute_backoff_seconds,
    is_retryable_error,
)
from core.model_router.router import ModelRouter
from core.model_router.types import ModelResourceProfile, RouteTarget
from core.orchestrator.main import (
    app,
    get_model_router,
    get_vision_service,
)
from modules.vision import (
    ImageResourceLimits,
    OllamaVisionProvider,
    VisionResourceGuard,
    VisionResourceSnapshot,
    VisionService,
)
from tests.unit.test_vision_module import make_image_bytes


@pytest.mark.asyncio
async def test_granular_timeouts_connection_pooling_and_clean_aclose() -> None:
    t_large = build_httpx_timeout(180.0, connect_timeout=8.0, write_timeout=25.0, pool_timeout=6.0)
    assert t_large.read == 180.0
    assert t_large.connect == 8.0
    assert t_large.write == 25.0
    assert t_large.pool == 6.0

    # Small read timeout caps connect/write/pool cleanly
    t_small = build_httpx_timeout(3.0, connect_timeout=10.0, write_timeout=30.0, pool_timeout=10.0)
    assert t_small.read == 3.0
    assert t_small.connect == 3.0
    assert t_small.write == 3.0
    assert t_small.pool == 3.0

    client = OllamaClient(
        base_url="http://127.0.0.1:11434",
        model="qwen3:8b",
        timeout=120.0,
        connect_timeout=5.0,
        max_connections=8,
        max_keepalive_connections=3,
    )
    http1 = client._get_client()
    assert http1.timeout.read == 120.0
    assert http1.timeout.connect == 5.0
    await client.aclose()
    assert client._client is None

    # Re-acquiring after aclose builds a fresh open client pool
    http2 = client._get_client()
    assert http2 is not http1
    assert not http2.is_closed
    await client.aclose()


@pytest.mark.asyncio
async def test_ollama_transient_retry_recovery_and_non_retryable_fail_fast() -> None:
    attempts = {"chat": 0, "404": 0, "timeout": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        model = body["model"]
        if model == "transient-model":
            attempts["chat"] += 1
            if attempts["chat"] == 1:
                raise httpx.ConnectError("transient socket reset")
            if attempts["chat"] == 2:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "0.01"},
                    json={"error": "loading model"},
                )
            return httpx.Response(
                200,
                json={
                    "model": model,
                    "message": {"role": "assistant", "content": "Recovered on attempt 3"},
                    "done": True,
                },
            )
        if model == "missing-model":
            attempts["404"] += 1
            return httpx.Response(404, json={"error": "model 'missing-model' not found"})
        if model == "slow-model":
            attempts["timeout"] += 1
            raise httpx.ReadTimeout("inference timed out")
        return httpx.Response(404)

    policy = RetryPolicy(
        max_retries=2,
        initial_backoff_seconds=0.01,
        max_backoff_seconds=0.05,
        retry_on_timeout=False,
    )
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    ) as hc:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="transient-model",
            retry_policy=policy,
            client=hc,
        )
        # 1. Transient ConnectError + 503 recover on attempt 3
        raw = await client.chat_raw([{"role": "user", "content": "hi"}], model="transient-model")
        assert raw["message"]["content"] == "Recovered on attempt 3"
        assert attempts["chat"] == 3

        # 2. 404 ModelNotFoundError NEVER retries
        with pytest.raises(ModelNotFoundError):
            await client.chat_raw([{"role": "user", "content": "hi"}], model="missing-model")
        assert attempts["404"] == 1

        # 3. Timeout does NOT retry when retry_on_timeout=False
        with pytest.raises(ProviderTimeoutError):
            await client.chat_raw([{"role": "user", "content": "hi"}], model="slow-model")
        assert attempts["timeout"] == 1

    # Verify backoff & retry_after cap math
    assert compute_backoff_seconds(0, policy, retry_after=10.0) == 0.05
    assert is_retryable_error(ProviderConnectionError("x"), policy) is True
    assert is_retryable_error(ProviderAPIError("x", provider="p", status_code=401), policy) is False
    assert is_retryable_error(ProviderAPIError("x", provider="p", status_code=429), policy) is True


@pytest.mark.asyncio
async def test_stream_retries_before_first_chunk_only_and_cloud_retries_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHASE5_CLOUD_KEY", "test-cloud-secret-12345")
    ollama_stream_calls = {"count": 0}

    def ollama_handler(_: httpx.Request) -> httpx.Response:
        ollama_stream_calls["count"] += 1
        if ollama_stream_calls["count"] == 1:
            return httpx.Response(503, json={"error": "model warming up"})
        ndjson = "\n".join(
            [
                json.dumps({"model": "qwen3:8b", "message": {"content": "Hello "}, "done": False}),
                json.dumps({"model": "qwen3:8b", "message": {"content": "stream"}, "done": True}),
            ]
        )
        return httpx.Response(200, text=ndjson)

    cloud_calls = {"count": 0}

    def cloud_handler(_: httpx.Request) -> httpx.Response:
        cloud_calls["count"] += 1
        if cloud_calls["count"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0.01"},
                json={"error": {"message": "rate limit"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {"message": {"role": "assistant", "content": "Cloud OK"}, "finish_reason": "stop"}
                ],
            },
        )

    fast_policy = RetryPolicy(max_retries=2, initial_backoff_seconds=0.01, max_backoff_seconds=0.02)

    async with (
        httpx.AsyncClient(
            base_url="http://127.0.0.1:11434",
            transport=httpx.MockTransport(ollama_handler),
        ) as ollama_hc,
        httpx.AsyncClient(
            base_url="https://cloud.invalid/v1",
            transport=httpx.MockTransport(cloud_handler),
        ) as cloud_hc,
    ):
        ollama_prov = OllamaProvider(
            client=OllamaClient(
                base_url="http://127.0.0.1:11434",
                model="qwen3:8b",
                retry_policy=fast_policy,
                client=ollama_hc,
            )
        )
        chunks = [c async for c in ollama_prov.stream([{"role": "user", "content": "hi"}])]
        assert "".join(c.delta for c in chunks) == "Hello stream"
        assert ollama_stream_calls["count"] == 2

        cloud_cfg = ProviderConfig(
            name="cloud",
            kind="openai_compatible",
            enabled=True,
            is_local=False,
            base_url="https://cloud.invalid/v1",
            default_model="gpt-4o-mini",
            api_key_env="PHASE5_CLOUD_KEY",
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        cloud_prov = OpenAICompatibleProvider(cloud_cfg, client=cloud_hc)
        resp = await cloud_prov.generate([{"role": "user", "content": "hi"}])
        assert resp.content == "Cloud OK"
        assert cloud_calls["count"] == 2


@pytest.mark.asyncio
async def test_ollama_auto_unloads_previous_model_on_switch_and_lists_ps() -> None:
    events: list[tuple[str, str, object]] = []
    running_models = [
        {
            "name": "qwen3:8b",
            "size": 5_400_000_000,
            "size_vram": 5_200 * 1024 * 1024,
            "digest": "sha256:abc",
            "expires_at": "2027-01-01T05:00:00Z",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": list(running_models)})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode())
            events.append(("unload", body["model"], body.get("keep_alive")))
            running_models[:] = [m for m in running_models if m["name"] != body["model"]]
            return httpx.Response(200, json={"done": True, "done_reason": "unload"})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            events.append(("chat", body["model"], None))
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": f"ok:{body['model']}"},
                    "done": True,
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    ) as hc:
        prov = OllamaProvider(
            client=OllamaClient(
                base_url="http://127.0.0.1:11434",
                model="qwen3:8b",
                client=hc,
            ),
            auto_unload_on_switch=True,
        )

        # 1. Inspect running VRAM models via /api/ps
        ps = await prov.list_running_models()
        assert len(ps) == 1
        assert ps[0].name == "qwen3:8b"
        assert ps[0].size_vram_mb == 5200

        # 2. Load qwen3:8b then switch to qwen3:4b -> qwen3:8b is unloaded (keep_alive=0) first!
        r1 = await prov.generate([{"role": "user", "content": "1"}], model="qwen3:8b")
        assert r1.model == "qwen3:8b"
        r2 = await prov.generate([{"role": "user", "content": "2"}], model="qwen3:4b")
        assert r2.model == "qwen3:4b"
        assert events == [
            ("chat", "qwen3:8b", None),
            ("unload", "qwen3:8b", 0),
            ("chat", "qwen3:4b", None),
        ]

        # 3. Explicit unload_all_models releases active model
        released = await prov.unload_all_models()
        assert "qwen3:4b" in released
        assert prov.active_loaded_model is None


@pytest.mark.asyncio
async def test_resource_aware_model_selection_downgrades_and_enforces_budget() -> None:
    snap_holder = {"snap": HardwareMemorySnapshot(available_ram_mb=8192, free_vram_mb=5800, total_ram_mb=16384)}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": f"served:{body['model']}"},
                    "done": True,
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b", "qwen3:4b"),
        model_profiles={
            "qwen3:8b": ModelResourceProfile(
                model="qwen3:8b",
                estimated_vram_mb=5200,
                estimated_ram_mb=1500,
                quantization="Q4_K_M",
                tier="primary",
            ),
            "qwen3:4b": ModelResourceProfile(
                model="qwen3:4b",
                estimated_vram_mb=2900,
                estimated_ram_mb=1000,
                quantization="Q4_K_M",
                tier="compact",
            ),
        },
    )
    router_cfg = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={"ollama": ollama_cfg},
        hardware=HardwareLimitsConfig(
            gpu_vram_gb=6.0,
            system_ram_gb=16.0,
            vram_headroom_mb=256,
            ram_headroom_mb=1024,
            enforce_resource_limits=True,
        ),
    )

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    ) as hc:
        router = ModelRouter(
            config=router_cfg,
            providers={
                "ollama": OllamaProvider(
                    client=OllamaClient(base_url="http://127.0.0.1:11434", model="qwen3:8b", client=hc),
                    config=ollama_cfg,
                )
            },
            snapshot_provider=lambda: snap_holder["snap"],
        )

        # 1. Ample VRAM (5800 MB) -> selects primary qwen3:8b
        r1 = await router.generate([{"role": "user", "content": "hi"}])
        assert r1.model == "qwen3:8b"
        assert r1.fallback_used is False

        # 2. Already loaded qwen3:8b remains usable even when reported free VRAM drops (it's resident!)
        snap_holder["snap"] = HardwareMemorySnapshot(available_ram_mb=6000, free_vram_mb=400, total_ram_mb=16384)
        assess_loaded = router.assess_route_resources(model="qwen3:8b")
        assert assess_loaded.fits_budget is True
        assert "resident" in assess_loaded.reason

        # 3. Unloaded state with tight VRAM (3500 MB) -> auto-downgrades to compact local qwen3:4b!
        await router.unload_local_models()
        snap_holder["snap"] = HardwareMemorySnapshot(available_ram_mb=6000, free_vram_mb=3500, total_ram_mb=16384)
        r2 = await router.generate([{"role": "user", "content": "tight vram"}])
        assert r2.model == "qwen3:4b"
        assert r2.fallback_used is True
        assert r2.requested_model == "qwen3:8b"

        # 4. Critically low RAM (500 MB) -> raises ResourceBudgetError when nothing fits
        await router.unload_local_models()
        snap_holder["snap"] = HardwareMemorySnapshot(available_ram_mb=500, free_vram_mb=500, total_ram_mb=16384)
        with pytest.raises(ResourceBudgetError):
            await router.generate([{"role": "user", "content": "oom guard"}])


def test_models_yaml_loads_phase5_profiles_and_runtime_api_and_vision_vram_coordination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "p5_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "p5_kb.db"))

    # 1. Verify configs/models.yaml loads Phase 5 profiles & safety defaults cleanly
    cfg = load_router_config()
    assert cfg.hardware.auto_unload_on_switch is True
    assert cfg.providers["ollama"].connect_timeout == 10.0
    assert cfg.providers["ollama"].max_retries == 2
    assert "qwen3:8b" in cfg.providers["ollama"].model_profiles
    assert cfg.providers["ollama"].model_profiles["qwen3:8b"].quantization == "Q4_K_M"
    assert cfg.providers["openai"].enabled is False
    assert cfg.providers["openrouter"].enabled is False

    # 2. Verify /api/v1/models/runtime, /api/v1/models/unload, and Vision VRAM unload coordination
    unloaded_calls: list[str] = []
    running = [{"name": "qwen3:8b", "size": 5_400_000_000, "size_vram": 5_200 * 1024 * 1024}]

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": list(running)})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode())
            if body.get("keep_alive") == 0:
                unloaded_calls.append(body["model"])
                running[:] = [m for m in running if m["name"] != body["model"]]
            return httpx.Response(200, json={"done": True})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Chat OK"},
                    "done": True,
                },
            )
        return httpx.Response(404)

    def vision_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "llava",
                "message": {"role": "assistant", "content": "A blue square."},
                "done": True,
            },
        )

    ollama_cfg = cfg.providers["ollama"]
    router_cfg = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={"ollama": ollama_cfg},
        hardware=cfg.hardware,
    )
    router = ModelRouter(
        config=router_cfg,
        providers={
            "ollama": OllamaProvider(
                client=OllamaClient(
                    base_url="http://127.0.0.1:11434",
                    model="qwen3:8b",
                    client=httpx.AsyncClient(
                        base_url="http://127.0.0.1:11434",
                        transport=httpx.MockTransport(ollama_handler),
                    ),
                ),
                config=ollama_cfg,
            )
        },
        snapshot_provider=lambda: HardwareMemorySnapshot(
            available_ram_mb=9000,
            free_vram_mb=5800,
            total_ram_mb=16384,
        ),
    )

    vision_svc = VisionService(
        provider=OllamaVisionProvider(
            base_url="http://127.0.0.1:11434",
            default_model="llava",
            client=httpx.AsyncClient(
                base_url="http://127.0.0.1:11434",
                transport=httpx.MockTransport(vision_handler),
            ),
        ),
        resource_guard=VisionResourceGuard(
            limits=ImageResourceLimits(),
            snapshot_provider=lambda: VisionResourceSnapshot(
                available_ram_mb=9000,
                free_vram_mb=5800,
            ),
        ),
    )

    app.dependency_overrides[get_model_router] = lambda: router
    app.dependency_overrides[get_vision_service] = lambda: vision_svc
    try:
        with TestClient(app) as client:
            # GET /api/v1/models/runtime
            rt = client.get("/api/v1/models/runtime")
            assert rt.status_code == 200
            rt_body = rt.json()
            assert rt_body["active_model"] == "qwen3:8b"
            assert rt_body["hardware"]["free_vram_mb"] == 5800
            assert rt_body["active_route_assessment"]["fits_budget"] is True
            assert len(rt_body["running_local_models"]["ollama"]) == 1
            assert "qwen3:8b" in rt_body["model_profiles"]["ollama"]

            # Vision analysis automatically triggers VRAM release (keep_alive=0) of qwen3:8b!
            img_b64 = base64.b64encode(make_image_bytes()).decode("ascii")
            vis_resp = client.post(
                "/api/v1/vision/analyze",
                json={"image_base64": img_b64, "filename": "probe.png"},
            )
            assert vis_resp.status_code == 200
            assert "qwen3:8b" in unloaded_calls

            # Simulate model loaded again, then explicitly call POST /api/v1/models/unload
            running.append({"name": "qwen3:8b", "size": 5_400_000_000, "size_vram": 5_200 * 1024 * 1024})
            unload_resp = client.post("/api/v1/models/unload")
            assert unload_resp.status_code == 200
            assert unload_resp.json()["unloaded"] == ["ollama/qwen3:8b"]
            assert unload_resp.json()["count"] == 1
    finally:
        app.dependency_overrides.clear()


def test_chat_api_returns_503_on_resource_budget_error_without_polluting_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "p5_oom_mem.db"))
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "p5_oom_kb.db"))

    ollama_cfg = ProviderConfig(
        name="ollama",
        kind="ollama",
        enabled=True,
        is_local=True,
        base_url="http://127.0.0.1:11434",
        default_model="qwen3:8b",
        models=("qwen3:8b",),
        model_profiles={
            "qwen3:8b": ModelResourceProfile(
                model="qwen3:8b",
                estimated_vram_mb=5200,
                estimated_ram_mb=1500,
                quantization="Q4_K_M",
            )
        },
    )
    router_cfg = ModelRouterConfig(
        default_provider="ollama",
        default_model="qwen3:8b",
        providers={"ollama": ollama_cfg},
        hardware=HardwareLimitsConfig(
            vram_headroom_mb=256,
            ram_headroom_mb=1024,
            enforce_resource_limits=True,
        ),
    )
    router = ModelRouter(
        config=router_cfg,
        providers={
            "ollama": OllamaProvider(
                client=OllamaClient(
                    base_url="http://127.0.0.1:11434",
                    model="qwen3:8b",
                    client=httpx.AsyncClient(
                        base_url="http://127.0.0.1:11434",
                        transport=httpx.MockTransport(lambda _: httpx.Response(200)),
                    ),
                ),
                config=ollama_cfg,
            )
        },
        snapshot_provider=lambda: HardwareMemorySnapshot(
            available_ram_mb=600,
            free_vram_mb=1200,
            total_ram_mb=16384,
        ),
    )
    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/chat", json={"message": "Heavy request"})
            assert resp.status_code == 503
            assert "budget" in resp.json()["detail"].lower()
            # Failed new session must be cleaned up automatically
            sessions = client.get("/api/v1/sessions").json()
            assert sessions["count"] == 0
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_retry_on_timeout_enabled_recovers_from_transient_timeout() -> None:
    calls = {"count": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            raise httpx.ReadTimeout("transient stall")
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": "Recovered after timeout"},
                "done": True,
            },
        )

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    ) as hc:
        client = OllamaClient(
            base_url="http://127.0.0.1:11434",
            model="qwen3:8b",
            retry_policy=RetryPolicy(
                max_retries=1,
                initial_backoff_seconds=0.01,
                retry_on_timeout=True,
            ),
            client=hc,
        )
        reply = await client.chat([{"role": "user", "content": "ping"}])
        assert reply == "Recovered after timeout"
        assert calls["count"] == 2
