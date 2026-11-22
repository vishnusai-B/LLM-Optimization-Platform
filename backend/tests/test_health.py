from tests.conftest import create_test_client


async def test_health_endpoint(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "LLM Cost Optimizer"


async def test_liveness_endpoint(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        response = await client.get("/health/live")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "alive"
    assert data["uptime_seconds"] >= 0.0


async def test_readiness_endpoint_ready(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "postgres": "ok", "redis": "ok"}


async def test_readiness_endpoint_503_when_redis_down(build_unit_app) -> None:
    app = build_unit_app(redis_fail=True)
    async with await create_test_client(app) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "postgres": "ok", "redis": "error"}


async def test_readiness_endpoint_503_when_db_down(build_unit_app) -> None:
    app = build_unit_app(db_fail=True)
    async with await create_test_client(app) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "postgres": "unavailable",
        "redis": "ok",
    }
