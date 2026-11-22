from pathlib import Path

from app.core.config import Settings
from app.main import create_app
from tests.conftest import create_test_client

EXPECTED_SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "strict-origin-when-cross-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
    "content-security-policy": (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
}


async def test_security_headers_present_on_normal_and_error_responses(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        for header, expected_val in EXPECTED_SECURITY_HEADERS.items():
            assert health_resp.headers.get_list(header) == [expected_val]

        not_found_resp = await client.get("/api/v1/does-not-exist")
        assert not_found_resp.status_code == 404
        for header, expected_val in EXPECTED_SECURITY_HEADERS.items():
            assert not_found_resp.headers.get_list(header) == [expected_val]


async def test_security_headers_present_on_413_and_cors_preserved() -> None:
    settings = Settings(
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        max_request_body_bytes=1024,
    )
    app = create_app(settings)
    async with await create_test_client(app) as client:
        oversized = await client.post(
            "/api/v1/auth/login",
            headers={"Origin": "http://localhost:3000"},
            content=b"x" * 2048,
        )
        assert oversized.status_code == 413
        for header, expected_val in EXPECTED_SECURITY_HEADERS.items():
            assert oversized.headers.get_list(header) == [expected_val]

        preflight = await client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"
        for header, expected_val in EXPECTED_SECURITY_HEADERS.items():
            assert preflight.headers.get_list(header) == [expected_val]

        patch_preflight = await client.options(
            "/api/v1/analytics/alerts/00000000-0000-0000-0000-000000000001/acknowledge",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "PATCH",
            },
        )
        assert patch_preflight.status_code == 200
        assert patch_preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert "PATCH" in patch_preflight.headers.get("access-control-allow-methods", "")

        blocked_preflight = await client.options(
            "/api/v1/analytics/alerts/00000000-0000-0000-0000-000000000001/acknowledge",
            headers={
                "Origin": "https://untrusted.example.com",
                "Access-Control-Request-Method": "PATCH",
            },
        )
        assert blocked_preflight.status_code == 400
        assert blocked_preflight.headers.get("access-control-allow-origin") is None
        assert "strict-transport-security" not in health_like_headers(preflight.headers)


def health_like_headers(headers) -> set[str]:
    return {k.lower() for k in headers.keys()}


async def test_no_hsts_on_http_and_docs_usable_in_dev(build_unit_app) -> None:
    app = build_unit_app()
    async with await create_test_client(app) as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert "strict-transport-security" not in health_resp.headers

        docs_resp = await client.get("/docs")
        assert docs_resp.status_code == 200
        assert "content-security-policy" not in docs_resp.headers


def test_nginx_config_hardening_and_csp_compatibility() -> None:
    nginx_conf = Path(__file__).resolve().parents[2] / "frontend" / "nginx.conf"
    if not nginx_conf.exists():
        # In isolated container mounts where only backend/ is mounted, skip file check.
        return
    content = nginx_conf.read_text(encoding="utf-8")
    assert "server_tokens off;" in content
    assert "Content-Security-Policy" in content
    assert "script-src 'self'" in content
    assert "'unsafe-inline'" in content  # only for style-src (Recharts/React)
    assert "Strict-Transport-Security" not in content
