from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import auth
from plugins import ais_pg_usage as plugin
from routes import channels


@pytest.mark.parametrize("case", ["ok", "401", "timeout", "no-key", "other"])
def test_ais_pg_usage_through_balance_route(monkeypatch, case):
    app = FastAPI()
    app.include_router(channels.router)
    app.dependency_overrides[channels.rate_limit_dependency] = lambda: None
    monkeypatch.setattr(channels, "get_app", lambda: app)
    monkeypatch.setattr(auth, "ensure_initialized", _initialized)
    monkeypatch.setattr(auth, "is_global_ip_blocked", lambda *_: False)
    monkeypatch.delenv("AIS_PG_DASHBOARD_KEY", raising=False)
    if case != "no-key":
        monkeypatch.setenv("AIS_PG_DASHBOARD_KEY", "test-dashboard-key")

    calls = []

    def relay(request):
        calls.append(request)
        assert request.method == "GET" and str(request.url) == plugin.STATUS_URL
        assert request.headers["Authorization"] == "Bearer test-dashboard-key"
        if case == "timeout":
            raise httpx.ReadTimeout("mock timeout", request=request)
        if case == "401":
            return httpx.Response(401, json={"detail": "not for the browser"})
        return httpx.Response(200, json={"accounts": [
            {"email": "one@example.test", "requestsCount": 7, "cookie": "not for the browser",
             "topModels": [{"model": "gemini-4-hydrogen", "count": 7}, {"model": 1, "count": 2}]},
            {"email": "two@example.test", "requestsCount": 0, "id": "not for the browser"},
        ]})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(plugin.httpx, "AsyncClient", lambda **kwargs: async_client(
        transport=httpx.MockTransport(relay), **kwargs
    ))
    payload = {"provider": "other" if case == "other" else "ais-pg",
               "preferences": {"enabled_plugins": [plugin.PLUGIN_NAME]}}
    plugin.setup(None)
    try:
        client = TestClient(app)
        assert client.post("/v1/channels/balance", json=payload).status_code == 403
        assert not calls
        app.dependency_overrides[channels.verify_admin_api_key] = lambda: "test-admin"
        response = client.post("/v1/channels/balance", json=payload)
        assert response.status_code == 200
        result = response.json().get("extensions", {})
        if case == "other":
            assert plugin.PLUGIN_NAME not in result
        else:
            assert result[plugin.PLUGIN_NAME] == ([
                {"name": "one@example.test", "count": 7, "models": [{"model": "gemini-4-hydrogen", "count": 7}]},
                {"name": "two@example.test", "count": 0, "models": []},
            ] if case == "ok" else None)
        assert "not for the browser" not in response.text
        assert len(calls) == (0 if case in {"no-key", "other"} else 1)
    finally:
        plugin.teardown(None)


async def _initialized(_app):
    return SimpleNamespace()
