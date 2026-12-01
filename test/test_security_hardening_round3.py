"""Round 3 安全加固与边界防御回归测试。"""

import base64
import io
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image
from starlette.requests import Request


def _make_request(headers: dict[str, str], client_ip: str = "203.0.113.10") -> Request:
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/v1/models",
        "headers": raw_headers,
        "client": (client_ip, 12345),
    }
    return Request(scope)


@pytest.mark.asyncio
async def test_token_extraction_strict_bearer_whitespace_and_length_bounds():
    from core.auth import MAX_API_TOKEN_LENGTH, extract_token
    from core.middleware import get_api_key_from_headers

    # Rejects Basic auth scheme instead of treating base64 credentials as API key
    req_basic = _make_request({"Authorization": "Basic dXNlcjpwYXNz"})
    assert await extract_token(req_basic, None) is None
    assert get_api_key_from_headers(req_basic.scope["headers"]) is None

    # Handles multiple spaces and trims Bearer token
    req_multi_space = _make_request({"Authorization": "bearer    sk-valid-key   "})
    assert await extract_token(req_multi_space, None) == "sk-valid-key"
    assert get_api_key_from_headers(req_multi_space.scope["headers"]) == "sk-valid-key"

    # Whitespace-only x-api-key must not shadow valid Authorization Bearer header
    req_blank_x = _make_request({
        "x-api-key": "   ",
        "Authorization": "Bearer sk-fallback-key",
    })
    assert await extract_token(req_blank_x, None) == "sk-fallback-key"
    assert get_api_key_from_headers(req_blank_x.scope["headers"]) == "sk-fallback-key"

    # Oversized token is rejected early
    huge_token = "k" * (MAX_API_TOKEN_LENGTH + 1)
    req_huge = _make_request({"Authorization": f"Bearer {huge_token}"})
    assert await extract_token(req_huge, None) is None
    assert get_api_key_from_headers(req_huge.scope["headers"]) is None


@pytest.mark.asyncio
async def test_admin_jwt_enforces_ancestor_key_ip_blacklist(monkeypatch):
    from core.auth import verify_admin_api_key
    from core.ip_blacklist import apply_runtime_ip_blacklists
    from core.jwt_utils import issue_jwt, set_admin_password_fingerprint, set_jwt_secret
    from core.key_hierarchy import prepare_key_hierarchy
    from core.middleware import request_info

    set_jwt_secret("round3-test-jwt-secret-0123456789abcdef")
    set_admin_password_fingerprint(None)
    admin_jwt = issue_jwt({"sub": "admin", "role": "admin"})

    raw_keys = [
        {
            "id": "root-key",
            "api": "zk-parent-root",
            "role": "admin",
            "model": ["all"],
            "ip_blacklist": ["198.51.100.77"],
        },
        {
            "id": "child-admin",
            "parent_id": "root-key",
            "api": "zk-child-admin",
            "role": "admin",
            "enabled": True,
            "model": ["all"],
        },
    ]
    # Put child-admin first so _resolve_admin_api_index picks index 0 (child-admin)
    prepared = prepare_key_hierarchy([raw_keys[1], raw_keys[0]])
    app = SimpleNamespace(
        state=SimpleNamespace(
            admin_initialized=True,
            needs_setup=False,
            config={"api_keys": prepared, "providers": [], "preferences": {}},
            api_keys_db=prepared,
            api_list=[k["api"] for k in prepared],
        )
    )
    apply_runtime_ip_blacklists(app)
    monkeypatch.setattr("core.auth.ensure_initialized", lambda _app: _noop_async())

    # Blocked IP inherited from parent key must be rejected even for admin JWT
    # (and even when request_info is unset on non-/v1 routes like /auth/me)
    tok = request_info.set({})
    try:
        req = _make_request({"Authorization": f"Bearer {admin_jwt}"}, client_ip="198.51.100.77")
        req.scope["app"] = app
        with pytest.raises(HTTPException) as exc_info:
            await verify_admin_api_key(req, None)
        assert exc_info.value.status_code == 403
    finally:
        request_info.reset(tok)

    # Non-blocked IP succeeds
    tok_ok = request_info.set({})
    try:
        req_ok = _make_request({"Authorization": f"Bearer {admin_jwt}"}, client_ip="198.51.100.88")
        req_ok.scope["app"] = app
        assert await verify_admin_api_key(req_ok, None) == admin_jwt
    finally:
        request_info.reset(tok_ok)


async def _noop_async():
    return None


def test_security_pbkdf2_iteration_bounds_and_constant_time_credentials():
    from core.jwt_utils import decode_jwt, set_jwt_secret
    from core.security import hash_password, verify_password, verify_user_credentials

    valid_hash = hash_password("CorrectHorseBatteryStaple")
    assert verify_user_credentials("admin", valid_hash, "admin", "CorrectHorseBatteryStaple") is True
    assert verify_user_credentials("admin", valid_hash, "wrong-user", "CorrectHorseBatteryStaple") is False
    assert verify_user_credentials("admin", valid_hash, "admin", "wrong-pass") is False
    assert verify_user_credentials(None, None, "admin", "any-pass") is False

    # Rejects excessive PBKDF2 iterations immediately without CPU freeze
    tampered_huge = valid_hash.replace("$120000$", "$999999999$", 1)
    tampered_zero = valid_hash.replace("$120000$", "$0$", 1)
    assert verify_password("CorrectHorseBatteryStaple", tampered_huge) is False
    assert verify_password("CorrectHorseBatteryStaple", tampered_zero) is False

    with pytest.raises(ValueError):
        hash_password("secret123", iterations=5_000_000)

    set_jwt_secret("round3-test-jwt-secret-0123456789abcdef")
    assert decode_jwt("a." + ("b" * 5000) + ".c") is None


def test_outbound_http_url_redacts_query_keys_and_userinfo():
    from core.http import _sanitize_logged_url

    gemini_url = httpx.URL(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&key=AIzaSySuperSecretKey123"
    )
    sanitized = _sanitize_logged_url(gemini_url)
    assert "AIzaSySuperSecretKey123" not in sanitized
    assert "alt=sse" in sanitized
    assert "key=REDACTED" in sanitized

    userinfo_url = httpx.URL("https://myuser:mypassword@api.example.com/v1/chat/completions?token=tok_secret")
    sanitized_user = _sanitize_logged_url(userinfo_url)
    assert "myuser" not in sanitized_user
    assert "mypassword" not in sanitized_user
    assert "tok_secret" not in sanitized_user


@pytest.mark.asyncio
async def test_data_uri_validation_image_pixel_cap_and_safe_json_parser(monkeypatch):
    import core.file_utils as file_utils
    import core.response_builders as rb

    # Malformed data URI without comma raises 400 instead of 500 ValueError
    with pytest.raises(HTTPException) as exc_bad_uri:
        await file_utils.get_base64_file("data:image/png;base64_missing_comma")
    assert exc_bad_uri.value.status_code == 400

    # Oversized inline data URI is rejected
    monkeypatch.setattr(file_utils, "MAX_FILE_BYTES", 1024)
    huge_b64 = "A" * 4096
    with pytest.raises(HTTPException) as exc_big_uri:
        await file_utils.get_base64_file(f"data:image/png;base64,{huge_b64}")
    assert exc_big_uri.value.status_code == 400

    # Image pixel flood protection
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(255, 0, 0)).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    assert rb.get_image_format(png_bytes) == "png"

    monkeypatch.setattr(rb, "MAX_IMAGE_PIXELS", 10_000)  # 200x200 = 40,000 > 10,000
    assert rb.get_image_format(png_bytes) is None

    webp_buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(0, 255, 0)).save(webp_buf, format="WEBP")
    webp_b64 = "data:image/webp;base64," + base64.b64encode(webp_buf.getvalue()).decode("ascii")
    with pytest.raises(ValueError, match="safety limit"):
        rb.convert_webp_base64_to_png(webp_b64)

    # parse_json_safely fast JSON path + bounded AST fallback + deep nesting defense
    assert rb.parse_json_safely('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}
    assert rb.parse_json_safely("{'single_quoted': True}") == {"single_quoted": True}
    deeply_nested = "(" * 400 + "1" + ")" * 400
    with pytest.raises(ValueError):
        rb.parse_json_safely(deeply_nested + " invalid")


def test_admin_preferences_reject_header_crlf_injection():
    from routes.admin import _validate_preferences

    # Valid headers pass
    _validate_preferences(
        {
            "user_agent": "Miora/1.0",
            "headers": {"X-Custom-Trace": "enabled"},
        },
        "providers",
    )

    # CRLF in header value is rejected
    with pytest.raises(ValueError, match="CR/LF"):
        _validate_preferences(
            {"headers": {"X-Test": "ok\r\nEvil-Header: injected"}},
            "providers",
        )

    # CRLF in user_agent is rejected
    with pytest.raises(ValueError, match="CR/LF"):
        _validate_preferences(
            {"user_agent": "Agent\nInjected: 1"},
            "global",
        )

    # Invalid header name with whitespace or colon is rejected
    with pytest.raises(ValueError, match="valid HTTP header names"):
        _validate_preferences(
            {"custom_headers": {"Bad Header": "value"}},
            "providers",
        )
