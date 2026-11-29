"""kaggle_verifier_pool 离线自检：参数解析、额度封顶、挑卡顺序与认证头注入。

不触网、不读真实 keys；签发/查询函数均不在覆盖范围（需真实 Kaggle 容器）。
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plugins.kaggle_verifier_pool as pool


@pytest.fixture
def isolated_state(tmp_path, monkeypatch):
    from core.middleware import request_info

    monkeypatch.setattr(pool, "DEFAULT_KEYS_FILE", str(tmp_path / "no_keys.json"))
    monkeypatch.setattr(pool, "DEFAULT_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setattr(pool, "_cached_state", None)
    # 其他测试在无请求上下文时会写入 request_info 的共享默认 dict（如 linux_toolcall），这里给每个用例独立上下文。
    token = request_info.set({})
    yield tmp_path
    request_info.reset(token)


def test_parse_options_string_and_dict():
    assert pool.parse_options(None)["pick_order"] == "random"
    cfg = pool.parse_options("pin_key=48,max_tokens_cap=4096,min_quota=2.0,pick_order=forward")
    assert cfg["pin_key"] == "48"
    assert cfg["max_tokens_cap"] == 4096
    assert cfg["min_quota"] == 2.0
    assert cfg["pick_order"] == "forward"
    cfg2 = pool.parse_options({"pin_key": " KGAT_ab12 ", "max_tokens_cap": "99999"})
    assert cfg2["pin_key"] == "KGAT_ab12"
    assert cfg2["max_tokens_cap"] == 32768 or cfg2["max_tokens_cap"] == 99999  # 无上限夹取仅下限


def test_cap_max_tokens_openai_and_gemini():
    payload = {"messages": [], "max_tokens": 128000}
    pool._cap_max_tokens(payload, 65536)
    assert payload["max_tokens"] == 65536

    payload = {"messages": []}
    pool._cap_max_tokens(payload, 65536)
    assert payload["max_tokens"] == 65536

    payload = {"contents": [], "generationConfig": {"maxOutputTokens": 99999}}
    pool._cap_max_tokens(payload, 65536)
    assert payload["generationConfig"]["maxOutputTokens"] == 65536

    payload = {"contents": [], "systemInstruction": {"parts": [{"text": ""}]}}
    pool._cap_max_tokens(payload, 65536)
    pool._sanitize_gemini_payload(payload)
    assert payload["generationConfig"]["maxOutputTokens"] == 65536
    assert "systemInstruction" not in payload


def test_strip_url_key_param():
    url = "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-argon:generateContent?key=KGAT_x&alt=sse"
    out = pool._strip_url_key_param(url)
    assert "key=" not in out and "alt=sse" in out
    assert pool._strip_url_key_param("https://x.y/z?alt=sse") == "https://x.y/z?alt=sse"


def test_gemini_channel_preserves_kaggle_models_prefix():
    src = (Path(__file__).resolve().parents[1] / "core/channels/gemini_channel.py").read_text(encoding="utf-8")
    assert "if base_path.endswith('/models'):" in src
    assert "parsed_url.path.split('/models')[0]" not in src
    from urllib.parse import urlparse

    def build_gemini_url(base_url: str, original_model: str, gemini_stream: str = "generateContent", sse_param: str = "") -> str:
        parsed_url = urlparse(base_url)
        if base_url.endswith('#'):
            return base_url[:-1].rstrip('/')
        base_path = parsed_url.path.rstrip('/')
        if base_path.endswith('/models'):
            base_path = base_path[:-len('/models')]
        return f"{parsed_url.scheme}://{parsed_url.netloc}{base_path}/models/{original_model}:{gemini_stream}{sse_param}"

    assert build_gemini_url("https://mp-staging.kaggle.net/models/genai/v1", "gemini-4-argon") == (
        "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-argon:generateContent"
    )
    assert build_gemini_url("https://generativelanguage.googleapis.com/v1beta", "gemini-4-argon") == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon:generateContent"
    )
    assert build_gemini_url("https://generativelanguage.googleapis.com/v1beta/models", "gemini-4-argon") == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-argon:generateContent"
    )


def test_slot_validity_and_renewal_window():
    now = time.time()
    valid = {"verifier_token": "kaggleweb:CiQAAA", "expires_at": now + 3600}
    expiring = {"verifier_token": "kaggleweb:CiQAAA", "expires_at": now + 100}
    dead = {"verifier_token": "kaggleweb:CiQAAA", "expires_at": now - 10}
    assert pool._slot_valid(valid, now) and pool._slot_valid(expiring, now)
    assert not pool._slot_valid(dead, now) and not pool._slot_valid(None, now)
    assert not pool._slot_needs_renewal(valid, now)
    assert pool._slot_needs_renewal(expiring, now) and pool._slot_needs_renewal(dead, now)


def test_candidate_order_reverse_exhausted_and_pin():
    keys = [f"KGAT_{i:032x}" for i in range(1, 49)]
    state = {"cursor_index": None, "exhausted_kgats": {}}
    # 默认是 random 洗牌：包含全部 48 把且顺序被打乱
    opts_rand = pool.parse_options(None)
    order_rand = pool._candidate_order(keys, state, opts_rand)
    assert len(order_rand) == 48 and {idx for idx, _ in order_rand} == set(range(1, 49))

    opts = pool.parse_options("pick_order=reverse")
    order = pool._candidate_order(keys, state, opts)
    assert order[0][0] == 48 and order[-1][0] == 1

    # 朋友正序在用 1~5 时，exhausted 标记会被跳过
    state["exhausted_kgats"] = {keys[47]: time.time()}
    order = pool._candidate_order(keys, state, opts)
    assert all(k != keys[47] for _, k in order) and len(order) == 47

    # pin 到第 7 把时第一个候选必须是它
    opts_pin = pool.parse_options("pin_key=7")
    order = pool._candidate_order(keys, state, opts_pin)
    assert order[0][0] == 7 and order[0][1] == keys[6]


def _seeded_state(tmp_path, kgat_keys):
    now = time.time()
    return {
        "active": {
            "verifier_token": "kaggleweb:ACTIVE_TOKEN",
            "kgat": kgat_keys[0],
            "index": 1,
            "minted_at": now,
            "expires_at": now + 10 * 3600,
            "quota_remaining": 9.0,
        },
        "standby": {
            "verifier_token": "kaggleweb:STANDBY_TOKEN",
            "kgat": kgat_keys[1],
            "index": 2,
            "minted_at": now,
            "expires_at": now + 10 * 3600,
            "quota_remaining": 9.5,
        },
        "cursor_index": 2,
        "rotate_nonce": "0",
        "exhausted_kgats": {},
        "updated_at": now,
    }


def test_request_interceptor_injects_per_protocol_and_caps(isolated_state):
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 3)]
    state = _seeded_state(isolated_state, kgat_keys)
    (isolated_state / "state.json").write_text(json.dumps(state), encoding="utf-8")

    provider = {"api": kgat_keys, "preferences": {"enabled_plugins": ["kaggle_verifier_pool"]}}

    async def run(url, engine, headers, payload):
        return await pool.kaggle_verifier_pool_request_interceptor(
            None, engine, provider, kgat_keys[0], url, dict(headers), payload,
        )

    # Gemini 原生：x-goog-api-key + 剥离 URL key
    url, headers, payload = asyncio.run(run(
        "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-argon:generateContent?key=KGAT_deadbeef",
        "gemini", {"Authorization": "Bearer KGAT_deadbeef"},
        {"contents": [], "generationConfig": {"maxOutputTokens": 99999}},
    ))
    assert headers["x-goog-api-key"] == "kaggleweb:ACTIVE_TOKEN"
    assert "Authorization" not in headers and "key=" not in url
    assert payload["generationConfig"]["maxOutputTokens"] == 65536

    # Anthropic 原生：x-api-key
    url, headers, payload = asyncio.run(run(
        "https://mp-staging.kaggle.net/models/anthropic/v1/messages",
        "claude", {}, {"messages": [], "max_tokens": 128000},
    ))
    assert headers["x-api-key"] == "kaggleweb:ACTIVE_TOKEN"
    assert payload["max_tokens"] == 65536

    # OpenAI 兼容：Authorization Bearer
    url, headers, payload = asyncio.run(run(
        "https://mp-staging.kaggle.net/models/openapi/v1/chat/completions",
        "openai", {}, {"messages": [], "max_completion_tokens": 999999},
    ))
    assert headers["Authorization"] == "Bearer kaggleweb:ACTIVE_TOKEN"
    assert payload["max_completion_tokens"] == 65536


def test_proxy_ctx_routes_through_warp_and_fails_closed(monkeypatch):
    import contextlib
    from core import http as core_http

    monkeypatch.setattr(pool, "_last_proxy", {"url": None, "require": False})
    seen = {}

    @contextlib.contextmanager
    def fake_proxy_context(proxy_url=None, *, require_proxy=False):
        seen["url"] = proxy_url
        seen["require"] = require_proxy
        yield

    monkeypatch.setattr(core_http, "proxy_context", fake_proxy_context)

    provider = {"preferences": {"enabled_plugins": ["warp_only"]}}
    with pool._proxy_ctx(provider):
        pass
    assert seen["require"] is True and str(seen["url"]).startswith("socks5://")

    seen.clear()
    with pool._proxy_ctx({"preferences": {"enabled_plugins": ["kaggle_verifier_pool"]}}):
        pass
    assert seen == {}

    with pytest.raises(ValueError):
        with pool._proxy_ctx({"preferences": {"enabled_plugins": ["warp_only:ftp://127.0.0.1:1"]}}):
            pass


def test_rotate_nonce_promotes_standby(isolated_state, monkeypatch):
    # 隔离后台续签协程，避免测试触网
    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: None)
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 3)]
    state = _seeded_state(isolated_state, kgat_keys)
    (isolated_state / "state.json").write_text(json.dumps(state), encoding="utf-8")
    provider = {
        "api": kgat_keys,
        "preferences": {"enabled_plugins": ["kaggle_verifier_pool:rotate_nonce=1"]},
    }

    async def run():
        return await pool.kaggle_verifier_pool_request_interceptor(
            None, "openai", provider, kgat_keys[0],
            "https://mp-staging.kaggle.net/models/openapi/v1/chat/completions", {}, {"messages": []},
        )

    _, headers, _ = asyncio.run(run())
    assert headers["Authorization"] == "Bearer kaggleweb:STANDBY_TOKEN"
    new_state = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert new_state["active"]["verifier_token"] == "kaggleweb:STANDBY_TOKEN"
    assert new_state["standby"] is None
    assert new_state["rotate_nonce"] == "1"


def test_quota_error_promotes_standby_and_rewrites_status(isolated_state, monkeypatch):
    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: None)
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 3)]
    state = _seeded_state(isolated_state, kgat_keys)
    (isolated_state / "state.json").write_text(json.dumps(state), encoding="utf-8")

    chunk = {"status_code": 403, "error": "The max estimated cost of operation exceeds your available quota (based on max_output_tokens)"}
    out = asyncio.run(pool.kaggle_verifier_pool_response_interceptor(chunk, "gemini", "gemini-4-argon", False))
    assert out["status_code"] == 502

    new_state = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert new_state["active"]["verifier_token"] == "kaggleweb:STANDBY_TOKEN"
    assert new_state["standby"] is None
    assert kgat_keys[0] in new_state["exhausted_kgats"]


def test_mixed_490_pool_loading_and_quota_refill_cooldown(isolated_state):
    keys_file = isolated_state / "no_keys.json"
    keys_file.write_text(
        json.dumps({
            "kgat_bearer_tokens": [{"token": "KGAT_" + "a" * 32}],
            "legacy_kaggle_json_accounts": [
                {"username": "alice", "key": "1" * 32},
                {"kaggle_json": {"username": "bob", "key": "2" * 32}},
            ],
        }),
        encoding="utf-8",
    )
    creds, _ = pool._load_keys_source({"api": ["charlie:" + "3" * 32]})
    assert len(creds) == 4
    assert creds[0] == "KAGGLE_BASIC:charlie:" + "3" * 32
    assert creds[1] == "KGAT_" + "a" * 32
    assert creds[2] == "KAGGLE_BASIC:alice:" + "1" * 32
    assert pool._cred_auth_header(creds[0]).startswith("Basic ")
    assert pool._cred_owner_slug(creds[0]) == "charlie"

    # Kaggle 官方数组返回结构：daily + monthly + refillTime
    raw_quota = [
        {"hasRefillTime": True, "quotaUsed": 9.2, "totalQuotaAllowed": 10.0, "refillPeriod": "daily", "refillTime": "2099-01-01T00:00:00.1234567Z"},
        {"hasRefillTime": True, "quotaUsed": 15.0, "totalQuotaAllowed": 100.0, "refillPeriod": "monthly", "refillTime": "2099-02-01T00:00:00Z"},
    ]
    details = pool._parse_quota_details(raw_quota)
    assert round(details["remaining"], 2) == 0.80
    assert details["refill_until"] > time.time() + 86400

    state = {"exhausted_kgats": {}, "invalid_keys": {}}
    pool._mark_cooldown(state, creds[1], reason="low_quota", until=details["refill_until"])
    pool._mark_invalid(state, creds[2], reason="HTTP 401")
    counts = pool._pool_counts(creds, state)
    assert counts == {
        "total": 4,
        "available": 2,
        "cooling": 1,
        "invalid": 1,
        "kgat_count": 1,
        "legacy_json_count": 3,
    }


def test_normalize_kaggle_genai_url_handles_hash_and_unpatched_channel():
    from types import SimpleNamespace
    provider_hash = {
        "base_url": "https://mp-staging.kaggle.net/models/genai/v1#",
        "model_prefix": "kg/",
    }
    req_stream = SimpleNamespace(model="kg/gemini-4-argon", stream=True)
    req_nonstream = SimpleNamespace(model="kg/gemini-3.8-flash", stream=False)

    # 1. Trailing '#' in base_url caused gemini_channel to skip appending /models/{model}:{action}
    fixed_stream = pool._normalize_kaggle_genai_url(
        "https://mp-staging.kaggle.net/models/genai/v1", req_stream, "gemini", provider_hash
    )
    assert fixed_stream == "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-argon:streamGenerateContent?alt=sse"

    # 2. Unpatched gemini_channel stripped /models/genai/v1 prefix
    fixed_unpatched = pool._normalize_kaggle_genai_url(
        "https://mp-staging.kaggle.net/models/gemini-3.8-flash:generateContent",
        req_nonstream,
        "gemini",
        {"base_url": "https://mp-staging.kaggle.net/models/genai/v1", "model_prefix": "kg/"},
    )
    assert fixed_unpatched == "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-3.8-flash:generateContent"


def test_foreground_mint_skips_standby_wait_and_ip_mismatch_remaps_to_502(isolated_state, monkeypatch):
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 4)]
    mint_calls = []
    bg_triggered = []

    async def fake_mint_from_candidates(keys, state, opts, exclude_kgat="", provider=None):
        idx = len(mint_calls) + 1
        now = time.time()
        mint_calls.append((idx, exclude_kgat))
        return {
            "verifier_token": f"kaggleweb:MINTED_{idx}",
            "kgat": keys[idx - 1],
            "index": idx,
            "minted_at": now,
            "last_ip_check_at": now,
            "expires_at": now + 3600,
            "quota_remaining": 10.0,
        }

    monkeypatch.setattr(pool, "_mint_from_candidates", fake_mint_from_candidates)
    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: bg_triggered.append(True))

    provider = {"api": kgat_keys, "preferences": {"enabled_plugins": ["kaggle_verifier_pool"]}}
    _, headers, _ = asyncio.run(
        pool.kaggle_verifier_pool_request_interceptor(
            None,
            "gemini",
            provider,
            kgat_keys[0],
            "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-carbon:streamGenerateContent?alt=sse",
            {},
            {"contents": []},
        )
    )
    # Foreground request path must only mint active once and delegate standby to background
    assert headers["x-goog-api-key"] == "kaggleweb:MINTED_1"
    assert len(mint_calls) == 1
    assert len(bg_triggered) == 1

    # Background _ensure_pool_Task (foreground_only=False) then populates standby
    asyncio.run(pool._ensure_pool_Task(kgat_keys, [], pool.parse_options(None), provider=provider, foreground_only=False))
    saved = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert saved["active"]["verifier_token"] == "kaggleweb:MINTED_1"
    assert saved["standby"]["verifier_token"] == "kaggleweb:MINTED_2"
    assert saved["active"]["last_ip_check_at"] > 0

    # Verify core/handler.py remaps Kaggle IP-bound 403 to retryable 502
    handler_src = (Path(__file__).resolve().parents[1] / "core/handler.py").read_text(encoding="utf-8")
    assert "your token can't be used from this ip address" in handler_src


def test_stream_403_rewrite_syncs_stream_error_status_for_retry(isolated_state, monkeypatch):
    from core.middleware import request_info
    from core.plugins.interceptors import get_interceptor_registry
    from core.response import _apply_response_path_interceptors

    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: None)
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 3)]
    state = _seeded_state(isolated_state, kgat_keys)
    (isolated_state / "state.json").write_text(json.dumps(state), encoding="utf-8")

    # Ensure kaggle_verifier_pool response interceptor is registered
    pool.setup(None)
    assert get_interceptor_registry() is not None

    info = {
        "provider": {"api": kgat_keys, "preferences": {"enabled_plugins": ["kaggle_verifier_pool"]}},
        "_kaggle_used_verifier_token": "kaggleweb:ACTIVE_TOKEN",
    }
    tok = request_info.set(info)
    try:
        chunk = {
            "status_code": 403,
            "error": "The max estimated cost of operation ($0.42) exceeds your available quota (based on max_output_tokens)",
        }
        out = asyncio.run(
            _apply_response_path_interceptors(
                chunk,
                "gemini",
                "gemini-4-carbon",
                is_stream=True,
                enabled_plugins=["kaggle_verifier_pool"],
                provider=info["provider"],
            )
        )
    finally:
        request_info.reset(tok)

    assert out["status_code"] == 502
    assert info["_stream_error"]["status_code"] == 502
    assert info["status_code"] == 502
    # 撤掉全局注册（含 quota_display UI slot），避免污染后续依赖 slot 注册表的测试。
    pool.teardown(None)


def test_stale_inflight_403_does_not_evict_newly_promoted_active(isolated_state, monkeypatch):
    from core.middleware import request_info

    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: None)
    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 4)]
    state = _seeded_state(isolated_state, kgat_keys)
    (isolated_state / "state.json").write_text(json.dumps(state), encoding="utf-8")

    provider = {"api": kgat_keys, "preferences": {"enabled_plugins": ["kaggle_verifier_pool"]}}
    chunk = {"status_code": 403, "error": "The max estimated cost of operation exceeds your available quota"}

    # Request A fails on ACTIVE_TOKEN -> evicts #1 and promotes STANDBY_TOKEN (#2)
    tok_a = request_info.set({"provider": provider, "_kaggle_used_verifier_token": "kaggleweb:ACTIVE_TOKEN"})
    try:
        out_a = asyncio.run(pool.kaggle_verifier_pool_response_interceptor(chunk, "gemini", "gemini-4-carbon", True))
    finally:
        request_info.reset(tok_a)
    assert out_a["status_code"] == 502
    st_after_a = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert st_after_a["active"]["verifier_token"] == "kaggleweb:STANDBY_TOKEN"
    assert kgat_keys[0] in st_after_a["exhausted_kgats"]

    # Concurrent Request B returns a delayed 403 from the ALREADY-REPLACED ACTIVE_TOKEN -> must NOT evict STANDBY_TOKEN (#2)!
    tok_b = request_info.set({"provider": provider, "_kaggle_used_verifier_token": "kaggleweb:ACTIVE_TOKEN"})
    try:
        out_b = asyncio.run(pool.kaggle_verifier_pool_response_interceptor(chunk, "gemini", "gemini-4-carbon", True))
    finally:
        request_info.reset(tok_b)
    assert out_b["status_code"] == 502
    st_after_b = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert st_after_b["active"]["verifier_token"] == "kaggleweb:STANDBY_TOKEN"
    assert kgat_keys[1] not in st_after_b["exhausted_kgats"]


def test_active_slots_round_robin_and_targeted_eviction(isolated_state, monkeypatch):
    from core.middleware import request_info

    kgat_keys = [f"KGAT_{i:032x}" for i in range(1, 6)]
    monkeypatch.setattr(pool, "_rr_counter", 0)
    monkeypatch.setattr(pool, "_trigger_bg_maintenance", lambda *a, **k: None)

    async def fake_mint_from_candidates(keys, state, opts, exclude_kgat="", provider=None):
        excluded = pool._normalize_exclude_kgats(exclude_kgat)
        now = time.time()
        for idx, k in enumerate(keys, start=1):
            if k in excluded or pool._is_in_cooldown(k, state, now):
                continue
            return {
                "verifier_token": f"kaggleweb:SLOT_{idx}",
                "kgat": k,
                "index": idx,
                "minted_at": now,
                "last_ip_check_at": now,
                "expires_at": now + 3600,
                "quota_remaining": 10.0,
            }
        return None

    monkeypatch.setattr(pool, "_mint_from_candidates", fake_mint_from_candidates)
    opts = pool.parse_options("active_slots=3,pick_order=forward")
    assert opts["active_slots"] == 3
    provider = {"api": kgat_keys, "preferences": {"enabled_plugins": ["kaggle_verifier_pool:active_slots=3,pick_order=forward"]}}

    # Background maintenance populates 3 distinct active slots + 1 distinct standby
    asyncio.run(pool._ensure_pool_Task(kgat_keys, [], opts, provider=provider, foreground_only=False))
    saved = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert [s["verifier_token"] for s in saved["actives"]] == [
        "kaggleweb:SLOT_1",
        "kaggleweb:SLOT_2",
        "kaggleweb:SLOT_3",
    ]
    assert saved["standby"]["verifier_token"] == "kaggleweb:SLOT_4"

    # 6 requests distribute round-robin across SLOT_1, SLOT_2, SLOT_3
    seen_tokens = []
    for _ in range(6):
        info = {"provider": provider}
        rt = request_info.set(info)
        try:
            _, headers, _ = asyncio.run(
                pool.kaggle_verifier_pool_request_interceptor(
                    None,
                    "gemini",
                    provider,
                    kgat_keys[0],
                    "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-carbon:streamGenerateContent?alt=sse",
                    {},
                    {"contents": []},
                )
            )
            seen_tokens.append(headers["x-goog-api-key"])
            assert info["_kaggle_used_verifier_token"] == headers["x-goog-api-key"]
        finally:
            request_info.reset(rt)
    assert seen_tokens == [
        "kaggleweb:SLOT_1",
        "kaggleweb:SLOT_2",
        "kaggleweb:SLOT_3",
        "kaggleweb:SLOT_1",
        "kaggleweb:SLOT_2",
        "kaggleweb:SLOT_3",
    ]

    # When SLOT_2 hits 403, only SLOT_2 is evicted and replaced by standby SLOT_4; SLOT_1 and SLOT_3 remain untouched
    rt2 = request_info.set({"provider": provider, "_kaggle_used_verifier_token": "kaggleweb:SLOT_2"})
    try:
        out = asyncio.run(
            pool.kaggle_verifier_pool_response_interceptor(
                {"status_code": 403, "error": "The max estimated cost of operation exceeds your available quota"},
                "gemini",
                "gemini-4-carbon",
                True,
            )
        )
    finally:
        request_info.reset(rt2)
    assert out["status_code"] == 502
    saved2 = json.loads((isolated_state / "state.json").read_text(encoding="utf-8"))
    assert [s["verifier_token"] for s in saved2["actives"]] == [
        "kaggleweb:SLOT_1",
        "kaggleweb:SLOT_4",
        "kaggleweb:SLOT_3",
    ]
    assert saved2["standby"] is None
    assert kgat_keys[1] in saved2["exhausted_kgats"]
    assert kgat_keys[0] not in saved2["exhausted_kgats"]
    assert kgat_keys[2] not in saved2["exhausted_kgats"]



