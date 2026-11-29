from types import SimpleNamespace
import pytest
from fastapi import HTTPException

import plugins.cache_format_guard as guard


@pytest.fixture
def isolated_guard_state(tmp_path, monkeypatch):
    state_file = tmp_path / "guard_state.json"
    monkeypatch.setenv("ZOAHOLIC_CACHE_GUARD_STATE_FILE", str(state_file))
    guard._MEMORY_STATE = None
    yield state_file
    guard._MEMORY_STATE = None


def test_default_options_match_requirements():
    opts = guard.parse_options(None)
    assert opts["allow_gemini"] is True
    assert opts["allow_claude"] is True
    assert opts["allow_responses"] is True
    assert opts["allow_openai_chat"] is False
    assert opts["min_prompt_tokens"] == 100000
    assert opts["window_size"] == 8
    assert opts["min_cache_rate"] == 60.0
    assert opts["ban_hours"] == 24.0


def test_format_restriction_blocks_openai_chat_and_allows_selected(isolated_guard_state):
    opts = guard.parse_options(None)
    # Gemini / Claude / Responses allowed by default
    guard.check_request_allowed(opts, client_ip="1.2.3.4", endpoint="POST /v1beta/models/{model}:generateContent")
    guard.check_request_allowed(opts, client_ip="1.2.3.4", endpoint="POST /v1/messages")
    guard.check_request_allowed(opts, client_ip="1.2.3.4", endpoint="POST /v1/responses")

    # OpenAI /v1/chat/completions blocked by default with popup message
    with pytest.raises(HTTPException) as exc_info:
        guard.check_request_allowed(opts, client_ip="1.2.3.4", endpoint="POST /v1/chat/completions")
    assert exc_info.value.status_code == 403
    assert "调用格式限制提醒" in exc_info.value.detail
    assert "OpenAI Chat" in exc_info.value.detail


def test_low_cache_sliding_window_bans_after_8_requests_for_24h(isolated_guard_state):
    opts = guard.parse_options(None)
    ip = "203.0.113.88"
    key = "zk-shared-friends-key-9999"

    # Short requests (<100k) are ignored and never trigger a ban
    for _ in range(10):
        assert guard.record_request_usage(50000, 0, opts, client_ip=ip, api_key=key) is None

    # 7 requests with >=100k tokens and 20% cache hit rate -> not yet at window_size=8
    for _ in range(7):
        assert guard.record_request_usage(120000, 24000, opts, client_ip=ip, api_key=key) is None
    guard.check_request_allowed(opts, client_ip=ip, api_key=key, endpoint="POST /v1/messages")

    # 8th request pushes window to 8 requests with 20% average cache rate (< 60%) -> triggers 24h ban!
    ban = guard.record_request_usage(120000, 24000, opts, client_ip=ip, api_key=key)
    assert ban is not None
    assert ban["cache_rate"] == 20.0
    assert ban["ban_hours"] == 24.0

    # Subsequent request from banned IP immediately raises 403 with popup alert
    with pytest.raises(HTTPException) as exc_info:
        guard.check_request_allowed(opts, client_ip=ip, api_key=key, endpoint="POST /v1/messages")
    assert exc_info.value.status_code == 403
    assert "低缓存自动封禁提醒" in exc_info.value.detail
    assert "20.0% < 要求 60%" in exc_info.value.detail

    # Another friend using the same shared key from a different IP is NOT affected when ban_target="ip"
    guard.check_request_allowed(opts, client_ip="198.51.100.77", api_key=key, endpoint="POST /v1/messages")

    # Changing unban_nonce immediately unbans everyone
    opts_unban = guard.parse_options("unban_nonce=1")
    guard.check_request_allowed(opts_unban, client_ip=ip, api_key=key, endpoint="POST /v1/messages")


def test_reviewer_edge_cases_multiline_json_split_sse_and_custom_messages(isolated_guard_state, monkeypatch):
    # 1. Comma-containing whitelist_ips, ban_message, format_reject_message
    raw = (
        "allow_gemini=true,allow_claude=false,whitelist_ips=127.0.0.1, 10.0.0.1,"
        "ban_message=您已被封禁({ip}, 命中率 {rate} < {min_rate}，剩余 {remaining}),"
        "format_reject_message=格式错误：当前 {current}，仅限 {allowed}"
    )
    opts = guard.parse_options(raw)
    assert opts["whitelist_ips"] == ["127.0.0.1", "10.0.0.1"]
    assert "10.0.0.1" in opts["whitelist_ips"]

    with pytest.raises(HTTPException) as exc_fmt:
        guard.check_request_allowed(opts, client_ip="8.8.8.8", endpoint="POST /v1/messages")
    assert "格式错误：当前 Claude 原生 (/v1/messages)" in exc_fmt.value.detail

    # 2. Multi-line JSON string in non-streaming passthrough (e.g. Gemini :generateContent)
    fake_info = {"client_ip": "203.0.113.99", "api_key": "zk-test"}
    monkeypatch.setattr(guard, "_get_request_info", lambda: fake_info)
    multiline_gemini = '{\n  "candidates": [{"finishReason": "STOP"}],\n  "usageMetadata": {\n    "promptTokenCount": 150000,\n    "cachedContentTokenCount": 15000\n  }\n}'
    guard._observe_chunk_and_maybe_record(multiline_gemini, is_stream=False, opts=opts, scope_tag="channel:test")
    state = guard._load_state()
    assert len(state["windows"]["ip:203.0.113.99"]) == 1
    assert state["windows"]["ip:203.0.113.99"][0]["prompt_tokens"] == 150000
    assert state["windows"]["ip:203.0.113.99"][0]["cached_tokens"] == 15000

    # 3. Streaming SSE split across chunks + Claude message_start -> message_stop
    fake_info2 = {"client_ip": "203.0.113.99", "api_key": "zk-test"}
    monkeypatch.setattr(guard, "_get_request_info", lambda: fake_info2)
    chunk_part1 = 'event: message_start\ndata: {"type": "message_start", "message": {"usage": {"input_tokens": 100000, '
    chunk_part2 = '"cache_read_input_tokens": 10000, "cache_creation_input_tokens": 10000}}}\n\n'
    chunk_stop = 'event: message_stop\ndata: {"type": "message_stop"}\n\n'

    # Part 1 alone is incomplete line -> not recorded yet
    guard._observe_chunk_and_maybe_record(chunk_part1, is_stream=True, opts=opts, scope_tag="key")
    assert len(guard._load_state()["windows"]["ip:203.0.113.99"]) == 1
    # Part 2 completes message_start -> still waits for message_stop before recording
    guard._observe_chunk_and_maybe_record(chunk_part2, is_stream=True, opts=opts, scope_tag="key")
    assert len(guard._load_state()["windows"]["ip:203.0.113.99"]) == 1
    # message_stop triggers final recording (total_prompt = 100k + 10k + 10k = 120k, cached = 10k)
    guard._observe_chunk_and_maybe_record(chunk_stop, is_stream=True, opts=opts, scope_tag="key")
    assert len(guard._load_state()["windows"]["ip:203.0.113.99"]) == 2
    assert guard._load_state()["windows"]["ip:203.0.113.99"][1]["prompt_tokens"] == 120000
    assert guard._load_state()["windows"]["ip:203.0.113.99"][1]["cached_tokens"] == 10000

