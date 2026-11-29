"""
渠道与 Key 协议格式限制 + 持续低缓存自动封禁插件 (cache_format_guard)

核心功能：
1. 入站协议格式白名单（可自由勾选允许的调用格式）：
   - Gemini 原生格式 (`/v1beta/models/...:generateContent` / `:streamGenerateContent`)
   - Claude 原生格式 (`/v1/messages`)
   - OpenAI Responses 格式 (`/v1/responses`)
   - OpenAI Chat Completions 格式 (`/v1/chat/completions`)
   当客户端使用未授权的协议格式请求该渠道或该 Key 时，在发往上游前直接拦截并弹窗报错（0 上游 Token 消耗）。

2. 持续低缓存自动封禁（防“缓存杀手”预设/客户端）：
   - 仅统计单次输入达到 `min_prompt_tokens`（默认 100,000 tokens，即 100k）的大上下文请求，豁免短对话与新会话冷启动；
   - 按滑动窗口记录最近 `window_size` 次（默认 8 次）达标请求的累计缓存命中率：`sum(cached_tokens) / sum(prompt_tokens)`；
   - 若窗口内平均缓存命中率低于 `min_cache_rate`（默认 60%），自动封禁该客户端 IP / Key `ban_hours` 小时（默认 24 小时）；
   - 封禁期间任何请求直接秒拒并返回清晰弹窗提醒（含当前命中率、解封倒计时与排查建议）；
   - 同时支持挂载在「渠道插件配置」或「Key 插件配置」中。
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from fastapi import HTTPException

from core.log_config import logger
from core.plugins import (
    register_request_interceptor,
    unregister_request_interceptor,
    register_response_interceptor,
    unregister_response_interceptor,
)
from core.plugins.interceptors import (
    InterceptorRegistry,
    get_current_plugin_options,
    get_plugin_options,
    parse_enabled_plugins,
    register_channel_inbound_interceptor,
    unregister_channel_inbound_interceptor,
    register_channel_outbound_interceptor,
    unregister_channel_outbound_interceptor,
    register_inbound_interceptor,
    unregister_inbound_interceptor,
    register_key_outbound_interceptor,
    unregister_key_outbound_interceptor,
)
from core.utils import safe_get


def _get_request_info() -> Dict[str, Any]:
    try:
        from core.middleware import request_info
        info = request_info.get()
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}



PLUGIN_NAME = "cache_format_guard"

DEFAULT_MIN_PROMPT_TOKENS = 100000
DEFAULT_WINDOW_SIZE = 8
DEFAULT_MIN_CACHE_RATE = 60.0
DEFAULT_BAN_HOURS = 24.0
DEFAULT_REJECT_STATUS = 403

PARAMS_SCHEMA = [
    {
        "key": "allow_gemini",
        "label": "允许 Gemini 原生格式 (/v1beta/models)",
        "type": "toggle",
        "default": True,
        "hint": "允许通过 Gemini 原生 generateContent / streamGenerateContent 接口调用",
        "serialize": "key_value",
    },
    {
        "key": "allow_claude",
        "label": "允许 Claude 原生格式 (/v1/messages)",
        "type": "toggle",
        "default": True,
        "hint": "允许通过 Anthropic Claude /v1/messages 原生接口调用",
        "serialize": "key_value",
    },
    {
        "key": "allow_responses",
        "label": "允许 OpenAI Responses 格式 (/v1/responses)",
        "type": "toggle",
        "default": True,
        "hint": "允许通过 OpenAI /v1/responses 接口调用",
        "serialize": "key_value",
    },
    {
        "key": "allow_openai_chat",
        "label": "允许 OpenAI Chat 格式 (/v1/chat/completions)",
        "type": "toggle",
        "default": False,
        "hint": "默认关闭（禁止普通 /v1/chat/completions 调用）；如需放行请手动开启",
        "serialize": "key_value",
    },
    {
        "key": "enable_low_cache_ban",
        "label": "启用持续低缓存自动封禁",
        "type": "toggle",
        "default": True,
        "hint": "开启后自动统计大上下文请求的缓存命中率，持续低于阈值自动封禁",
        "serialize": "key_value",
    },
    {
        "key": "min_prompt_tokens",
        "label": "最小统计 Token 阈值 (默认 100k)",
        "type": "number",
        "default": DEFAULT_MIN_PROMPT_TOKENS,
        "min": 1000,
        "max": 2000000,
        "hint": "仅当单次请求输入 prompt_tokens 达到此阈值时才计入低缓存滑动窗口（默认 100000 = 100k）",
        "serialize": "key_value",
    },
    {
        "key": "window_size",
        "label": "滑动窗口统计次数 (默认 8 次)",
        "type": "number",
        "default": DEFAULT_WINDOW_SIZE,
        "min": 1,
        "max": 100,
        "hint": "累计达到该次数的大 Token 请求后计算窗口平均缓存命中率（默认 8 次）",
        "serialize": "key_value",
    },
    {
        "key": "min_cache_rate",
        "label": "最低缓存命中率 % (默认 60%)",
        "type": "number",
        "default": int(DEFAULT_MIN_CACHE_RATE),
        "min": 1,
        "max": 99,
        "hint": "滑动窗口内累计 cached_tokens / prompt_tokens 百分比低于此值即触发封禁（默认 60%）",
        "serialize": "key_value",
    },
    {
        "key": "ban_hours",
        "label": "封禁时长 (小时，默认 24h)",
        "type": "number",
        "default": int(DEFAULT_BAN_HOURS),
        "min": 1,
        "max": 8760,
        "hint": "触发低缓存封禁后的持续小时数（默认 24 小时）",
        "serialize": "key_value",
    },
    {
        "key": "ban_target",
        "label": "封禁粒度（多人共用 Key 推荐按 IP 或 IP+Key）",
        "type": "select",
        "default": "ip",
        "options": [
            {"value": "ip", "label": "按客户端 IP 封禁（多人共用 Key 时仅封禁违规者 IP，弹窗提醒本人）"},
            {"value": "ip_key", "label": "按 IP + Key 组合封禁（仅封禁该 IP 使用该 Key）"},
            {"value": "key", "label": "按整把 API Key 封禁（一人低缓存则整把 Key 封禁并向所有人弹窗）"},
        ],
        "hint": "公用 Key 场景下选 ip 或 ip_key 可精准封禁低缓存的个人 IP；选 key 则直接封禁整把公用 Key",
        "serialize": "key_value",
    },
    {
        "key": "whitelist_ips",
        "label": "IP 白名单（免封禁，逗号或换行分隔）",
        "type": "text",
        "default": "",
        "placeholder": "如 127.0.0.1, 192.168.1.100",
        "hint": "白名单内的 IP 永不触发低缓存封禁",
        "serialize": "key_value",
    },
    {
        "key": "reject_status",
        "label": "拦截弹窗 HTTP 状态码 (403 或 429)",
        "type": "select",
        "default": "403",
        "options": [
            {"value": "403", "label": "403 Forbidden（推荐：立即终止不重试，客户端直接弹窗显示原因）"},
            {"value": "429", "label": "429 Too Many Requests（限流状态码弹窗）"},
        ],
        "hint": "返回 403 时 Zoaholic 不会触发跨渠道重试，客户端会直接弹窗展示封禁/格式错误提示",
        "serialize": "key_value",
    },
    {
        "key": "ban_message",
        "label": "自定义低缓存封禁弹窗文案（可自行修改，留空用默认）",
        "type": "text",
        "default": "",
        "placeholder": "留空使用默认详细提醒；支持变量 {ip} {key} {rate} {min_rate} {window} {min_tokens_k} {remaining}",
        "hint": "自定义被封禁时客户端弹出的错误提醒文字；可直接写固定文案，也可插入 {rate} (实际缓存率)、{remaining} (剩余解封时间) 等占位符",
        "serialize": "key_value",
    },
    {
        "key": "format_reject_message",
        "label": "自定义格式拦截弹窗文案（可自行修改，留空用默认）",
        "type": "text",
        "default": "",
        "placeholder": "留空使用默认详细提醒；支持变量 {allowed} {current}",
        "hint": "自定义用错接口格式时客户端弹出的错误提醒文字；支持 {allowed} (允许格式) 与 {current} (当前格式) 占位符",
        "serialize": "key_value",
    },
    {
        "key": "unban_nonce",
        "label": "一键解封重置号（修改此值保存即清空全部封禁记录）",
        "type": "text",
        "default": "0",
        "placeholder": "0",
        "hint": "需要手动提前解封所有被 Ban 的 IP/Key 时，将此数字随便改一下（如改为 1）并保存即可",
        "serialize": "key_value",
    },
]

PLUGIN_INFO = {
    "name": PLUGIN_NAME,
    "version": "1.0.0",
    "description": "协议格式白名单限制 (Gemini/Claude/Responses/Chat) + 持续低缓存 IP/Key 自动封禁与弹窗提醒",
    "author": "Zoaholic Custom",
    "dependencies": [],
    "metadata": {
        "category": "interceptors",
        "tags": ["security", "cache", "format", "ban", "guard"],
        "params_hint": (
            "支持自由勾选允许的调用格式 (gemini/claude/responses/openai_chat)，"
            "并自动封禁持续低缓存命中率的 IP 或 Key（默认 >=100k tokens、8 次窗口、低于 60% 封禁 24 小时，请求时直接弹窗提醒）。"
        ),
        "params_schema": PARAMS_SCHEMA,
    },
}

EXTENSIONS = [
    f"interceptors:{PLUGIN_NAME}_inbound",
    f"interceptors:{PLUGIN_NAME}_channel_inbound",
    f"interceptors:{PLUGIN_NAME}_request",
    f"interceptors:{PLUGIN_NAME}_response",
    f"interceptors:{PLUGIN_NAME}_channel_outbound",
    f"interceptors:{PLUGIN_NAME}_key_outbound",
]


def _resolve_state_file() -> Path:
    env_path = os.environ.get("ZOAHOLIC_CACHE_GUARD_STATE_FILE")
    if env_path:
        return Path(env_path)
    data_dir = Path("/home/data")
    if data_dir.exists() and data_dir.is_dir():
        return data_dir / "cache_format_guard_state.json"
    local_data = Path("data")
    if local_data.exists() and local_data.is_dir():
        return local_data / "cache_format_guard_state.json"
    return Path("/tmp/cache_format_guard_state.json")


_MEMORY_STATE: Optional[Dict[str, Any]] = None
_ORIG_APPLY_REQUEST_INTERCEPTORS = None
_ORIG_APPLY_CHANNEL_INBOUND_INTERCEPTORS = None
_ORIG_HANDLER_REQUEST_MODEL = None


class _GuardImmediateReject(BaseException):
    """继承自 BaseException 以直接穿透 handler.py 内部的 except Exception 重试循环，不污染渠道统计与 Key 轮换。"""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _empty_state() -> Dict[str, Any]:
    return {
        "windows": {},
        "bans": {},
        "unban_nonce": "0",
        "updated_at": time.time(),
    }


def _load_state() -> Dict[str, Any]:
    global _MEMORY_STATE
    state_file = _resolve_state_file()
    if _MEMORY_STATE is not None and not os.environ.get("ZOAHOLIC_CACHE_GUARD_STATE_FILE"):
        return _MEMORY_STATE
    try:
        if state_file.exists():
            data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("windows", {})
                data.setdefault("bans", {})
                data.setdefault("unban_nonce", "0")
                _MEMORY_STATE = data
                return data
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] failed to load state file {state_file}: {exc}")
    _MEMORY_STATE = _empty_state()
    return _MEMORY_STATE


def _save_state(state: Dict[str, Any]) -> None:
    global _MEMORY_STATE
    state["updated_at"] = time.time()
    _MEMORY_STATE = state
    state_file = _resolve_state_file()
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = state_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_file.replace(state_file)
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] failed to save state file {state_file}: {exc}")


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "on", "y"}:
        return True
    if s in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _parse_float(val: Any, default: float, min_val: float = 0.0, max_val: float = 1e12) -> float:
    try:
        v = float(val)
        return max(min_val, min(max_val, v))
    except (TypeError, ValueError):
        return default


def _parse_int(val: Any, default: int, min_val: int = 1, max_val: int = 10_000_000) -> int:
    try:
        s = str(val).strip().lower()
        if s.endswith("k"):
            v = int(float(s[:-1]) * 1000)
        else:
            v = int(float(s))
        return max(min_val, min(max_val, v))
    except (TypeError, ValueError):
        return default


def _split_list(val: Any) -> List[str]:
    if not val:
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).replace(";", ",").replace("\n", ",").replace("|", ",")
    return [x.strip() for x in s.split(",") if x.strip()]


_KNOWN_OPTION_KEYS_RE = re.compile(
    r",(?=\s*(?:allow_gemini|allow_claude|allow_responses|allow_openai_chat|allowed_formats|"
    r"enable_low_cache_ban|min_prompt_tokens|window_size|min_cache_rate|ban_hours|ban_target|"
    r"whitelist_ips|reject_status|ban_message|format_reject_message|unban_nonce)\s*=)"
)


def parse_options(raw_options: Any) -> Dict[str, Any]:
    opts: Dict[str, Any] = {
        "allow_gemini": True,
        "allow_claude": True,
        "allow_responses": True,
        "allow_openai_chat": False,
        "enable_low_cache_ban": True,
        "min_prompt_tokens": DEFAULT_MIN_PROMPT_TOKENS,
        "window_size": DEFAULT_WINDOW_SIZE,
        "min_cache_rate": DEFAULT_MIN_CACHE_RATE,
        "ban_hours": DEFAULT_BAN_HOURS,
        "ban_target": "ip",
        "whitelist_ips": [],
        "reject_status": DEFAULT_REJECT_STATUS,
        "ban_message": "",
        "format_reject_message": "",
        "unban_nonce": "0",
    }

    kv: Dict[str, Any] = {}
    if isinstance(raw_options, dict):
        kv = dict(raw_options)
    elif isinstance(raw_options, str) and raw_options.strip():
        text = raw_options.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed_json = json.loads(text)
                if isinstance(parsed_json, dict):
                    kv = parsed_json
            except Exception:
                pass
        if not kv:
            for item in _KNOWN_OPTION_KEYS_RE.split(text):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    k, v = item.split("=", 1)
                    kv[k.strip()] = v.strip()

    if "allowed_formats" in kv and kv["allowed_formats"]:
        fmt_set = {x.lower() for x in _split_list(kv["allowed_formats"])}
        opts["allow_gemini"] = bool(fmt_set & {"gemini", "v1beta", "google"})
        opts["allow_claude"] = bool(fmt_set & {"claude", "anthropic", "messages"})
        opts["allow_responses"] = bool(fmt_set & {"responses", "response", "codex"})
        opts["allow_openai_chat"] = bool(fmt_set & {"openai", "openai_chat", "chat", "completions"})

    for bool_key in ("allow_gemini", "allow_claude", "allow_responses", "allow_openai_chat", "enable_low_cache_ban"):
        if bool_key in kv:
            opts[bool_key] = _parse_bool(kv[bool_key], opts[bool_key])

    if "min_prompt_tokens" in kv:
        opts["min_prompt_tokens"] = _parse_int(kv["min_prompt_tokens"], DEFAULT_MIN_PROMPT_TOKENS, 1, 10_000_000)
    if "window_size" in kv:
        opts["window_size"] = _parse_int(kv["window_size"], DEFAULT_WINDOW_SIZE, 1, 500)
    if "min_cache_rate" in kv:
        rate_val = _parse_float(kv["min_cache_rate"], DEFAULT_MIN_CACHE_RATE, 0.0, 100.0)
        if 0 < rate_val <= 1.0:
            rate_val *= 100.0
        opts["min_cache_rate"] = rate_val
    if "ban_hours" in kv:
        opts["ban_hours"] = _parse_float(kv["ban_hours"], DEFAULT_BAN_HOURS, 0.01, 87600.0)
    if "ban_target" in kv:
        bt = str(kv["ban_target"]).strip().lower()
        if bt in {"ip", "ip_key", "ip_and_key", "key"}:
            opts["ban_target"] = "ip_key" if bt == "ip_and_key" else bt
    if "whitelist_ips" in kv:
        opts["whitelist_ips"] = _split_list(kv["whitelist_ips"])
    if "reject_status" in kv:
        opts["reject_status"] = _parse_int(kv["reject_status"], DEFAULT_REJECT_STATUS, 400, 599)
    if "ban_message" in kv and kv["ban_message"] is not None:
        opts["ban_message"] = str(kv["ban_message"]).strip()
    if "format_reject_message" in kv and kv["format_reject_message"] is not None:
        opts["format_reject_message"] = str(kv["format_reject_message"]).strip()
    if "unban_nonce" in kv and kv["unban_nonce"] is not None:
        opts["unban_nonce"] = str(kv["unban_nonce"]).strip() or "0"

    return opts


def detect_inbound_format(endpoint: str = "", dialect_id: str = "", request_obj: Any = None, payload: Any = None) -> str:
    """识别客户端入站请求的协议格式：gemini | claude | responses | openai_chat"""
    ep = str(endpoint or "").lower()
    did = str(dialect_id or "").lower()

    if not ep or not did:
        info = _get_request_info()
        if isinstance(info, dict):
            if not ep:
                ep = str(info.get("endpoint") or "").lower()
            if not did:
                did = str(info.get("dialect_id") or "").lower()

    if not ep and request_obj is not None:
        raw_url = getattr(request_obj, "url", None)
        if raw_url is not None:
            ep = str(getattr(raw_url, "path", raw_url) or "").lower()

    if (
        did == "gemini"
        or "/v1beta/" in ep
        or ":generatecontent" in ep
        or ":streamgeneratecontent" in ep
        or ":counttokens" in ep
        or "/v1/models/" in ep
    ):
        return "gemini"
    if did in {"claude", "anthropic"} or "/v1/messages" in ep or ep.endswith("/messages"):
        return "claude"
    if did in {"responses", "openai-responses", "codex"} or "/v1/responses" in ep or ep.endswith("/responses"):
        return "responses"
    if "/v1/chat/completions" in ep or "/chat/completions" in ep or "/v1/completions" in ep:
        return "openai_chat"
    if did == "openai":
        return "openai_chat"

    if isinstance(payload, dict):
        if "contents" in payload and "messages" not in payload:
            return "gemini"
        if "input" in payload and "messages" not in payload:
            return "responses"

    return "openai_chat"


def _allowed_formats_set(opts: Dict[str, Any]) -> Set[str]:
    allowed: Set[str] = set()
    if opts.get("allow_gemini", True):
        allowed.add("gemini")
    if opts.get("allow_claude", True):
        allowed.add("claude")
    if opts.get("allow_responses", True):
        allowed.add("responses")
    if opts.get("allow_openai_chat", False):
        allowed.add("openai_chat")
    return allowed


_FORMAT_LABELS = {
    "gemini": "Gemini 原生 (/v1beta/models)",
    "claude": "Claude 原生 (/v1/messages)",
    "responses": "OpenAI Responses (/v1/responses)",
    "openai_chat": "OpenAI Chat (/v1/chat/completions)",
}


def _mask_key(api_key: str) -> str:
    s = str(api_key or "").strip()
    if not s or s in {"dialect-pending", "admin-jwt", "unknown"}:
        return s or "unknown"
    if len(s) <= 10:
        return s[:3] + "***"
    return f"{s[:6]}...{s[-4:]}"


def _subject_keys(client_ip: str, api_key: str, ban_target: str) -> List[str]:
    ip_str = str(client_ip or "unknown").strip() or "unknown"
    key_str = str(api_key or "unknown").strip() or "unknown"
    if ban_target == "key":
        return [f"key:{key_str}"]
    if ban_target == "ip_key":
        return [f"ip_key:{ip_str}|{key_str}", f"ip:{ip_str}", f"key:{key_str}"]
    return [f"ip:{ip_str}", f"ip_key:{ip_str}|{key_str}", f"key:{key_str}"]


def _primary_subject_key(client_ip: str, api_key: str, ban_target: str) -> str:
    ip_str = str(client_ip or "unknown").strip() or "unknown"
    key_str = str(api_key or "unknown").strip() or "unknown"
    if ban_target == "key":
        return f"key:{key_str}"
    if ban_target == "ip_key":
        return f"ip_key:{ip_str}|{key_str}"
    return f"ip:{ip_str}"


def _format_remaining_time(seconds: float) -> str:
    sec = max(0, int(seconds))
    hours = sec // 3600
    minutes = (sec % 3600) // 60
    if hours > 0:
        return f"{hours}小时{minutes}分钟"
    if minutes > 0:
        return f"{minutes}分钟"
    return f"{sec}秒"


def _sync_unban_nonce(state: Dict[str, Any], opts: Dict[str, Any]) -> None:
    cfg_nonce = str(opts.get("unban_nonce") or "0").strip() or "0"
    applied = state.setdefault("applied_nonces", [])
    if not isinstance(applied, list):
        applied = []
        state["applied_nonces"] = applied
    if cfg_nonce != "0" and cfg_nonce not in applied:
        applied.append(cfg_nonce)
        state["unban_nonce"] = cfg_nonce
        state["bans"] = {}
        state["windows"] = {}
        _save_state(state)
        logger.info(f"[{PLUGIN_NAME}] cleared all bans and windows via unban_nonce={cfg_nonce}")


def _check_active_ban(
    state: Dict[str, Any],
    client_ip: str,
    api_key: str,
    opts: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    whitelist = set(opts.get("whitelist_ips") or [])
    if client_ip and client_ip in whitelist:
        return None

    bans = state.get("bans")
    if not isinstance(bans, dict) or not bans:
        return None

    now = time.time()
    dirty = False
    matched_ban: Optional[Dict[str, Any]] = None

    for sub_key in _subject_keys(client_ip, api_key, opts.get("ban_target", "ip")):
        entry = bans.get(sub_key)
        if not isinstance(entry, dict):
            continue
        exp = float(entry.get("expires_at") or 0)
        if exp <= now:
            bans.pop(sub_key, None)
            dirty = True
            continue
        matched_ban = entry
        break

    if dirty:
        _save_state(state)
    return matched_ban


def _raise_guard_rejection(status_code: int, message: str) -> None:
    """抛出拦截异常，并标记 request_info 防止渠道 Key 被误冷却或触发无效重试。"""
    info = _get_request_info()
    in_handler_loop = False
    if info:
        info["_stream_error_handled"] = True
        info["_used_api_key"] = None
        info["_cache_format_guard_rejected"] = message
        in_handler_loop = bool(info.get("_cache_guard_in_handler"))
    if in_handler_loop:
        raise _GuardImmediateReject(status_code=status_code, detail=message)
    raise HTTPException(status_code=status_code, detail=message)


def check_request_allowed(
    opts: Dict[str, Any],
    client_ip: str = "",
    api_key: str = "",
    endpoint: str = "",
    dialect_id: str = "",
    request_obj: Any = None,
    payload: Any = None,
) -> None:
    """在请求发往上游前校验：1) 是否处于低缓存封禁期；2) 是否符合允许的协议格式。"""
    info = _get_request_info()
    if isinstance(info, dict):
        if not client_ip:
            client_ip = str(info.get("client_ip") or "")
        if not api_key or api_key == "dialect-pending":
            api_key = str(info.get("api_key") or api_key or "")
        if not endpoint:
            endpoint = str(info.get("endpoint") or "")
        if not dialect_id:
            dialect_id = str(info.get("dialect_id") or "")

    state = _load_state()
    _sync_unban_nonce(state, opts)

    # 1. 检查是否已被低缓存封禁
    if opts.get("enable_low_cache_ban", True):
        active_ban = _check_active_ban(state, client_ip, api_key, opts)
        if active_ban is not None:
            rem_str = _format_remaining_time(float(active_ban.get("expires_at") or 0) - time.time())
            rate = float(active_ban.get("cache_rate") or 0.0)
            req_cnt = int(active_ban.get("window_size") or opts.get("window_size") or DEFAULT_WINDOW_SIZE)
            min_tok_k = int((opts.get("min_prompt_tokens") or DEFAULT_MIN_PROMPT_TOKENS) / 1000)
            min_rate = float(opts.get("min_cache_rate") or DEFAULT_MIN_CACHE_RATE)
            target_desc = (
                f"API Key ({_mask_key(api_key)})"
                if str(active_ban.get("subject", "")).startswith("key:")
                else f"客户端 IP ({client_ip or 'unknown'})"
            )
            custom_ban_tpl = str(opts.get("ban_message") or "").strip()
            if custom_ban_tpl:
                try:
                    msg = custom_ban_tpl.format(
                        target=target_desc,
                        ip=client_ip or "unknown",
                        key=_mask_key(api_key),
                        window=req_cnt,
                        min_tokens_k=min_tok_k,
                        rate=f"{rate:.1f}%",
                        min_rate=f"{min_rate:.0f}%",
                        remaining=rem_str,
                    )
                except Exception:
                    msg = custom_ban_tpl
            else:
                msg = (
                    f"【低缓存自动封禁提醒】{target_desc} 因连续 {req_cnt} 次大上下文请求 (>={min_tok_k}k tokens) "
                    f"平均缓存命中率过低（实际 {rate:.1f}% < 要求 {min_rate:.0f}%），已被系统自动封禁 "
                    f"（剩余解封时间：{rem_str}）。请检查客户端/酒馆预设是否含动态时间戳、每轮乱序注入世界书或破坏了固定前缀缓存！"
                )
            logger.warning(f"[{PLUGIN_NAME}] blocked banned request: ip={client_ip} key={_mask_key(api_key)} rate={rate:.1f}%")
            _raise_guard_rejection(int(opts.get("reject_status") or DEFAULT_REJECT_STATUS), msg)

    # 2. 检查请求入站协议格式是否在白名单中
    fmt = detect_inbound_format(endpoint=endpoint, dialect_id=dialect_id, request_obj=request_obj, payload=payload)
    allowed_set = _allowed_formats_set(opts)
    if fmt not in allowed_set:
        allowed_labels = " / ".join(_FORMAT_LABELS.get(f, f) for f in ("gemini", "claude", "responses", "openai_chat") if f in allowed_set) or "无"
        cur_label = _FORMAT_LABELS.get(fmt, fmt)
        custom_fmt_tpl = str(opts.get("format_reject_message") or "").strip()
        if custom_fmt_tpl:
            try:
                msg = custom_fmt_tpl.format(
                    allowed=allowed_labels,
                    current=cur_label,
                    format=fmt,
                    endpoint=endpoint,
                )
            except Exception:
                msg = custom_fmt_tpl
        else:
            msg = (
                f"【调用格式限制提醒】当前渠道/Key 仅允许使用 [{allowed_labels}] 格式调用，"
                f"禁止使用当前请求格式（{cur_label}）。请在客户端中切换为受支持的接口格式后再试！"
            )
        logger.warning(f"[{PLUGIN_NAME}] rejected disallowed format={fmt} (endpoint={endpoint!r}, allowed={sorted(allowed_set)})")
        _raise_guard_rejection(int(opts.get("reject_status") or DEFAULT_REJECT_STATUS), msg)


def extract_usage_from_obj(obj: Any) -> Optional[Tuple[int, int]]:
    """从响应 JSON / SSE 事件对象中提取 (prompt_tokens, cached_tokens)。"""
    if not isinstance(obj, dict):
        return None

    # 1. Gemini 原生 usageMetadata
    usage_meta = obj.get("usageMetadata")
    if isinstance(usage_meta, dict):
        prompt = int(usage_meta.get("promptTokenCount") or 0)
        cached = int(usage_meta.get("cachedContentTokenCount") or 0)
        if prompt > 0:
            return prompt, cached

    # 2. OpenAI Responses 嵌套 response.usage
    resp_inner = obj.get("response")
    if isinstance(resp_inner, dict) and isinstance(resp_inner.get("usage"), dict):
        u = resp_inner["usage"]
        prompt = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        details = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
        cached = int((details.get("cached_tokens") if isinstance(details, dict) else 0) or u.get("cached_tokens") or 0)
        if prompt > 0:
            return prompt, cached

    # 3. Claude message_start 嵌套 message.usage
    msg_inner = obj.get("message")
    if isinstance(msg_inner, dict) and isinstance(msg_inner.get("usage"), dict):
        u = msg_inner["usage"]
        raw_in = int(u.get("input_tokens") or 0)
        cache_read = int(u.get("cache_read_input_tokens") or 0)
        cache_create = int(u.get("cache_creation_input_tokens") or 0)
        total_prompt = raw_in + cache_read + cache_create
        if total_prompt > 0:
            return total_prompt, cache_read

    # 4. 顶层 usage (OpenAI Chat / Claude 非流式或 message_delta / DeepSeek)
    usage = obj.get("usage")
    if isinstance(usage, dict):
        if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
            cache_read = int(usage.get("cache_read_input_tokens") or 0)
            cache_create = int(usage.get("cache_creation_input_tokens") or 0)
            if "input_tokens" in usage and usage.get("input_tokens") is not None:
                total_prompt = int(usage.get("input_tokens") or 0) + cache_read + cache_create
            else:
                raw_prompt = int(usage.get("prompt_tokens") or 0)
                total_prompt = raw_prompt if raw_prompt >= (cache_read + cache_create) else (raw_prompt + cache_read + cache_create)
            if total_prompt > 0:
                return total_prompt, cache_read

        prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = int(
            (details.get("cached_tokens") if isinstance(details, dict) else 0)
            or usage.get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        if prompt > 0:
            return prompt, cached

    return None


def record_request_usage(
    prompt_tokens: int,
    cached_tokens: int,
    opts: Dict[str, Any],
    client_ip: str = "",
    api_key: str = "",
) -> Optional[Dict[str, Any]]:
    """记录单次完成请求的缓存命中情况；若触发封禁则返回封禁详情字典。"""
    if not opts.get("enable_low_cache_ban", True):
        return None

    min_prompt = int(opts.get("min_prompt_tokens") or DEFAULT_MIN_PROMPT_TOKENS)
    if prompt_tokens < min_prompt:
        return None

    whitelist = set(opts.get("whitelist_ips") or [])
    if client_ip and client_ip in whitelist:
        return None

    state = _load_state()
    _sync_unban_nonce(state, opts)

    subject = _primary_subject_key(client_ip, api_key, opts.get("ban_target", "ip"))
    windows = state.setdefault("windows", {})
    history: List[Dict[str, Any]] = windows.get(subject)
    if not isinstance(history, list):
        history = []

    window_size = int(opts.get("window_size") or DEFAULT_WINDOW_SIZE)
    cached_clamped = max(0, min(int(cached_tokens), int(prompt_tokens)))
    now = time.time()

    history.append({
        "ts": now,
        "prompt_tokens": int(prompt_tokens),
        "cached_tokens": cached_clamped,
    })
    if len(history) > window_size:
        history = history[-window_size:]
    windows[subject] = history

    ban_entry: Optional[Dict[str, Any]] = None
    if len(history) >= window_size:
        total_prompt = sum(int(x.get("prompt_tokens") or 0) for x in history)
        total_cached = sum(int(x.get("cached_tokens") or 0) for x in history)
        cache_rate = (total_cached / total_prompt * 100.0) if total_prompt > 0 else 0.0
        min_rate = float(opts.get("min_cache_rate") or DEFAULT_MIN_CACHE_RATE)

        if cache_rate < min_rate:
            ban_hours = float(opts.get("ban_hours") or DEFAULT_BAN_HOURS)
            expires_at = now + ban_hours * 3600.0
            ban_entry = {
                "subject": subject,
                "client_ip": client_ip or "unknown",
                "api_key_masked": _mask_key(api_key),
                "banned_at": now,
                "expires_at": expires_at,
                "ban_hours": ban_hours,
                "window_size": window_size,
                "total_prompt_tokens": total_prompt,
                "total_cached_tokens": total_cached,
                "cache_rate": round(cache_rate, 2),
                "min_cache_rate": min_rate,
            }
            state.setdefault("bans", {})[subject] = ban_entry
            # 封禁后清空该主体的滑动窗口，解封后重新计数
            windows.pop(subject, None)
            logger.warning(
                f"[{PLUGIN_NAME}] AUTO-BANNED {subject} for {ban_hours}h: "
                f"window={window_size} requests, cache_rate={cache_rate:.1f}% < {min_rate:.1f}% "
                f"(cached={total_cached}/{total_prompt})"
            )

    _save_state(state)
    return ban_entry


def _observe_chunk_and_maybe_record(
    chunk: Any,
    is_stream: bool,
    opts: Dict[str, Any],
    scope_tag: str = "default",
) -> None:
    """从流式或非流式响应块中采集 usage，并在每笔请求完成时按 scope_tag 写入一次滑动窗口。"""
    info = _get_request_info() or None

    if isinstance(info, dict):
        recorded_scopes = info.setdefault("_cache_guard_recorded_scopes", set())
        if scope_tag in recorded_scopes:
            return

    prompt_tok = 0
    cached_tok = 0
    is_final = not is_stream

    if isinstance(chunk, dict):
        if "error" in chunk:
            return
        extracted = extract_usage_from_obj(chunk)
        if extracted:
            prompt_tok, cached_tok = extracted
    elif isinstance(chunk, str):
        stripped_chunk = chunk.strip()
        # 1) 非流式或整包多行 JSON 字符串（如 Gemini :generateContent / OpenAI /v1/responses 透传非流式）
        if stripped_chunk.startswith("{") and stripped_chunk.endswith("}") and not stripped_chunk.startswith("data:"):
            try:
                whole_obj = json.loads(stripped_chunk)
                if isinstance(whole_obj, dict):
                    if "error" in whole_obj:
                        return
                    extracted = extract_usage_from_obj(whole_obj)
                    if extracted:
                        prompt_tok, cached_tok = extracted
                    is_final = True
            except Exception:
                pass

        # 2) 流式 SSE 按行解析（含跨网络块 _line_buf 拼接缓冲）
        if prompt_tok == 0 and (is_stream or "data:" in chunk):
            text_to_scan = chunk
            if isinstance(info, dict) and is_stream:
                buf_map = info.setdefault("_cache_guard_line_bufs", {})
                prev_buf = buf_map.get(scope_tag, "")
                text_to_scan = prev_buf + chunk
                if not text_to_scan.endswith("\n"):
                    parts = text_to_scan.split("\n")
                    buf_map[scope_tag] = parts.pop()
                    lines_iter = parts
                else:
                    buf_map[scope_tag] = ""
                    lines_iter = text_to_scan.splitlines()
            else:
                lines_iter = text_to_scan.splitlines()

            for raw_line in lines_iter:
                line = raw_line.strip()
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    is_final = True
                    continue
                if not (line.startswith("{") and line.endswith("}")):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                extracted = extract_usage_from_obj(obj)
                if extracted:
                    p, c = extracted
                    if p > prompt_tok:
                        prompt_tok = p
                    if c > cached_tok:
                        cached_tok = c
                if isinstance(obj, dict):
                    evt_type = obj.get("type")
                    if evt_type in {"message_stop", "response.completed"}:
                        is_final = True
                    # OpenAI SSE 中独立 usage 块在 finish_reason 之后、[DONE] 之前到达
                    if isinstance(obj.get("usage"), dict) and evt_type != "message_start":
                        is_final = True
                    cands = obj.get("candidates")
                    if isinstance(cands, list) and cands and isinstance(cands[0], dict) and cands[0].get("finishReason"):
                        is_final = True

    if isinstance(info, dict):
        p_key = f"_cache_guard_prompt_{scope_tag}"
        c_key = f"_cache_guard_cached_{scope_tag}"
        if prompt_tok > int(info.get(p_key) or 0):
            info[p_key] = prompt_tok
        if cached_tok > int(info.get(c_key) or 0):
            info[c_key] = cached_tok

        final_prompt = int(info.get(p_key) or (info.get("prompt_tokens") if is_final else 0) or 0)
        final_cached = int(info.get(c_key) or (info.get("cached_tokens") if is_final else 0) or 0)
        if is_final and final_prompt >= int(opts.get("min_prompt_tokens") or DEFAULT_MIN_PROMPT_TOKENS):
            info.setdefault("_cache_guard_recorded_scopes", set()).add(scope_tag)
            record_request_usage(
                prompt_tokens=final_prompt,
                cached_tokens=final_cached,
                opts=opts,
                client_ip=str(info.get("client_ip") or ""),
                api_key=str(info.get("api_key") or ""),
            )
    elif is_final and prompt_tok >= int(opts.get("min_prompt_tokens") or DEFAULT_MIN_PROMPT_TOKENS):
        record_request_usage(prompt_tokens=prompt_tok, cached_tokens=cached_tok, opts=opts)


# ==================== 各阶段拦截器回调 ====================

async def cache_format_guard_inbound_interceptor(
    request_data: Any,
    request: Any,
    api_key_info: Dict[str, Any],
    enabled_plugins: Optional[List[Any]],
) -> Any:
    """Key 级入站拦截器（当插件勾选在 Key 插件配置中时生效）"""
    raw_opts = parse_enabled_plugins(enabled_plugins).get(PLUGIN_NAME)
    opts = parse_options(raw_opts)
    api_key = str((api_key_info or {}).get("api_key") or "")
    check_request_allowed(opts, api_key=api_key, request_obj=request)
    return request_data


async def cache_format_guard_channel_inbound_interceptor(
    request_data: Any,
    request: Any,
    provider: Dict[str, Any],
    api_key_info: Dict[str, Any],
    enabled_plugins: Optional[List[Any]],
) -> Any:
    """渠道级入站拦截器"""
    raw_opts = get_plugin_options(PLUGIN_NAME, provider) or parse_enabled_plugins(enabled_plugins).get(PLUGIN_NAME)
    opts = parse_options(raw_opts)
    api_key = str((api_key_info or {}).get("api_key") or "")
    check_request_allowed(opts, api_key=api_key, request_obj=request)
    return request_data


async def cache_format_guard_request_interceptor(
    request: Any,
    engine: str,
    provider: Dict[str, Any],
    api_key: Optional[str],
    url: str,
    headers: Dict[str, Any],
    payload: Dict[str, Any],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """渠道级请求拦截器（同时覆盖普通请求与原生方言透传请求）"""
    raw_opts = get_plugin_options(PLUGIN_NAME, provider)
    opts = parse_options(raw_opts)
    check_request_allowed(opts, request_obj=request, payload=payload)
    return url, headers, payload


async def cache_format_guard_response_interceptor(
    response_chunk: Any,
    engine: str,
    model: str,
    is_stream: bool,
) -> Any:
    """响应拦截器：采集流式/非流式 usage 并更新低缓存滑动窗口"""
    raw_opts = get_current_plugin_options(PLUGIN_NAME)
    opts = parse_options(raw_opts)
    _observe_chunk_and_maybe_record(response_chunk, is_stream=is_stream, opts=opts, scope_tag="channel")
    return response_chunk


async def cache_format_guard_channel_outbound_interceptor(
    response_chunk: Any,
    engine: str,
    model: str,
    provider: Dict[str, Any],
    is_stream: bool,
    enabled_plugins: Optional[List[Any]] = None,
) -> Any:
    """渠道出站拦截器：双保险采集 usage"""
    raw_opts = get_plugin_options(PLUGIN_NAME, provider) or parse_enabled_plugins(enabled_plugins).get(PLUGIN_NAME)
    opts = parse_options(raw_opts)
    prov_name = str((provider or {}).get("provider") or "channel")
    _observe_chunk_and_maybe_record(response_chunk, is_stream=is_stream, opts=opts, scope_tag=f"channel:{prov_name}")
    return response_chunk


async def cache_format_guard_key_outbound_interceptor(
    response_chunk: Any,
    engine: str,
    model: str,
    api_key_info: Dict[str, Any],
    is_stream: bool,
    enabled_plugins: Optional[List[Any]] = None,
) -> Any:
    """Key 出站拦截器：当插件挂在 Key 上时采集 usage"""
    raw_opts = parse_enabled_plugins(enabled_plugins).get(PLUGIN_NAME)
    opts = parse_options(raw_opts)
    _observe_chunk_and_maybe_record(response_chunk, is_stream=is_stream, opts=opts, scope_tag="key")
    return response_chunk


def _install_http_exception_passthrough() -> None:
    """确保渠道级 channel_inbound / request_interceptor 抛出的拦截异常能直接中断请求并返回给客户端（无需改动核心文件）。"""
    global _ORIG_APPLY_REQUEST_INTERCEPTORS, _ORIG_APPLY_CHANNEL_INBOUND_INTERCEPTORS, _ORIG_HANDLER_REQUEST_MODEL
    if _ORIG_APPLY_REQUEST_INTERCEPTORS is None:
        _ORIG_APPLY_REQUEST_INTERCEPTORS = InterceptorRegistry.apply_request_interceptors

        async def _wrapped_apply_request_interceptors(
            self,
            request: Any,
            engine: str,
            provider: Dict[str, Any],
            api_key: Optional[str],
            url: str,
            headers: Dict[str, Any],
            payload: Dict[str, Any],
            enabled_plugins: Optional[List[str]] = None,
        ):
            interceptors = self.get_request_interceptors(enabled_only=True)
            enabled_plugin_names = None
            if enabled_plugins is not None:
                enabled_plugin_names = set(parse_enabled_plugins(enabled_plugins).keys())

            for interceptor in interceptors:
                if interceptor.plugin_name:
                    if not enabled_plugin_names or interceptor.plugin_name not in enabled_plugin_names:
                        continue
                try:
                    result = await interceptor.callback(request, engine, provider, api_key, url, headers, payload)
                    if result is not None:
                        if isinstance(result, tuple) and len(result) == 3:
                            url, headers, payload = result
                        else:
                            logger.warning(
                                f"Request interceptor '{interceptor.id}' returned invalid result, expected (url, headers, payload)"
                            )
                except (HTTPException, _GuardImmediateReject):
                    raise
                except Exception as e:
                    logger.error(f"Request interceptor '{interceptor.id}' error: {e}")

            return url, headers, payload

        InterceptorRegistry.apply_request_interceptors = _wrapped_apply_request_interceptors

    if _ORIG_HANDLER_REQUEST_MODEL is None:
        try:
            from core.handler import ModelRequestHandler
            _ORIG_HANDLER_REQUEST_MODEL = ModelRequestHandler.request_model

            async def _wrapped_request_model(self, *args, **kwargs):
                info = _get_request_info()
                if isinstance(info, dict):
                    info["_cache_guard_in_handler"] = True
                    dialect_id = kwargs.get("dialect_id")
                    if dialect_id and not info.get("dialect_id"):
                        info["dialect_id"] = dialect_id
                try:
                    return await _ORIG_HANDLER_REQUEST_MODEL(self, *args, **kwargs)
                except _GuardImmediateReject as exc:
                    raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None

            ModelRequestHandler.request_model = _wrapped_request_model
        except Exception:
            pass


def _uninstall_http_exception_passthrough() -> None:
    global _ORIG_APPLY_REQUEST_INTERCEPTORS, _ORIG_HANDLER_REQUEST_MODEL
    if _ORIG_APPLY_REQUEST_INTERCEPTORS is not None:
        InterceptorRegistry.apply_request_interceptors = _ORIG_APPLY_REQUEST_INTERCEPTORS
        _ORIG_APPLY_REQUEST_INTERCEPTORS = None
    if _ORIG_HANDLER_REQUEST_MODEL is not None:
        try:
            from core.handler import ModelRequestHandler
            ModelRequestHandler.request_model = _ORIG_HANDLER_REQUEST_MODEL
        except Exception:
            pass
        _ORIG_HANDLER_REQUEST_MODEL = None


def setup(manager=None):
    _install_http_exception_passthrough()
    common_meta = {
        "description": PLUGIN_INFO["description"],
        "params_hint": PLUGIN_INFO["metadata"]["params_hint"],
        "params_schema": PARAMS_SCHEMA,
    }
    register_inbound_interceptor(
        f"{PLUGIN_NAME}_inbound",
        cache_format_guard_inbound_interceptor,
        priority=15,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "inbound_interceptors"},
        overwrite=True,
    )
    register_channel_inbound_interceptor(
        f"{PLUGIN_NAME}_channel_inbound",
        cache_format_guard_channel_inbound_interceptor,
        priority=15,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "channel_inbound_interceptors"},
        overwrite=True,
    )
    register_request_interceptor(
        f"{PLUGIN_NAME}_request",
        cache_format_guard_request_interceptor,
        priority=15,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "request_interceptors"},
        overwrite=True,
    )
    register_response_interceptor(
        f"{PLUGIN_NAME}_response",
        cache_format_guard_response_interceptor,
        priority=85,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "response_interceptors"},
        overwrite=True,
    )
    register_channel_outbound_interceptor(
        f"{PLUGIN_NAME}_channel_outbound",
        cache_format_guard_channel_outbound_interceptor,
        priority=85,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "channel_outbound_interceptors"},
        overwrite=True,
    )
    register_key_outbound_interceptor(
        f"{PLUGIN_NAME}_key_outbound",
        cache_format_guard_key_outbound_interceptor,
        priority=85,
        plugin_name=PLUGIN_NAME,
        metadata={**common_meta, "stage": "key_outbound_interceptors"},
        overwrite=True,
    )
    logger.info(f"[{PLUGIN_NAME}] v{PLUGIN_INFO['version']} initialized (default: >=100k tokens, window=8, min_cache=60%, ban=24h)")


def teardown(manager=None):
    unregister_inbound_interceptor(f"{PLUGIN_NAME}_inbound")
    unregister_channel_inbound_interceptor(f"{PLUGIN_NAME}_channel_inbound")
    unregister_request_interceptor(f"{PLUGIN_NAME}_request")
    unregister_response_interceptor(f"{PLUGIN_NAME}_response")
    unregister_channel_outbound_interceptor(f"{PLUGIN_NAME}_channel_outbound")
    unregister_key_outbound_interceptor(f"{PLUGIN_NAME}_key_outbound")
    _uninstall_http_exception_passthrough()
