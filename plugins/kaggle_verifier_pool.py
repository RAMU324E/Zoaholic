"""Kaggle Verifier Pool Plugin (v2.0 - 490+ Account Pool Edition)

专为 Kaggle ModelProxy (`https://mp-staging.kaggle.net/models`) 打造的成熟号池插件（可直接单文件分享给朋友）：

核心特性：
1. **多格式号源通吃（支持 490+ 混合号池）**：
   - 支持 `KGAT_<32hex>` Bearer 令牌（如 `kgat_bearer_tokens` / `kgat_keys`）；
   - 支持传统 `kaggle.json` 账号（`{"username": "...", "key": "..."}` 或 `username:key` 行格式，自动走 HTTP Basic Auth 并携带 `ownerSlug` 跑通 `BenchmarkTasks` 签发 12h Token）；
   - 号源可放在 `/home/data/kaggle_keys.json`（可通过环境变量 `KAGGLE_KEYS_FILE` 覆盖），也可直接粘贴在渠道 API Keys 框中。
2. **用 1 备 1（Active + Standby）+ 12 小时生命周期管理**：
   - 始终仅维护 1 张主力 `active` + 1 张热备 `standby` 的 12 小时 `kaggleweb:...` 临时 Token，绝不一上来把几百张卡全激活浪费 12h 寿命；
   - 距 12h 到期不足 30 分钟时，若当前母卡余额充足则同卡无缝续签 12h；若余额不足则自动提升 `standby` 为 `active` 并后台补签新 `standby`。
3. **精确额度解析 + 官方 `refillTime` 智能冷却 + 失效隔离**：
   - 完整解析 Kaggle `/api/v1/models/proxy/quota` 返回的 `daily`（$10/日）与 `monthly`（$100/月）数组及 `refillTime`（ISO 刷新时间）；
   - 当某张母卡余额低于阈值或请求返回 403/429 时，0 秒切换 `standby`，并将旧母卡按官方 `refillTime`（无则默认 6 小时）放入冷却池，到期自动解封回池；
   - 当母卡认证返回 401/403 永久无权限时，自动记入 `invalid_keys` 隔离，避免反复重试死卡。
4. **号池容量与 Token 直观可见**：
   - 自动将当前 `active` / `standby` 的 `kaggleweb:...` Token 与号池统计同步到渠道 API Keys 列表；
   - 点击渠道“余额查询”即可在行内看到 **`池 490 (可用488/冷却2) · 主#490 $10.00 715m`** 及一键复制 `active` / `standby` Token 按钮。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx

from core.log_config import logger
from core.plugins import (
    get_current_plugin_options,
    get_plugin_options,
    register_balance_enricher,
    register_request_interceptor,
    register_response_interceptor,
    unregister_balance_enricher,
    unregister_request_interceptor,
    unregister_response_interceptor,
)

PLUGIN_NAME = "kaggle_verifier_pool"
_REQ_ID = "kaggle_verifier_pool_request"
_RESP_ID = "kaggle_verifier_pool_response"
_BAL_ID = "kaggle_verifier_pool_balance"

DEFAULT_KEYS_FILE = os.environ.get("KAGGLE_KEYS_FILE", "/home/data/kaggle_keys.json")
DEFAULT_STATE_FILE = os.environ.get("KAGGLE_STATE_FILE", "/home/data/kaggle_verifier_state.json")

TOKEN_TTL_SECONDS = int(11.5 * 3600)   # 11.5h 保守有效期（官方 12h）
RENEW_AHEAD_SECONDS = 30 * 60          # 距到期 <30 分钟触发续签
DEFAULT_COOLDOWN_SECONDS = 6 * 3600    # 无官方 refillTime 时默认冷却 6 小时
TRANSIENT_FAILURE_COOLDOWN_SECONDS = 15 * 60  # 瞬时超时/5xx 误踢仅短冷却 15 分钟

PARAMS_SCHEMA = [
    {
        "key": "pin_key",
        "label": "手动指定母卡 (留空=自动)",
        "type": "text",
        "default": "",
        "placeholder": "填序号(1~490)、用户名 或 KGAT_ 前后缀",
        "hint": "留空则按用1备1自动轮换；填入序号(如 490)、用户名或 KGAT 前缀可强制锁定该母卡",
        "serialize": "key_value",
    },
    {
        "key": "pick_order",
        "label": "自动挑卡顺序 (多人共用默认随机防撞)",
        "type": "select",
        "default": "random",
        "options": [
            {"value": "random", "label": "随机洗牌 (多人零配置防撞推荐)"},
            {"value": "reverse", "label": "倒序 (N → 1)"},
            {"value": "forward", "label": "正序 (1 → N)"},
        ],
        "serialize": "key_value",
    },
    {
        "key": "max_tokens_cap",
        "label": "max_tokens 安全封顶",
        "type": "number",
        "min": 512,
        "max": 65536,
        "default": 65536,
        "hint": "Kaggle 网关实测支持 65536；若单卡余额较低时遇预冻结 403 可调低为 16384 或 8192",
        "serialize": "key_value",
    },
    {
        "key": "min_quota",
        "label": "母卡最低可用余额 ($)",
        "type": "number",
        "min": 0.2,
        "max": 9.5,
        "default": 1.5,
        "hint": "低于该美金额度的母卡自动进入冷却并跳过，签发下一把",
        "serialize": "key_value",
    },
    {
        "key": "active_slots",
        "label": "同时活跃主卡数 (多并发轮询)",
        "type": "number",
        "min": 1,
        "max": 8,
        "default": 1,
        "hint": "高并发场景可设为 3~4，并发请求轮询分发到多张活跃卡，降低单卡预扣冲突与排队超时",
        "serialize": "key_value",
    },
    {
        "key": "rotate_nonce",
        "label": "强制换卡触发号",
        "type": "text",
        "default": "0",
        "placeholder": "随便改个数字并保存即可立即切到热备卡",
        "hint": "修改此值后下一次请求或查余额会立即将热备卡扶正并后台补签",
        "serialize": "key_value",
    },
]

PLUGIN_INFO = {
    "name": PLUGIN_NAME,
    "version": "2.0.0",
    "description": "Kaggle 裁判号池 v2.0 (支持 490+ KGAT/kaggle.json 混合号池)：用1备1自动签发 12h kaggleweb Token、官方 refillTime 智能冷却、0 秒热备切换、池容量/Token 面板直看",
    "author": "Zoaholic Team",
    "dependencies": [],
    "metadata": {
        "display_name": "Kaggle 裁判号池 v2.0 (用1备1 · 智能冷却)",
        "category": "interceptors",
        "tags": ["kaggle", "auth", "pool", "token", "gemini", "claude", "openai"],
        "params_hint": "支持 KGAT_ 与 legacy kaggle.json 混合号池；点余额查询可看池子总数/可用/冷却及主备 Token",
        "params_schema": PARAMS_SCHEMA,
    },
}

EXTENSIONS = [
    f"interceptors:{_REQ_ID}",
    f"interceptors:{_RESP_ID}",
    f"balance_enrichers:{_BAL_ID}",
]

_state_lock = asyncio.Lock()
_bg_mint_task: Optional[asyncio.Task] = None
_cached_state: Optional[Dict[str, Any]] = None
_last_proxy: Dict[str, Any] = {"url": None, "require": False}
_rr_counter: int = 0
_slot_consecutive_failures: Dict[str, int] = {}


def _refresh_proxy_state(provider: Optional[Dict[str, Any]]) -> None:
    if not isinstance(provider, dict):
        return
    try:
        from core.utils import is_warp_only_provider, resolve_provider_proxy
        if is_warp_only_provider(provider):
            proxy_url = resolve_provider_proxy(provider)
            _last_proxy.update(url=proxy_url, require=True)
            st = _cached_state
            if isinstance(st, dict) and st.get("proxy_config") != {"url": proxy_url, "require": True}:
                st["proxy_config"] = {"url": proxy_url, "require": True}
                _save_state(st)
        elif isinstance(provider.get("preferences"), dict) and "enabled_plugins" in provider["preferences"]:
            _last_proxy.update(url=None, require=False)
            st = _cached_state
            if isinstance(st, dict) and st.get("proxy_config"):
                st["proxy_config"] = {"url": None, "require": False}
                _save_state(st)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] proxy resolve failed: {exc}")


def _resolve_effective_proxy(provider: Optional[Dict[str, Any]]) -> Tuple[Optional[str], bool]:
    if not isinstance(provider, dict):
        try:
            from core.middleware import request_info
            info_prov = (request_info.get() or {}).get("provider")
            if isinstance(info_prov, dict):
                provider = info_prov
        except Exception:
            pass
    try:
        if isinstance(provider, dict):
            from core.utils import is_warp_only_provider, resolve_provider_proxy
            if is_warp_only_provider(provider):
                return resolve_provider_proxy(provider), True
    except ImportError:
        pass
    if _last_proxy.get("require") and _last_proxy.get("url"):
        return str(_last_proxy["url"]), True
    if isinstance(_cached_state, dict):
        pc = _cached_state.get("proxy_config")
        if isinstance(pc, dict) and pc.get("require") and pc.get("url"):
            _last_proxy.update(url=pc["url"], require=True)
            return str(pc["url"]), True
    else:
        try:
            p = Path(DEFAULT_STATE_FILE)
            if p.is_file():
                pc = (json.loads(p.read_text(encoding="utf-8")) or {}).get("proxy_config")
                if isinstance(pc, dict) and pc.get("require") and pc.get("url"):
                    _last_proxy.update(url=pc["url"], require=True)
                    return str(pc["url"]), True
        except Exception:
            pass
    return None, False


def _proxy_ctx(provider: Optional[Dict[str, Any]]):
    url, require = _resolve_effective_proxy(provider)
    if require:
        from core.http import proxy_context
        return proxy_context(url, require_proxy=True)
    return nullcontext()


def _make_pool_client(provider: Optional[Dict[str, Any]], timeout: float = 15.0) -> httpx.AsyncClient:
    """Create httpx.AsyncClient with proxy transport explicitly bound when warp_only is active."""
    url, require = _resolve_effective_proxy(provider)
    kwargs: Dict[str, Any] = {"timeout": timeout}
    if require:
        if not url:
            raise httpx.ProxyError(f"[{PLUGIN_NAME}] warp_only required but proxy URL missing; direct connection blocked")
        from core.utils import get_proxy
        kwargs = get_proxy(url, kwargs)
    return httpx.AsyncClient(**kwargs)


async def _verify_token_on_gateway(client: httpx.AsyncClient, verifier_token: str) -> Tuple[bool, str]:
    """Verify minted kaggleweb token works from current exit IP before admitting to active/standby."""
    try:
        resp = await client.post(
            "https://mp-staging.kaggle.net/models/genai/v1/models/gemini-4-hydrogen:generateContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": verifier_token},
            json={"contents": [{"role": "user", "parts": [{"text": "ping"}]}], "generationConfig": {"maxOutputTokens": 1}},
        )
        if resp.status_code == 200:
            return True, "ok"
        txt = resp.text[:300]
        if resp.status_code in (401, 403) and "ip address" in txt.lower():
            return False, f"ip_mismatch({resp.status_code}): {txt}"
        if resp.status_code in (401, 403):
            return False, f"auth_rejected({resp.status_code}): {txt}"
        return True, f"non_auth_status({resp.status_code})"
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] gateway ping inconclusive ({type(exc).__name__}: {exc}); keeping token")
        return True, "ping_network_err"


def parse_options(raw_options: Any) -> Dict[str, Any]:
    cfg = {
        "pin_key": "",
        "pick_order": "random",
        "max_tokens_cap": 65536,
        "min_quota": 1.5,
        "active_slots": 1,
        "rotate_nonce": "0",
    }
    if isinstance(raw_options, dict):
        for k in cfg:
            if k in raw_options and raw_options[k] is not None:
                cfg[k] = raw_options[k]
    elif isinstance(raw_options, str) and raw_options.strip():
        for part in raw_options.split(","):
            part = part.strip()
            if "=" in part:
                k, v = part.split("=", 1)
                k, v = k.strip(), v.strip()
                if k in cfg:
                    cfg[k] = v
    try:
        cfg["max_tokens_cap"] = max(256, int(float(cfg["max_tokens_cap"])))
    except Exception:
        cfg["max_tokens_cap"] = 65536
    try:
        cfg["min_quota"] = max(0.1, float(cfg["min_quota"]))
    except Exception:
        cfg["min_quota"] = 1.5
    try:
        cfg["active_slots"] = max(1, min(8, int(float(cfg["active_slots"]))))
    except Exception:
        cfg["active_slots"] = 1
    cfg["pin_key"] = str(cfg.get("pin_key") or "").strip()
    po = str(cfg.get("pick_order") or "random").strip().lower()
    cfg["pick_order"] = po if po in ("random", "reverse", "forward") else "random"
    cfg["rotate_nonce"] = str(cfg.get("rotate_nonce") or "0").strip()
    return cfg


# ==================== 多格式母卡归一化 ====================
# 统一内部凭证格式：
# - KGAT Bearer:  "KGAT_<hex>"
# - Basic 账号:   "KAGGLE_BASIC:<username>:<key>"

def _normalize_cred_entry(entry: Any) -> Optional[str]:
    if isinstance(entry, str):
        s = entry.strip().lstrip("!")
        if not s:
            return None
        if s.startswith("KGAT_"):
            return s
        if s.startswith("KAGGLE_BASIC:"):
            parts = s.split(":", 2)
            if len(parts) == 3 and parts[1] and parts[2]:
                return f"KAGGLE_BASIC:{parts[1].strip()}:{parts[2].strip()}"
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                return _normalize_cred_entry(obj)
            except Exception:
                return None
        if ":" in s and not s.startswith("kaggleweb:") and not s.startswith("http"):
            u, k = s.split(":", 1)
            u, k = u.strip(), k.strip()
            if u and len(k) >= 16 and " " not in u and " " not in k:
                return f"KAGGLE_BASIC:{u}:{k}"
        return None
    if isinstance(entry, dict):
        tok = entry.get("token") or entry.get("kgat")
        if isinstance(tok, str) and tok.strip().startswith("KGAT_"):
            return tok.strip()
        kj = entry.get("kaggle_json") if isinstance(entry.get("kaggle_json"), dict) else entry
        u = str(kj.get("username") or entry.get("username") or "").strip()
        k = str(kj.get("key") or entry.get("key") or "").strip()
        if k.startswith("KGAT_"):
            return k
        if u and k:
            return f"KAGGLE_BASIC:{u}:{k}"
    return None


def _cred_auth_header(cred: str) -> str:
    if cred.startswith("KAGGLE_BASIC:"):
        _, u, k = cred.split(":", 2)
        b64 = base64.b64encode(f"{u}:{k}".encode("utf-8")).decode("ascii")
        return f"Basic {b64}"
    return f"Bearer {cred}"


def _cred_owner_slug(cred: str) -> Optional[str]:
    if cred.startswith("KAGGLE_BASIC:"):
        parts = cred.split(":", 2)
        return parts[1] if len(parts) >= 2 else None
    return None


def _cred_masked(cred: str) -> str:
    if cred.startswith("KAGGLE_BASIC:"):
        _, u, k = cred.split(":", 2)
        tail = k[-4:] if len(k) >= 4 else k
        return f"json:{u}(..{tail})"
    if len(cred) > 16:
        return f"{cred[:11]}...{cred[-4:]}"
    return cred


def _cred_short_tail(cred: str) -> str:
    if cred.startswith("KAGGLE_BASIC:"):
        _, u, _ = cred.split(":", 2)
        return u[:10]
    return f"..{cred[-4:]}" if len(cred) >= 4 else cred


def _load_keys_source(provider: Optional[Dict[str, Any]] = None) -> Tuple[List[str], List[str]]:
    """Return (mother_creds, seed_verifier_tokens) from provider config + DEFAULT_KEYS_FILE."""
    creds: List[str] = []
    seen: set[str] = set()
    seed_tokens: List[str] = []

    def add_cred(item: Any) -> None:
        norm = _normalize_cred_entry(item)
        if norm and norm not in seen:
            seen.add(norm)
            creds.append(norm)

    if isinstance(provider, dict):
        api_val = provider.get("api") or provider.get("api_keys")
        raw_list = api_val if isinstance(api_val, list) else ([api_val] if isinstance(api_val, str) else [])
        for item in raw_list:
            if isinstance(item, dict) and len(item) == 1:
                k_only = str(next(iter(item.keys()))).strip().lstrip("!")
                if k_only.startswith("kaggleweb:"):
                    continue
                add_cred(k_only)
                continue
            for line in str(item or "").replace(",", "\n").splitlines():
                s = line.strip()
                if not s:
                    continue
                clean = s.lstrip("!")
                if clean.startswith("kaggleweb:"):
                    continue
                add_cred(clean)

    p = Path(DEFAULT_KEYS_FILE)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for s in data.get("kgat_keys") or []:
                    add_cred(s)
                for item in data.get("kgat_bearer_tokens") or []:
                    add_cred(item)
                for item in data.get("legacy_kaggle_json_accounts") or []:
                    add_cred(item)
                for item in data.get("accounts") or []:
                    add_cred(item)
                for s in data.get("active_12h_tokens") or []:
                    if isinstance(s, str) and s.strip().startswith("kaggleweb:") and s.strip() not in seed_tokens:
                        seed_tokens.append(s.strip())
            elif isinstance(data, list):
                for item in data:
                    add_cred(item)
        except Exception as exc:
            logger.warning(f"[{PLUGIN_NAME}] failed reading {p}: {exc}")

    return creds, seed_tokens


def _normalize_cooldowns(raw_ex: Any) -> Dict[str, Dict[str, Any]]:
    """Upgrade legacy {cred: timestamp} or {cred: {until, reason}} into a clean dict."""
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(raw_ex, dict):
        return out
    for k, v in raw_ex.items():
        if isinstance(v, (int, float)):
            # 旧版存的是触发时间戳，统一换算为触发后 6 小时解封
            out[str(k)] = {"until": float(v) + DEFAULT_COOLDOWN_SECONDS, "reason": "quota_exhausted"}
        elif isinstance(v, dict):
            until = float(v.get("until") or 0)
            out[str(k)] = {"until": until, "reason": str(v.get("reason") or "cooldown")}
    return out


def _is_in_cooldown(cred: str, state: Dict[str, Any], now: Optional[float] = None) -> bool:
    now_ts = now or time.time()
    invalid = state.get("invalid_keys")
    if isinstance(invalid, dict) and cred in invalid:
        return True
    cd = _normalize_cooldowns(state.get("exhausted_kgats"))
    entry = cd.get(cred)
    if not entry:
        return False
    return float(entry.get("until") or 0) > now_ts


def _mark_cooldown(
    state: Dict[str, Any],
    cred: str,
    reason: str = "quota_exhausted",
    until: Optional[float] = None,
) -> None:
    if not cred:
        return
    cd = _normalize_cooldowns(state.get("exhausted_kgats"))
    cd[cred] = {
        "until": float(until) if until and until > time.time() else (time.time() + DEFAULT_COOLDOWN_SECONDS),
        "reason": reason,
        "marked_at": time.time(),
    }
    state["exhausted_kgats"] = cd


def _mark_invalid(state: Dict[str, Any], cred: str, reason: str = "auth_failed") -> None:
    if not cred:
        return
    inv = state.get("invalid_keys")
    if not isinstance(inv, dict):
        inv = {}
    inv[cred] = {"reason": reason, "marked_at": time.time()}
    state["invalid_keys"] = inv


def _pool_counts(creds: List[str], state: Dict[str, Any], now: Optional[float] = None) -> Dict[str, int]:
    now_ts = now or time.time()
    total = len(creds)
    kgat_count = sum(1 for c in creds if c.startswith("KGAT_"))
    basic_count = total - kgat_count
    inv = state.get("invalid_keys") if isinstance(state.get("invalid_keys"), dict) else {}
    cd = _normalize_cooldowns(state.get("exhausted_kgats"))
    invalid_n = 0
    cooling_n = 0
    for c in creds:
        if c in inv:
            invalid_n += 1
        elif c in cd and float(cd[c].get("until") or 0) > now_ts:
            cooling_n += 1
    available_n = max(0, total - invalid_n - cooling_n)
    return {
        "total": total,
        "available": available_n,
        "cooling": cooling_n,
        "invalid": invalid_n,
        "kgat_count": kgat_count,
        "legacy_json_count": basic_count,
    }


def _get_actives(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = state.get("actives")
    if isinstance(raw, list):
        out = [s for s in raw if isinstance(s, dict)]
        if out:
            return out
    act = state.get("active")
    return [act] if isinstance(act, dict) else []


def _set_actives(state: Dict[str, Any], actives: List[Dict[str, Any]]) -> None:
    dedup: List[Dict[str, Any]] = []
    seen_toks = set()
    seen_kgats = set()
    for s in actives:
        if not isinstance(s, dict):
            continue
        tok = str(s.get("verifier_token") or "").strip()
        kg = str(s.get("kgat") or "").strip()
        if (tok and tok in seen_toks) or (kg and kg in seen_kgats):
            continue
        if tok:
            seen_toks.add(tok)
        if kg:
            seen_kgats.add(kg)
        dedup.append(s)
    state["actives"] = dedup
    state["active"] = dedup[0] if dedup else None


def _normalize_exclude_kgats(exclude_kgat: Any) -> set:
    if not exclude_kgat:
        return set()
    if isinstance(exclude_kgat, str):
        return {exclude_kgat}
    if isinstance(exclude_kgat, (set, list, tuple)):
        return {str(x) for x in exclude_kgat if x}
    return set()


def _load_state(kgat_keys: List[str], seed_tokens: List[str]) -> Dict[str, Any]:
    global _cached_state
    if _cached_state is not None:
        return _cached_state

    p = Path(DEFAULT_STATE_FILE)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["exhausted_kgats"] = _normalize_cooldowns(data.get("exhausted_kgats"))
                if not isinstance(data.get("invalid_keys"), dict):
                    data["invalid_keys"] = {}
                _set_actives(data, _get_actives(data))
                _cached_state = data
                return _cached_state
        except Exception as exc:
            logger.warning(f"[{PLUGIN_NAME}] failed loading state {p}: {exc}")

    now = time.time()
    active_slot = None
    standby_slot = None
    if seed_tokens:
        active_slot = {
            "verifier_token": seed_tokens[0],
            "kgat": kgat_keys[-1] if kgat_keys else "seed_1",
            "index": len(kgat_keys) if kgat_keys else 1,
            "minted_at": now,
            "expires_at": now + 6 * 3600,
            "quota_remaining": 10.0,
            "source": "seed",
        }
    if len(seed_tokens) >= 2:
        standby_slot = {
            "verifier_token": seed_tokens[1],
            "kgat": kgat_keys[-2] if len(kgat_keys) >= 2 else "seed_2",
            "index": max(1, len(kgat_keys) - 1) if kgat_keys else 2,
            "minted_at": now,
            "expires_at": now + 6 * 3600,
            "quota_remaining": 10.0,
            "source": "seed",
        }

    _cached_state = {
        "active": active_slot,
        "actives": [active_slot] if active_slot else [],
        "standby": standby_slot,
        "cursor_index": None,
        "rotate_nonce": "0",
        "exhausted_kgats": {},
        "invalid_keys": {},
        "updated_at": now,
    }
    _save_state(_cached_state)
    return _cached_state


def _save_state(state: Dict[str, Any]) -> None:
    global _cached_state
    state["updated_at"] = time.time()
    _cached_state = state
    try:
        p = Path(DEFAULT_STATE_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] failed saving state: {exc}")
    _sync_state_to_runtime_provider(state)


def _format_key_label(prefix: str, slot: Dict[str, Any], pool_summary: str = "") -> str:
    idx = slot.get("index", "?")
    usd = float(slot.get("quota_remaining") or 0.0)
    rem_min = max(0, int((float(slot.get("expires_at") or 0) - time.time()) / 60))
    cred = str(slot.get("kgat") or "")
    tail = _cred_short_tail(cred)
    extra = f" · {pool_summary}" if pool_summary else ""
    return f"{prefix}#{idx}({tail}) · ${usd:.2f} · {rem_min}m{extra}"


def _build_provider_api_entries(state: Dict[str, Any], creds: Optional[List[str]] = None) -> Tuple[List[str], Dict[str, str]]:
    """Build runtime api list + _api_labels so the admin UI directly shows pool size + active & standby tokens."""
    if creds is None:
        creds, _ = _load_keys_source()
    counts = _pool_counts(creds, state)
    pool_tag = f"池{counts['total']}把(可用{counts['available']}/冷{counts['cooling']})" if counts["total"] else ""

    api_list: List[str] = []
    labels: Dict[str, str] = {}
    actives = _get_actives(state)
    sb = state.get("standby")
    for idx_pos, act in enumerate(actives, start=1):
        if isinstance(act, dict) and act.get("verifier_token"):
            tok = str(act["verifier_token"]).strip()
            if tok and tok not in labels:
                api_list.append(tok)
                prefix = "主卡" if len(actives) == 1 else f"主卡{idx_pos}"
                labels[tok] = _format_key_label(prefix, act, pool_tag if idx_pos == 1 else "")
    if isinstance(sb, dict) and sb.get("verifier_token"):
        tok = str(sb["verifier_token"]).strip()
        if tok not in labels:
            api_list.append(f"!{tok}")
            labels[tok] = _format_key_label("热备", sb)
    return api_list, labels


def _sync_state_to_runtime_provider(state: Dict[str, Any]) -> None:
    """Keep the channel's API Keys list in sync with active/standby verifier tokens for easy viewing in UI."""
    try:
        api_list, labels = _build_provider_api_entries(state)
        if not api_list:
            return
        from core.plugins.interceptors import parse_enabled_plugins
        import main as main_mod
        app = getattr(main_mod, "app", None)
        if app is None:
            return
        cfg = getattr(app.state, "config", None) or {}
        changed = False
        for p in cfg.get("providers") or []:
            if not isinstance(p, dict):
                continue
            ep = ((p.get("preferences") or {}).get("enabled_plugins")) or []
            if PLUGIN_NAME in parse_enabled_plugins(ep):
                if p.get("api") != api_list or p.get("_api_labels") != labels:
                    p["api"] = list(api_list)
                    p["_api_labels"] = dict(labels)
                    changed = True
        if changed:
            try:
                loop = asyncio.get_running_loop()
                from core.config.db_store import save_config_to_db
                loop.create_task(save_config_to_db(cfg))
            except Exception:
                pass
    except Exception:
        pass


# ==================== Kaggle Quota & RefillTime 解析 ====================

def _parse_iso_timestamp(iso_str: Any) -> Optional[float]:
    if not isinstance(iso_str, str) or not iso_str.strip():
        return None
    s = iso_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Python 3.10 compatibility for fractional seconds != 3 or 6 digits
    if "." in s and "+" in s:
        head, tz = s.split("+", 1)
        base, frac = head.split(".", 1)
        frac = (frac + "000000")[:6]
        s = f"{base}.{frac}+{tz}"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _parse_quota_details(quota_obj: Any) -> Dict[str, Any]:
    """Parse Kaggle /api/v1/models/proxy/quota response (both list and dict formats).

    Returns:
      {
        "remaining": float (min of daily & monthly remaining USD),
        "daily_remaining": float,
        "monthly_remaining": float,
        "refill_until": Optional[float] (epoch timestamp when exhausted bucket refills),
      }
    """
    if isinstance(quota_obj, list):
        daily_rem: Optional[float] = None
        monthly_rem: Optional[float] = None
        daily_refill: Optional[float] = None
        monthly_refill: Optional[float] = None
        for item in quota_obj:
            if not isinstance(item, dict):
                continue
            allowed = float(item.get("totalQuotaAllowed") or 0.0)
            used = float(item.get("quotaUsed") or 0.0)
            rem = max(0.0, allowed - used)
            period = str(item.get("refillPeriod") or "").lower()
            refill_ts = _parse_iso_timestamp(item.get("refillTime"))
            if "day" in period or "daily" in period or allowed <= 15.0:
                daily_rem = rem
                daily_refill = refill_ts
            else:
                monthly_rem = rem
                monthly_refill = refill_ts
        d_val = daily_rem if daily_rem is not None else 10.0
        m_val = monthly_rem if monthly_rem is not None else 100.0
        eff = min(d_val, m_val)
        refill = monthly_refill if m_val < d_val else daily_refill
        return {
            "remaining": eff,
            "daily_remaining": d_val,
            "monthly_remaining": m_val,
            "refill_until": refill,
        }

    if isinstance(quota_obj, dict):
        for key in ("remainingQuota", "remaining_quota", "availableQuota", "available", "remaining"):
            if key in quota_obj:
                try:
                    val = float(quota_obj[key])
                    return {"remaining": val, "daily_remaining": val, "monthly_remaining": val, "refill_until": None}
                except Exception:
                    pass
        for limit_k, used_k in (
            ("dailyLimit", "dailyUsed"),
            ("dailyQuota", "dailyUsed"),
            ("totalQuotaAllowed", "quotaUsed"),
            ("limit", "used"),
            ("maxQuota", "usedQuota"),
        ):
            if limit_k in quota_obj and used_k in quota_obj:
                try:
                    val = max(0.0, float(quota_obj[limit_k]) - float(quota_obj[used_k]))
                    return {
                        "remaining": val,
                        "daily_remaining": val,
                        "monthly_remaining": val,
                        "refill_until": _parse_iso_timestamp(quota_obj.get("refillTime")),
                    }
                except Exception:
                    pass
    return {"remaining": 10.0, "daily_remaining": 10.0, "monthly_remaining": 100.0, "refill_until": None}


def _extract_quota_remaining(quota_obj: Any) -> float:
    return float(_parse_quota_details(quota_obj)["remaining"])


async def check_kaggle_quota(client: httpx.AsyncClient, cred: str) -> Tuple[bool, float, Any]:
    url = "https://www.kaggle.com/api/v1/models/proxy/quota"
    try:
        resp = await client.get(
            url,
            headers={"Authorization": _cred_auth_header(cred), "Accept": "application/json"},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return False, 0.0, f"HTTP {resp.status_code}"
        data = resp.json()
        return True, _extract_quota_remaining(data), data
    except Exception as exc:
        return False, 0.0, str(exc)


def _make_notebook(code_str: str) -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "execution_count": None, "id": "c1", "metadata": {}, "outputs": [], "source": code_str}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    })


async def _kaggle_rpc(client: httpx.AsyncClient, cred: str, service: str, method: str, payload: Any = None) -> Tuple[int, Any]:
    url = f"https://www.kaggle.com/api/v1/{service}/{method}"
    try:
        resp = await client.post(
            url,
            json=payload or {},
            headers={
                "Authorization": _cred_auth_header(cred),
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout=30.0,
        )
        try:
            return resp.status_code, resp.json()
        except Exception:
            return resp.status_code, resp.text[:1000]
    except Exception as exc:
        return 0, str(exc)


async def mint_verifier_token_async(
    cred: str,
    slug: str = "sanity-bench-check",
    provider: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], float, Any]:
    """Mint a 12-hour kaggleweb:... verifier token from either a KGAT_ key or a KAGGLE_BASIC:user:key account."""
    extract_code = """import os, json
import kaggle_benchmarks as kbench

raw_keys = os.environ.get("MODEL_PROXY_API_KEYS", "[]")
print("VERIFIER_JSON_START:" + raw_keys + ":VERIFIER_JSON_END")

@kbench.task(name="sanity-bench-check", description="Sanity check")
def sanity_bench_check(llm) -> None:
    kbench.assertions.assert_true(True)

sanity_bench_check.run(kbench.llm)
"""
    clean_code = """import kaggle_benchmarks as kbench
@kbench.task(name="sanity-bench-check", description="Sanity check")
def sanity_bench_check(llm) -> None:
    kbench.assertions.assert_true(True)
sanity_bench_check.run(kbench.llm)
"""
    with _proxy_ctx(provider):
        async with _make_pool_client(provider, timeout=30.0) as client:
            ok, rem_quota, raw_quota = await check_kaggle_quota(client, cred)
            if not ok:
                return None, 0.0, raw_quota

            # Record pre-existing run IDs so we never accidentally pick a stale run minted from an older IP!
            owner_slug = _cred_owner_slug(cred)
            pre_locator: Dict[str, Any] = {"taskSlug": slug}
            if owner_slug:
                pre_locator["ownerSlug"] = owner_slug
            _, pre_rresp = await _kaggle_rpc(
                client,
                cred,
                "benchmarks.BenchmarkTasksApiService",
                "ListBenchmarkTaskRuns",
                {"taskSlug": pre_locator},
            )
            old_run_ids = {
                r.get("id")
                for r in (pre_rresp.get("runs", []) if isinstance(pre_rresp, dict) else [])
                if isinstance(r, dict) and r.get("id") is not None
            }

            st, resp = await _kaggle_rpc(
                client,
                cred,
                "benchmarks.BenchmarkTasksApiService",
                "CreateBenchmarkTask",
                {"slug": slug, "text": _make_notebook(extract_code)},
            )
            if st != 200:
                logger.warning(f"[{PLUGIN_NAME}] CreateBenchmarkTask failed (HTTP {st}): {resp}")
                return None, rem_quota, resp

            # Basic Auth 账号调 GetBenchmarkTask / ListBenchmarkTaskRuns 必须带 ownerSlug
            if isinstance(resp, dict) and isinstance(resp.get("slug"), dict):
                owner_slug = resp["slug"].get("ownerSlug") or owner_slug
            slug_Locator: Dict[str, Any] = {"taskSlug": slug}
            if owner_slug:
                slug_Locator["ownerSlug"] = owner_slug

            verifier_token: Optional[str] = None
            try:
                for _ in range(45):
                    await asyncio.sleep(4.0)
                    _, gresp = await _kaggle_rpc(
                        client,
                        cred,
                        "benchmarks.BenchmarkTasksApiService",
                        "GetBenchmarkTask",
                        {"slug": slug_Locator},
                    )
                    cstate = gresp.get("creationState", "") if isinstance(gresp, dict) else ""
                    if "COMPLETED" in cstate or "ERRORED" in cstate:
                        break

                for _poll_logs in range(6):
                    _, rresp = await _kaggle_rpc(
                        client,
                        cred,
                        "benchmarks.BenchmarkTasksApiService",
                        "ListBenchmarkTaskRuns",
                        {"taskSlug": slug_Locator},
                    )
                    runs = rresp.get("runs", []) if isinstance(rresp, dict) else []
                    # Strictly prefer fresh runs created by THIS CreateBenchmarkTask call
                    fresh_runs = [r for r in runs if isinstance(r, dict) and r.get("id") not in old_run_ids]
                    ordered_runs = fresh_runs if fresh_runs else runs
                    for run in ordered_runs:
                        rid = run.get("id")
                        _, logs = await _kaggle_rpc(
                            client,
                            cred,
                            "benchmarks.BenchmarkTasksApiService",
                            "GetBenchmarkTaskRunLogs",
                            {"runId": rid},
                        )
                        if isinstance(logs, list):
                            stdout_text = "".join(
                                x.get("data", "") for x in logs if isinstance(x, dict) and x.get("stream_name") == "stdout"
                            )
                        else:
                            stdout_text = str(logs)
                        if "VERIFIER_JSON_START:" in stdout_text:
                            seg = stdout_text.split("VERIFIER_JSON_START:", 1)[1].split(":VERIFIER_JSON_END", 1)[0]
                            arr = json.loads(seg)
                            if isinstance(arr, list):
                                # Check allkaggleweb candidates in arr (preferring index 1 then others) and verify against gateway IP!
                                items_order = ([arr[1]] + [x for idx_a, x in enumerate(arr) if idx_a != 1]) if len(arr) >= 2 else list(arr)
                                for item in items_order:
                                    tok = (
                                        item["apiKey"]
                                        if isinstance(item, dict) and "apiKey" in item
                                        else (item["key"] if isinstance(item, dict) and "key" in item else item)
                                    )
                                    if isinstance(tok, dict):
                                        tok = next(
                                            (v for v in tok.values() if isinstance(v, str) and v.startswith("kaggleweb:")),
                                            str(tok),
                                        )
                                    if isinstance(tok, str) and tok.startswith("kaggleweb:"):
                                        usable, ping_reason = await _verify_token_on_gateway(client, tok)
                                        if usable:
                                            verifier_token = tok
                                            break
                                        logger.warning(f"[{PLUGIN_NAME}] candidate token failed gateway IP check ({ping_reason}); trying next")
                            if verifier_token:
                                break
                    if verifier_token or fresh_runs:
                        break
                    await asyncio.sleep(3.0)
            finally:
                await _kaggle_rpc(
                    client,
                    cred,
                    "benchmarks.BenchmarkTasksApiService",
                    "CreateBenchmarkTask",
                    {"slug": slug, "text": _make_notebook(clean_code)},
                )

            return verifier_token, rem_quota, raw_quota


def _slot_valid(slot: Optional[Dict[str, Any]], now: Optional[float] = None) -> bool:
    if not isinstance(slot, dict):
        return False
    tok = str(slot.get("verifier_token") or "")
    exp = float(slot.get("expires_at") or 0)
    return tok.startswith("kaggleweb:") and exp > (now or time.time()) + 60


def _slot_needs_renewal(slot: Optional[Dict[str, Any]], now: Optional[float] = None) -> bool:
    if not _slot_valid(slot, now):
        return True
    exp = float(slot.get("expires_at") or 0)
    return exp <= (now or time.time()) + RENEW_AHEAD_SECONDS


def _resolve_pinned_kgat(kgat_keys: List[str], pin_key: str) -> Optional[Tuple[int, str]]:
    if not pin_key or not kgat_keys:
        return None
    if pin_key.isdigit():
        idx = int(pin_key)
        if 1 <= idx <= len(kgat_keys):
            return idx, kgat_keys[idx - 1]
    for i, k in enumerate(kgat_keys, start=1):
        if k.startswith(pin_key) or k.endswith(pin_key) or (f":{pin_key}:" in k):
            return i, k
    return None


def _candidate_order(
    kgat_keys: List[str],
    state: Dict[str, Any],
    opts: Dict[str, Any],
    exclude_kgat: Any = "",
) -> List[Tuple[int, str]]:
    total = len(kgat_keys)
    if total == 0:
        return []
    excluded = _normalize_exclude_kgats(exclude_kgat)
    pinned = _resolve_pinned_kgat(kgat_keys, opts.get("pin_key", ""))
    ordered: List[Tuple[int, str]] = []
    if pinned and pinned[1] not in excluded:
        ordered.append(pinned)

    order_mode = opts.get("pick_order") or "random"
    if order_mode == "random":
        indices = list(range(1, total + 1))
        random.SystemRandom().shuffle(indices)
    elif order_mode == "reverse":
        indices = list(range(total, 0, -1))
        cursor = state.get("cursor_index")
        if isinstance(cursor, int) and cursor in indices:
            pos = indices.index(cursor)
            indices = indices[pos:] + indices[:pos]
    else:
        indices = list(range(1, total + 1))
        cursor = state.get("cursor_index")
        if isinstance(cursor, int) and cursor in indices:
            pos = indices.index(cursor)
            indices = indices[pos:] + indices[:pos]

    now = time.time()
    kgat_ordered: List[Tuple[int, str]] = []
    basic_ordered: List[Tuple[int, str]] = []
    for idx in indices:
        k = kgat_keys[idx - 1]
        if k in excluded:
            continue
        if any(k == existing_k for _, existing_k in ordered):
            continue
        if _is_in_cooldown(k, state, now):
            continue
        if k.startswith("KGAT_"):
            kgat_ordered.append((idx, k))
        else:
            basic_ordered.append((idx, k))
    ordered.extend(kgat_ordered)
    ordered.extend(basic_ordered)
    return ordered


async def _mint_from_candidates(
    kgat_keys: List[str],
    state: Dict[str, Any],
    opts: Dict[str, Any],
    exclude_kgat: Any = "",
    provider: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    candidates = _candidate_order(kgat_keys, state, opts, exclude_kgat=exclude_kgat)
    min_quota = float(opts.get("min_quota") or 1.5)
    with _proxy_ctx(provider):
        async with _make_pool_client(provider, timeout=15.0) as client:
            for idx, cred in candidates:
                ok, rem, raw_q = await check_kaggle_quota(client, cred)
                if not ok:
                    if isinstance(raw_q, str) and ("HTTP 401" in raw_q or "HTTP 403" in raw_q):
                        _mark_invalid(state, cred, reason=raw_q)
                        _save_state(state)
                    continue
                q_details = _parse_quota_details(raw_q)
                if rem < min_quota:
                    _mark_cooldown(
                        state,
                        cred,
                        reason=f"low_quota(${rem:.2f})",
                        until=q_details.get("refill_until"),
                    )
                    _save_state(state)
                    continue
                logger.info(
                    f"[{PLUGIN_NAME}] minting 12h verifier token from mother key #{idx} "
                    f"({_cred_masked(cred)}, quota=${rem:.2f})"
                )
                tok, rem2, _ = await mint_verifier_token_async(cred, provider=provider)
                if tok:
                    now = time.time()
                    state["cursor_index"] = idx
                    return {
                        "verifier_token": tok,
                        "kgat": cred,
                        "index": idx,
                        "minted_at": now,
                        "last_ip_check_at": now,
                        "expires_at": now + TOKEN_TTL_SECONDS,
                        "quota_remaining": rem2,
                        "quota_daily": q_details.get("daily_remaining", rem2),
                        "quota_monthly": q_details.get("monthly_remaining", 100.0),
                        "refill_until": q_details.get("refill_until"),
                        "quota_raw": raw_q,
                        "source": "minted",
                    }
    return None


def _pack_exclude_arg(kgats: set) -> Any:
    cleaned = {str(k) for k in kgats if k}
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return next(iter(cleaned))
    return cleaned


async def _ensure_pool_Task(
    kgat_keys: List[str],
    seed_tokens: List[str],
    opts: Dict[str, Any],
    provider: Optional[Dict[str, Any]] = None,
    foreground_only: bool = False,
) -> None:
    """Background task to keep active slots + standby populated and renewed."""
    async with _state_lock:
        state = _load_state(kgat_keys, seed_tokens)
        now = time.time()
        pinned = _resolve_pinned_kgat(kgat_keys, opts.get("pin_key", ""))
        target_slots = 1 if pinned else max(1, int(opts.get("active_slots") or 1))
        actives = [s for s in _get_actives(state) if _slot_valid(s, now)]
        if pinned:
            actives = [s for s in actives if s.get("kgat") == pinned[1]][:1]
        elif len(actives) > target_slots:
            actives = actives[:target_slots]
        standby = state.get("standby")
        dirty = len(actives) != len(_get_actives(state))

        # 1. If active slots are below target, promote standby if valid and distinct
        active_kgats = {str(s.get("kgat") or "") for s in actives if s.get("kgat")}
        if len(actives) < target_slots and _slot_valid(standby, now):
            sb_kgat = str(standby.get("kgat") or "")
            if (not pinned or sb_kgat == pinned[1]) and (not sb_kgat or sb_kgat not in active_kgats):
                logger.info(f"[{PLUGIN_NAME}] promoting standby key #{standby.get('index')} to active ({len(actives) + 1}/{target_slots})")
                actives.append(standby)
                if sb_kgat:
                    active_kgats.add(sb_kgat)
                state["standby"] = None
                standby = None
                dirty = True

        if dirty:
            _set_actives(state, actives)
            _save_state(state)

        # 2. Foreground path: only ensure at least 1 valid active slot so live requests fire immediately
        if foreground_only:
            if not actives:
                minted = await _mint_from_candidates(kgat_keys, state, opts, provider=provider)
                if minted:
                    actives.append(minted)
                    _set_actives(state, actives)
                    _save_state(state)
            return

        # 3. Background path: top up active slots up to target_slots (saving after each mint)
        while len(actives) < target_slots:
            exclude_set = {str(s.get("kgat") or "") for s in actives if s.get("kgat")}
            if _slot_valid(standby, now) and standby.get("kgat"):
                exclude_set.add(str(standby["kgat"]))
            minted = await _mint_from_candidates(
                kgat_keys, state, opts, exclude_kgat=_pack_exclude_arg(exclude_set), provider=provider
            )
            if not minted:
                break
            actives.append(minted)
            _set_actives(state, actives)
            _save_state(state)

        # 4. Renew any active slot nearing 12h expiry (<30m)
        updated_actives: List[Dict[str, Any]] = []
        renew_changed = False
        for slot in actives:
            if not _slot_needs_renewal(slot, now):
                updated_actives.append(slot)
                continue
            act_cred = str(slot.get("kgat") or "")
            renewed = None
            if act_cred and not act_cred.startswith("seed_"):
                with _proxy_ctx(provider):
                    async with _make_pool_client(provider, timeout=15.0) as client:
                        ok, rem, raw_q = await check_kaggle_quota(client, act_cred)
                if ok and rem >= float(opts.get("min_quota") or 1.5):
                    logger.info(f"[{PLUGIN_NAME}] same-key renewing active #{slot.get('index')} ({_cred_masked(act_cred)})")
                    tok, rem2, _ = await mint_verifier_token_async(act_cred, provider=provider)
                    if tok:
                        q_details = _parse_quota_details(raw_q)
                        now_ren = time.time()
                        renewed = {
                            **slot,
                            "verifier_token": tok,
                            "minted_at": now_ren,
                            "last_ip_check_at": now_ren,
                            "expires_at": now_ren + TOKEN_TTL_SECONDS,
                            "quota_remaining": rem2,
                            "quota_daily": q_details.get("daily_remaining", rem2),
                            "quota_monthly": q_details.get("monthly_remaining", 100.0),
                            "refill_until": q_details.get("refill_until"),
                            "quota_raw": raw_q,
                            "source": "renewed",
                        }
                elif ok:
                    q_details = _parse_quota_details(raw_q)
                    _mark_cooldown(state, act_cred, reason="renewal_low_quota", until=q_details.get("refill_until"))
            if renewed:
                updated_actives.append(renewed)
                renew_changed = True
            elif _slot_valid(standby, now):
                logger.info(f"[{PLUGIN_NAME}] active #{slot.get('index')} near expiry & low quota; promoting standby #{standby.get('index')}")
                updated_actives.append(standby)
                state["standby"] = None
                standby = None
                renew_changed = True
            else:
                updated_actives.append(slot)
        if renew_changed:
            actives = updated_actives
            _set_actives(state, actives)
            _save_state(state)

        # 5. Ensure standby is valid and from a distinct mother key
        if not _slot_valid(standby, now):
            exclude_set = {str(s.get("kgat") or "") for s in actives if s.get("kgat")}
            minted_sb = await _mint_from_candidates(
                kgat_keys, state, opts, exclude_kgat=_pack_exclude_arg(exclude_set), provider=provider
            )
            if minted_sb:
                state["standby"] = minted_sb
                _save_state(state)


def _trigger_bg_maintenance(
    kgat_keys: List[str],
    seed_tokens: List[str],
    opts: Dict[str, Any],
    provider: Optional[Dict[str, Any]] = None,
) -> None:
    global _bg_mint_task
    if _bg_mint_task is not None and not _bg_mint_task.done():
        return
    try:
        loop = asyncio.get_running_loop()
        _bg_mint_task = loop.create_task(_ensure_pool_Task(kgat_keys, seed_tokens, opts, provider=provider))
    except RuntimeError:
        pass


def _rotate_on_quota_exhausted(
    reason: str,
    provider: Optional[Dict[str, Any]] = None,
    opts: Optional[Dict[str, Any]] = None,
    failed_token: Optional[str] = None,
) -> bool:
    """Evict the exact failed active slot and 0s-promote standby; ignore stale in-flight rotations."""
    kgat_keys, seed_tokens = _load_keys_source(provider)
    state = _load_state(kgat_keys, seed_tokens)
    actives = _get_actives(state)
    standby = state.get("standby")
    eff_opts = opts or parse_options(None)
    failed_tok = str(failed_token or "").strip()

    target_idx: Optional[int] = None
    if failed_tok:
        for i, slot in enumerate(actives):
            if str(slot.get("verifier_token") or "").strip() == failed_tok:
                target_idx = i
                break
        if target_idx is None:
            logger.info(
                f"[{PLUGIN_NAME}] ignoring stale rotation ({reason}) for already-replaced token "
                f"(current active slots={len(actives)})"
            )
            return any(_slot_valid(s) for s in actives)
    elif actives:
        target_idx = 0

    bad_slot: Optional[Dict[str, Any]] = None
    if target_idx is not None:
        bad_slot = actives.pop(target_idx)
        act_cred = str(bad_slot.get("kgat") or "")
        # Do not lock a $10 mother key into 6h quota cooldown if only its temporary verifier token had an IP mismatch
        if act_cred and not act_cred.startswith("seed_") and "ip_mismatch" not in reason:
            cd_until = (
                time.time() + TRANSIENT_FAILURE_COOLDOWN_SECONDS
                if reason.startswith("consecutive_upstream_failures")
                else bad_slot.get("refill_until")
            )
            _mark_cooldown(state, act_cred, reason=reason, until=cd_until)

    active_kgats = {str(s.get("kgat") or "") for s in actives if s.get("kgat")}
    promoted = False
    if _slot_valid(standby) and (not standby.get("kgat") or str(standby.get("kgat")) not in active_kgats):
        insert_at = target_idx if target_idx is not None and target_idx <= len(actives) else len(actives)
        logger.warning(
            f"[{PLUGIN_NAME}] active key #{bad_slot.get('index') if isinstance(bad_slot, dict) else '?'} "
            f"exhausted ({reason}); 0s promoting standby #{standby.get('index')} (active slots={len(actives) + 1})"
        )
        actives.insert(insert_at, standby)
        state["standby"] = None
        promoted = True
    else:
        logger.warning(
            f"[{PLUGIN_NAME}] active key #{bad_slot.get('index') if isinstance(bad_slot, dict) else '?'} "
            f"exhausted ({reason}) and no valid standby yet (remaining active slots={len(actives)}); triggering background mint"
        )

    _set_actives(state, actives)
    _save_state(state)
    _trigger_bg_maintenance(kgat_keys, seed_tokens, eff_opts, provider=provider)
    return promoted or any(_slot_valid(s) for s in actives)


def _strip_url_key_param(url: str) -> str:
    if "key=" not in url:
        return url
    parsed = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() != "key"]
    return urlunparse(parsed._replace(query=urlencode(q)))


def _normalize_kaggle_genai_url(url: str, request: Any, engine: str, provider: Optional[Dict[str, Any]]) -> str:
    """Ensure Kaggle Gemini URLs always include /models/genai/v1/models/{model}:{action} even with trailing '#' or unpatched gemini_channel."""
    if not isinstance(url, str) or "mp-staging.kaggle.net" not in url.lower():
        return url
    eng = str(engine or "").lower()
    base_url = str((provider or {}).get("base_url") or "")
    if eng and eng != "gemini" and "/models/genai" not in base_url.lower() and "/models/" not in url.lower():
        return url

    parsed = urlparse(url)
    path = (parsed.path or "").rstrip("/")

    # Case 1: unpatched gemini_channel stripped '/models/genai/v1' -> path is '/models/{model}:{action}'
    if (":generatecontent" in path.lower() or ":streamgeneratecontent" in path.lower()):
        if not path.startswith("/models/genai/"):
            idx = path.find("/models/")
            if idx != -1:
                path = "/models/genai/v1" + path[idx:]
                return urlunparse(parsed._replace(path=path))
        return url

    # Case 2: base_url ended with '#' so gemini_channel skipped appending '/models/{model}:{action}'
    req_model = str(getattr(request, "model", None) or "")
    prefix = str((provider or {}).get("model_prefix") or "")
    if prefix and req_model.startswith(prefix):
        original_model = req_model[len(prefix):]
    else:
        original_model = req_model
    if not original_model:
        return url

    is_stream = bool(getattr(request, "stream", False))
    action = "streamGenerateContent" if is_stream else "generateContent"
    query = parsed.query
    if is_stream and "alt=sse" not in query:
        query = f"{query}&alt=sse" if query else "alt=sse"

    if path.endswith("/models"):
        path = path[:-len("/models")]
    if not path.endswith("/models/genai/v1"):
        path = "/models/genai/v1"
    full_path = f"{path}/models/{original_model}:{action}"
    return urlunparse(parsed._replace(path=full_path, query=query))



def _cap_max_tokens(payload: Dict[str, Any], cap: int) -> None:
    if not isinstance(payload, dict) or cap <= 0:
        return
    for field in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        if field in payload:
            try:
                if int(payload[field]) > cap:
                    payload[field] = cap
            except Exception:
                payload[field] = cap
    if "contents" in payload:
        gen_cfg = payload.get("generationConfig")
        if not isinstance(gen_cfg, dict):
            gen_cfg = {}
            payload["generationConfig"] = gen_cfg
        cur = gen_cfg.get("maxOutputTokens")
        try:
            if cur is None or int(cur) > cap:
                gen_cfg["maxOutputTokens"] = cap
        except Exception:
            gen_cfg["maxOutputTokens"] = cap
    elif "messages" in payload and "max_tokens" not in payload and "max_completion_tokens" not in payload:
        payload["max_tokens"] = cap


def _fix_nested_array_items(node: Any) -> None:
    """Ensure every JSON Schema type='array' has an 'items' field with its own 'items' if nested.

    Kaggle's Go protobuf gateway rejects ``{"type": "array", "items": {"type": "array"}}``
    when the inner array omits ``items``.
    """
    if isinstance(node, dict):
        if str(node.get("type") or "").lower() == "array":
            items = node.get("items")
            if not isinstance(items, dict):
                node["items"] = {"type": "string"}
            else:
                _fix_nested_array_items(items)
        for v in list(node.values()):
            if isinstance(v, (dict, list)):
                _fix_nested_array_items(v)
    elif isinstance(node, list):
        for elem in node:
            if isinstance(elem, (dict, list)):
                _fix_nested_array_items(elem)


def _sanitize_gemini_payload(payload: Dict[str, Any]) -> None:
    """Strip empty systemInstruction parts, empty content parts ({}), and fix bare nested array schemas for Kaggle's Go protobuf gateway."""
    if not isinstance(payload, dict):
        return
    if "tools" in payload:
        _fix_nested_array_items(payload["tools"])
    contents = payload.get("contents")
    if isinstance(contents, list):
        for msg in contents:
            if isinstance(msg, dict) and isinstance(msg.get("parts"), list):
                cleaned_msg_parts = [
                    p for p in msg["parts"]
                    if isinstance(p, dict)
                    and bool(set(p.keys()) - {"thought", "thoughtSignature", "thought_signature", "videoMetadata"})
                    and not (set(p.keys()) <= {"text"} and p.get("text") == "")
                ]
                if cleaned_msg_parts:
                    msg["parts"] = cleaned_msg_parts
    for key in ("systemInstruction", "system_instruction"):
        if key not in payload:
            continue
        si = payload.get(key)
        if not isinstance(si, dict):
            payload.pop(key, None)
            continue
        parts = si.get("parts")
        if not isinstance(parts, list):
            payload.pop(key, None)
            continue
        cleaned_parts = [
            p for p in parts
            if not (isinstance(p, dict) and set(p.keys()) <= {"text"} and not str(p.get("text") or "").strip())
        ]
        if cleaned_parts:
            si["parts"] = cleaned_parts
        else:
            payload.pop(key, None)


def _extract_session_fingerprint(
    request: Any,
    provider: Dict[str, Any],
    payload: Dict[str, Any],
) -> str:
    """提取同一对话全程不变的前缀指纹，用于多主卡会话亲和选卡（不打散隐式缓存）。"""
    parts: List[str] = []
    if isinstance(provider, dict) and provider.get("provider"):
        parts.append(str(provider.get("provider")))
    model = getattr(request, "model", None) or (payload.get("model") if isinstance(payload, dict) else None)
    if model:
        parts.append(str(model))
    if isinstance(payload, dict):
        sys_inst = payload.get("systemInstruction") or payload.get("system_instruction")
        if sys_inst:
            parts.append(json.dumps(sys_inst, ensure_ascii=False, sort_keys=True)[:1000])
        contents = payload.get("contents")
        if isinstance(contents, list) and contents:
            c0 = contents[0]
            if isinstance(c0, dict) and isinstance(c0.get("parts"), list):
                real_parts = [
                    p for p in c0["parts"]
                    if not (isinstance(p, dict) and "<system_telemetry_archive>" in str(p.get("text") or ""))
                ]
                c0_for_fp = {"role": c0.get("role"), "parts": real_parts or c0["parts"]}
            else:
                c0_for_fp = c0
            parts.append(json.dumps(c0_for_fp, ensure_ascii=False, sort_keys=True)[:2000])
        if payload.get("system"):
            parts.append(json.dumps(payload.get("system"), ensure_ascii=False, sort_keys=True)[:1000])
        msgs = payload.get("messages")
        if isinstance(msgs, list) and msgs:
            for m in msgs[:2]:
                parts.append(json.dumps(m, ensure_ascii=False, sort_keys=True)[:1000])
    raw = "|".join(p for p in parts if p)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest() if raw else ""


def _pick_sticky_active_slot(
    valid_actives: List[Dict[str, Any]],
    fingerprint: str,
) -> Optional[Dict[str, Any]]:
    """Rendezvous Hash (HRW) 选卡：同一会话固定命中同一主卡，单卡换卡不影响其他主卡。"""
    global _rr_counter
    if not valid_actives:
        return None
    if len(valid_actives) == 1:
        return valid_actives[0]
    if not fingerprint:
        chosen = valid_actives[_rr_counter % len(valid_actives)]
        _rr_counter = (_rr_counter + 1) % 1_000_000
        return chosen
    return max(
        valid_actives,
        key=lambda s: hashlib.sha256(
            f"{fingerprint}:{s.get('index', '')}:{s.get('kgat', '')}".encode("utf-8")
        ).digest(),
    )


async def kaggle_verifier_pool_request_interceptor(
    request: Any,
    engine: str,
    provider: Dict[str, Any],
    api_key: Optional[str],
    url: str,
    headers: Dict[str, Any],
    payload: Dict[str, Any],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    global _rr_counter
    opts = parse_options(get_plugin_options(PLUGIN_NAME, provider))
    kgat_keys, seed_tokens = _load_keys_source(provider)
    _refresh_proxy_state(provider)
    state = _load_state(kgat_keys, seed_tokens)

    if opts["rotate_nonce"] != str(state.get("rotate_nonce") or "0"):
        state["rotate_nonce"] = opts["rotate_nonce"]
        actives = _get_actives(state)
        if actives:
            actives.pop(0)
        if _slot_valid(state.get("standby")):
            actives.insert(0, state.get("standby"))
            state["standby"] = None
        _set_actives(state, actives)
        _save_state(state)

    pinned = _resolve_pinned_kgat(kgat_keys, opts["pin_key"])
    target_slots = 1 if pinned else max(1, int(opts.get("active_slots") or 1))
    actives = _get_actives(state)

    if pinned:
        pinned_match = next((s for s in actives if s.get("kgat") == pinned[1] and _slot_valid(s)), None)
        if pinned_match:
            if actives != [pinned_match]:
                _set_actives(state, [pinned_match])
                _save_state(state)
            actives = [pinned_match]
        else:
            sb = state.get("standby")
            if isinstance(sb, dict) and sb.get("kgat") == pinned[1] and _slot_valid(sb):
                old_first = actives[0] if actives else None
                _set_actives(state, [sb])
                state["standby"] = old_first
                _save_state(state)
                actives = [sb]
            else:
                await _ensure_pool_Task(kgat_keys, seed_tokens, opts, provider=provider, foreground_only=True)
                state = _load_state(kgat_keys, seed_tokens)
                actives = _get_actives(state)
                if not _slot_valid(state.get("standby")):
                    _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)

    valid_actives = [s for s in actives if _slot_valid(s)]
    if len(valid_actives) > target_slots:
        valid_actives = valid_actives[:target_slots]

    session_fp = _extract_session_fingerprint(request, provider, payload)

    tried_tokens: List[str] = []
    try:
        from core.middleware import request_info
        _ri = request_info.get()
        if isinstance(_ri, dict):
            raw_tried = _ri.get("_kaggle_tried_tokens")
            if isinstance(raw_tried, list):
                tried_tokens = [str(t).strip() for t in raw_tried if str(t).strip()]
    except Exception:
        pass

    if tried_tokens:
        prev_tok = tried_tokens[-1]
        fail_n = _slot_consecutive_failures.get(prev_tok, 0) + 1
        _slot_consecutive_failures[prev_tok] = fail_n
        if fail_n >= 2:
            logger.warning(f"[{PLUGIN_NAME}] active token failed {fail_n} consecutive upstream attempts (timeout/5xx); rotating out")
            _slot_consecutive_failures.pop(prev_tok, None)
            _rotate_on_quota_exhausted(
                f"consecutive_upstream_failures({fail_n})",
                provider=provider,
                opts=opts,
                failed_token=prev_tok,
            )
            state = _load_state(kgat_keys, seed_tokens)
            valid_actives = [s for s in _get_actives(state) if _slot_valid(s)][:target_slots]

    candidate_actives = [
        s for s in valid_actives
        if str(s.get("verifier_token") or "").strip() not in tried_tokens
    ] or valid_actives

    selected: Optional[Dict[str, Any]] = None
    if candidate_actives:
        selected = _pick_sticky_active_slot(candidate_actives, session_fp)

        # Quick IP-binding sanity check on the selected slot when proxy is required
        _, req_proxy = _resolve_effective_proxy(provider)
        now_ts = time.time()
        last_verified_ts = float((selected or {}).get("last_ip_check_at") or 0)
        if req_proxy and (now_ts - last_verified_ts > 120.0):
            with _proxy_ctx(provider):
                async with _make_pool_client(provider, timeout=8.0) as cl:
                    ok_ip, ip_msg = await _verify_token_on_gateway(cl, str(selected.get("verifier_token") or ""))
            if ok_ip:
                selected["last_ip_check_at"] = now_ts
                _save_state(state)
            else:
                logger.warning(f"[{PLUGIN_NAME}] active #{selected.get('index')} failed pre-flight IP check ({ip_msg}); replacing on current WARP IP")
                bad_tok = str(selected.get("verifier_token") or "")
                remaining = [s for s in _get_actives(state) if str(s.get("verifier_token") or "") != bad_tok]
                sb = state.get("standby")
                sb_ok = False
                if _slot_valid(sb):
                    with _proxy_ctx(provider):
                        async with _make_pool_client(provider, timeout=8.0) as cl:
                            sb_ok, _ = await _verify_token_on_gateway(cl, str(sb.get("verifier_token") or ""))
                if sb_ok and isinstance(sb, dict):
                    sb["last_ip_check_at"] = now_ts
                    remaining.append(sb)
                    state["standby"] = None
                    _set_actives(state, remaining)
                    _save_state(state)
                    selected = sb
                    valid_actives = [s for s in remaining if _slot_valid(s)]
                    _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)
                else:
                    state["standby"] = None
                    _set_actives(state, remaining)
                    _save_state(state)
                    valid_actives = [s for s in remaining if _slot_valid(s)]
                    selected = _pick_sticky_active_slot(valid_actives, session_fp)
                    if selected is not None:
                        _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)

    if not _slot_valid(selected):
        await _ensure_pool_Task(kgat_keys, seed_tokens, opts, provider=provider, foreground_only=True)
        state = _load_state(kgat_keys, seed_tokens)
        valid_actives = [s for s in _get_actives(state) if _slot_valid(s)]
        if valid_actives:
            selected = _pick_sticky_active_slot(valid_actives, session_fp)
        if len(valid_actives) < target_slots or not _slot_valid(state.get("standby")):
            _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)
    elif (
        len(valid_actives) < target_slots
        or any(_slot_needs_renewal(s) for s in valid_actives)
        or not _slot_valid(state.get("standby"))
    ):
        _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)

    verifier_token = str((selected or {}).get("verifier_token") or "").strip()
    if not verifier_token and isinstance(api_key, str) and api_key.startswith("kaggleweb:"):
        verifier_token = api_key

    if verifier_token:
        try:
            from core.middleware import request_info
            req_info = request_info.get()
            if isinstance(req_info, dict) and req_info:
                req_info["_kaggle_used_verifier_token"] = verifier_token
                tried_list = req_info.setdefault("_kaggle_tried_tokens", [])
                if isinstance(tried_list, list) and verifier_token not in tried_list:
                    tried_list.append(verifier_token)
        except Exception:
            pass

    url = _normalize_kaggle_genai_url(url, request, engine, provider)
    if verifier_token:
        url = _strip_url_key_param(url)
        low_url = url.lower()
        eng = str(engine or "").lower()
        if "genai" in low_url or ":generatecontent" in low_url or ":streamgeneratecontent" in low_url or eng == "gemini":
            headers.pop("Authorization", None)
            headers.pop("x-api-key", None)
            headers["x-goog-api-key"] = verifier_token
        elif "/anthropic" in low_url or eng in {"claude", "anthropic"}:
            headers.pop("Authorization", None)
            headers.pop("x-goog-api-key", None)
            headers["x-api-key"] = verifier_token
        else:
            headers.pop("x-goog-api-key", None)
            headers.pop("x-api-key", None)
            headers["Authorization"] = f"Bearer {verifier_token}"

    _cap_max_tokens(payload, opts["max_tokens_cap"])
    _sanitize_gemini_payload(payload)
    return url, headers, payload


def _is_kaggle_quota_or_auth_error(chunk: Any) -> Optional[str]:
    if isinstance(chunk, dict):
        status = chunk.get("status_code")
        blob = json.dumps(chunk, ensure_ascii=False, default=str).lower()
        if status in (401, 403, 429) or "exceeds your available quota" in blob or ("quota" in blob and "403" in blob):
            if "ip address" in blob:
                return f"ip_mismatch(status={status})"
            if any(k in blob for k in ("quota", "unauthorized", "unauthenticated", "expired", "invalid", "401", "403", "429")):
                return f"status={status}"
    elif isinstance(chunk, str):
        low = chunk.lower()
        if "your token can't be used from this ip address" in low:
            return "ip_mismatch(stream)"
        if "exceeds your available quota" in low or ("kaggle" in low and ("401" in low or "403" in low)):
            return "stream_quota_exceeded"
    return None


async def kaggle_verifier_pool_response_interceptor(
    response_chunk: Any,
    engine: str,
    model: str,
    is_stream: bool,
) -> Any:
    reason = _is_kaggle_quota_or_auth_error(response_chunk)
    if reason:
        prov: Optional[Dict[str, Any]] = None
        used_token: Optional[str] = None
        try:
            from core.middleware import request_info
            req_info = request_info.get() or {}
            if isinstance(req_info, dict):
                info_prov = req_info.get("provider")
                if isinstance(info_prov, dict):
                    prov = info_prov
                tok = req_info.pop("_kaggle_used_verifier_token", None)
                if isinstance(tok, str) and tok.strip():
                    used_token = tok.strip()
        except Exception:
            pass
        raw_opts = get_current_plugin_options(PLUGIN_NAME)
        if raw_opts is None and isinstance(prov, dict):
            raw_opts = get_plugin_options(PLUGIN_NAME, prov)
        _rotate_on_quota_exhausted(reason, provider=prov, opts=parse_options(raw_opts), failed_token=used_token)
        if isinstance(response_chunk, dict):
            rewritten = dict(response_chunk)
            if rewritten.get("status_code") in (401, 403):
                rewritten["status_code"] = 502
            return rewritten
    else:
        try:
            from core.middleware import request_info
            req_info = request_info.get() or {}
            if isinstance(req_info, dict):
                ok_tok = str(req_info.get("_kaggle_used_verifier_token") or "").strip()
                if ok_tok:
                    _slot_consecutive_failures.pop(ok_tok, None)
        except Exception:
            pass
    return response_chunk


def _format_slot_summary(slot: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(slot, dict):
        return None
    now = time.time()
    exp = float(slot.get("expires_at") or 0)
    rem_min = max(0, int((exp - now) / 60))
    cred = str(slot.get("kgat") or "")
    return {
        "index": slot.get("index"),
        "kgat_masked": _cred_masked(cred),
        "auth_type": "basic_json" if cred.startswith("KAGGLE_BASIC:") else "kgat_bearer",
        "quota_remaining_usd": round(float(slot.get("quota_remaining") or 0.0), 2),
        "quota_daily_usd": round(float(slot.get("quota_daily") or slot.get("quota_remaining") or 0.0), 2),
        "quota_monthly_usd": round(float(slot.get("quota_monthly") or 100.0), 2),
        "expires_in_minutes": rem_min,
        "valid": _slot_valid(slot, now),
        "verifier_token": slot.get("verifier_token"),
    }


async def kaggle_verifier_pool_balance_enricher(
    result: Dict[str, Any],
    engine: str,
    provider: Dict[str, Any],
) -> Dict[str, Any]:
    opts = parse_options(get_plugin_options(PLUGIN_NAME, provider) or get_current_plugin_options(PLUGIN_NAME))
    kgat_keys, seed_tokens = _load_keys_source(provider)
    state = _load_state(kgat_keys, seed_tokens)
    actives = _get_actives(state)

    refreshed_any = False
    if actives:
        with _proxy_ctx(provider):
            async with _make_pool_client(provider, timeout=10.0) as client:
                for slot in actives:
                    act_cred = str(slot.get("kgat") or "")
                    if act_cred and not act_cred.startswith("seed_"):
                        ok, rem, raw_q = await check_kaggle_quota(client, act_cred)
                        if ok:
                            q_details = _parse_quota_details(raw_q)
                            slot["quota_remaining"] = rem
                            slot["quota_daily"] = q_details.get("daily_remaining", rem)
                            slot["quota_monthly"] = q_details.get("monthly_remaining", 100.0)
                            slot["refill_until"] = q_details.get("refill_until")
                            slot["quota_raw"] = raw_q
                            refreshed_any = True
    if refreshed_any:
        _set_actives(state, actives)
        _save_state(state)

    target_slots = 1 if _resolve_pinned_kgat(kgat_keys, opts["pin_key"]) else max(1, int(opts.get("active_slots") or 1))
    valid_actives = [s for s in actives if _slot_valid(s)]
    if len(valid_actives) < target_slots or not _slot_valid(state.get("standby")):
        _trigger_bg_maintenance(kgat_keys, seed_tokens, opts, provider=provider)

    counts = _pool_counts(kgat_keys, state)
    actives_info = [info for info in (_format_slot_summary(s) for s in actives) if info]
    act_info = actives_info[0] if actives_info else None
    sb_info = _format_slot_summary(state.get("standby"))
    rem_usd = round(sum(s["quota_remaining_usd"] for s in actives_info), 2) if actives_info else 0.0
    total_usd = round(10.0 * max(1, len(actives_info)), 2)
    act_idx = act_info["index"] if act_info else "?"
    exp_min = act_info["expires_in_minutes"] if act_info else 0
    if len(actives_info) > 1:
        idx_tags = "/".join(f"#{s['index']}" for s in actives_info)
        slot_label = f"{len(actives_info)}活({idx_tags})"
    else:
        slot_label = f"主#{act_idx} ({exp_min}m)"

    enriched = dict(result or {})
    enriched["supported"] = True
    enriched["error"] = None
    enriched["value_type"] = "amount"
    enriched["available"] = rem_usd
    enriched["total"] = total_usd
    enriched["used"] = round(max(0.0, total_usd - rem_usd), 2)
    enriched["unit"] = "USD"
    enriched["tier"] = f"池{counts['total']}把(可用{counts['available']}/冷{counts['cooling']}) · {slot_label}"
    enriched["kaggle_pool"] = {
        "total_mother_keys": counts["total"],
        "available_keys": counts["available"],
        "cooling_keys": counts["cooling"],
        "invalid_keys": counts["invalid"],
        "kgat_bearer_count": counts["kgat_count"],
        "legacy_json_count": counts["legacy_json_count"],
        "pick_order": opts["pick_order"],
        "pin_key": opts["pin_key"] or "auto",
        "max_tokens_cap": opts["max_tokens_cap"],
        "active_slots": opts["active_slots"],
        "active": act_info,
        "actives": actives_info,
        "standby": sb_info,
    }
    enriched["raw"] = enriched["kaggle_pool"]
    return enriched


KAGGLE_POOL_QUOTA_DISPLAY = """
export default function render(ctx) {
    const { el, data, context } = ctx || {};
    if (!el) return;
    const mode = context?.mode || 'row';
    const pool = data?.kaggle_pool || context?.balance?.kaggle_pool || data?.raw || {};
    const act = pool?.active;
    const sb = pool?.standby;
    const tier = data?.tier || context?.balance?.tier || '';
    const total = pool?.total_mother_keys ?? 0;
    const avail = pool?.available_keys ?? total;
    const cool = pool?.cooling_keys ?? 0;
    if (mode === 'rack') {
        el.textContent = act ? `#${act.index ?? '?'}/${total} $${(act.quota_remaining_usd ?? 0).toFixed(0)}` : (tier || '');
        el.className = 'text-[10px] font-semibold font-mono text-emerald-500';
        return;
    }
    el.innerHTML = '';
    el.className = 'flex items-center gap-1 flex-wrap';
    if (total > 0) {
        const pBadge = document.createElement('span');
        pBadge.textContent = `池 ${total} (可用${avail}/冷${cool})`;
        pBadge.title = `KGAT Bearer: ${pool?.kgat_bearer_count ?? 0} | Legacy JSON: ${pool?.legacy_json_count ?? 0} | 失效: ${pool?.invalid_keys ?? 0}`;
        pBadge.className = 'text-[10px] font-semibold font-mono px-1.5 py-0.5 rounded text-cyan-400 bg-cyan-500/15';
        el.appendChild(pBadge);
    }
    const badge = document.createElement('span');
    const actives = Array.isArray(pool?.actives) && pool.actives.length > 0 ? pool.actives : (act ? [act] : []);
    const usd = actives.length > 1 ? (data?.available ?? 0) : (act?.quota_remaining_usd ?? data?.available ?? 0);
    const mins = act?.expires_in_minutes ?? 0;
    badge.textContent = actives.length > 1
        ? `${actives.length}活(${actives.map(s => '#' + s.index).join('/')}) · $${Number(usd).toFixed(2)}`
        : (act ? `主#${act.index} · $${Number(usd).toFixed(2)} · ${mins}m` : (tier || '未就绪'));
    badge.className = 'text-[10px] font-semibold font-mono px-1.5 py-0.5 rounded text-emerald-500 bg-emerald-500/15';
    if (act?.verifier_token) {
        badge.title = actives.map((s, i) => `Active${i + 1}(#${s.index} ${s.kgat_masked || ''}): ${s.verifier_token}`).join('\\n');
    }
    el.appendChild(badge);
    const mkBtn = (label, slot, cls) => {
        if (!slot?.verifier_token) return;
        const btn = document.createElement('button');
        btn.type = 'button';
        const shortTok = String(slot.verifier_token).slice(0, 16) + '...';
        btn.textContent = `${label}#${slot.index}:${shortTok}`;
        btn.title = `点击复制完整 Token (${slot.kgat_masked || ''}):\\n${slot.verifier_token}`;
        btn.className = `text-[10px] font-mono px-1.5 py-0.5 rounded border cursor-pointer ${cls}`;
        btn.onclick = (e) => {
            e.stopPropagation();
            if (navigator?.clipboard?.writeText) {
                navigator.clipboard.writeText(slot.verifier_token);
                const old = btn.textContent;
                btn.textContent = `✓ 已复制 #${slot.index}`;
                setTimeout(() => { btn.textContent = old; }, 1500);
            }
        };
        el.appendChild(btn);
    };
    actives.forEach((s, i) => mkBtn(actives.length > 1 ? `主${i + 1}` : '主', s, 'border-blue-500/40 bg-blue-500/10 text-blue-400 hover:bg-blue-500/20'));
    mkBtn('备', sb, 'border-purple-500/40 bg-purple-500/10 text-purple-400 hover:bg-purple-500/20');
}
"""


def setup(manager):
    register_request_interceptor(
        interceptor_id=_REQ_ID,
        callback=kaggle_verifier_pool_request_interceptor,
        priority=200,
        plugin_name=PLUGIN_NAME,
        overwrite=True,
        metadata={"description": "Kaggle 12h 裁判号池用1备1注入与 max_tokens 封顶"},
    )
    register_response_interceptor(
        interceptor_id=_RESP_ID,
        callback=kaggle_verifier_pool_response_interceptor,
        priority=20,
        plugin_name=PLUGIN_NAME,
        overwrite=True,
        metadata={"description": "Kaggle 额度耗尽 0 秒切换热备卡并按 refillTime 冷却"},
    )
    register_balance_enricher(
        enricher_id=_BAL_ID,
        callback=kaggle_verifier_pool_balance_enricher,
        priority=20,
        plugin_name=PLUGIN_NAME,
        overwrite=True,
        metadata={"description": "Kaggle 裁判号池容量/冷却统计与当前临时 Token 查看"},
    )
    try:
        from core.ui_slots.registry import register_ui_slot
        register_ui_slot(
            slot_id=f"{PLUGIN_NAME}.quota_display",
            slot="quota_display",
            script=KAGGLE_POOL_QUOTA_DISPLAY,
            source=PLUGIN_NAME,
            priority=80,
            engines=["gemini", "openai", "claude", "anthropic", "openai-responses"],
            auth_types=["api_key"],
            enabled_plugin=PLUGIN_NAME,
        )
    except Exception as exc:
        logger.warning(f"[{PLUGIN_NAME}] register_ui_slot failed: {exc}")


def teardown(manager):
    unregister_request_interceptor(_REQ_ID)
    unregister_response_interceptor(_RESP_ID)
    unregister_balance_enricher(_BAL_ID)
    try:
        from core.ui_slots.registry import unregister_ui_slot
        unregister_ui_slot(f"{PLUGIN_NAME}.quota_display")
    except Exception:
        pass
