"""HTTP header 合并与客户端 IP 提取。"""

import os
from typing import Any, Optional
from ipaddress import ip_address, ip_network


_DEFAULT_TRUSTED_PROXIES = (
    ip_network("127.0.0.0/8"),
    ip_network("10.0.0.0/8"),
    ip_network("172.16.0.0/12"),
    ip_network("192.168.0.0/16"),
    ip_network("::1/128"),
    ip_network("fc00::/7"),
)
_TRUSTED_PROXY_CACHE: tuple[str, bool, tuple[Any, ...]] | None = None


def _is_trusted_proxy(peer_host: str | None) -> bool:
    """检查直连上游节点是否位于受信任反代白名单网段内。"""
    global _TRUSTED_PROXY_CACHE
    if not peer_host or peer_host == "unknown":
        return False
    raw_env = (os.getenv("TRUSTED_PROXIES") or "").strip()
    if _TRUSTED_PROXY_CACHE is None or _TRUSTED_PROXY_CACHE[0] != raw_env:
        if raw_env == "*":
            _TRUSTED_PROXY_CACHE = (raw_env, True, ())
        elif raw_env.lower() in ("none", "false", "0"):
            _TRUSTED_PROXY_CACHE = (raw_env, False, ())
        elif raw_env:
            nets = []
            for item in raw_env.split(","):
                item = item.strip()
                if not item:
                    continue
                try:
                    nets.append(ip_network(item, strict=False))
                except ValueError:
                    pass
            _TRUSTED_PROXY_CACHE = (raw_env, False, tuple(nets))
        else:
            _TRUSTED_PROXY_CACHE = (raw_env, False, _DEFAULT_TRUSTED_PROXIES)
    _, trust_all, trusted_nets = _TRUSTED_PROXY_CACHE
    if trust_all:
        return True
    try:
        addr = ip_address(peer_host.strip())
    except ValueError:
        return False
    return any(addr in net for net in trusted_nets)


# 迁移说明：
# 修改原因：该模块承载业务逻辑，不应继续放在 utils_pkg 这种通用工具包中。
# 修改方式：按照 Scout 的归位方案迁移到 core 对应业务模块，并只调整必要的内部导入路径。
# 目的：让业务代码按领域归属维护，同时保留根 utils.py 和 utils_pkg shim 的旧导入兼容性。
def has_header_case_insensitive(headers: dict, key: str) -> bool:
    """大小写无关地检查请求头是否存在。"""
    if not isinstance(headers, dict):
        return False

    key_lower = str(key).lower()
    return any(str(existing_key).lower() == key_lower for existing_key in headers.keys())


def _set_header_case_insensitive(headers: Optional[dict], key: str, value) -> None:
    """大小写无关地写入请求头，避免 Content-Type/content-type 一类重复键。"""
    if not isinstance(headers, dict):
        return

    key_str = str(key)
    key_lower = key_str.lower()
    target_key = None

    for existing_key in headers.keys():
        if str(existing_key).lower() == key_lower:
            target_key = existing_key
            break

    normalized_value = ",".join(str(i) for i in value) if isinstance(value, list) else str(value)

    if target_key is None:
        headers[key_str] = normalized_value
    else:
        headers[target_key] = normalized_value


def apply_custom_headers(headers: dict, custom_headers: Optional[dict]) -> None:
    """将渠道自定义 headers 合并到请求头中。

    custom_headers 的值支持两种格式：
    - str: 直接设置
    - list[str]: 用逗号拼接后设置（符合 RFC 7230 §3.2.2）

    示例::
        {"anthropic-beta": ["val1", "val2"]}  →  "anthropic-beta": "val1,val2"
        {"X-Custom": "abc"}                   →  "X-Custom": "abc"
    """
    if not isinstance(custom_headers, dict):
        return
    for k, v in custom_headers.items():
        if v is None:
            continue
        # 值为 "null" 字符串时删除该 header（用于屏蔽渠道硬编码的头）
        if isinstance(v, str) and v.strip().lower() == "null":
            key_lower = str(k).lower()
            for existing_key in list(headers.keys()):
                if str(existing_key).lower() == key_lower:
                    del headers[existing_key]
                    break
            continue
        _set_header_case_insensitive(headers, k, v)


def extract_client_ip(headers: Any, fallback_host: str | None = None) -> str:
    """统一从请求头提取真实客户端 IP（默认 X-Forwarded-For 最右跳 > X-Real-IP > fallback；仅显式开启 TRUST_CF_CONNECTING_IP 时优先 CF-Connecting-IP）。"""
    if headers is not None and (fallback_host is None or _is_trusted_proxy(fallback_host)):
        if os.getenv("TRUST_CF_CONNECTING_IP", "").strip().lower() in ("1", "true", "yes"):
            cf_ip = (headers.get("cf-connecting-ip") or "").strip()
            if cf_ip:
                return cf_ip
        forwarded_for = headers.get("x-forwarded-for")
        if forwarded_for:
            hops = [part.strip() for part in str(forwarded_for).split(",") if part.strip()]
            if hops:
                return hops[-1]
        real_ip = (headers.get("x-real-ip") or "").strip()
        if real_ip:
            return real_ip
    return fallback_host or "unknown"
