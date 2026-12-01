"""
认证与限流模块

提供全局的 HTTPBearer、安全校验和速率限制依赖。
所有路由建议只从此模块导入 verify_api_key / verify_admin_api_key / rate_limit_dependency。
"""

from typing import Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from core.ip_blacklist import (
    extract_client_ip,
    get_client_ip_from_request_info,
    is_global_ip_blocked,
    is_key_ip_blocked,
    raise_ip_blocked,
)
from core.log_config import logger
from core.initialization import ensure_initialized, require_initialized
from utils import InMemoryRateLimiter

# 全局安全方案和速率限制器
security = HTTPBearer(auto_error=False)  # 设置 auto_error=False 以便我们自己处理缺失的情况
rate_limiter = InMemoryRateLimiter()
MAX_API_TOKEN_LENGTH = 8192


def normalize_extracted_token(raw_token: Optional[str]) -> Optional[str]:
    """裁剪首尾空白并校验合理长度上限，避免空字符串覆盖 Bearer 或超大 Header 放大哈希开销。"""
    if not isinstance(raw_token, str):
        return None
    cleaned = raw_token.strip()
    if not cleaned or len(cleaned) > MAX_API_TOKEN_LENGTH:
        return None
    return cleaned


def parse_bearer_authorization(auth_header: Optional[str]) -> Optional[str]:
    """严格解析 Authorization: Bearer <token>，忽略 Basic 等其他认证方案并兼容多空格。"""
    if not isinstance(auth_header, str):
        return None
    scheme, sep, param = auth_header.strip().partition(" ")
    if not sep or scheme.lower() != "bearer":
        return None
    return normalize_extracted_token(param)


async def _extract_token(request: Request, credentials: Optional[HTTPAuthorizationCredentials] = None) -> Optional[str]:
    """
    从请求中提取 API token，支持两种方式：
    1. x-api-key 头部
    2. Authorization: Bearer <token>
    """
    # 优先使用非空 x-api-key
    x_api_key = normalize_extracted_token(request.headers.get("x-api-key"))
    if x_api_key:
        return x_api_key

    # 其次使用 Authorization Bearer
    if credentials and credentials.credentials:
        scheme = getattr(credentials, "scheme", "Bearer") or "Bearer"
        if str(scheme).lower() == "bearer":
            cred_token = normalize_extracted_token(credentials.credentials)
            if cred_token:
                return cred_token

    # 最后尝试手动解析 Authorization 头（仅接受 Bearer）
    return parse_bearer_authorization(request.headers.get("Authorization"))


_DEFAULT_UNLIMITED_RATE = [(999999, 60)]


async def rate_limit_dependency(request: Request):
    """
    全局速率限制依赖

    根据 app.state.global_rate_limit 对所有请求进行限流。
    """
    app = request.app
    global_limit = getattr(app.state, "global_rate_limit", None)
    if not global_limit or global_limit == _DEFAULT_UNLIMITED_RATE:
        return
    if await rate_limiter.is_rate_limited("global", global_limit):
        raise HTTPException(status_code=429, detail="Too many requests")


def compute_admin_api_keys(api_keys_db: list) -> list[str]:
    """计算允许作为管理员明文凭证的 API Key 列表（绝不包含显式 role='user' 的 Key）。"""
    if not isinstance(api_keys_db, list) or not api_keys_db:
        return []
    admin_keys = [
        str(item.get("api"))
        for item in api_keys_db
        if isinstance(item, dict) and item.get("api") and "admin" in str(item.get("role", "") or "").lower()
    ]
    if admin_keys:
        return admin_keys
    if len(api_keys_db) == 1 and isinstance(api_keys_db[0], dict) and api_keys_db[0].get("api"):
        first_role = str(api_keys_db[0].get("role", "") or "").strip().lower()
        if not first_role:
            return [str(api_keys_db[0]["api"])]
    return []


def _resolve_admin_api_index(app) -> Optional[int]:
    """从当前 app.state.api_keys_db 中解析 admin key 的索引。

    说明：
    - 管理控制台使用 JWT 登录（/auth/login）。
    - 但网关的 /v1 端点鉴权/统计仍以“配置中的 API Key”作为计费/分组依据。
    - 因此当收到 admin JWT 时，需要把它映射到某个 admin API Key 的 api_index。
    """

    api_keys_db = getattr(app.state, "api_keys_db", None) or []
    if not isinstance(api_keys_db, list):
        return None

    admin_keys = compute_admin_api_keys(api_keys_db)
    for i, item in enumerate(api_keys_db):
        if isinstance(item, dict) and item.get("api") and str(item["api"]) in admin_keys:
            return i

    return None


def resolve_api_key_index(app, token: Optional[str]) -> Optional[int]:
    """O(1) 查找 token 在 app.state.api_list 中的下标，列表变更或原地修改时自动重建缓存。"""
    if not token or not isinstance(token, str) or len(token) > MAX_API_TOKEN_LENGTH or app is None:
        return None
    state = getattr(app, "state", None)
    if state is None:
        return None
    api_list = getattr(state, "api_list", None)
    if not isinstance(api_list, list) or not api_list:
        return None

    cached = getattr(state, "_api_list_index_cache", None)
    list_len = len(api_list)
    if cached is None or cached[0] is not api_list or cached[1] != list_len:
        index_map = {k: i for i, k in enumerate(api_list)}
        cached = (api_list, list_len, index_map)
        setattr(state, "_api_list_index_cache", cached)
    else:
        index_map = cached[2]

    idx = index_map.get(token)
    if idx is not None and 0 <= idx < list_len and api_list[idx] == token:
        return idx

    # 防御原地替换元素的测试场景：若缓存未命中或位置失配，做一次兜底校验并同步缓存
    if idx is not None:
        index_map = {k: i for i, k in enumerate(api_list)}
        setattr(state, "_api_list_index_cache", (api_list, list_len, index_map))
        return index_map.get(token)
    return None


def is_api_key_disabled(app, api_index: Optional[int]) -> bool:
    """检查 api_keys 条目是否被管理员禁用。未设置 enabled 字段视为启用。"""
    if api_index is None:
        return False
    try:
        entry = app.state.api_keys_db[api_index]
    except Exception:
        return False
    return isinstance(entry, dict) and entry.get("enabled", True) is False


def _is_admin_jwt_token(token: Optional[str]) -> bool:
    """判断 token 是否是管理控制台 JWT（用于禁用检查的控制台豁免）。"""
    try:
        from core.jwt_utils import is_admin_jwt
        return bool(token) and is_admin_jwt(token)
    except Exception:
        return False


def _resolve_request_client_ip(request: Optional[Request]) -> Optional[str]:
    """优先从中间件上下文获取客户端 IP；对于未经过 /v1 中间件的路由（如 /auth/*），回退直接解析 Request。"""
    ip = get_client_ip_from_request_info()
    if ip:
        return ip
    if request is None:
        return None
    client = getattr(request, "client", None)
    return extract_client_ip(getattr(request, "headers", None), getattr(client, "host", None) or None)


async def verify_api_key(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> int:
    """
    验证普通 API Key 并返回其在配置中的索引

    支持：
    - x-api-key 头部
    - Authorization: Bearer <api_key>

    兼容：
    - 管理控制台的 admin JWT（Authorization: Bearer <jwt>）
      会被映射到配置中的 admin API Key 的 api_index。
    """
    await ensure_initialized(request.app)
    token = await _extract_token(request, credentials)
    client_ip = _resolve_request_client_ip(request)
    return authenticate_api_key_token(request.app, token, client_ip, request=request)


async def verify_admin_api_key(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> str:
    """验证管理员凭证。

    兼容两种方式：
    1) 传统：admin API Key（Authorization Bearer / x-api-key）
    2) 新方式：JWT（Authorization: Bearer <jwt>，payload.role=admin）

    返回：原始 token 字符串（可能是 api key 或 jwt）。
    """

    app = request.app
    await ensure_initialized(app)

    token = await _extract_token(request, credentials)
    client_ip = _resolve_request_client_ip(request)
    if is_global_ip_blocked(app, client_ip):
        # 修改原因：管理接口同样属于请求入口，全局 IP 黑名单应覆盖管理员凭证。
        # 修改方式：在 JWT 或 admin key 校验前检查全局黑名单。
        # 目的：被全局禁止的 IP 不能绕过管理接口修改配置。
        raise_ip_blocked()

    if not token or not isinstance(token, str) or len(token) > MAX_API_TOKEN_LENGTH:
        raise HTTPException(status_code=403, detail="Invalid or missing credentials")

    # 1) 先尝试当作 JWT
    try:
        from core.jwt_utils import is_admin_jwt

        if is_admin_jwt(token):
            admin_index = _resolve_admin_api_index(app)
            if admin_index is not None:
                # 修改原因：admin JWT 映射到 admin API Key 时，除了自身黑名单，还应继承父级 Key 的 IP 黑名单策略。
                # 修改方式：统一调用 check_key_ancestry_access(..., admin_jwt=True)，豁免 Key 禁用开关但完整检查祖先链 IP 黑名单。
                # 目的：防止子级 admin Key 绕过父级 Key 配置的 IP 访问限制。
                check_key_ancestry_access(app, admin_index, client_ip, admin_jwt=True)
            return token
    except HTTPException:
        # 修改原因：JWT 分支中可能抛出 IP 黑名单拦截错误，不能被宽泛异常处理吞掉。
        # 修改方式：先单独重新抛出 HTTPException，再处理 jwt 模块不可用等普通异常。
        # 目的：确保 admin JWT 命中 Key 级 IP 黑名单时直接返回 ip_blocked。
        raise
    except Exception:
        # jwt 模块不可用/异常则继续按 api key 处理
        pass

    # 2) 回退按 admin API key 处理
    return authenticate_admin_api_key_token(app, token, client_ip)

def check_key_ancestry_access(app, api_index: int, client_ip, *, admin_jwt: bool = False) -> None:
    """Check activation and IP policy without replacing the caller identity."""
    keys = app.state.api_keys_db
    entry = keys[api_index]

    # 快路径：无父级继承关系的根 Key 直接检查自身，避免每次请求构造字典与祖先链列表
    if isinstance(entry, dict) and not entry.get("parent_id") and not entry.get("_ancestor_keys"):
        if entry.get("enabled", True) is False and not admin_jwt:
            raise HTTPException(status_code=403, detail="API Key has been disabled")
        if is_key_ip_blocked(app, api_index, client_ip):
            raise_ip_blocked()
        return

    from core.key_hierarchy import key_chain

    state = app.state
    cached = getattr(state, "_key_ancestry_cache", None)
    keys_len = len(keys)
    if cached is None or cached[0] is not keys or cached[1] != keys_len:
        indices = {key['api']: index for index, key in enumerate(keys) if isinstance(key, dict) and 'api' in key}
        hierarchy_cfg = {"api_keys": keys}
        cached = (keys, keys_len, indices, hierarchy_cfg)
        setattr(state, "_key_ancestry_cache", cached)
    else:
        indices = cached[2]
        hierarchy_cfg = cached[3]

    for key in key_chain(hierarchy_cfg, entry['api']):
        index = indices[key['api']]
        if is_api_key_disabled(app, index) and not admin_jwt:
            raise HTTPException(status_code=403, detail="API Key has been disabled")
        if is_key_ip_blocked(app, index, client_ip):
            raise_ip_blocked()


def authenticate_api_key_token(
    app,
    token: Optional[str],
    client_ip: Optional[str],
    request: Optional[Request] = None,
) -> int:
    """统一校验普通/方言请求的 API Key（含全局与 Key 级 IP 黑名单、BYOK 前缀、Admin JWT、Key 禁用检查与统计身份回写）。"""
    require_initialized(app)
    if is_global_ip_blocked(app, client_ip):
        raise_ip_blocked()

    if not token or not isinstance(token, str) or len(token) > MAX_API_TOKEN_LENGTH:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")

    from core.byok import (
        get_byok_prefixes,
        is_byok_api_key,
        resolve_byok_token,
        store_byok_request_state,
        update_request_info_auth,
    )
    from core.jwt_utils import is_admin_jwt

    api_list = getattr(app.state, "api_list", [])
    api_index: Optional[int] = resolve_api_key_index(app, token)
    token_for_stats = token
    byok_real_key: Optional[str] = None
    byok_template_key: Optional[str] = None

    if api_index is not None and is_byok_api_key(getattr(app.state, "api_keys_db", []), api_index):
        # BYOK 模板 key 不能直接作为客户端 key 使用，必须走前缀解析。
        api_index = None

    if api_index is None:
        byok_result = resolve_byok_token(token, get_byok_prefixes(app))
        if byok_result is not None:
            api_index, byok_template_key, byok_real_key = byok_result
            token_for_stats = byok_template_key

    if api_index is None and is_admin_jwt(token):
        api_index = _resolve_admin_api_index(app)
        if api_index is not None and 0 <= api_index < len(api_list):
            token_for_stats = api_list[api_index]

    if api_index is None:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")

    check_key_ancestry_access(app, api_index, client_ip, admin_jwt=_is_admin_jwt_token(token))

    if request is not None:
        store_byok_request_state(
            request,
            byok_real_key=byok_real_key,
            template_key=byok_template_key,
            token_for_stats=token_for_stats,
        )
        update_request_info_auth(app, api_index, token_for_stats, byok_real_key, byok_template_key)
        from core.middleware import request_info
        from core.key_hierarchy import snapshot_key_ancestry
        info = request_info.get()
        if info and getattr(request, 'scope', {}).get('type') != 'websocket':
            snapshot_key_ancestry(info, app.state.api_keys_db[api_index])

    return api_index


def authenticate_admin_api_key_token(app, token: Optional[str], client_ip: Optional[str], *, require_explicit_role=False) -> str:
    """Static admin credential only; setup recovery is the sole caller bypassing readiness."""
    if is_global_ip_blocked(app, client_ip):
        raise_ip_blocked()
    if not token or not isinstance(token, str) or len(token) > MAX_API_TOKEN_LENGTH:
        raise HTTPException(status_code=403, detail="Invalid or missing credentials")
    api_list = app.state.api_list

    from core.byok import is_byok_api_key

    api_index: Optional[int] = resolve_api_key_index(app, token)
    if api_index is not None and is_byok_api_key(getattr(app.state, "api_keys_db", []), api_index):
        # BYOK 配置中的 byok-xxx-* 是本地模板身份，不是可直接使用的完整客户端 key。
        api_index = None

    if api_index is None:
        raise HTTPException(status_code=403, detail="Invalid or missing credentials")

    # 禁用的 admin Key 同样不能用于管理接口（JWT 路径已在上方提前返回，不受影响）
    check_key_ancestry_access(app, api_index, client_ip)

    if is_key_ip_blocked(app, api_index, client_ip):
        # 修改原因：admin API Key 也可以配置 Key 级 IP 黑名单。
        # 修改方式：普通 admin key 匹配成功后按 api_index 检查预解析黑名单。
        # 目的：管理端和用户端都遵守同一层级的访问控制规则。
        raise_ip_blocked()

    if token not in compute_admin_api_keys(app.state.api_keys_db):
        raise HTTPException(status_code=403, detail="Permission denied")
    return token


# Shared public helpers retain all existing local entry points.
extract_token = _extract_token
is_admin_jwt_token = _is_admin_jwt_token


def list_admin_api_keys(conf_or_keys) -> list[str]:
    keys = conf_or_keys.get("api_keys", []) if isinstance(conf_or_keys, dict) else conf_or_keys
    return compute_admin_api_keys(keys)


def select_admin_api_key(conf_or_keys) -> Optional[str]:
    keys = list_admin_api_keys(conf_or_keys)
    return keys[0] if keys else None
