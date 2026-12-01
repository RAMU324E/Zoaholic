import base64
import hashlib
import hmac
import os


# 说明：
# - 不引入额外依赖（如 passlib/bcrypt），使用标准库 PBKDF2-HMAC。
# - 存储格式：pbkdf2_sha256$<iterations>$<salt_b64>$<hash_b64>

_DEFAULT_ITERATIONS = 120_000
_MIN_ITERATIONS = 1
_MAX_ITERATIONS = 2_000_000
_MAX_PASSWORD_INPUT_CHARS = 4096
_DUMMY_PASSWORD_HASH = (
    f"pbkdf2_sha256${_DEFAULT_ITERATIONS}$"
    f"{base64.b64encode(b'miora-dummy-salt').decode('ascii')}$"
    f"{base64.b64encode(b'0' * 32).decode('ascii')}"
)


def hash_password(password: str | None, *, iterations: int = _DEFAULT_ITERATIONS) -> str:
    if password is None:
        raise ValueError("password is required")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not (_MIN_ITERATIONS <= iterations <= _MAX_ITERATIONS):
        raise ValueError("iterations out of allowed range")
    password_bytes = password.encode("utf-8")

    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password_bytes, salt, iterations)

    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"pbkdf2_sha256${iterations}${salt_b64}${dk_b64}"


def verify_password(password: str, password_hash: str | None) -> bool:
    if not password_hash or not isinstance(password_hash, str) or len(password_hash) > 1024:
        return False
    if password is not None and not isinstance(password, str):
        return False
    if isinstance(password, str) and len(password) > _MAX_PASSWORD_INPUT_CHARS:
        return False

    try:
        scheme, iterations_s, salt_b64, dk_b64 = password_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iterations_s)
        if not (_MIN_ITERATIONS <= iterations <= _MAX_ITERATIONS):
            return False
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        if not salt or not expected:
            return False
    except Exception:
        return False

    password_bytes = (password or "").encode("utf-8")
    actual = hashlib.pbkdf2_hmac("sha256", password_bytes, salt, iterations)

    return hmac.compare_digest(actual, expected)


def verify_user_credentials(
    expected_username: str | None,
    password_hash: str | None,
    candidate_username: str | None,
    candidate_password: str | None,
) -> bool:
    """常量时间校验用户名与密码，消除通过响应耗时枚举管理员用户名的侧信道。"""
    target_hash = password_hash if (isinstance(password_hash, str) and password_hash) else _DUMMY_PASSWORD_HASH
    pwd_ok = verify_password(candidate_password or "", target_hash)
    if not isinstance(expected_username, str) or not isinstance(candidate_username, str) or not password_hash:
        return False
    user_ok = hmac.compare_digest(
        expected_username.encode("utf-8"),
        candidate_username.encode("utf-8"),
    )
    return user_ok and pwd_ok
