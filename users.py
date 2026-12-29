#!/usr/bin/env python3
"""
users.py — 用户表 + 登录态 + 权限判断。

**两个系统共用一份**（rag-on-book 和 gitchat 都在公网上，都需要"这是谁的会话"）。
用户库存哪：`USERS_DB_PATH` 环境变量，默认 rag-on-book/data/users.db。
gitchat 通过 `RAGBOOK_USERS_DB_PATH` 指到同一个文件 —— 两个进程共享同一份用户表，
admin 在哪儿登录都能用。

设计约束：
  1. 密码用 **PBKDF2-HMAC-SHA256 + 每用户随机 salt**（hashlib 标准库，零新依赖）。
     不引 bcrypt/argon2 —— 那是新依赖，而这里要防的是"别人看到明文密码"，
     不是防离线爆破到极致。迭代次数 200k 是哈希开销和登录延迟的平衡点。
  2. **user_id 从 1 开始**。0 是哨兵值，表示"没有归属"（存量会话）。
     用户表里永远不会出现 id=0。
  3. 登录态用 Flask session cookie（signed）。**secret_key 从环境变量读，不写死**
     —— 写死的 secret 意味着任何人能伪造登录态。
  4. admin 权限是 users 表上的一个布尔列，不是单独的 role 表 —— 两种角色不值得一张表。

权限模型（2026-12-28 用户拍板）：
  - 普通用户：只看自己的会话，只能开自己的对话，只能删自己的会话
  - admin：能看到并**延续无归属（user_id=0）的会话**（存量 197 个都是这种），
    也能删除任何人的会话
  - admin 的会话列表显示**全部**会话，每行标归属徽章 —— 否则 admin
    找不到别人的会话去删
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import time

# ---------- 配置 ----------

_PBKDF2_ROUNDS = 200_000
_SALT_BYTES = 16

# 用户库路径 —— 两个应用共享同一个文件
_DEFAULT_DB = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "users.db")
DB_PATH = os.environ.get("RAGBOOK_USERS_DB_PATH") or _DEFAULT_DB

# 无归属会话的哨兵 user_id
NO_OWNER = 0


def _db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)  # autocommit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with _db() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,   -- 从 1 开始
                username   TEXT NOT NULL UNIQUE,
                pw_hash    TEXT NOT NULL,      -- pbkdf2$<rounds>$<salt_hex>$<hash_hex>
                is_admin   INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
        """)


# ---------- 密码 ----------

def hash_password(password: str, *, rounds: int = _PBKDF2_ROUNDS) -> str:
    """明文密码 → 存储串。格式 pbkdf2$rounds$salt_hex$hash_hex。"""
    salt = secrets.token_bytes(_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    return f"pbkdf2${rounds}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """校验明文密码。格式不对或用户不存在都返回 False（不泄露原因）。"""
    try:
        algo, rounds, salt_hex, hash_hex = stored.split("$")
        if algo != "pbkdf2":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"),
            bytes.fromhex(salt_hex), int(rounds))
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(dk.hex(), hash_hex)


# ---------- 用户 CRUD ----------

def create_user(username: str, password: str, is_admin: bool = False) -> dict:
    """建用户。用户名重复 → 抛 ValueError。"""
    username = (username or "").strip()
    if not username:
        raise ValueError("用户名不能为空")
    if not password:
        raise ValueError("密码不能为空")
    init_db()
    with _db() as c:
        try:
            cur = c.execute(
                "INSERT INTO users(username, pw_hash, is_admin, created_at) VALUES(?,?,?,?)",
                (username, hash_password(password), 1 if is_admin else 0, time.time()),
            )
        except sqlite3.IntegrityError:
            raise ValueError(f"用户名已存在: {username}")
        return {"id": cur.lastrowid, "username": username, "is_admin": bool(is_admin)}


def get_user(uid: int) -> dict | None:
    if not uid:
        return None
    with _db() as c:
        row = c.execute(
            "SELECT id, username, is_admin FROM users WHERE id=?", (uid,)).fetchone()
    return _row_to_user(row)


def get_user_by_name(username: str) -> dict | None:
    with _db() as c:
        row = c.execute(
            "SELECT id, username, is_admin FROM users WHERE username=?", (username,)).fetchone()
    return _row_to_user(row)


def list_users() -> list[dict]:
    with _db() as c:
        rows = c.execute(
            "SELECT id, username, is_admin FROM users ORDER BY id").fetchall()
    return [_row_to_user(r) for r in rows]


def _row_to_user(row) -> dict | None:
    if row is None:
        return None
    return {"id": row["id"], "username": row["username"], "is_admin": bool(row["is_admin"])}


def delete_user(uid: int) -> bool:
    """删用户。**不动他的会话** —— 会话归 user_id 保留，
    用户没了会话还在（admin 仍能删，列表里显示为「已注销用户」）。"""
    with _db() as c:
        cur = c.execute("DELETE FROM users WHERE id=?", (uid,))
        return cur.rowcount > 0


def authenticate(username: str, password: str) -> dict | None:
    """用户名 + 密码 → 用户 dict。失败返回 None。"""
    with _db() as c:
        row = c.execute(
            "SELECT id, username, pw_hash, is_admin FROM users WHERE username=?",
            ((username or "").strip(),)).fetchone()
    if not row:
        # 用户不存在时也跑一遍 pbkdf2 —— 否则"用户名不存在"比"密码错"快得多，
        # 能被用来枚举用户名。
        hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"),
                            b"\x00" * _SALT_BYTES, _PBKDF2_ROUNDS)
        return None
    if not verify_password(password or "", row["pw_hash"]):
        return None
    return {"id": row["id"], "username": row["username"], "is_admin": bool(row["is_admin"])}


# ---------- 登录态 ----------

def current_user() -> dict | None:
    """当前登录用户（从 Flask session cookie 读）。没登录 → None。

    ⚠️ 必须在 Flask 请求上下文里调用。
    """
    from flask import session  # 局部 import —— users.py 不该硬依赖 flask
    uid = session.get("uid")
    if not uid:
        return None
    return get_user(uid)


# ---------- 主 token 直通（admin 的免登录通道） ----------

# 各 app 注册自己的主 token 校验函数。注册了之后，
# 带对主 token 的请求一律**当成 admin** —— 这样 admin 不必登录，
# 也能延续无归属的存量会话、删任何人的会话。
_token_checker = None


def set_token_checker(fn) -> None:
    """注册主 token 校验函数（各 app 启动时调一次）。

    fn() -> bool：带对 token 返回 True。
    """
    global _token_checker
    _token_checker = fn


def admin_user() -> dict:
    """admin 用户对象。

    ⚠️ **users 表里必须真的有一行 admin** —— 启动时 ensure_admin() 会建。
    找不到就抛异常，**不返回 id=0 的合成 admin** ——
    id=0 是"无归属"哨兵值，合成 admin 会让 admin 新建的会话
    看起来像"无归属"，把整个权限模型搅乱。
    """
    u = get_user_by_name("admin")
    if not u:
        raise RuntimeError(
            "users 表里没有 admin 用户 —— 启动时应该调 ensure_admin()")
    return u


def effective_user() -> dict | None:
    """**当前请求的有效用户** —— 所有 API 都应该用这个，不是 current_user()。

    判定顺序：
      1. 带了主 token → admin（免登录通道）
      2. 否则看登录态 cookie
      3. 都没有 → None（未登录）
    """
    if _token_checker is not None:
        try:
            if _token_checker():
                return admin_user()
        except RuntimeError:
            # admin 用户不存在 —— 后面 ensure_admin() 会建。
            # 这里不能 500，得让请求继续走（会被判成未登录 → 401）。
            pass
        except Exception:
            pass   # token 校验抛错 = 没带 token，不是 500
    return current_user()


def login(user: dict) -> None:
    """写登录态。"""
    from flask import session
    session.clear()
    session["uid"] = user["id"]
    session.permanent = True


def logout() -> None:
    """清登录态。"""
    from flask import session
    session.clear()


def is_admin(user: dict | None) -> bool:
    return bool(user and user.get("is_admin"))


# ---------- Flask app 配置 ----------

def configure_app(app) -> None:
    """给 Flask app 配好登录态所需的东西。**两个应用的 app 都要调这个**。

    生产入口是各自的 server.py（不是 web.py），两边各有一个 Flask 实例 ——
    secret_key 必须两处一致，否则 A 系统登录了 B 系统不认。

    secret_key 来源优先级：
      1. 环境变量 SECRET_KEY / RAGBOOK_SECRET_KEY  ← 生产必须设这个
      2. 随机生成（临时）—— 重启后登录态失效，但功能可用
    """
    app.secret_key = os.environ.get("SECRET_KEY") or os.environ.get("RAGBOOK_SECRET_KEY")
    if not app.secret_key:
        app.secret_key = os.urandom(32)     # 临时值 —— 重启后登录态失效
        app.config["_SECRET_IS_EPHEMERAL"] = True
    else:
        app.config["_SECRET_IS_EPHEMERAL"] = False
    app.permanent_session_lifetime = 14 * 24 * 3600   # 登录保持 14 天
    # cookie 加固：httponly 防 JS 读，samesite=lax 防 CSRF（跨站发请求）
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )


def secret_is_ephemeral() -> bool:
    """secret_key 是临时的（没设环境变量）—— 启动时该警告。"""
    return not (os.environ.get("SECRET_KEY") or os.environ.get("RAGBOOK_SECRET_KEY"))


# ---------- 会话归属判断（权限模型的单一来源） ----------

def can_see_session(user: dict | None, owner_id: int) -> bool:
    """能不能看到这个会话。

    - admin：全部能看（含别人的、无归属的）
    - 普通用户：只有自己的
    - 未登录：什么都看不到
    """
    if not user:
        return False
    if is_admin(user):
        return True
    return owner_id == user["id"]


def can_delete_session(user: dict | None, owner_id: int) -> bool:
    """能不能删这个会话。

    - admin：能删任何人的
    - 普通用户：只能删自己的
    """
    if not user:
        return False
    if is_admin(user):
        return True
    return owner_id == user["id"]


def can_continue_session(user: dict | None, owner_id: int) -> bool:
    """能不能**继续**这个会话（接着聊）。

    - admin：能延续无归属（user_id=0）的会话 —— 这是存量 197 个会话的归属
    - 普通用户：只能继续自己的
    - admin 也能继续别人的（他本来就是全局管理员）
    """
    if not user:
        return False
    if is_admin(user):
        return True
    return owner_id == user["id"]


def owner_label(owner_id: int, users: list[dict] | None = None) -> str:
    """归属徽章的文案。"""
    if owner_id == NO_OWNER:
        return "未归属"
    if users:
        for u in users:
            if u["id"] == owner_id:
                return u["username"]
    return f"用户 {owner_id}"


def ensure_admin(username: str = "admin", password: str | None = None) -> dict:
    """确保有一个 admin 用户存在。没有就建。

    密码从环境变量 ADMIN_PASSWORD 读；没设就用随机生成的并打印出来
    （一次性，让管理员自己改）—— **绝不写死默认密码**。

    **两个应用同时启动时会竞争** —— 所以创建失败（用户名已存在）要当成成功，
    不能抛异常把服务搞挂。
    """
    init_db()
    existing = get_user_by_name(username)
    if existing:
        # 已存在的 admin 不改密码 —— 每次重启都改会让管理员抓狂
        return existing
    pw = password or os.environ.get("ADMIN_PASSWORD")
    if not pw:
        pw = secrets.token_urlsafe(12)
    try:
        u = create_user(username, pw, is_admin=True)
        print(f"[users] 已创建 admin 用户 '{username}' (id={u['id']})")
        if not password and not os.environ.get("ADMIN_PASSWORD"):
            print(f"[users] admin 初始密码: {pw}")
            print("[users] 请立刻改密码 —— 这个密码只打印这一次")
        return u
    except ValueError:
        # 另一个进程刚建好 —— 竞争条件，不是错误
        existing = get_user_by_name(username)
        if existing:
            return existing
        raise
