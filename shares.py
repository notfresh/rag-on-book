#!/usr/bin/env python3
"""分享快照：把会话里的若干轮对话固化成**不可变副本**，用哈希当令牌。

设计约束（均来自用户拍板）：
  1. 快照独立存储 —— 原会话被删，分享页照样能看。分享页不引用 messages 表。
  2. 令牌 = sha256(前缀 + 会话id + 排序后的消息id) 前 20 位。
     幂等：同一批轮次重复分享返回同一个 token，不产生垃圾链接。
  3. 不过期，只能撤销。
  4. 撤销后再分享同一批 → **复活**原记录，不新建。
     否则用户会看到"我删了它怎么又冒出来一条"。
  5. 只读：快照生成后没有任何写入口，分享页不能聊、不能编辑。

⚠️ 哈希幂等的正确性依赖「消息内容不变」。当前 messages 表只追加，
   没有编辑 / 重新生成功能，所以安全。**将来若加"重新生成"**（同一条
   message id 内容被覆盖），哈希不变但内容变了，用户会拿到显示旧内容的链接
   且看起来"没生效" —— 届时必须把内容摘要或版本号并入哈希输入。
"""

import hashlib
import json
import os
import sqlite3
import time

_DB = os.environ.get("RAGBOOK_SHARES_DB_PATH") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "shares.db")

_PREFIX = "ragbook-share|"   # 换前缀 = 所有旧链接失效，别乱改
_TOKEN_LEN = 20


def _db():
    os.makedirs(os.path.dirname(_DB), exist_ok=True)
    c = sqlite3.connect(_DB)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _db() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS shares (
                token       TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                message_ids TEXT NOT NULL,   -- 逗号分隔，已排序
                title       TEXT,
                book        TEXT,
                payload     TEXT NOT NULL,   -- JSON 快照 [{role,content,hits,llm_ms}]
                created_at  REAL NOT NULL,
                revoked     INTEGER NOT NULL DEFAULT 0
            )
        """)
        # user_id = 谁创建的这份分享（2026-12-29 加「我的分享」时补的）。
        # **必须记在快照上，不能靠 session_id 反查** —— 原会话删了/换主人了就查不到了。
        # 0 = 无归属（存量分享）。
        try:
            c.execute("ALTER TABLE shares ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        except sqlite3.OperationalError:
            pass   # 列已存在
        c.execute("CREATE INDEX IF NOT EXISTS idx_share_user ON shares(user_id)")


def token_for(session_id: str, message_ids) -> str:
    """同一批轮次 → 恒定 token。

    必须先排序：用户勾选顺序不同不该产生两个链接。
    用 hashlib 而不是内置 hash()——后者每个进程加随机盐，重启后算不出旧值。
    """
    ids = ",".join(str(i) for i in sorted(int(x) for x in message_ids))
    raw = f"{_PREFIX}{session_id}|{ids}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:_TOKEN_LEN]


def create_or_revive(session_id: str, message_ids, title: str,
                     payload: list, book: str = "",
                     user_id: int = 0) -> tuple[str, bool]:
    """建分享或复活已撤销的同名分享。返回 (token, 是否新建)。

    user_id = 创建者。**复活时保留原创建者** —— 同一批轮次重新分享，
    作者不变（否则 admin 分享别人的会话会把它过户到自己名下）。
    """
    init_db()
    tok = token_for(session_id, message_ids)
    ids_csv = ",".join(str(i) for i in sorted(int(x) for x in message_ids))
    blob = json.dumps(payload, ensure_ascii=False)
    now = time.time()
    with _db() as c:
        row = c.execute("SELECT revoked, user_id FROM shares WHERE token=?",
                        (tok,)).fetchone()
        if row:
            # 命中旧记录：权限位清零 + 刷新快照（内容理论不变，刷新无害且更保险）
            # user_id 用**原值** —— 不因为重新分享就换主人。
            owner = row["user_id"] if "user_id" in row.keys() else 0
            c.execute(
                "UPDATE shares SET revoked=0, title=?, book=?, payload=?, message_ids=?, user_id=? WHERE token=?",
                (title, book, blob, ids_csv, int(owner or 0), tok),
            )
            return tok, False
        c.execute(
            "INSERT INTO shares (token, session_id, message_ids, title, book, payload, created_at, revoked, user_id)"
            " VALUES (?,?,?,?,?,?,?,0,?)",
            (tok, session_id, ids_csv, title, book, blob, now, int(user_id or 0)),
        )
    return tok, True


def get(token: str):
    """取一条未撤销的分享；不存在或已撤销返回 None。"""
    init_db()
    with _db() as c:
        row = c.execute("SELECT * FROM shares WHERE token=? AND revoked=0", (token,)).fetchone()
    if not row:
        return None
    out = dict(row)
    out["payload"] = json.loads(out["payload"] or "[]")
    return out


def revoke(token: str) -> bool:
    init_db()
    with _db() as c:
        cur = c.execute("UPDATE shares SET revoked=1 WHERE token=? AND revoked=0", (token,))
        return cur.rowcount > 0


def list_shares(limit: int = 100) -> list[dict]:
    """所有分享（含已撤销），按时间倒序。不含 payload，省带宽。"""
    init_db()
    with _db() as c:
        rows = c.execute(
            "SELECT token, session_id, message_ids, title, book, created_at, revoked, user_id"
            " FROM shares ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_by_user(user_id: int, limit: int = 100,
                 include_revoked: bool = False) -> list[dict]:
    """某个用户的分享（「我的分享」）。按时间倒序。

    include_revoked=True → 已撤销的也列出来（用户想看看自己撤销过什么）。
    不含 payload —— 列表页不需要正文。
    """
    init_db()
    sql = ("SELECT token, session_id, message_ids, title, book, created_at, revoked, user_id"
           " FROM shares WHERE user_id=?")
    if not include_revoked:
        sql += " AND revoked=0"
    sql += " ORDER BY created_at DESC LIMIT ?"
    with _db() as c:
        rows = c.execute(sql, (int(user_id or 0), limit)).fetchall()
    return [dict(r) for r in rows]


def list_public(limit: int = 100, offset: int = 0) -> list[dict]:
    """广场：所有**未撤销**的分享，按时间倒序。

    不含 payload —— 广场只列标题/作者/时间，点进去才看正文。
    exclude_user_id：排除某人自己的（可选，用于"别人分享的"）。
    """
    init_db()
    with _db() as c:
        rows = c.execute(
            "SELECT token, session_id, title, book, created_at, revoked, user_id"
            " FROM shares WHERE revoked=0 ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, int(offset or 0)),
        ).fetchall()
    return [dict(r) for r in rows]


def count_public() -> int:
    """广场总条数（未撤销）。"""
    init_db()
    with _db() as c:
        return c.execute("SELECT COUNT(*) FROM shares WHERE revoked=0").fetchone()[0]
