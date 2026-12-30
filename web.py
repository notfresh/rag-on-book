#!/usr/bin/env python3
"""
web.py — rag-on-book 的前端 + 会话层 + 检索原语（被 server.py 当库用）

本文件不再是独立后端入口。线上服务是 server.py（读书 Agent，端口 83），
它 import 本模块拿到：会话 CRUD、书清单、目录树、章节精确召回、原文读取、
分享快照，以及整份前端页面 INDEX_HTML。

进程级缓存：bge 模型只加载一次（ensure_loaded / get_book_client）。
"""

import json
import os
import sqlite3
import sys
import time
import uuid
from threading import Lock

# 让同仓模块（books / shares / index）能被 import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, render_template_string, Response

import books as books_mod
import shares
import share_page
import users as users_mod
from index import ENCODE_THREADS

app = Flask(__name__)
# 登录态的 cookie 签名密钥 + cookie 加固 —— 统一走 users.configure_app()，
# 两个应用的 app 都调它，保证 secret_key 一致（A 系统登录了 B 系统也认）。
users_mod.configure_app(app)
if users_mod.secret_is_ephemeral():
    print("[web] 警告：没设 SECRET_KEY，登录态重启即失效（多人用请务必设）")

# ---------- SQLite 持久化 ----------
# DB_PATH 可被环境变量覆盖 —— gitchat 项目复用本模块的会话层时，
# 用自己的库（RAGBOOK_DB_PATH），不跟 rag-on-book 抢同一个 sqlite 文件。
DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DB_DIR, exist_ok=True)
DB_PATH = os.environ.get("RAGBOOK_DB_PATH") or os.path.join(DB_DIR, "sessions.db")


def _db():
    """每次调用拿一个新连接（SQLite + 多线程 Flask）。"""
    conn = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)  # autocommit
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # 并发读不阻塞写
    return conn


def init_db():
    with _db() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '新对话',
                book TEXT,                    -- 会话绑定的书（多书支持，2026-11-18）
                user_id INTEGER NOT NULL DEFAULT 0,  -- 归属用户；0 = 无归属（存量会话）
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,         -- 'user' | 'assistant'
                content TEXT NOT NULL,
                hits TEXT,                  -- JSON
                llm_ms INTEGER,
                ts REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_session_updated ON sessions(updated_at DESC);
        """)


def _ensure_book_column():
    """老库补 book 列（ALTER 是元数据操作，不重写数据）。"""
    with _db() as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(sessions)")]
        if "book" not in cols:
            c.execute("ALTER TABLE sessions ADD COLUMN book TEXT")


def _ensure_user_id_column():
    """老库补 user_id 列（2026-12-28 加用户模块）。

    存量会话全部是 0（无归属）—— 符合用户要求："没有用户的 session 都默认填 0"。
    admin 能延续这些会话。

    顺序很重要：**必须先补列，再建索引** —— 老库没有 user_id 列时
    建索引会报 "no such column"。
    """
    with _db() as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(sessions)")]
        if "user_id" not in cols:
            c.execute("ALTER TABLE sessions ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        c.execute("CREATE INDEX IF NOT EXISTS idx_session_user ON sessions(user_id)")


def _ensure_branch_column():
    """老库补 branch 列（2026-12-29 加分支选择）。

    存的是**当前分析分支**（gitchat 用）。空串 = 跟着仓库 HEAD 走。
    """
    with _db() as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(sessions)")]
        if "branch" not in cols:
            c.execute("ALTER TABLE sessions ADD COLUMN branch TEXT DEFAULT ''")


def _ensure_user_prefs_table():
    """建 user_prefs 表（2026-12-30 加「用户级分支偏好」）。

    sessions.branch 是**会话级**的 —— 换个会话就没了。
    这张表记**用户级**偏好：上次在这个仓库选的分支，换会话也带出来。

    按仓库分别记 —— 不同仓库的默认分支不一样。
    主键 (user_id, repo_id)。
    """
    with _db() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS user_prefs (
                user_id INTEGER NOT NULL DEFAULT 0,
                repo_id  TEXT NOT NULL,
                branch   TEXT NOT NULL DEFAULT '',
                updated_at REAL,
                PRIMARY KEY (user_id, repo_id)
            );
        """)


def get_user_pref_branch(user_id: int, repo_id: str) -> str:
    """用户在这个仓库上次选的分支。空串 = 没记过 / 跟仓库默认走。

    用户不存在或 repo_id 为空 → 空串（调用方自己决定怎么兜底）。
    """
    if not repo_id:
        return ""
    try:
        with _db() as c:
            row = c.execute(
                "SELECT branch FROM user_prefs WHERE user_id=? AND repo_id=?",
                (int(user_id or 0), repo_id)).fetchone()
    except sqlite3.Error:
        return ""
    if not row:
        return ""
    return row["branch"] or ""


def set_user_pref_branch(user_id: int, repo_id: str, branch: str) -> bool:
    """记下用户在这个仓库选的分支。返回是否写成功。

    branch 空串 = 清掉这个偏好（回到仓库默认分支）。
    """
    if not repo_id:
        return False
    try:
        with _db() as c:
            if branch:
                c.execute(
                    "INSERT INTO user_prefs(user_id, repo_id, branch, updated_at) "
                    "VALUES(?,?,?,?) ON CONFLICT(user_id, repo_id) "
                    "DO UPDATE SET branch=excluded.branch, updated_at=excluded.updated_at",
                    (int(user_id or 0), repo_id, branch, time.time()))
            else:
                c.execute("DELETE FROM user_prefs WHERE user_id=? AND repo_id=?",
                          (int(user_id or 0), repo_id))
        return True
    except sqlite3.Error:
        return False


def _ensure_favorites_table():
    """收藏表（2026-12-30 加「收藏按钮」时建的）。

    只存 (user_id, message_id) 两个维度 —— **不存内容副本**：
    正文在 messages 表里，收藏是"指向"不是"复制"。
    复制一份的话，原消息删了/会话删了就变成悬空数据。

    message_id 指向 messages.id（全局自增），所以主键是 (user_id, message_id)。
    """
    with _db() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS favorites (
                user_id    INTEGER NOT NULL DEFAULT 0,
                message_id INTEGER NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (user_id, message_id)
            );
            CREATE INDEX IF NOT EXISTS idx_fav_user ON favorites(user_id, created_at DESC);
        """)


def toggle_favorite(user_id: int, message_id: int) -> bool:
    """收藏/取消收藏一条消息。返回收藏后的状态（True=已收藏）。

    幂等语义用 INSERT OR IGNORE + 检查行数实现：
    已收藏 → 删掉（返回 False）；没收藏 → 插入（返回 True）。
    """
    _ensure_favorites_table()
    uid, mid = int(user_id or 0), int(message_id)
    with _db() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO favorites(user_id, message_id, created_at) "
            "VALUES(?,?,?)", (uid, mid, time.time()))
        if cur.rowcount > 0:
            return True
        c.execute("DELETE FROM favorites WHERE user_id=? AND message_id=?", (uid, mid))
        return False


def unfavorite(user_id: int, message_id: int) -> bool:
    """取消收藏。返回是否真的删掉了。

    **跟 toggle 分开** —— toggle 在"没收藏"时会把它加上，
    而"取消收藏"在没收藏时应该什么都不做。
    """
    try:
        with _db() as c:
            cur = c.execute("DELETE FROM favorites WHERE user_id=? AND message_id=?",
                             (int(user_id or 0), int(message_id)))
            return cur.rowcount > 0
    except sqlite3.Error:
        return False


def is_favorite(user_id: int, message_id: int) -> bool:
    """这条消息收藏了吗。"""
    try:
        with _db() as c:
            row = c.execute(
                "SELECT 1 FROM favorites WHERE user_id=? AND message_id=?",
                (int(user_id or 0), int(message_id))).fetchone()
            return row is not None
    except sqlite3.Error:
        return False


def list_favorite_message_ids(user_id: int) -> set[int]:
    """这个用户收藏了哪些消息 id。渲染消息时用来标星。

    返回 set 而不是 list —— 前端要的是"在不在里面"。
    """
    try:
        with _db() as c:
            rows = c.execute(
                "SELECT message_id FROM favorites WHERE user_id=?",
                (int(user_id or 0),)).fetchall()
        return {int(r["message_id"]) for r in rows}
    except sqlite3.Error:
        return set()


def list_favorites(user_id: int, limit: int = 200) -> list[dict]:
    """「我的收藏」列表：收藏的消息 + 它所属会话 + 正文摘要。

    正文从 messages 表 JOIN 出来 —— 不在 favorites 表里存副本。
    原会话被删了 → JOIN 不到 → 这条收藏自然消失（不留悬空数据）。
    """
    _ensure_favorites_table()
    with _db() as c:
        rows = c.execute(
            "SELECT f.message_id, f.created_at AS fav_at,"
            "       m.session_id, m.role, m.content, m.llm_ms,"
            "       s.title AS session_title, s.book"
            "  FROM favorites f"
            "  JOIN messages m ON m.id = f.message_id"
            "  LEFT JOIN sessions s ON s.id = m.session_id"
            " WHERE f.user_id=?"
            " ORDER BY f.created_at DESC LIMIT ?",
            (int(user_id or 0), int(limit))).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        content = d.pop("content") or ""
        # 列表页只给摘要 —— 全量正文要占地方，右边展示时再按 id 取。
        d["excerpt"] = content[:160]
        d["content_len"] = len(content)
        out.append(d)
    return out


def get_or_create_session(sid: str | None, book: str | None = None,
                          user_id: int = 0) -> str:
    """有 sid 就拿，没有就新建。返回 sid。

    user_id：新建会话的归属。**只在新建时用** —— 已存在的会话不改归属
    （admin 延续别人的会话时不该把会话过户到自己名下）。

    存量会话（没有 user_id 列之前建的）user_id=0 = 无归属。
    """
    if sid:
        with _db() as c:
            row = c.execute("SELECT id FROM sessions WHERE id=?", (sid,)).fetchone()
            if row:
                return sid
    # 新建
    new_sid = str(uuid.uuid4())
    now = time.time()
    with _db() as c:
        c.execute("INSERT INTO sessions(id, title, book, user_id, created_at, updated_at) VALUES(?,?,?,?,?,?)",
                  (new_sid, "新对话", book, int(user_id or 0), now, now))
    return new_sid


def get_session_owner(sid: str) -> int | None:
    """会话归属的 user_id。会话不存在 → None。"""
    with _db() as c:
        row = c.execute("SELECT user_id FROM sessions WHERE id=?", (sid,)).fetchone()
    return row["user_id"] if row else None


def get_session_book(sid: str) -> str:
    """会话绑定的 book（rag-on-book 是书名，gitchat 是 repo_id）。

    会话不存在 → 空串。
    """
    with _db() as c:
        row = c.execute("SELECT book FROM sessions WHERE id=?", (sid,)).fetchone()
    return (row["book"] or "") if row else ""


def get_session_branch(sid: str) -> str:
    """会话当前分析的分支。空串 = 跟着仓库 HEAD 走。

    会话不存在 → 空串（不报错，调用方自己决定怎么处理）。
    """
    with _db() as c:
        row = c.execute("SELECT branch FROM sessions WHERE id=?", (sid,)).fetchone()
    if not row:
        return ""
    return (row["branch"] or "") if "branch" in row.keys() else ""


def set_session_branch(sid: str, branch: str) -> bool:
    """改会话的当前分析分支。返回是否改成功（会话不存在 → False）。

    branch 空串 = 回到「跟 HEAD 走」。
    """
    with _db() as c:
        cur = c.execute("UPDATE sessions SET branch=?, updated_at=? WHERE id=?",
                        (branch or "", time.time(), sid))
        return cur.rowcount > 0


def add_message(sid: str, role: str, content: str, hits: list | None = None,
                llm_ms: int = 0) -> int:
    """写一条消息，返回它的 id。

    返回 id 是为了「收藏」—— 前端要拿着 message_id 去收藏。
    """
    with _db() as c:
        cur = c.execute(
            "INSERT INTO messages(session_id, role, content, hits, llm_ms, ts) VALUES(?,?,?,?,?,?)",
            (sid, role, content, json.dumps(hits or [], ensure_ascii=False), llm_ms, time.time()),
        )
        c.execute("UPDATE sessions SET updated_at=? WHERE id=?", (time.time(), sid))
        return int(cur.lastrowid)


def get_messages(sid: str) -> list[dict]:
    with _db() as c:
        rows = c.execute(
            "SELECT id, role, content, hits, llm_ms, ts FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r["id"],          # 分享要按消息 id 选轮次，前端必须拿得到
            "role": r["role"],
            "content": r["content"],
            "hits": json.loads(r["hits"] or "[]"),
            "llm_ms": r["llm_ms"],
            "ts": r["ts"],
        })
    return out


def list_sessions(limit: int = 50, user=None) -> list[dict]:
    """按 updated_at 倒序。**按当前用户过滤**。

    - admin：全部会话（要能删别人的，就得能*找到*它们的）
    - 普通用户：只有自己的
    - 未登录：空列表

    每条带上 owner_id 和 owner_label，前端画归属徽章。
    """
    uid = (user or {}).get("id")
    is_admin = bool((user or {}).get("is_admin"))
    with _db() as c:
        if not user:
            return []
        if is_admin:
            rows = c.execute(
                """SELECT s.id, s.title, s.book, s.user_id, s.created_at, s.updated_at,
                          (SELECT content FROM messages WHERE session_id=s.id AND role='user' ORDER BY id LIMIT 1) AS first_q,
                          (SELECT COUNT(*) FROM messages WHERE session_id=s.id) AS msg_count
                   FROM sessions s ORDER BY s.updated_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        else:
            rows = c.execute(
                """SELECT s.id, s.title, s.book, s.user_id, s.created_at, s.updated_at,
                          (SELECT content FROM messages WHERE session_id=s.id AND role='user' ORDER BY id LIMIT 1) AS first_q,
                          (SELECT COUNT(*) FROM messages WHERE session_id=s.id) AS msg_count
                   FROM sessions s WHERE s.user_id=? ORDER BY s.updated_at DESC LIMIT ?""",
                (uid, limit),
            ).fetchall()
    users = users_mod.list_users()
    return [{
        "id": r["id"],
        "title": r["title"],
        "book": r["book"] or "",
        "user_id": r["user_id"] or 0,
        "owner_label": users_mod.owner_label(r["user_id"] or 0, users),
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
        "first_q": r["first_q"] or "",
        "msg_count": r["msg_count"],
    } for r in rows]


def rename_session(sid: str, title: str):
    title = (title or "").strip()[:80] or "新对话"
    with _db() as c:
        c.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?", (title, time.time(), sid))


def delete_session(sid: str):
    with _db() as c:
        c.execute("DELETE FROM messages WHERE session_id=?", (sid,))
        c.execute("DELETE FROM sessions WHERE id=?", (sid,))


# 初始化表（启动时）
init_db()
_ensure_book_column()
_ensure_user_id_column()      # 存量会话补 user_id=0（无归属）—— 2026-12-28
_ensure_branch_column()       # 存量会话补 branch（当前分析分支）—— 2026-12-29
_ensure_user_prefs_table()    # 用户级分支偏好表（跨会话带出分支）—— 2026-12-30
users_mod.init_db()           # 用户表（两个应用共用一份）
shares.init_db()              # 分享快照表（启动时建 —— 不然 user_id 列的迁移会漏掉）
# 确保 admin 存在 —— 没设 ADMIN_PASSWORD 时随机生成并打印一次。
# 必须在任何请求进来之前建好（effective_user() 靠它做 token 直通）。
users_mod.ensure_admin()


# ---------- 全局模型客户端（进程复用） ----------
_model = None
_clients: dict[str, object] = {}   # book_id → MilvusClient（每本书一个独立库）
_lock = Lock()


def ensure_loaded():
    """懒加载：第一次请求时才加载模型。

    向量库客户端按书开 —— 每本书一个独立的 Milvus Lite 文件，
    开着的客户端缓存在 _clients 里复用（Milvus Lite 是文件锁，重复打开会失败）。
    """
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import torch
                torch.set_num_threads(ENCODE_THREADS)
                from sentence_transformers import SentenceTransformer
                print("[web] 加载 bge-small-zh-v1.5 ...", flush=True)
                _model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
                print("[web] 模型就绪", flush=True)


def get_book_client(book_id: str):
    """取（并缓存）某本书的向量库客户端。"""
    if book_id in _clients:
        return _clients[book_id]
    with _lock:
        if book_id in _clients:
            return _clients[book_id]
        from index import get_client, COLLECTION
        if not books_mod.has_vector_store(book_id):
            raise RuntimeError(
                f"书 {book_id} 没有向量库, 先跑 python3 index.py --book {book_id}")
        client = get_client(book_id)
        if not client.has_collection(COLLECTION):
            raise RuntimeError(
                f"书 {book_id} 的向量库里没有 collection, 先跑 "
                f"python3 index.py --book {book_id}")
        client.load_collection(COLLECTION)
        _clients[book_id] = client
        print(f"[web] 向量库就绪: {book_id}", flush=True)
        return client


# ---------- Layer 1：元信息过滤（精确召回，不调 embedding） ----------
# 两种策略，由书的 manifest 决定：
#   chapter_book → "第N章" / "第N章某节"
#   note_set     → 主题名（书名或分组名）
import re


_outline_cache: dict[str, dict] = {}


def get_outline(book_id: str) -> dict:
    """读某本书的目录树（parse.py 生成的 outline.json）。"""
    if book_id in _outline_cache:
        return _outline_cache[book_id]
    path = os.path.join(books_mod.BOOKS_DIR, book_id, "outline.json")
    if not os.path.exists(path):
        return {"kind": "topic", "items": []}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {"kind": "topic", "items": []}
    _outline_cache[book_id] = data
    return data


def detect_meta_query(query: str, book: dict) -> tuple[str | None, dict]:
    """检测 query 是不是元信息提问。返回 (milvus_filter_expr, meta_info)。

    两个都为空表示不是元信息提问，走 bge 向量检索。
    """
    meta_cfg = book.get("meta") or {}
    meta_kind = meta_cfg.get("kind")
    book_id = book["id"]

    if meta_kind == books_mod.META_CHAPTER:
        return _detect_chapter_query(query, book)
    if meta_kind == books_mod.META_TOPIC:
        return _detect_topic_query(query, book)
    return None, {}


def _detect_chapter_query(query: str, book: dict) -> tuple[str | None, dict]:
    """章节式："第N章" / "第N章某节"。章节表从 outline.json 读（parse.py 自动生成）。

    注意（2026-11-18）：outline.items 里除了正文章，还有"前置/后记/致谢/导读"
    这些附加条目（OCR 版面书的附加区域）。判断章号范围时**只能数正文章**，
    否则 max_chapter 会把附加条目也算进去（32 而不是 23），越界提示就错了。
    """
    outline = get_outline(book["id"])
    items = outline.get("items") or []
    # 没有 kind 字段的（旧书 DDIA）都是正文章
    chapters = [it for it in items if (it.get("kind") or "chapter") == "chapter"]
    by_key = {it["key"]: it for it in chapters}

    ch_num = books_mod.detect_chapter_num(query)
    if not ch_num:
        return None, {}
    if ch_num not in by_key:
        # 边界：用户问的章号超出范围 → 上层直接提示，不调 LLM
        return None, {"out_of_range": True, "max_chapter": len(chapters), "chapter": ch_num}

    item = by_key[ch_num]
    ch_title = item.get("title", "")

    # 是否点名了节（把"第N章"和"是什么/讲什么"等噪声词去掉，剩下的去匹配小节）
    noise = re.sub(r'第\s*\d{1,3}\s*章', '', query)
    noise = re.sub(r'(是什么|讲什么|讲讲|介绍|总结|主要内容|大概|简介|讲的什么|说的是|内容是)', '', noise)
    noise = noise.strip(" ？?，,。.：: ")
    matched = books_mod.fuzzy_match_section(noise, item.get("sections") or []) if noise else None

    if matched:
        filter_expr = f"book == '{book['id']}' && chapter == '{ch_num}' && section == '{matched}'"
        return filter_expr, {
            "chapter": ch_num, "chapter_title": ch_title, "section": matched,
            "skip_embedding": True, "sort_by": "pk", "book": book["id"],
        }
    filter_expr = f"book == '{book['id']}' && chapter == '{ch_num}'"
    return filter_expr, {
        "chapter": ch_num, "chapter_title": ch_title, "section": None,
        "skip_embedding": True, "sort_by": "pk", "book": book["id"],
    }


def _detect_topic_query(query: str, book: dict) -> tuple[str | None, dict]:
    """主题式：认出主题名（书名或分组名）→ 精确召回该主题的全部块。

    note_set 没有"第N章"，主题名就是一级定位。
    """
    outline = get_outline(book["id"])
    topic = books_mod.match_topic(query, book, outline)
    if not topic:
        return None, {}

    outline = get_outline(book["id"])
    # 主题可能是分组名（"算法"）或具体文件名（"快速排序"）
    group_names = [it["key"] for it in outline.get("items") or []]
    if topic in group_names:
        # 分组级：召回该组下所有文件 —— 用 part 字段过滤
        filter_expr = f"book == '{book['id']}' && part == '{topic}'"
        return filter_expr, {
            "topic": topic, "scope": "group", "skip_embedding": True,
            "sort_by": "pk", "book": book["id"],
        }

    # 文件级：chapter_title 存的是主题名（文件名去掉分组前缀）
    filter_expr = f"book == '{book['id']}' && chapter_title == '{topic}'"
    return filter_expr, {
        "topic": topic, "scope": "file", "skip_embedding": True,
        "sort_by": "pk", "book": book["id"],
    }


def meta_search(client, filter_expr: str, meta_info: dict) -> list[dict]:
    """元信息精确召回：用 filter 查 milvus，按 pk 升序（章节内顺序）。"""
    from index import COLLECTION
    res = client.query(
        COLLECTION,
        filter=filter_expr,
        output_fields=["book", "part", "chapter", "chapter_title", "section",
                       "subsection", "heading_path", "source", "content"],
        limit=400,  # 一章/一个主题最多也就几百块
        sort="pk",  # milvus query 支持 sort
    )
    return res


# ---------- 路由 ----------
def _parse_json_body() -> dict:
    """宽容的 JSON body 解析，替代 request.get_json(silent=True)。

    - 接受裸换行（\x0a）等控制字符：textarea 内容里用户按回车会产生裸 \n，
      默认 strict JSON parser 会拒绝、Flask get_json(silent=True) 返 None，
      进而 `data.get("query") or ""` 拿到 ""，触发 "query 不能为空"。
    - 解析失败（含空 body / 非 JSON）返空 dict，行为与 silent=True 一致。
    """
    raw = request.get_data(cache=False, as_text=True)
    if not raw:
        return {}
    try:
        return json.loads(raw, strict=False) or {}
    except (ValueError, TypeError):
        return {}


def _resolve_book(book_id: str | None) -> dict | None:
    """取指定书；取不到或没指定 → 第一本已建索引的书。"""
    try:
        if book_id:
            return books_mod.get_book(book_id)
        candidates = [b for b in books_mod.list_books() if b.get("chunk_count")]
        return candidates[0] if candidates else None
    except books_mod.BookError:
        return None


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/api/books")
def api_books():
    """书清单 + 目录树（前端渲染书选择器与目录侧栏）。"""
    out = []
    for b in books_mod.list_books():
        outline = get_outline(b["id"])
        out.append({
            "id": b["id"],
            "title": b["title"],
            "subtitle": b.get("subtitle", ""),
            "author": b.get("author", ""),
            "kind": b["kind"],
            "meta_kind": b.get("meta", {}).get("kind", ""),
            # 空状态的推荐问题：优先读 book.json 的 meta.suggestions，
            # 没配就让前端按目录树自己推导 —— 不再按 meta_kind 硬编 DDIA 那四条（换书就不对了）。
            "suggestions": b.get("meta", {}).get("suggestions", []),
            "chunk_count": b.get("chunk_count", 0),
            "outline": outline,
        })
    return jsonify({"books": out})


@app.route("/api/outline/<book_id>")
def api_outline(book_id):
    """单本书的目录树。"""
    try:
        books_mod.get_book(book_id)
    except books_mod.BookError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({"book_id": book_id, "outline": get_outline(book_id)})


def auto_title_if_new(sid: str, query: str):
    """如果会话标题还是默认"新对话"，用 query 前 30 字设为标题。"""
    with _db() as c:
        row = c.execute("SELECT title FROM sessions WHERE id=?", (sid,)).fetchone()
        if row and row["title"] == "新对话":
            auto_title = (query[:30] + ("…" if len(query) > 30 else "")).strip()
            # 参数顺序必须跟 SQL 的占位符顺序一致：title, updated_at, id
            # （2026-12-28 修：这里原本传的是 (auto_title, sid, time.time())，
            #  sid 填进了 updated_at、time 填进了 id → WHERE 匹配不到任何行，
            #  rowcount=0，标题从来没被自动设置过。）
            c.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?",
                      (auto_title, time.time(), sid))


@app.route("/api/sessions", methods=["GET"])
def api_sessions_list():
    """会话列表（按 updated_at 倒序，按当前用户过滤）。"""
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    return jsonify({"sessions": list_sessions(user=user), "user": user})


@app.route("/api/sessions", methods=["POST"])
def api_sessions_create():
    """新建空会话（不立即提问）。归属 = 当前用户。"""
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    data = _parse_json_body()
    sid = get_or_create_session(None, book=data.get("book") or None, user_id=user["id"])
    return jsonify({"session_id": sid})


@app.route("/api/sessions/<sid>/rename", methods=["POST"])
def api_sessions_rename(sid):
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    owner = get_session_owner(sid)
    if owner is None:
        return jsonify({"error": "会话不存在"}), 404
    if not users_mod.can_see_session(user, owner):
        return jsonify({"error": "没有权限改这个会话"}), 403
    data = _parse_json_body()
    rename_session(sid, data.get("title", ""))
    return jsonify({"ok": True})


@app.route("/api/sessions/<sid>", methods=["DELETE"])
def api_sessions_delete(sid):
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    owner = get_session_owner(sid)
    if owner is None:
        return jsonify({"error": "会话不存在"}), 404
    if not users_mod.can_delete_session(user, owner):
        return jsonify({"error": "没有权限删这个会话"}), 403
    delete_session(sid)
    return jsonify({"ok": True})


@app.route("/api/session/<sid>")
def api_session(sid):
    """单个会话：消息 + 标题 + 绑定的书。

    title 必须返回 —— 前端切换/刷新会话时靠它显示会话名，
    漏了会导致"重命名后刷新就没了"。

    归属校验：只有本人和 admin 能读。
    """
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    owner = get_session_owner(sid)
    if owner is None:
        return jsonify({"error": "会话不存在"}), 404
    if not users_mod.can_see_session(user, owner):
        return jsonify({"error": "没有权限看这个会话"}), 403
    with _db() as c:
        row = c.execute("SELECT title, book FROM sessions WHERE id=?", (sid,)).fetchone()
    return jsonify({
        "session_id": sid,
        "messages": get_messages(sid),
        "title": (row["title"] if row else "") or "新对话",
        "book": (row["book"] if row else "") or "",
        "user_id": owner,
        "owner_label": users_mod.owner_label(owner, users_mod.list_users()),
    })


# ---------- 登录 / 用户 ----------

@app.route("/api/login", methods=["POST"])
def api_login():
    """POST /api/login {username, password} → {user}

    登录态写在 signed cookie 里（Flask session）。
    """
    data = _parse_json_body()
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    user = users_mod.authenticate(username, password)
    if not user:
        # 不区分"用户不存在"和"密码错" —— 区分了能被用来枚举用户名
        return jsonify({"error": "用户名或密码不对"}), 401
    users_mod.login(user)
    return jsonify({"ok": True, "user": user})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    """POST /api/logout → 清登录态。"""
    users_mod.logout()
    return jsonify({"ok": True})


@app.route("/api/me")
def api_me():
    """GET /api/me → 当前用户（没登录 → {user: null}）。

    前端启动时先问这个 —— 没登录就跳登录页，别等第一次 API 报 401。
    """
    user = users_mod.effective_user()
    return jsonify({"user": user})


@app.route("/api/users", methods=["GET"])
def api_users_list():
    """GET /api/users → 用户列表（只有 admin 能看）。"""
    user = users_mod.effective_user()
    if not users_mod.is_admin(user):
        return jsonify({"error": "只有 admin 能看用户列表"}), 403
    return jsonify({"users": users_mod.list_users()})


@app.route("/api/users", methods=["POST"])
def api_users_create():
    """POST /api/users {username, password} → 建用户（只有 admin 能建）。"""
    user = users_mod.effective_user()
    if not users_mod.is_admin(user):
        return jsonify({"error": "只有 admin 能建用户"}), 403
    data = _parse_json_body()
    try:
        u = users_mod.create_user(
            (data.get("username") or "").strip(),
            data.get("password") or "",
            is_admin=bool(data.get("is_admin")),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "user": u})


@app.route("/api/users/<int:uid>", methods=["DELETE"])
def api_users_delete(uid):
    """DELETE /api/users/<uid> → 删用户（只有 admin 能删，不能删自己）。

    **不删他的会话** —— 会话保留（user_id 还在），列表里显示为「已注销用户」。
    """
    user = users_mod.effective_user()
    if not users_mod.is_admin(user):
        return jsonify({"error": "只有 admin 能删用户"}), 403
    if uid == user["id"]:
        return jsonify({"error": "不能删自己"}), 400
    ok = users_mod.delete_user(uid)
    return jsonify({"ok": True}) if ok else (jsonify({"error": "用户不存在"}), 404)


# 分享：server.py 也挂了一份（同一个函数体，两边行为一致）。
# 这里再挂一份是为了让 web.py 的 app 自成一体（能单测、不用起 server.py）。
@app.route("/api/share", methods=["POST"])
def share_create_route():
    return share_create()


# ---------- 分享快照（只读副本，独立于原会话） ----------
# 三个 handler 都写成**普通函数**，由 web.py 和本仓的 server.py 各自
# 用 @route 挂载。逻辑只此一份，server.py 不复制函数体
# （这是修 rename/source 路由漂移时定下的做法）。
#
# **gitchat 也复用这里的逻辑**（2026-12-28）—— 它也有分享，
# 挑轮次 + 组 payload 的规则必须两边一致，否则"同一批消息两个应用选出来不一样"。
# 差异只有两处，用参数注入，不写 if(host) 分支：
#   - label_resolver：会话绑定的对象的显示名（书名 / 仓库名）
#   - share_page.render_page 的 hits_html_fn：证据卡片的形状不同


class ShareError(Exception):
    """分享参数/状态错误。status 给 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def collect_share_snapshot(sid: str, message_ids, label_resolver=None,
                           default_title: str = "新对话"):
    """挑出选中的轮次，组装成快照 payload。

    返回 (meta, payload)：
      meta    = {"ids": [...], "title": str, "label": str}
      payload = [{"role","content","hits","llm_ms"}]

    label_resolver：可选回调，把 sessions.book 里的 id 转成**给人看的名字**
    （ragbook → 书名，gitchat → 仓库显示名）。None → 原样用 id。
    default_title：会话没标题时的兜底（ragbook → "读书问答"，gitchat → "代码考古"）。

    抛 ShareError：会话不存在（404）/ message_ids 非法或选中的轮次不在会话里（400）。
    """
    with _db() as c:
        sess = c.execute("SELECT title, book FROM sessions WHERE id=?", (sid,)).fetchone()
        rows = c.execute(
            "SELECT id, role, content, hits, llm_ms FROM messages WHERE session_id=? ORDER BY id",
            (sid,),
        ).fetchall()
    if not rows:
        raise ShareError("会话不存在或为空", 404)

    want = set()
    for i in message_ids:
        try:
            want.add(int(i))
        except (TypeError, ValueError):
            raise ShareError(f"message_ids 里有非法值: {i!r}")
    picked = [r for r in rows if r["id"] in want]
    if not picked:
        raise ShareError("选中的轮次不在这段会话里")

    payload = [{
        "role": r["role"],
        "content": r["content"],
        "hits": json.loads(r["hits"] or "[]"),
        "llm_ms": r["llm_ms"],
    } for r in picked]
    title = ((sess["title"] if sess else "") or "").strip() or default_title
    label = (sess["book"] if sess else "") or ""
    if label_resolver:
        label = label_resolver(label) or label
    return {"ids": [r["id"] for r in picked], "title": title, "label": label}, payload


def _book_label(book_id: str) -> str:
    """书 id → 书名。分享页要给人看，不是给程序看。"""
    if not book_id:
        return ""
    try:
        return books_mod.get_book(book_id).get("title") or book_id
    except Exception:
        return book_id


def share_create():
    """POST /api/share {session_id, message_ids:[...]} → {token, url}

    快照在**创建时**就把内容和引用整段拷进 shares.db，
    之后原会话删了、改了都不影响分享页。

    归属校验：只有会话主人和 admin 能分享。
    """
    d = request.get_json(silent=True) or {}
    sid = (d.get("session_id") or "").strip()
    ids = d.get("message_ids") or []
    if not sid or not ids:
        return jsonify({"error": "session_id 和 message_ids 必填"}), 400

    # 分享别人的会话 = 泄露。校验归属。
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    owner = get_session_owner(sid)
    if owner is None:
        return jsonify({"error": "会话不存在"}), 404
    if not users_mod.can_see_session(user, owner):
        return jsonify({"error": "没有权限分享这个会话"}), 403

    try:
        meta, payload = collect_share_snapshot(sid, ids, label_resolver=_book_label,
                                               default_title="读书问答")
    except ShareError as e:
        return jsonify({"error": e.message}), e.status

    token, created = shares.create_or_revive(
        sid, meta["ids"], meta["title"], payload, meta["label"])
    return jsonify({"ok": True, "token": token, "url": "/s/" + token, "created": created})


def share_view(token):
    """GET /s/<token> → 只读 HTML 页面。"""
    sh = shares.get(token)
    if not sh:
        return Response(
            "<!doctype html><meta charset=utf-8><meta name=robots content=noindex>"
            "<body style='background:#0b0d10;color:#a8b0bd;font:15px/1.7 sans-serif;"
            "text-align:center;padding:80px 20px'>这份分享不存在，或已被作者撤销。</body>",
            status=404, mimetype="text/html")
    return Response(share_page.render_page(sh, label=f"《{sh['book']}》" if sh.get("book") else None,
                                          page_title="读书问答分享", default_title="读书问答"),
                    mimetype="text/html")


def share_delete(token):
    """DELETE /api/share/<token> → 撤销（快照数据保留，只有权限位翻转）。

    归属校验：只有分享的会话主人和 admin 能撤销。
    （没这个校验的话，任何登录用户都能撤销别人的分享 —— 分享页虽然免登录，
      但**撤销**不是公开操作。）
    """
    sh = shares.get(token)
    if not sh:
        return jsonify({"error": "分享不存在或已撤销"}), 404
    user = users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    owner = get_session_owner(sh["session_id"])
    if owner is not None and not users_mod.can_delete_session(user, owner):
        return jsonify({"error": "没有权限撤销这个分享"}), 403
    ok = shares.revoke(token)
    return jsonify({"ok": True}) if ok else (jsonify({"error": "分享不存在或已撤销"}), 404)


@app.route("/api/chapter/<book_id>/<path:rel>")
def api_source(book_id: str, rel: str):
    """按需返回某本书里某个源文件的 markdown（前端 marked 渲染）。

    用于"点击引用 → 展开原文"功能。路径只允许读 books/<book_id>/ 之内。
    """
    try:
        books_mod.get_book(book_id)
    except books_mod.BookError as e:
        return jsonify({"error": str(e)}), 404
    # rel 形如 "content/zh/ch3.md" 或 "notes/算法 - 排序.md"
    rel = rel.split("#")[0]                     # 去掉锚点
    base = os.path.realpath(os.path.join(books_mod.BOOKS_DIR, book_id))
    target = os.path.realpath(os.path.join(base, rel))
    if not target.startswith(base + os.sep) or not os.path.exists(target):
        return jsonify({"error": f"文件不存在: {rel}"}), 404
    with open(target, "r", encoding="utf-8") as f:
        md_content = f.read()
    # 剥掉 YAML frontmatter —— 否则渲染出来是一堆 "title: 事务" 的元数据行，不是正文
    md_content = re.sub(r"^---\s*\n.*?\n---\s*\n", "", md_content, count=1, flags=re.S)
    return jsonify({"book": book_id, "source": rel, "markdown": md_content})


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "model_loaded": _model is not None, "db": DB_PATH,
                    "books": [b["id"] for b in books_mod.list_books()]})


# ---------- 前端 HTML ----------
INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>RAG on Book · 读书问答</title>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js"></script>
<style>
  :root {
    --bg:#0b0d10; --surface:#12151a; --surface-2:#171b22; --elevated:#1c212a;
    --line:#242a33; --line-soft:#1e242c;
    --fg:#e6e9ee; --fg-dim:#9aa4b2; --fg-faint:#6b7686;
    --accent:#d9a441; --accent-soft:rgba(217,164,65,.12); --accent-line:rgba(217,164,65,.3);
    --user:#1c2430; --user-line:#2b3644;
    --ok:#5fb98b; --danger:#e08585; --radius:10px; --radius-sm:7px;
    --sidebar-w:268px; --toc-w:230px;
    --font:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
    --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }
  * { box-sizing:border-box; }
  html,body { height:100%; }
  body { margin:0; background:var(--bg); color:var(--fg); font-family:var(--font);
         font-size:14px; line-height:1.6; overflow:hidden; }

  /* ---------- 登录页 ---------- */
  /* 没登录时盖住整个应用。hidden 属性控制显隐（不能用 display:none 之外的方式，
     因为 [hidden] 的默认样式可能被覆盖）。 */
  .login-page { position:fixed; inset:0; z-index:999; background:var(--bg);
                display:flex; align-items:center; justify-content:center; }
  .login-page[hidden] { display:none; }
  .login-card { width:min(340px, 88vw); background:var(--surface); border:1px solid var(--line);
                border-radius:var(--radius); padding:28px 26px 24px; text-align:center;
                box-shadow:0 20px 60px rgba(0,0,0,.5); }
  .login-mark { width:44px; height:44px; margin:0 auto 12px; border-radius:11px;
                background:var(--accent-soft); border:1px solid var(--accent-line);
                color:var(--accent); font-weight:700; font-size:20px; line-height:44px; }
  .login-title { font-size:17px; font-weight:600; }
  .login-sub { color:var(--fg-faint); font-size:12.5px; margin:4px 0 20px; }
  .login-card input { width:100%; margin-bottom:10px; padding:10px 12px; font-size:14px;
                      background:var(--surface-2); color:var(--fg);
                      border:1px solid var(--line); border-radius:var(--radius-sm);
                      outline:none; font-family:var(--font); }
  .login-card input:focus { border-color:var(--accent-line); }
  .login-err { color:var(--danger); font-size:12.5px; min-height:17px; margin-bottom:6px; }
  .login-btn { width:100%; padding:10px; font-size:14px; font-weight:600; cursor:pointer;
               background:var(--accent); color:#1a1408; border:none;
               border-radius:var(--radius-sm); font-family:var(--font); }
  .login-btn:hover { filter:brightness(1.08); }

  /* ---------- 用户管理弹窗 ---------- */
  .um-modal { position:fixed; inset:0; z-index:1000; background:rgba(0,0,0,.55);
              display:flex; align-items:center; justify-content:center; padding:16px; }
  .um-modal[hidden] { display:none; }
  .um-card { width:min(400px,92vw); max-height:88vh; overflow:auto; background:var(--surface);
             border:1px solid var(--line); border-radius:var(--radius);
             padding:18px 20px 20px; box-shadow:0 20px 60px rgba(0,0,0,.5); }
  .um-head { display:flex; align-items:center; margin-bottom:12px; }
  .um-title { font-size:15px; font-weight:600; }
  .um-head .spacer { flex:1; }
  .um-x { background:none; border:none; color:var(--fg-faint); font-size:16px; cursor:pointer;
          padding:2px 6px; border-radius:5px; font-family:var(--font); }
  .um-x:hover { background:var(--surface-2); color:var(--fg); }
  .um-list { border:1px solid var(--line-soft); border-radius:var(--radius-sm);
             max-height:220px; overflow:auto; margin-bottom:16px; }
  .um-row { display:flex; align-items:center; gap:8px; padding:9px 12px;
            border-bottom:1px solid var(--line-soft); font-size:13px; }
  .um-row:last-child { border-bottom:none; }
  .um-name { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .um-tag { display:inline-block; padding:0 5px; font-size:10.5px; line-height:1.6;
            border-radius:4px; background:var(--accent-soft); color:var(--accent);
            border:1px solid var(--accent-line); }
  .um-self { color:var(--fg-faint); font-size:11.5px; }
  .um-btn { padding:3px 10px; font-size:12px; cursor:pointer; border-radius:5px;
            background:none; border:1px solid var(--line); color:var(--fg-dim);
            font-family:var(--font); }
  .um-btn:hover:not(:disabled) { border-color:var(--danger); color:var(--danger); }
  .um-btn:disabled { opacity:.4; cursor:not-allowed; }
  .um-empty { padding:14px 12px; color:var(--fg-faint); font-size:12.5px; text-align:center; }
  .um-form { border-top:1px solid var(--line-soft); padding-top:14px; }
  .um-sub { font-size:12.5px; color:var(--fg-dim); margin-bottom:9px; }
  .um-form input[type=text], .um-form input[type=password] {
      width:100%; margin-bottom:9px; padding:9px 11px; font-size:14px;
      background:var(--surface-2); color:var(--fg); border:1px solid var(--line);
      border-radius:var(--radius-sm); outline:none; font-family:var(--font); }
  .um-form input[type=text]:focus, .um-form input[type=password]:focus {
      border-color:var(--accent-line); }
  .um-check { display:flex; align-items:center; gap:6px; font-size:12.5px;
              color:var(--fg-dim); margin-bottom:10px; cursor:pointer; }
  .um-check input { width:auto; margin:0; }

  /* ---------- 账号菜单 ---------- */
  .user-menu { position:relative; }
  .user-btn { display:flex; align-items:center; gap:5px; padding:5px 10px; cursor:pointer;
              background:var(--surface-2); color:var(--fg-dim); font-size:12.5px;
              border:1px solid var(--line); border-radius:var(--radius-sm);
              font-family:var(--font); max-width:130px; }
  .user-btn:hover { color:var(--fg); border-color:var(--accent-line); }
  .user-btn span:first-child { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .user-btn .caret { color:var(--fg-faint); font-size:10px; }
  .user-drop { position:absolute; right:0; top:calc(100% + 6px); min-width:150px; z-index:60;
               background:var(--elevated); border:1px solid var(--line);
               border-radius:var(--radius-sm); box-shadow:0 12px 32px rgba(0,0,0,.45);
               overflow:hidden; }
  .user-drop[hidden] { display:none; }
  .ud-row { padding:9px 12px; color:var(--fg-faint); font-size:11.5px;
            border-bottom:1px solid var(--line-soft); }
  .ud-item { display:block; width:100%; text-align:left; padding:9px 12px; cursor:pointer;
             background:none; border:none; color:var(--fg-dim); font-size:13px;
             font-family:var(--font); }
  .ud-item:hover { background:var(--surface); color:var(--fg); }
  /* 必须显式写 —— 上面 .ud-item{display:block} 的作者样式优先级高于 UA 的
     [hidden]{display:none}，不写这条 hidden 属性形同虚设，
     普通用户也能看到「管理用户」按钮（点了只会弹"只有 admin 能管理用户"）。 */
  .ud-item[hidden] { display:none; }

  /* ---------- 会话归属徽章（只在 admin 视角出现） ---------- */
  .owner-badge { display:inline-block; margin-left:6px; padding:1px 6px; font-size:10.5px;
                 line-height:1.5; border-radius:4px; vertical-align:middle;
                 background:var(--surface-2); color:var(--fg-faint);
                 border:1px solid var(--line); font-weight:400; }
  .owner-badge.legacy { color:var(--accent); border-color:var(--accent-line);
                        background:var(--accent-soft); }
  .sess-item .title-row { display:flex; align-items:center; min-width:0; }
  .sess-item .title-row > div:first-child, .sess-item .title-row { min-width:0; }

  /* ---------- 布局骨架 ---------- */
  /* 三列固定：sidebar | toc | main。用 grid-column 显式指定，
     这样即使 toc 被 display:none 拿掉，main 仍在第 3 列，不会串行换行。
     （初版用 auto-placement + .with-toc 切列数，toc 一 display:none
       main 就掉到第二行 —— 主区塌到左上角） */
  .app { display:grid; grid-template-columns:var(--sidebar-w) var(--toc-w) 1fr; height:100vh; }
  .app:not(.with-toc) { grid-template-columns:var(--sidebar-w) 0 1fr; }
  .app:not(.with-toc) .toc { display:none; }
  /* 桌面端收起目录列（顶栏"目录"按钮控制）。三个选择器都得写：
     .app:not(.with-toc) 是 0,2,0，只写 .app(0,1,0) 压不住，列数收不回去。*/
  .app.toc-collapsed,
  .app.with-toc.toc-collapsed,
  .app:not(.with-toc).toc-collapsed { grid-template-columns:var(--sidebar-w) 0 1fr; }
  .app.toc-collapsed .toc { display:none; }
  .sidebar { grid-column:1; grid-row:1; }
  .toc { grid-column:2; grid-row:1; }
  .main { grid-column:3; grid-row:1; }

  /* ---------- 左侧：会话栏 ---------- */
  .sidebar { background:var(--surface); border-right:1px solid var(--line);
             display:flex; flex-direction:column; min-height:0; }
  .brand { padding:16px 18px 12px; display:flex; align-items:center; gap:9px; }
  .brand .mark { width:26px; height:26px; border-radius:7px; display:grid; place-items:center;
                 background:linear-gradient(135deg,var(--accent),#b8791f); color:#1a1206;
                 font-weight:700; font-size:13px; letter-spacing:-.5px; }
  .brand .name { font-weight:600; font-size:14.5px; letter-spacing:.2px; }
  .brand .ver { font-size:11px; color:var(--fg-faint); }

  .newbtn { margin:4px 14px 12px; padding:8px 12px; background:transparent; color:var(--fg);
            border:1px solid var(--line); border-radius:var(--radius-sm); cursor:pointer;
            font-family:inherit; font-size:13px; display:flex; align-items:center; justify-content:center;
            gap:7px; transition:border-color .15s, background .15s; }
  .newbtn:hover { border-color:var(--accent-line); background:var(--accent-soft); color:var(--accent); }
  .newbtn .plus { font-size:15px; line-height:1; }

  .sess-scroll { flex:1; overflow-y:auto; padding-bottom:12px; }
  .sess-item { padding:9px 14px 9px 16px; cursor:pointer; display:flex; align-items:flex-start; gap:8px;
               border-left:2px solid transparent; transition:background .12s; }
  .sess-item:hover { background:var(--surface-2); }
  .sess-item.active { background:var(--accent-soft); border-left-color:var(--accent); }
  .sess-item .title { flex:1; min-width:0; font-size:13px; overflow:hidden;
                      text-overflow:ellipsis; white-space:nowrap; }
  .sess-item.active .title { color:var(--accent); }
  .sess-item .meta { font-size:11px; color:var(--fg-faint); margin-top:2px;
                     overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .sess-item .actions { display:none; gap:2px; }
  .sess-item:hover .actions { display:flex; }
  .sess-item .actions button { background:transparent; border:0; color:var(--fg-faint);
                               cursor:pointer; padding:2px 4px; font-size:13px; border-radius:4px; }
  .sess-item .actions button:hover { color:var(--fg); background:var(--elevated); }
  .empty-list { padding:20px 16px; color:var(--fg-faint); font-size:12px; text-align:center; line-height:1.8; }

  .side-foot { padding:10px 14px; border-top:1px solid var(--line-soft); font-size:11px;
               color:var(--fg-faint); display:flex; justify-content:space-between; align-items:center; }

  /* ---------- 中间：目录栏 ---------- */
  .toc { background:var(--bg); border-right:1px solid var(--line); overflow-y:auto; padding:14px 0 24px;
         display:flex; flex-direction:column; min-height:0; }
  .toc-head { padding:0 16px 10px; }
  .toc-head .t { font-size:11px; text-transform:uppercase; letter-spacing:.9px; color:var(--fg-faint); }
  .toc-item { padding:6px 16px 6px 18px; font-size:12.5px; color:var(--fg-dim); cursor:pointer;
              border-left:2px solid transparent; display:flex; justify-content:space-between; gap:8px; }
  .toc-item:hover { color:var(--fg); background:var(--surface); }
  .toc-item.sub { padding-left:30px; font-size:12px; color:var(--fg-faint); }
  .toc-item.sub:hover { color:var(--fg-dim); }
  .toc-item .n { color:var(--fg-faint); font-family:var(--mono); font-size:11px; flex-shrink:0; }
  .toc-group { padding:12px 16px 4px; font-size:10.5px; text-transform:uppercase;
               letter-spacing:.9px; color:var(--fg-faint); }

  /* ---------- 右侧：主区 ---------- */
  .main { display:flex; flex-direction:column; min-width:0; min-height:0; background:var(--bg); }
  .topbar { padding:11px 20px; border-bottom:1px solid var(--line); display:flex;
            align-items:center; gap:12px; background:rgba(11,13,16,.85); backdrop-filter:blur(12px); }
  .book-select { display:flex; align-items:center; gap:8px; }
  .book-select select { background:var(--surface-2); color:var(--fg); border:1px solid var(--line);
                        border-radius:var(--radius-sm); padding:5px 9px; font-family:inherit; font-size:13px;
                        cursor:pointer; outline:none; max-width:280px; }
  .book-select select:focus { border-color:var(--accent-line); }
  .book-meta { font-size:11.5px; color:var(--fg-faint); }
  .topbar .spacer { flex:1; }
  .sess-title { color:var(--fg-dim); font-size:13px; max-width:320px; overflow:hidden;
                text-overflow:ellipsis; white-space:nowrap; cursor:text; padding:3px 8px;
                border-radius:5px; border:1px solid transparent; }
  .sess-title:hover { border-color:var(--line); }
  .sess-title[contenteditable=true] { background:var(--surface-2); border-color:var(--accent-line);
                                      outline:none; color:var(--fg); }
  .toc-toggle { display:block; background:transparent; border:1px solid var(--line); color:var(--fg-dim);
                border-radius:var(--radius-sm); padding:5px 9px; cursor:pointer; font-size:13px; }
  /* 目录展开时按钮点亮，收起时保持灰底 —— 让"现在到底显不显示目录"一眼可辨 */
  .toc-toggle.active { border-color:var(--accent-line); color:var(--fg); background:var(--surface); }

  /* ---------- 消息流 ---------- */
  .chat { flex:1; overflow-y:auto; padding:24px 20px 8px; }
  .thread { max-width:820px; margin:0 auto; }
  .msg { margin-bottom:22px; display:flex; gap:12px; }
  .msg .avatar { width:26px; height:26px; border-radius:7px; flex-shrink:0; display:grid; place-items:center;
                 font-size:11px; font-weight:600; margin-top:1px; }
  .msg.user .avatar { background:var(--user); color:var(--fg-dim); border:1px solid var(--user-line); }
  .msg.assistant .avatar { background:linear-gradient(135deg,var(--accent),#b8791f); color:#1a1206; }
  .msg .body { flex:1; min-width:0; }
  .msg.user .body { background:var(--user); border:1px solid var(--user-line); border-radius:var(--radius);
                    padding:9px 13px; white-space:pre-wrap; display:inline-block; max-width:100%; }
  .msg.assistant .body { font-size:14.2px; }
  /* ---------- 进度卡 + 停止（2026-12-27）---------- */
  .prog-card { border:1px solid var(--line-soft); border-radius:var(--radius);
               padding:10px 12px; background:var(--surface); display:flex;
               flex-direction:column; gap:6px; }
  .prog-head { display:flex; align-items:center; gap:8px; font-size:13.5px; color:var(--fg); }
  .prog-head .spacer { flex:1; }
  .prog-time { font-size:12px; color:var(--fg-faint); font-variant-numeric:tabular-nums; }
  .prog-stats { font-size:12px; color:var(--fg-dim); }
  .spinner { width:13px; height:13px; border:2px solid var(--line); border-top-color:var(--accent);
             border-radius:50%; display:inline-block; animation:spin .8s linear infinite;
             flex-shrink:0; }
  @keyframes spin { to { transform:rotate(360deg); } }
  .stop-btn { align-self:flex-start; padding:4px 14px; font-size:12px; cursor:pointer;
              background:transparent; color:var(--fg-dim); border:1px solid var(--line);
              border-radius:var(--radius-sm); font-family:inherit;
              transition:border-color .15s, color .15s; }
  .stop-btn:hover:not(:disabled) { border-color:var(--danger); color:var(--danger); }
  .stop-btn:disabled { opacity:.5; cursor:default; }
  .msg .body h1, .msg .body h2, .msg .body h3 { margin:14px 0 7px; line-height:1.35; font-weight:600; }
  .msg .body h1 { font-size:18px; } .msg .body h2 { font-size:16px; } .msg .body h3 { font-size:14.5px; }
  .msg .body p { margin:7px 0; }
  .msg .body ul, .msg .body ol { margin:7px 0; padding-left:20px; }
  .msg .body li { margin:3px 0; }
  .msg .body code { background:var(--surface-2); padding:1.5px 5px; border-radius:4px;
                    font-family:var(--mono); font-size:12.5px; color:#e8c789; }
  .msg .body pre { background:var(--surface); border:1px solid var(--line-soft); padding:11px 13px;
                   border-radius:var(--radius-sm); overflow-x:auto; }
  .msg .body pre code { background:transparent; padding:0; color:var(--fg); }
  .msg .body blockquote { border-left:2px solid var(--accent-line); padding:2px 0 2px 12px;
                          margin:9px 0; color:var(--fg-dim); }
  .msg .body a { color:var(--accent); }
  .msg .body a.ref { text-decoration:none; padding:1px 4px; border-radius:4px; font-weight:500;
                     background:var(--accent-soft); color:var(--accent); cursor:pointer; font-size:12.5px; }
  .msg .body a.ref:hover { background:var(--accent-line); }
  /* 回答工具条：复制等操作。默认淡，hover/触屏下才提起注意力 */
  .msg .acts { display:flex; align-items:center; gap:2px; margin-top:9px; }
  .msg .acts .act { width:29px; height:29px; display:grid; place-items:center; padding:0;
    border:0; border-radius:7px; background:transparent; color:var(--fg-faint);
    cursor:pointer; transition:background .15s, color .15s; }
  .msg .acts .act svg { width:15px; height:15px; display:block; }
  .msg .acts .act:hover { background:var(--surface-2); color:var(--fg); }
  .msg .acts .act:active { transform:scale(.94); }
  .msg .acts .act.ok { color:var(--accent); }
  .msg .acts .act.fail { color:var(--danger); }
  @media (hover:none) { .msg .acts .act { color:var(--fg-dim); } }

  /* ---------- 分享：选择模式 ---------- */
  .pick-dot { display:none; width:20px; height:20px; flex-shrink:0; align-self:flex-start;
    margin-top:3px; border-radius:50%; border:1.5px solid var(--line); background:var(--surface);
    place-items:center; transition:.15s; }
  .pick-dot::after { content:'✓'; font-size:12px; font-weight:700; color:#1a1206; opacity:0; }
  body.picking .msg.pickable .pick-dot { display:grid; }
  body.picking .msg.pickable { cursor:pointer; -webkit-tap-highlight-color:transparent;
    -webkit-user-select:none; user-select:none; }
  body.picking .msg.assistant.picked .pick-dot,
  body.picking .msg.user.picked .pick-dot { background:var(--accent); border-color:var(--accent); }
  body.picking .msg.assistant.picked .pick-dot::after,
  body.picking .msg.user.picked .pick-dot::after { opacity:1; }
  body.picking .msg.assistant.picked .body,
  body.picking .msg.user.picked .body { background:var(--accent-soft); border-radius:10px;
    box-shadow:0 0 0 1px var(--accent-line); }
  body.picking .msg .acts { display:none; }

  .share-bar { position:fixed; left:50%; transform:translateX(-50%); bottom:20px; z-index:60;
    display:none; align-items:center; gap:10px; background:var(--elevated);
    border:1px solid var(--line); border-radius:12px; padding:9px 12px;
    box-shadow:0 10px 30px rgba(0,0,0,.5); }
  body.picking .share-bar { display:flex; }
  .share-bar .cnt { font-size:13px; color:var(--fg-dim); white-space:nowrap; }
  .share-bar button { border:0; border-radius:8px; padding:7px 13px; font-size:13px;
    cursor:pointer; white-space:nowrap; }
  .share-bar .go { background:var(--accent); color:#1a1206; font-weight:600; }
  .share-bar .go:disabled { opacity:.4; cursor:default; }
  .share-bar .cancel { background:var(--surface-2); color:var(--fg-dim); }
  @media (max-width:520px) { .share-bar { left:12px; right:12px; transform:none; justify-content:space-between; } }

  /* 分享结果弹层 */
  .share-modal { position:fixed; inset:0; z-index:70; background:rgba(0,0,0,.55);
    display:grid; place-items:center; padding:20px; }
  .sm-card { background:var(--elevated); border:1px solid var(--line); border-radius:14px;
    padding:18px; width:min(460px,100%); box-shadow:0 20px 50px rgba(0,0,0,.6); }
  .sm-card .sm-t { font-size:14.5px; font-weight:600; margin-bottom:11px; }
  .sm-url { width:100%; background:var(--surface); border:1px solid var(--line); color:var(--fg-dim);
    border-radius:8px; padding:9px 11px; font-size:12.5px; font-family:ui-monospace,monospace; }
  .sm-ops { display:flex; gap:8px; justify-content:flex-end; margin-top:13px; }
  .sm-ops button { border:0; border-radius:8px; padding:8px 15px; font-size:13px; cursor:pointer; }
  .sm-ops .sm-copy { background:var(--accent); color:#1a1206; font-weight:600; }
  .sm-ops .sm-close { background:var(--surface-2); color:var(--fg-dim); }

  /* ---------- 引用区 ---------- */
  .hits { margin-top:14px; border-top:1px solid var(--line-soft); padding-top:10px; }
  .hits-head { color:var(--fg-faint); font-size:11px; margin-bottom:6px;
               display:flex; align-items:center; gap:6px; }
  .hit-group { margin-bottom:5px; }
  .hit-group > summary { cursor:pointer; padding:6px 10px; background:var(--surface);
                         border:1px solid var(--line-soft); border-radius:var(--radius-sm);
                         list-style:none; display:flex; justify-content:space-between;
                         align-items:center; gap:10px; font-size:12.5px; }
  .hit-group > summary::-webkit-details-marker { display:none; }
  .hit-group > summary::before { content:'▸'; color:var(--fg-faint); font-size:10px;
                                 transition:transform .15s; display:inline-block; margin-right:2px; }
  .hit-group[open] > summary::before { transform:rotate(90deg); }
  .hit-group .sec-name { color:var(--fg-dim); font-weight:500; }
  .hit-group .sec-cnt { color:var(--fg-faint); font-size:11px; font-family:var(--mono); flex-shrink:0; }
  .hit { margin:4px 0 0; padding:9px 11px; background:var(--surface); border:1px solid var(--line-soft);
         border-radius:var(--radius-sm); scroll-margin-top:20px; transition:background 1.4s ease-out; }
  .hit.highlight { background:var(--accent-soft); border-color:var(--accent-line); }
  .hit .path { color:var(--fg-dim); font-size:12.5px; display:flex; flex-wrap:wrap; align-items:center; gap:7px; }
  .hit .path .idx { color:var(--accent); font-family:var(--mono); font-size:11px; }
  .hit .path .score { color:var(--fg-faint); font-family:var(--mono); font-size:11px; }
  .hit .src-btn { color:var(--fg-faint); text-decoration:none; font-size:11.5px; padding:1px 6px;
                  border:1px solid var(--line); border-radius:4px; cursor:pointer; }
  .hit .src-btn:hover { color:var(--accent); border-color:var(--accent-line); }
  .hit .snip { color:var(--fg-dim); margin-top:5px; line-height:1.65; font-size:13px; }
  .hit .snip p { margin:3px 0; }

  .meta { color:var(--fg-faint); font-size:11px; margin-top:9px; font-family:var(--mono); }

  /* ---------- 原文抽屉 ---------- */
  .drawer-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.5); opacity:0; pointer-events:none;
                     transition:opacity .22s; z-index:40; }
  .drawer-backdrop.open { opacity:1; pointer-events:auto; }
  .drawer { position:fixed; top:0; right:0; height:100vh; width:min(720px,92vw);
            background:var(--surface); border-left:1px solid var(--line); z-index:41;
            transform:translateX(100%); transition:transform .24s cubic-bezier(.4,0,.2,1);
            display:flex; flex-direction:column; }
  .drawer.open { transform:translateX(0); }
  .drawer-head { padding:13px 18px; border-bottom:1px solid var(--line); display:flex;
                 align-items:center; gap:10px; flex-shrink:0; }
  .drawer-head .t { font-size:13.5px; font-weight:600; flex:1; min-width:0; overflow:hidden;
                    text-overflow:ellipsis; white-space:nowrap; }
  .drawer-head .close { background:transparent; border:0; color:var(--fg-faint); cursor:pointer;
                        font-size:17px; padding:2px 6px; border-radius:5px; }
  .drawer-head .close:hover { color:var(--fg); background:var(--surface-2); }
  .drawer-body { flex:1; overflow-y:auto; padding:18px 22px 40px; line-height:1.75; font-size:14px; }
  .drawer-body h1 { font-size:20px; margin:16px 0 9px; padding-bottom:7px; border-bottom:1px solid var(--line); }
  .drawer-body h2 { font-size:16px; color:var(--accent); margin:16px 0 7px; }
  .drawer-body h3 { font-size:14px; color:var(--fg-dim); margin:13px 0 6px; }
  .drawer-body p { margin:7px 0; }
  .drawer-body ul, .drawer-body ol { margin:7px 0; padding-left:22px; }
  .drawer-body code { background:var(--surface-2); padding:1.5px 5px; border-radius:4px;
                      font-family:var(--mono); font-size:12.5px; color:#e8c789; }
  .drawer-body pre { background:var(--bg); border:1px solid var(--line-soft); padding:11px 13px;
                     border-radius:var(--radius-sm); overflow-x:auto; }
  .drawer-body pre code { background:transparent; padding:0; color:var(--fg); }
  .drawer-body blockquote { border-left:2px solid var(--accent-line); padding-left:12px;
                            margin:9px 0; color:var(--fg-dim); }
  .drawer-body img { max-width:100%; border-radius:6px; }
  .drawer-body .highlight-anchor { background:var(--accent-soft); border-radius:4px; padding:1px 3px; }

  /* ---------- 输入区 ---------- */
  .composer { border-top:1px solid var(--line); padding:14px 20px 16px; background:var(--surface); }
  .input-wrap { max-width:820px; margin:0 auto; position:relative; }
  .input-row { display:flex; gap:9px; align-items:flex-end; }
  textarea { flex:1; background:var(--bg); color:var(--fg); border:1px solid var(--line);
            border-radius:var(--radius); padding:10px 13px; resize:none; font-family:inherit;
            font-size:14px; line-height:1.55; min-height:44px; max-height:180px; outline:none;
            transition:border-color .15s; }
  textarea:focus { border-color:var(--accent-line); }
  textarea::placeholder { color:var(--fg-faint); }
  .send { background:var(--accent); color:#1a1206; border:0; padding:0 18px; height:44px;
          border-radius:var(--radius); cursor:pointer; font-family:inherit; font-size:13.5px;
          font-weight:600; flex-shrink:0; transition:opacity .15s; }
  .send:disabled { opacity:.45; cursor:wait; }
  .hint { max-width:820px; margin:7px auto 0; font-size:11px; color:var(--fg-faint);
          display:flex; justify-content:space-between; gap:10px; }

  /* ---------- 空状态 ---------- */
  .empty { max-width:640px; margin:8vh auto 0; text-align:center; }
  .empty .eyebrow { font-size:11px; text-transform:uppercase; letter-spacing:1.4px;
                    color:var(--fg-faint); margin-bottom:14px; }
  .empty h2 { font-size:24px; font-weight:600; margin:0 0 8px; letter-spacing:-.3px; }
  .empty p { color:var(--fg-dim); font-size:13.5px; margin:0 0 26px; }
  .suggest { display:grid; gap:8px; text-align:left; }
  .suggest button { background:var(--surface); border:1px solid var(--line-soft); color:var(--fg-dim);
                    padding:11px 14px; border-radius:var(--radius-sm); cursor:pointer;
                    font-family:inherit; font-size:13px; text-align:left; transition:all .15s;
                    display:flex; align-items:center; gap:10px; }
  .suggest button:hover { border-color:var(--accent-line); color:var(--fg); background:var(--surface-2); }
  .suggest button .arrow { color:var(--fg-faint); font-size:12px; }

  /* ---------- 滚动条 ---------- */
  ::-webkit-scrollbar { width:9px; height:9px; }
  ::-webkit-scrollbar-track { background:transparent; }
  ::-webkit-scrollbar-thumb { background:#2a313b; border-radius:5px; border:2px solid var(--bg); }
  ::-webkit-scrollbar-thumb:hover { background:#39424f; }

  /* ---------- 响应式 ---------- */
  @media (max-width:1180px) {
    /* 三个选择器都写上：基础规则里的 .app:not(.with-toc) 特指 0,2,0，
       单写 .app（0,1,0）压不住它 —— 列数没切成 1 列，主区就被塞进 grid-column:1 的 0px 列里。*/
    .app, .app.with-toc, .app:not(.with-toc) { grid-template-columns:var(--sidebar-w) 0 1fr; }
    .app .toc { display:none; }
    .app .toc.open { display:flex; position:fixed; top:0; bottom:0; left:var(--sidebar-w);
                     /* 必须高于 .scrim(34)，否则遮罩盖在目录上，手指滑动全被遮罩吃掉、一碰就关。
                        与 .sidebar(35) 持平。*/ 
                     width:var(--toc-w); z-index:35; box-shadow:8px 0 30px rgba(0,0,0,.4); }
    .toc-toggle { display:block; }
  }
  @media (max-width:820px) {
    :root { --sidebar-w:0px; --toc-w:0px; }
    /* 同 1180 断点：必须同时压住 .app:not(.with-toc)，否则列数切不成 1 列、主区塌成 0 宽。*/
    .app, .app.with-toc, .app:not(.with-toc) { grid-template-columns:1fr; }
    .app .sidebar { grid-column:1; }
    .app .toc { grid-column:1; }
    .app .main { grid-column:1; }
    .sidebar { position:fixed; top:0; bottom:0; left:0; width:270px; z-index:35;
               transform:translateX(-100%); transition:transform .22s; }
    .sidebar.open { transform:translateX(0); box-shadow:8px 0 30px rgba(0,0,0,.5); }
    .menu-btn { display:block !important; }
    .app .toc.open { left:0; width:min(280px,85vw); }
    .chat { padding:16px 14px 8px; }
    .composer { padding:11px 14px 13px; }
    .drawer { width:100vw; }
    .topbar { padding:10px 14px; gap:8px; }
    /* 手机宽度一行放不下 5 个元素：去掉 book-meta（空状态里已写「作者 · 全部内容已建索引」），
       书选择器吃满剩余宽度，其余按钮不换行、不收缩 —— 否则「新建对话」会被截成「新…」、
       「目录」会折成两行。*/
    .book-meta { display:none; }
    .book-select { flex:1 1 auto; min-width:0; }
    .book-select select { width:100%; max-width:none; }
    .menu-btn, .toc-toggle { flex-shrink:0; white-space:nowrap; }
    .sess-title { max-width:96px; flex-shrink:0; white-space:nowrap; }
  }
  .menu-btn { display:none; background:transparent; border:1px solid var(--line); color:var(--fg-dim);
              border-radius:var(--radius-sm); padding:5px 9px; cursor:pointer; font-size:13px; }
  .scrim { position:fixed; inset:0; background:rgba(0,0,0,.45); z-index:34; display:none; }
  .scrim.open { display:block; }
</style>
</head>
<body>

<!-- ===== 登录页（没登录时盖住整个应用） ===== -->
<div class="login-page" id="loginPage" hidden>
  <form class="login-card" id="loginForm" onsubmit="return doLogin(event)">
    <div class="login-mark">R</div>
    <div class="login-title">RAG on Book</div>
    <div class="login-sub">读书问答 · 登录后使用</div>
    <input type="text" id="loginUser" placeholder="用户名" autocomplete="username" autofocus>
    <input type="password" id="loginPass" placeholder="密码" autocomplete="current-password">
    <div class="login-err" id="loginErr"></div>
    <button type="submit" class="login-btn">登录</button>
  </form>
</div>

<!-- ===== 用户管理弹窗（admin） ===== -->
<div class="um-modal" id="userModal" hidden>
  <div class="um-card">
    <div class="um-head">
      <span class="um-title">用户管理</span>
      <span class="spacer"></span>
      <button class="um-x" onclick="closeUserModal()" aria-label="关闭">✕</button>
    </div>
    <div class="um-list" id="umList"></div>
    <div class="um-form">
      <div class="um-sub">新建用户</div>
      <input type="text" id="umUser" placeholder="用户名" autocomplete="off">
      <input type="password" id="umPass" placeholder="密码" autocomplete="new-password">
      <label class="um-check"><input type="checkbox" id="umAdmin"> 管理员权限</label>
      <div class="login-err" id="umErr"></div>
      <button class="login-btn" onclick="createUser()">创建</button>
    </div>
  </div>
</div>

<div class="app" id="app">
  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="mark">R</div>
      <div>
        <div class="name">RAG on Book</div>
        <div class="ver">读书问答 · 本地检索</div>
      </div>
    </div>
    <button class="newbtn" onclick="newChat()"><span class="plus">＋</span> 新对话</button>
    <div class="sess-scroll"><div id="sessList"></div></div>
    <div class="side-foot">
      <span id="bookCount"></span>
      <span id="vecInfo"></span>
    </div>
  </aside>

  <nav class="toc" id="toc">
    <div class="toc-head"><div class="t" id="tocTitle">目录</div></div>
    <div id="tocList"></div>
  </nav>

  <main class="main">
    <div class="topbar">
      <button class="menu-btn" onclick="toggleSidebar()">☰</button>
      <div class="book-select">
        <select id="bookSel" onchange="onBookChange(this.value)"></select>
      </div>
      <span class="book-meta" id="bookMeta"></span>
      <button class="toc-toggle" id="tocBtn" onclick="toggleToc()">目录</button>
      <span class="spacer"></span>
      <span class="sess-title" id="sessTitle" title="点击重命名">新对话</span>
      <div class="user-menu">
        <button class="user-btn" id="userBtn" onclick="toggleUserMenu(event)" title="账号">
          <span id="userName">—</span><span class="caret">▾</span>
        </button>
        <div class="user-drop" id="userDrop" hidden>
          <div class="ud-row" id="udRole"></div>
          <button class="ud-item" id="udManage" onclick="manageUsers()">管理用户</button>
          <button class="ud-item" onclick="doLogout()">退出登录</button>
        </div>
      </div>
    </div>
    <div class="chat" id="msgs"></div>
    <div class="composer">
      <div class="input-wrap">
        <div class="input-row">
          <textarea id="q" placeholder="问点什么…（Enter 发送，Shift+Enter 换行）" autofocus></textarea>
          <button class="send" id="btn" onclick="send()">发送</button>
        </div>
        <div class="hint">
          <span id="hintLeft"></span>
          <span>Enter 发送 · Shift+Enter 换行</span>
        </div>
      </div>
    </div>
  </main>
</div>

<div class="scrim" id="scrim" onclick="closeMobile()"></div>
<div class="drawer-backdrop" id="drawerBg" onclick="closeDrawer()"></div>
<aside class="drawer" id="drawer">
  <div class="drawer-head">
    <span class="t" id="drawerTitle">原文</span>
    <button class="close" onclick="closeDrawer()">✕</button>
  </div>
  <div class="drawer-body" id="drawerBody"></div>
</aside>

<script>
if (window.marked) {
  marked.setOptions({ breaks: true, gfm: true, headerIds: true, headerPrefix: 'h-', mangle: false });
}
function md(text) {
  if (!text) return '';
  if (!window.marked || !window.DOMPurify) return escape(text);
  const html = marked.parse(String(text));
  return DOMPurify.sanitize(html, { ADD_ATTR: ['target', 'id'] });
}
function linkifyRefs(html) {
  return html.replace(/\[(\d{1,2})\]/g, (m, n) => `<a href="#ref-${n}" class="ref" data-ref="${n}">[${n}]</a>`);
}
function escape(s) {
  return String(s||'').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
}

// ===== 全局状态 =====
let SID = localStorage.getItem('ragbook_sid') || null;
let BOOKS = [];
// 当前登录用户 + 是否 admin（启动时从 /api/me 拿）
let ME = {id:0, username:'', is_admin:false};
let UM_USERS = {};
let IS_ADMIN = false;
// 当前书：URL 的 ?book= 优先（分享/收藏能直接定位），其次 localStorage，最后取第一本
const URL_BOOK = new URLSearchParams(location.search).get('book');
let BOOK = URL_BOOK || localStorage.getItem('ragbook_book') || null;
let OUTLINE = {kind:'topic', items:[]};
const $list = document.getElementById('sessList');
const $msgs = document.getElementById('msgs');
const $q = document.getElementById('q');
const $btn = document.getElementById('btn');
const $title = document.getElementById('sessTitle');
// API 基址：直连（/）和反代（/t/ragbook/）都能跑 —— 相对路径，不要硬编码前缀
const BASE = location.pathname.endsWith('/') ? location.pathname : location.pathname.replace(/[^/]*$/, '');
const $bookSel = document.getElementById('bookSel');
const $bookMeta = document.getElementById('bookMeta');
const $tocList = document.getElementById('tocList');
const $tocTitle = document.getElementById('tocTitle');
const $drawer = document.getElementById('drawer');
const $drawerBody = document.getElementById('drawerBody');
const $drawerTitle = document.getElementById('drawerTitle');
const $drawerBg = document.getElementById('drawerBg');

function currentBook() { return BOOKS.find(b => b.id === BOOK) || null; }

// ===== 书清单 =====
async function loadBooks() {
  const r = await fetch(BASE+'api/books');
  const d = await r.json();
  BOOKS = d.books || [];
  if (!BOOKS.length) {
    $bookSel.innerHTML = '<option>暂无书目</option>';
    return;
  }
  if (!BOOK || !BOOKS.some(b => b.id === BOOK)) {
    const first = BOOKS.find(b => b.chunk_count) || BOOKS[0];
    BOOK = first.id;
    localStorage.setItem('ragbook_book', BOOK);
  }
  $bookSel.innerHTML = BOOKS.map(b =>
    `<option value="${b.id}"${b.id===BOOK?' selected':''}>${escape(b.title)}</option>`).join('');
  document.getElementById('bookCount').textContent = BOOKS.length + ' 本书';
  applyBook();
}

// 让地址栏始终反映当前书：/t/ragbook/?book=<id>
// 用 replaceState 而不是 pushState —— 切书会顺带清空当前会话，进历史栈后"后退"会回到
// 一个书切了、对话却没了的半吊子状态，不如让 URL 只做定位不参与导航。
function syncUrl() {
  if (!BOOK) return;
  const want = BASE + '?book=' + encodeURIComponent(BOOK);
  if (location.pathname + location.search !== want) history.replaceState(null, '', want);
}

function applyBook() {
  const b = currentBook();
  if (!b) return;
  OUTLINE = b.outline || {kind:'topic', items:[]};
  $bookMeta.textContent = [b.author, b.chunk_count ? (b.chunk_count + ' 块') : '未建索引'].filter(Boolean).join(' · ');
  document.getElementById('vecInfo').textContent = '';
  localStorage.setItem('ragbook_book', BOOK);
  syncUrl();
  renderOutline();
  renderEmpty();
  // 占位文案也不按书硬编章号/术语：chapter 类统一给通用示例，避免黄仁勋那本提示「第8章·弱隔离级别」
  $q.placeholder = b.meta_kind === 'chapter'
    ? '问点什么…（如「第8章讲什么」「某一节讲了什么」）'
    : '问点什么…（如「快排怎么写」「TCP 三次握手为什么是三次」）';
}

function onBookChange(v) {
  BOOK = v;
  applyBook();
  // 切书 = 新话题，清空当前会话视图（后端会话保留）
  SID = null;
  localStorage.removeItem('ragbook_sid');
  loadSessions();
  $msgs.innerHTML = '';
  $title.textContent = '新对话';
  renderEmpty();
}

function renderOutline() {
  const items = OUTLINE.items || [];
  const app = document.getElementById('app');
  if (items.length) app.classList.add('with-toc'); else app.classList.remove('with-toc');
  if (OUTLINE.kind === 'chapter') {
    $tocTitle.textContent = '章节';
    // it.kind 区分条目类型（parse.py 生成）：
    //   chapter = 正文章（key 是章号）| region = 前置/后记/致谢 | guide = 导读文章
    // 三类的提问文案不同：章用"第N章 标题"，其余直接用标题。
    const askText = it => it.kind === 'chapter'
      ? `第${it.key}章 ${it.title}`
      : (it.title || '');
    $tocList.innerHTML = items.map(it => {
      const subs = (it.sections || []).map(s =>
        `<div class="toc-item sub" onclick="askAbout('${escape(askText(it)).replace(/'/g, "\\'")} ${escape(s).replace(/'/g, "\\'")}')">${escape(s)}</div>`).join('');
      const label = it.kind === 'chapter'
        ? `${escape(it.key)} · ${escape(it.title)}`
        : escape(it.title);
      return `<div class="toc-item" onclick="askAbout('${escape(askText(it)).replace(/'/g, "\\'")}')">
                <span>${label}</span></div>${subs}`;
    }).join('');
  } else {
    $tocTitle.textContent = '主题';
    // files 元素是 {name, topic} 对象（parse.py 生成的），取 name 展示、topic 提问
    const fname = f => (f && typeof f === 'object') ? (f.name || '') : String(f || '');
    const ftopic = f => (f && typeof f === 'object') ? (f.topic || f.name || '') : String(f || '');
    $tocList.innerHTML = items.map(it => {
      const files = (it.files || []).map(f =>
        `<div class="toc-item sub" onclick="askAbout('${escape(ftopic(f)).replace(/'/g, "\\'")}')">${escape(fname(f))}</div>`).join('');
      return `<div class="toc-group">${escape(it.title)}</div>
              <div class="toc-item" onclick="askAbout('${escape(it.title).replace(/'/g, "\\'")}')"><span>${escape(it.title)}</span>
                <span class="n">${(it.files||[]).length}</span></div>${files}`;
    }).join('');
  }
}

function askAbout(text) {
  $q.value = text;
  $q.focus();
  send();
}

// 空状态的推荐问题：book.json 的 meta.suggestions > 按目录树推导 > 通用兜底。
// 以前按 meta_kind 硬编第四章那四条，任何 chapter 类的书都套用 DDIA 的问题。
function suggestionsFor(b) {
  if (b.suggestions && b.suggestions.length) return b.suggestions.slice(0, 4);
  const items = (b.outline && b.outline.items) || [];
  if (b.meta_kind === 'chapter') {
    const chs = items.filter(it => /^\d+$/.test(it.key || ''));
    const picks = [chs[0], chs[Math.floor(chs.length / 2)], chs[chs.length - 1]].filter(Boolean);
    const out = picks.map(it => `第${it.key}章讲了什么？`);
    const withSec = chs.find(it => (it.sections || []).length > 1);
    if (withSec) out.push(`「${withSec.sections[1]}」讲了什么？`);
    if (out.length) return out.slice(0, 4);
  }
  return ['快速排序怎么实现？', 'TCP 三次握手为什么是三次？', 'B+ 树索引的原理？', 'MySQL 索引为什么用 B+ 树？'];
}

function renderEmpty() {
  const b = currentBook();
  if (!b) { $msgs.innerHTML = '<div class="empty"><h2>还没有可用的书</h2><p>先跑 parse.py + index.py 建索引</p></div>'; return; }
  const sug = suggestionsFor(b);
  $msgs.innerHTML = `<div class="empty">
    <div class="eyebrow">${escape(b.subtitle || b.title)}</div>
    <h2>${escape(b.title)}</h2>
    <p>${escape(b.author || '')}${b.author ? ' · ' : ''}全部内容已建索引，问点具体的</p>
    <div class="suggest">${sug.map(s =>
      `<button onclick="askAbout('${escape(s).replace(/'/g, "\\'")}')"><span>${escape(s)}</span><span class="arrow">→</span></button>`).join('')}</div>
  </div>`;
}

// ===== 会话 =====
$title.addEventListener('click', () => {
  const old = $title.textContent;
  $title.contentEditable = 'true';
  $title.focus();
  const r = document.createRange(); r.selectNodeContents($title);
  const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(r);
  const finish = () => {
    $title.contentEditable = 'false';
    $title.removeEventListener('blur', finish);
    $title.removeEventListener('keydown', onKey);
    const newTitle = ($title.textContent || '').trim() || old;
    $title.textContent = newTitle;
    if (SID && newTitle !== old) {
      fetch(BASE+'api/sessions/' + SID + '/rename', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({title: newTitle})
      }).then(() => loadSessions());
    }
  };
  const onKey = e => { if (e.key === 'Enter') { e.preventDefault(); $title.blur(); }
                      if (e.key === 'Escape') { $title.textContent = old; $title.blur(); } };
  $title.addEventListener('blur', finish);
  $title.addEventListener('keydown', onKey);
});

$q.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
$q.addEventListener('input', () => {
  $q.style.height = 'auto';
  $q.style.height = Math.min($q.scrollHeight, 180) + 'px';
});

async function loadSessions() {
  const r = await fetch(BASE+'api/sessions');
  const d = await r.json();
  $list.innerHTML = '';
  if (!d.sessions.length) {
    $list.innerHTML = '<div class="empty-list">还没有对话<br>点「＋ 新对话」开始</div>';
    return;
  }
  d.sessions.forEach(s => {
    const div = document.createElement('div');
    div.className = 'sess-item' + (s.id === SID ? ' active' : '');
    div.dataset.sid = s.id;
    const preview = s.first_q ? s.first_q.slice(0, 30) : '空对话';
    const ago = relTime(s.updated_at);
    const bookTag = s.book ? (BOOKS.find(b=>b.id===s.book)?.title || s.book) : '';
    // 归属徽章：只有 admin 能看到别人的会话，所以只在 admin 视角显示
    const ownerTag = IS_ADMIN && s.user_id !== ME.id
      ? `<span class="owner-badge${s.user_id===0?' legacy':''}">${escape(s.owner_label||'未归属')}</span>` : '';
    div.innerHTML = `
      <div class="title">
        <div class="title-row">${escape(s.title)}${ownerTag}</div>
        <div class="meta">${escape(bookTag ? bookTag + ' · ' : '')}${escape(preview)} · ${ago}</div>
      </div>
      <div class="actions">
        <button onclick="renameInline(event,'${s.id}')" title="重命名">✎</button>
        <button onclick="delSession(event,'${s.id}')" title="删除">🗑</button>
      </div>`;
    div.onclick = e => {
      if (e.target.closest('.actions')) return;
      switchSession(s.id);
    };
    $list.appendChild(div);
  });
}

function relTime(ts) {
  const d = (Date.now()/1000 - ts);
  if (d < 60) return '刚刚';
  if (d < 3600) return Math.floor(d/60) + '分钟前';
  if (d < 86400) return Math.floor(d/3600) + '小时前';
  if (d < 86400*7) return Math.floor(d/86400) + '天前';
  return new Date(ts*1000).toLocaleDateString('zh-CN', {month:'numeric', day:'numeric'});
}

async function loadSession(sid) {
  const r = await fetch(BASE+'api/session/' + sid);
  const d = await r.json();
  $msgs.innerHTML = '';
  if (!d.messages.length) {
    renderEmpty();
  } else {
    d.messages.forEach(m => {
      if (m.role === 'user') appendMsg('user', m.content);
      else appendMsg('assistant', m.content, m.hits, m.llm_ms ? `LLM ${m.llm_ms}ms` : '');
    });
  }
  $msgs.scrollTop = $msgs.scrollHeight;
}

async function switchSession(sid) {
  SID = sid;
  localStorage.setItem('ragbook_sid', SID);
  document.querySelectorAll('.sess-item').forEach(el => el.classList.toggle('active', el.dataset.sid === sid));
  const r = await fetch(BASE+'api/session/' + sid);
  const d = await r.json();
  $title.textContent = d.title || '新对话';
  if (d.book && d.book !== BOOK) { BOOK = d.book; $bookSel.value = BOOK; applyBook(); }
  await loadSession(sid);
}

async function newChat() {
  const r = await fetch(BASE+'api/sessions', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({book: BOOK})
  });
  const d = await r.json();
  SID = d.session_id;
  localStorage.setItem('ragbook_sid', SID);
  await loadSessions();
  switchSession(SID);
  $q.focus();
}

async function renameInline(ev, sid) {
  ev.stopPropagation();
  const item = ev.target.closest('.sess-item');
  const titleEl = item.querySelector('.title > div');
  const old = titleEl.textContent;
  const neu = prompt('新标题：', old);
  if (neu === null || neu.trim() === '' || neu === old) return;
  await fetch(BASE+'api/sessions/' + sid + '/rename', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({title: neu.trim().slice(0,80)})
  });
  if (sid === SID) $title.textContent = neu.trim().slice(0,80);
  await loadSessions();
}

async function delSession(ev, sid) {
  ev.stopPropagation();
  if (!confirm('删除这个会话？')) return;
  await fetch(BASE+'api/sessions/' + sid, {method:'DELETE'});
  if (sid === SID) {
    SID = null;
    localStorage.removeItem('ragbook_sid');
    $msgs.innerHTML = '';
    $title.textContent = '新对话';
    renderEmpty();
  }
  await loadSessions();
}

// ── 进度 + 停止（2026-12-27）────────────────────────────────────────
// task_id 前端生成 —— api/ask 是阻塞的，响应回来之前拿不到任何 id，
// 就没法拉进度、也没法喊停。自己在发请求那一刻就知道最省事。
let CURRENT_TASK = null;
let PROGRESS_TIMER = null;

function newTaskId() {
  return 't' + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

function showProgress(taskId) {
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.id = 'progressBox';
  div.innerHTML = `<div class="avatar">书</div>
    <div class="body">
      <div class="prog-card">
        <div class="prog-head">
          <span class="spinner"></span>
          <span id="progAction">正在检索这本书…</span>
          <span class="spacer"></span>
          <span class="prog-time" id="progTime">0s</span>
        </div>
        <div class="prog-stats" id="progStats">第 0 轮 · 0 次工具调用</div>
        <button class="btn stop-btn" id="stopBtn">停止</button>
      </div>
    </div>`;
  $msgs.appendChild(div);
  div.querySelector('#stopBtn').addEventListener('click', stopRun);
  $msgs.scrollTop = $msgs.scrollHeight;
  PROGRESS_TIMER = setInterval(() => pollProgress(taskId), 1500);
}

async function pollProgress(taskId) {
  try {
    const r = await fetch(BASE+'api/progress');
    const d = await r.json();
    const task = (d.tasks || []).find(t => t.task_id === taskId);
    if (!task) return;   // 任务已结束 —— 不用管，等 ask 返回
    const p = task.progress || {};
    const act = document.getElementById('progAction');
    const st = document.getElementById('progStats');
    const tm = document.getElementById('progTime');
    if (act && p.current_action) act.textContent = p.current_action;
    if (st) st.textContent = `第 ${p.turn || 0} 轮 · ${p.tool_calls || 0} 次工具调用`;
    if (tm) tm.textContent = Math.round(task.elapsed_s || 0) + 's';
  } catch (e) {
    // 轮询失败不打扰用户，但要留痕（静默 catch 会藏住真 bug）
    console.warn('[ragbook] 进度轮询失败:', e && e.message ? e.message : e);
  }
}

function clearProgress() {
  if (PROGRESS_TIMER) { clearInterval(PROGRESS_TIMER); PROGRESS_TIMER = null; }
  const box = document.getElementById('progressBox');
  if (box) box.remove();
  CURRENT_TASK = null;
}

async function stopRun() {
  if (!CURRENT_TASK) return;
  const btn = document.getElementById('stopBtn');
  if (btn) { btn.disabled = true; btn.textContent = '停止中…'; }
  try {
    await fetch(BASE+'api/stop', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ task_id: CURRENT_TASK })
    });
    const act = document.getElementById('progAction');
    if (act) act.textContent = '正在停止…';
  } catch (e) {
    if (btn) { btn.disabled = false; btn.textContent = '停止'; }
  }
}

async function send() {
  const q = $q.value.trim();
  if (!q) return;
  if (!SID) {
    const r = await fetch(BASE+'api/sessions', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({book: BOOK})
    });
    SID = (await r.json()).session_id;
  }
  $btn.disabled = true;
  $q.value = '';
  $q.style.height = 'auto';
  removeEmpty();
  appendMsg('user', q);

  // 进度卡 + 停止（超 5 秒内核自动汇报动作）
  // 进度卡本身就是"正在跑"的指示 —— 不再另起一个「正在检索…」占位消息，
  // 否则屏幕上两条都在说"在跑"，冗余。
  CURRENT_TASK = newTaskId();
  showProgress(CURRENT_TASK);

  const ctrl = new AbortController();
  const guard = setTimeout(() => ctrl.abort(), 120000);
  try {
    const r = await fetch(BASE+'api/ask', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ query:q, session_id:SID, top_k:5, book:BOOK, task_id:CURRENT_TASK }),
      signal: ctrl.signal
    });
    const raw = await r.text();
    let d = null;
    if (raw && (r.headers.get('content-type') || '').includes('application/json')) {
      try { d = JSON.parse(raw); } catch { d = null; }
    }
    clearProgress();
    if (!d) {
      appendMsg('assistant', `⚠️ 服务响应异常（HTTP ${r.status}）。若回答已生成会自动显示，否则请稍后重试。`);
      try { await loadSession(SID); } catch {}
    } else if (d.error) {
      appendMsg('assistant', '⚠️ ' + d.error, d.hits || []);
    } else {
      const intentTag = d.intent ? ` · ${d.intent}[${d.intent_src}]` : '';
      const stopped = (d.agent_stats || {}).exit_reason === 'stopped_by_user';
      appendMsg('assistant', stopped ? '（已被你停止）' : (d.answer || '（无回答）'), d.hits || [],
                `检索 ${d.search_ms}ms · LLM ${d.llm_ms}ms${intentTag}`);
      SID = d.session_id;
      localStorage.setItem('ragbook_sid', SID);
      await loadSessions();
      document.querySelectorAll('.sess-item').forEach(el => el.classList.toggle('active', el.dataset.sid === SID));
      const item = document.querySelector(`.sess-item[data-sid="${SID}"]`);
      if (item) $title.textContent = item.querySelector('.title > div').textContent;
    }
  } catch (e) {
    clearProgress();
    if (e.name === 'AbortError') {
      appendMsg('assistant', '⏳ 生成超时被中断。回答可能仍在生成：请稍等几秒刷新查看，或重新发送问题。');
    } else {
      appendMsg('assistant', '⚠️ 网络错误：' + e.message + '。请检查服务是否在线后重试。');
    }
  } finally {
    clearTimeout(guard);
  }
  $btn.disabled = false;
  $q.focus();
  $msgs.scrollTop = $msgs.scrollHeight;
}

function appendMsg(role, text, hits, meta) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const bodyHtml = role === 'assistant' ? linkifyRefs(md(text || '')) : escape(text || '');
  const hitsHtml = hits && hits.length ? renderHits(hits) : '';
  const metaHtml = meta ? `<div class="meta">${meta}</div>` : '';
  // 回答正文单独包一层 .ans：复制只拷这一层，不把引用块和耗时元信息一起带走
  div.innerHTML = `<div class="avatar">${role==='user'?'我':'书'}</div>
                   <div class="body"><div class="ans">${bodyHtml}</div>${buildActions(role, text)}${hitsHtml}${metaHtml}</div>`;
  div.dataset.raw = String(text || '');   // 分享选轮次时用它和库里的消息对齐
  // 监听挂在整条消息（div）上，不是 .body：
  // 勾选圈是 .body 的兄弟节点，挂在 .body 上点圈完全不触发 —— 手机上用户就是去点圈的。
  div.addEventListener('click', e => {
    if (document.body.classList.contains('picking')) {
      if (div.classList.contains('pickable')) { e.preventDefault(); togglePick(div); }
      return;
    }
    const act = e.target.closest('.act');
    if (act) {
      e.preventDefault();
      if (act.dataset.act === 'share') enterPickMode();
      else doCopyBtn(act, (div.querySelector('.ans') || {}).innerText || text || '');
      return;
    }
    const a = e.target.closest('a.ref');
    if (a) { e.preventDefault(); jumpToRef(a.dataset.ref, div); return; }
    const src = e.target.closest('.src-btn');
    if (src) { e.preventDefault(); openSource(src.dataset.book, src.dataset.source, src.dataset.anchor, div); }
  });
  $msgs.appendChild(div);
  $msgs.scrollTop = $msgs.scrollHeight;
  return div;
}

// ===== 回答工具条（复制）=====
const ICON_COPY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11.5" height="11.5" rx="2.6"/><path d="M5.6 15H5a1.5 1.5 0 0 1-1.5-1.5V5A1.5 1.5 0 0 1 5 3.5h8.5A1.5 1.5 0 0 1 15 5v.5"/></svg>';
const ICON_OK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.6l4.6 4.5L19 7.4"/></svg>';
const ICON_FAIL = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M7 7l10 10M17 7L7 17"/></svg>';
const ICON_SHARE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="17.6" cy="5.6" r="2.5"/><circle cx="6.4" cy="12" r="2.5"/><circle cx="17.6" cy="18.4" r="2.5"/><path d="M8.7 10.8l6.6-3.9M8.7 13.2l6.6 3.9"/></svg>';

// 占位/报错类消息不是"回答"，不该出现复制按钮
function isTransient(t) { return /^(正在检索|⚠️|⏳)/.test((t || '').trim()); }

function buildActions(role, text) {
  if (role !== 'assistant' || isTransient(text)) return '';
  return `<div class="acts"><button class="act" type="button" data-act="copy" title="复制" aria-label="复制">${ICON_COPY}</button><button class="act" type="button" data-act="share" title="分享" aria-label="分享">${ICON_SHARE}</button></div>`;
}

// 公网走的是 http:// —— 非安全上下文里 navigator.clipboard 是 undefined（手机浏览器尤其如此），
// 所以必须有 execCommand 兜底，否则按钮点了没反应。
function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text).then(() => true).catch(() => legacyCopy(text));
  }
  return Promise.resolve(legacyCopy(text));
}

function legacyCopy(text) {
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0;';
    document.body.appendChild(ta);
    ta.select();
    ta.setSelectionRange(0, ta.value.length);   // iOS 必须显式 setSelectionRange
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch (e) { return false; }
}

function doCopyBtn(btn, text) {
  copyText(text).then(ok => {
    clearTimeout(btn._reset);
    btn.classList.toggle('ok', ok);
    btn.classList.toggle('fail', !ok);
    btn.innerHTML = ok ? ICON_OK : ICON_FAIL;
    btn.title = ok ? '已复制' : '复制失败';
    btn._reset = setTimeout(() => {
      btn.classList.remove('ok', 'fail');
      btn.innerHTML = ICON_COPY;
      btn.title = '复制';
    }, 1400);
  });
}

// ===== 分享：手选几轮对话 =====
let picking = false;

// 把 DOM 里的消息和库里的消息按「角色 + 内容」对齐，拿到 message id。
// 为什么不在渲染时就带 id：/api/ask 的返回体里没有消息 id，
// 刚生成那条在库里有 id 但前端不知道；进选择模式时拉一次会话即可。
function alignMessageIds(msgs) {
  const nodes = Array.from(document.querySelectorAll('#msgs .msg'));
  const used = new Set();
  nodes.forEach(n => {
    const role = n.classList.contains('user') ? 'user' : 'assistant';
    const raw = n.dataset.raw || '';
    const hit = msgs.find(m => !used.has(m.id) && m.role === role && String(m.content || '') === raw);
    if (hit) { used.add(hit.id); n.dataset.mid = String(hit.id); }
  });
}

function ensureShareBar() {
  let bar = document.getElementById('shareBar');
  if (bar) return bar;
  bar = document.createElement('div');
  bar.id = 'shareBar';
  bar.className = 'share-bar';
  bar.innerHTML = `<span class="cnt" id="shareCnt">已选 0 轮</span>
    <span style="display:flex;gap:8px">
      <button class="cancel" type="button" id="shareCancel">取消</button>
      <button class="go" type="button" id="shareGo" disabled>分享</button>
    </span>`;
  document.body.appendChild(bar);
  bar.querySelector('#shareCancel').onclick = exitPickMode;
  bar.querySelector('#shareGo').onclick = submitShare;
  return bar;
}

// 一轮 = 提问 + 回答。点提问或点回答都算选这一轮，统一归到 assistant 节点上。
function turnOf(el) {
  if (el.classList.contains('assistant')) return el;
  const nx = el.nextElementSibling;
  return (nx && nx.classList.contains('assistant')) ? nx : null;
}
function pairOf(turn) {
  const pv = turn.previousElementSibling;
  return (pv && pv.classList.contains('user')) ? pv : null;
}

function addPickDot(el) {
  if (el.querySelector('.pick-dot')) return;
  const dot = document.createElement('div');
  dot.className = 'pick-dot';
  el.insertBefore(dot, el.firstChild);
}

async function enterPickMode() {
  if (!SID) { alert('先开始一段对话再分享'); return; }
  try {
    const r = await fetch(BASE + 'api/session/' + encodeURIComponent(SID));
    const d = await r.json();
    alignMessageIds(d.messages || []);
  } catch (e) { alert('读取会话失败：' + e.message); return; }

  let n = 0;
  document.querySelectorAll('#msgs .msg.assistant').forEach(el => {
    if (!el.dataset.mid) return;             // 占位/报错消息不在库里，不能选
    el.classList.add('pickable');
    addPickDot(el);
    const q = pairOf(el);
    if (q) { q.classList.add('pickable'); addPickDot(q); }
    n++;
  });
  if (!n) { alert('这段会话里还没有可分享的回答'); return; }
  ensureShareBar();
  picking = true;
  document.body.classList.add('picking');
  updateShareCnt();
}

function exitPickMode() {
  picking = false;
  document.body.classList.remove('picking');
  document.querySelectorAll('#msgs .msg').forEach(el => {
    el.classList.remove('pickable', 'picked');
    const d = el.querySelector('.pick-dot');
    if (d) d.remove();
  });
}

// 点提问或点回答都作用在同一个 turn 上；提问和回答一起高亮
function togglePick(el) {
  const turn = turnOf(el);
  if (!turn) return;
  const on = !turn.classList.contains('picked');
  turn.classList.toggle('picked', on);
  const q = pairOf(turn);
  if (q) q.classList.toggle('picked', on);
  updateShareCnt();
}

function pickedIds() {
  const ids = [];
  document.querySelectorAll('#msgs .msg.assistant.picked').forEach(el => {
    const q = pairOf(el);
    if (q && q.dataset.mid) ids.push(+q.dataset.mid);
    if (el.dataset.mid) ids.push(+el.dataset.mid);
  });
  return ids;
}

function updateShareCnt() {
  const n = document.querySelectorAll('#msgs .msg.assistant.picked').length;
  const cnt = document.getElementById('shareCnt');
  const go = document.getElementById('shareGo');
  if (cnt) cnt.textContent = '已选 ' + n + ' 轮';
  if (go) go.disabled = (n === 0);
}

async function submitShare() {
  const ids = pickedIds();
  if (!ids.length) return;
  const go = document.getElementById('shareGo');
  if (go) { go.disabled = true; go.textContent = '生成中…'; }
  try {
    const r = await fetch(BASE + 'api/share', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: SID, message_ids: ids })
    });
    const d = await r.json();
    if (d.error) { alert('分享失败：' + d.error); return; }
    exitPickMode();
    showShareResult(location.origin + BASE + 's/' + d.token, d.created);
  } catch (e) {
    alert('分享失败：' + e.message);
  } finally {
    if (go) { go.disabled = false; go.textContent = '分享'; }
  }
}

function showShareResult(url, created) {
  const el = document.createElement('div');
  el.className = 'share-modal';
  el.innerHTML = `<div class="sm-card">
      <div class="sm-t">${created ? '分享链接已生成' : '这个选择之前分享过，还是同一个链接'}</div>
      <input class="sm-url" readonly value="${escape(url)}">
      <div class="sm-ops">
        <button class="sm-copy" type="button">复制链接</button>
        <button class="sm-close" type="button">关闭</button>
      </div>
    </div>`;
  el.querySelector('.sm-close').onclick = () => el.remove();
  el.onclick = e => { if (e.target === el) el.remove(); };
  el.querySelector('.sm-copy').onclick = () => copyText(url).then(ok => {
    const b = el.querySelector('.sm-copy');
    b.textContent = ok ? '已复制' : '复制失败';
    setTimeout(() => { b.textContent = '复制链接'; }, 1400);
  });
  document.body.appendChild(el);
  const inp = el.querySelector('.sm-url');
  inp.focus(); inp.select();
}

function jumpToRef(n, msgDiv) {
  const target = msgDiv.querySelector(`.hit#ref-${n}`);
  if (!target) return;
  let p = target.parentElement;
  while (p && p !== msgDiv) {
    if (p.tagName === 'DETAILS' && !p.open) p.open = true;
    p = p.parentElement;
  }
  target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  target.classList.add('highlight');
  setTimeout(() => target.classList.remove('highlight'), 1500);
}

// ===== 原文抽屉 =====
const sourceCache = {};
async function openSource(book, source, anchor, msgDiv) {
  if (!book || !source) return;
  const key = book + '|' + source;
  $drawerTitle.textContent = source;
  $drawerBody.innerHTML = '<div style="color:var(--fg-faint)">加载中…</div>';
  $drawer.classList.add('open');
  $drawerBg.classList.add('open');
  try {
    let html = sourceCache[key];
    if (!html) {
      const url = BASE+'api/chapter/' + encodeURIComponent(book) + '/' +
                  source.split('#')[0].split('/').map(encodeURIComponent).join('/');
      const r = await fetch(url);
      const d = await r.json();
      if (d.error) throw new Error(d.error);
      html = md(d.markdown);
      sourceCache[key] = html;
    }
    $drawerBody.innerHTML = html;
    if (anchor) {
      const target = $drawerBody.querySelector('#' + CSS.escape(anchor));
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        target.classList.add('highlight-anchor');
        setTimeout(() => target.classList.remove('highlight-anchor'), 1800);
      }
    }
  } catch (e) {
    $drawerBody.innerHTML = '<div style="color:var(--danger)">加载失败：' + escape(e.message) + '</div>';
  }
}
function closeDrawer() {
  $drawer.classList.remove('open');
  $drawerBg.classList.remove('open');
}

function renderHits(hits) {
  const groups = {};
  hits.forEach((h, i) => {
    const parts = (h.heading_path || '').split(' > ');
    const section = parts.length >= 2 ? parts.slice(0,2).join(' › ') : (parts[0] || '其他');
    if (!groups[section]) groups[section] = { items: [], indices: [] };
    groups[section].items.push(h);
    groups[section].indices.push(i + 1);
  });
  const sections = Object.keys(groups);
  let html = `<div class="hits"><div class="hits-head">📎 引用 ${hits.length} 条 · ${sections.length} 节</div>`;
  sections.forEach(sec => {
    const g = groups[sec];
    const idxRange = g.indices.length === 1 ? `[${g.indices[0]}]` : `[${g.indices[0]}–${g.indices[g.indices.length-1]}]`;
    html += `<details class="hit-group"><summary><span class="sec-name">${escape(sec)}</span><span class="sec-cnt">${idxRange} · ${g.items.length}条</span></summary>`;
    g.items.forEach((h, k) => {
      const origIdx = g.indices[k];
      const anchor = (h.source || '').split('#')[1] || '';
      const srcBtn = h.source
        ? `<span class="src-btn" data-book="${escape(h.book || BOOK)}" data-source="${escape(h.source)}" data-anchor="${escape(anchor)}">查看原文</span>`
        : '';
      const snipMd = md('…' + (h.snippet || '') + '…');
      html += `<div class="hit" id="ref-${origIdx}">
        <div class="path"><span class="idx">[${origIdx}]</span>${escape(h.heading_path)}
          <span class="score">${h.score}%</span>${srcBtn}</div>
        <div class="snip">${snipMd}</div>
      </div>`;
    });
    html += `</details>`;
  });
  html += `</div>`;
  return html;
}

function removeEmpty() {
  const e = $msgs.querySelector('.empty'); if (e) e.remove();
}

// ===== 移动端 =====
const TOC_MQ = window.matchMedia('(max-width:1180px)');

// 目录按钮点亮/熄灭：桌面看"列有没有收起"，移动端看"抽屉有没有开着"
function syncTocBtn() {
  const btn = document.getElementById('tocBtn');
  if (!btn) return;
  const on = TOC_MQ.matches
    ? document.getElementById('toc').classList.contains('open')
    : !document.getElementById('app').classList.contains('toc-collapsed');
  btn.classList.toggle('active', on);
}

function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('open');
  document.getElementById('scrim').classList.toggle('open');
}
function toggleToc() {
  const app = document.getElementById('app');
  if (TOC_MQ.matches) {
    // 窄屏：目录是浮层抽屉（配遮罩）
    document.getElementById('toc').classList.toggle('open');
    document.getElementById('scrim').classList.toggle('open');
  } else {
    // 宽屏：整列进出网格，选择记到 localStorage
    app.classList.toggle('toc-collapsed');
    localStorage.setItem('ragbook_toc_collapsed', app.classList.contains('toc-collapsed') ? '1' : '0');
  }
  syncTocBtn();
}
function closeMobile() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('toc').classList.remove('open');
  document.getElementById('scrim').classList.remove('open');
  syncTocBtn();
}

(async () => {
  // ===== 登录门禁 =====
  // 没登录 → 显示登录页，不加载任何数据（后端也会 401，双保险）
  const me = await fetch(BASE+'api/me').then(r=>r.json()).catch(()=>({user:null}));
  if (!me.user) {
    document.getElementById('loginPage').hidden = false;
    document.getElementById('app').style.display = 'none';
    document.getElementById('loginUser').focus();
    return;
  }
  ME = me.user;
  IS_ADMIN = !!ME.is_admin;
  document.getElementById('userName').textContent = ME.username;
  document.getElementById('udRole').textContent = IS_ADMIN ? '管理员' : '普通用户';
  document.getElementById('udManage').hidden = !IS_ADMIN;

  // 恢复上次的桌面目录折叠状态，并跟随断点变化刷新按钮点亮态
  if (localStorage.getItem('ragbook_toc_collapsed') === '1') {
    document.getElementById('app').classList.add('toc-collapsed');
  }
  TOC_MQ.addEventListener('change', syncTocBtn);
  syncTocBtn();
  await loadBooks();
  await loadSessions();
  if (SID) {
    const item = document.querySelector(`.sess-item[data-sid="${SID}"]`);
    if (item) await switchSession(SID);
    else { SID = null; localStorage.removeItem('ragbook_sid'); renderEmpty(); }
  } else {
    renderEmpty();
  }
})();

// ===== 登录 / 账号 =====

async function doLogin(e) {
  if (e) e.preventDefault();
  const u = document.getElementById('loginUser').value.trim();
  const p = document.getElementById('loginPass').value;
  const err = document.getElementById('loginErr');
  err.textContent = '';
  if (!u || !p) { err.textContent = '用户名和密码都要填'; return false; }
  const r = await fetch(BASE+'api/login', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({username:u, password:p}),
  });
  const d = await r.json().catch(()=>({}));
  if (!r.ok) { err.textContent = d.error || '登录失败'; return false; }
  // 登录成功 → 重载整页（走正常启动流程）
  location.reload();
  return false;
}

async function doLogout() {
  await fetch(BASE+'api/logout', {method:'POST'});
  location.reload();
}

function toggleUserMenu(e) {
  if (e) e.stopPropagation();
  const d = document.getElementById('userDrop');
  d.hidden = !d.hidden;
}
document.addEventListener('click', e => {
  if (!e.target.closest('.user-menu')) document.getElementById('userDrop').hidden = true;
});

// admin 才有 —— 用户管理弹窗（列出 / 新建 / 删除）
async function manageUsers() {
  document.getElementById('userDrop').hidden = true;
  const r = await fetch(BASE+'api/users');
  const d = await r.json().catch(()=>({}));
  if (!r.ok) { alert(d.error || '只有 admin 能管理用户'); return; }
  openUserModal(d.users||[]);
}

function openUserModal(users) {
  const box = document.getElementById('userModal');
  const list = document.getElementById('umList');
  const me = ME ? ME.id : 0;

  // 用户名单独存一份 —— onclick 里只传 uid，用户名从 UM_USERS 取。
  // （用户名允许包含引号等字符，塞进 inline onclick 会被注入。）
  UM_USERS = {};
  users.forEach(u => { UM_USERS[u.id] = u.username; });

  list.innerHTML = users.map(u => {
    const self = u.id === me;
    return `<div class="um-row">
      <span class="um-name">${escape(u.username)}${u.is_admin?' <span class="um-tag">admin</span>':''}</span>
      ${self?'<span class="um-self">（我）</span>':''}
      <span class="um-act">
        <button class="um-btn" ${self?'disabled':''}
          onclick="deleteUser(${u.id})">删除</button>
      </span>
    </div>`;
  }).join('') || '<div class="um-empty">还没有别的用户</div>';
  box.hidden = false;
  document.getElementById('umUser').focus();
}

function closeUserModal() {
  document.getElementById('userModal').hidden = true;
}

async function createUser() {
  const nameEl = document.getElementById('umUser');
  const passEl = document.getElementById('umPass');
  const adminEl = document.getElementById('umAdmin');
  const errEl = document.getElementById('umErr');
  const username = nameEl.value.trim();
  const password = passEl.value;
  errEl.textContent = '';
  if (!username || !password) { errEl.textContent = '用户名和密码都要填'; return; }
  const cr = await fetch(BASE+'api/users', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({username, password, is_admin: adminEl.checked}),
  });
  const cd = await cr.json().catch(()=>({}));
  if (!cr.ok) { errEl.textContent = cd.error || '创建失败'; return; }
  nameEl.value=''; passEl.value=''; adminEl.checked=false;
  const r = await fetch(BASE+'api/users');
  const d = await r.json().catch(()=>({}));
  openUserModal(d.users||[]);
}

async function deleteUser(uid) {
  const username = (UM_USERS && UM_USERS[uid]) || ('id=' + uid);
  if (!confirm('确定删除用户「' + username + '」？\n\n他的会话会保留（显示为「已注销用户」）。')) return;
  const dr = await fetch(BASE+'api/users/'+uid, {method:'DELETE'});
  const dd = await dr.json().catch(()=>({}));
  if (!dr.ok) { alert(dd.error || '删除失败'); return; }
  const r = await fetch(BASE+'api/users');
  const d = await r.json().catch(()=>({}));
  openUserModal(d.users||[]);
}
</script>
</body>
</html>
"""


# 本文件不再有独立入口 —— 线上服务是 server.py（端口 83）。
# 单独调试用：python3 server.py
