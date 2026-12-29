#!/usr/bin/env python3
"""
server.py — rag-on-book 的线上后端（读书 Agent 服务，监听 127.0.0.1:83）

问答走 minimal-agent-v2 内核：ConversationLoop 多轮 tool 循环，模型自己决定调哪个工具。
检索能力（向量库 / 章节召回 / 读原文 / 会话存储 / 前端页面）全部来自本仓的
books.py / ask.py / web.py —— 本文件只做「入口 + 路由挂载 + 内核装配」。

API 契约与 web.py 完全兼容（前端零改动）：
  /            前端（复用 web.INDEX_HTML）
  /api/books   书清单（复用 web.api_books）
  /api/ask     **替换点**：V2 内核 + 读书工具集
  /api/sessions* 会话 CRUD（复用 web.*，同一 sessions.db）
  /api/chapter 原文抽屉（复用 web.api_source）

coding 工具（write/bash/read/...）一个都不挂载 —— 内核的 tools.py 不被 import。

内核位置：KERNEL_DIR 指向 minimal-agent-v2 的 checkout（默认本机的 ragbook-agent worktree，
它检出的就是 ragbook-kernel 分支）。换机器时把那个目录 clone 到同样路径即可。
"""
from __future__ import annotations

import json
import os
import sys
import time

BOOK_DIR = os.path.dirname(os.path.abspath(__file__))          # 本仓（书库 + 前端 + 入口）
KERNEL_DIR = os.environ.get("KERNEL_DIR", "/root/projects/ragbook-agent")
if KERNEL_DIR not in sys.path:
    sys.path.insert(0, KERNEL_DIR)   # 内核模块（tool_runner / conversation_loop / ...）
if BOOK_DIR not in sys.path:
    sys.path.insert(0, BOOK_DIR)    # 本仓模块（books / ask / web）

from flask import Flask, jsonify, request, Response  # noqa: E402

import tool_runner                    # noqa: E402
import ragbook_tools                  # noqa: E402  # import 即注册读书工具（幂等）
import web as web_mod                 # noqa: E402  # ragbook 会话层 + 前端 + 原文 API
import books as books_mod             # noqa: E402

from llm_client import LLMClient          # noqa: E402
from conversation_loop import ConversationLoop  # noqa: E402
from tool_runner import ToolRunner        # noqa: E402
from loop_controller import LoopController  # noqa: E402
from stop_signal import STOP_REASON        # noqa: E402
from task_registry import TaskRegistry    # noqa: E402  # 在跑任务登记表（停止/进度）

# ---------- LLM 配置（收敛在顶部） ----------

MODEL = os.environ.get("RAGBOOK_AGENT_MODEL", "deepseek-chat")
BASE_URL = os.environ.get("RAGBOOK_AGENT_BASE_URL", "https://api.deepseek.com/v1")
MAX_TURNS = int(os.environ.get("RAGBOOK_AGENT_MAX_TURNS", "8"))
HISTORY_CAP = 40          # 带给内核的历史消息上限（旧内核只有 4 条）
# 超过几秒开始向用户汇报进度（内核 ProgressReporter 的阈值）
PROGRESS_THRESHOLD_S = float(os.environ.get("RAGBOOK_PROGRESS_THRESHOLD_S", "5"))

PORT = int(os.environ.get("RAGBOOK_AGENT_PORT", "83"))

# 在跑任务登记表（进程内实例）
TASKS = TaskRegistry()


def _load_env_keys() -> None:
    """把 ~/.hermes/.env 的 KEY=VALUE 读进环境（不覆盖已有）。不打印任何值。"""
    env_path = os.path.expanduser("~/.hermes/.env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())


_load_env_keys()


def _llm() -> LLMClient:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError("未找到 DEEPSEEK_API_KEY（~/.hermes/.env 或环境变量）")
    return LLMClient(model=MODEL, base_url=BASE_URL, api_key=api_key)


# ---------- system prompt（读书搭子 + 工具使用规则） ----------

def _system_prompt(book_id: str) -> str:
    try:
        m = books_mod.get_book(book_id)
        title = m.get("title") or book_id
        author = m.get("author") or ""
    except Exception:
        title, author = book_id, ""
    who = f"《{title}》（{author}）" if author else f"《{title}》"
    return f"""你是「{who}」的读书搭子，帮助用户读这本书、回答关于书内容的问题。

当前数据源是《{title}》。可用工具：
- search_book：语义检索（概念、解释、跨章节找内容）
- lookup_section：按章节号/章节名/主题名精确召回（用户明确问某章/某主题时优先用）
- read_source：读某条引用的完整原文（需要更多上下文时用）
- list_books / switch_book：查看或切换数据源（用户想换书时用）
- deepseek_search / deepseek_fetch：联网搜索（**只**在书里确实没有答案、且问题需要外部事实时用）

回答规则：
1. 回答要基于工具返回的书内原文，引用时用 [N] 标注（N 是工具观测里 hits 的 i 序号）。
2. 不确定书里有没有答案时先检索，不要凭空编造书的内容。
3. 用户闲聊/打招呼时正常聊天，不必强行检索。
4. 回答用中文，结构清晰，长度与问题匹配。"""


# ---------- Flask 应用（API 契约兼容 web.py） ----------

app = Flask(__name__)
# 登录态：secret_key + cookie 加固。**必须调** —— 没配的话 flask.session
# 不可用，登录接口直接 500。走 users.configure_app() 是为了跟 gitchat
# 的 app 用同一份 secret_key（A 系统登录了 B 系统也认）。
web_mod.users_mod.configure_app(app)
if web_mod.users_mod.secret_is_ephemeral():
    print("[ragbook] 警告：没设 SECRET_KEY，登录态重启即失效（多人用请务必设）")


# ---------- 主 token（admin 免登录通道） ----------
# rag-on-book 原来**完全没有鉴权**（2026-12-28 之前公网裸奔）。
# 现在保留一个主 token：带对 token 的请求当成 admin —— 这样你自己
# 还是一键进，不用每次登录。token 从环境变量读，代码里不写死。
RAGBOOK_TOKEN = os.environ.get("RAGBOOK_TOKEN", "")


def _check_token() -> bool:
    """校验主 token：header X-Ragbook-Token 或 query ?token=。"""
    supplied = (request.headers.get("X-Ragbook-Token")
                or request.headers.get("X-GitChat-Token")
                or request.args.get("token")
                or "").strip()
    return bool(supplied) and supplied == RAGBOOK_TOKEN


# 注册给 users 层 —— 带对 token 的请求一律当 admin。
web_mod.users_mod.set_token_checker(_check_token)


@app.before_request
def _guard():
    """除静态页、健康检查、分享页、登录接口外，全部要登录态或主 token。

    **例外：/s/<token> 分享页免鉴权** —— 链接本身就是凭证。
    """
    path = request.path
    if path in ("/healthz", "/favicon.ico"):
        return None
    if path.startswith("/s/"):
        return None
    if path in ("/api/login", "/api/logout", "/api/me", "/api/users"):
        return None
    # **HTML 壳免鉴权** —— 前端要拿到页面才能显示登录框。
    # 页面本身没有数据（数据全在 /api/*，那些照样要登录）。
    # 判断方式：路径不是 /api/* 开头 → 当成页面/静态资源，放行。
    if not path.startswith("/api/"):
        return None
    if _check_token():
        return None
    if web_mod.users_mod.effective_user():
        return None
    return jsonify({"error": "需要登录（POST /api/login）或 token"}), 401


@app.route("/")
def index():
    return Response(web_mod.INDEX_HTML, mimetype="text/html")


@app.route("/api/books")
def api_books():
    return web_mod.api_books()


@app.route("/api/outline/<book_id>")
def api_outline(book_id):
    return web_mod.api_outline(book_id)


@app.route("/api/sessions", methods=["GET"])
def api_sessions_list():
    return web_mod.api_sessions_list()


@app.route("/api/sessions", methods=["POST"])
def api_sessions_create():
    return web_mod.api_sessions_create()


@app.route("/api/sessions/<sid>", methods=["DELETE"])
def api_sessions_delete(sid):
    return web_mod.api_sessions_delete(sid)


@app.route("/api/sessions/<sid>/rename", methods=["POST"])
@app.route("/api/session/<sid>/rename", methods=["POST"])   # 旧写法保留兼容
def api_sessions_rename(sid):
    # 前端调的是复数 /api/sessions/<sid>/rename（见 web.py:1376/1483），
    # 这里原来只注册了单数 /api/session/<sid>/rename → 重命名一直 404。
    return web_mod.api_sessions_rename(sid)


@app.route("/api/session/<sid>")
def api_session(sid):
    return web_mod.api_session(sid)


# ---- 登录 / 用户（逻辑全在 web.py，这里只挂路由）----
# 登录态是 Flask signed cookie，两个应用各自有 app 实例，
# 但用同一份 SECRET_KEY + 同一份 users.db → 一个系统登录，另一个也认。

@app.route("/api/login", methods=["POST"])
def api_login():
    return web_mod.api_login()


@app.route("/api/logout", methods=["POST"])
def api_logout():
    return web_mod.api_logout()


@app.route("/api/me")
def api_me():
    return web_mod.api_me()


@app.route("/api/users", methods=["GET"])
def api_users_list():
    return web_mod.api_users_list()


@app.route("/api/users", methods=["POST"])
def api_users_create():
    return web_mod.api_users_create()


@app.route("/api/users/<int:uid>", methods=["DELETE"])
def api_users_delete(uid):
    return web_mod.api_users_delete(uid)


@app.route("/api/chapter/<book_id>/<path:rel>")
@app.route("/api/source/<book_id>/<path:rel>")              # 旧写法保留兼容
def api_source(book_id, rel):
    # 前端"点击引用→展开原文"调的是 /api/chapter/...（见 web.py:1612），
    # 这里原来只注册了 /api/source/... → 原文抽屉一直 404。
    return web_mod.api_source(book_id, rel)


# ---- 分享快照（只读副本，独立于原会话）----
# 逻辑全在 web.py 的 share_create / share_view / share_delete，这里只挂路由，
# 不复制函数体（同上面 rename / source 的处理方式）。

@app.route("/api/share", methods=["POST"])
def share_create_route():
    return web_mod.share_create()


@app.route("/s/<token>")
def share_view_route(token):
    return web_mod.share_view(token)


@app.route("/api/share/<token>", methods=["DELETE"])
def share_delete_route(token):
    return web_mod.share_delete(token)


@app.route("/healthz")
def healthz():
    return jsonify({
        "ok": True,
        "kernel": "minimal-agent-v2 ragbook-kernel",
        "model": MODEL,
        "tools": list(ragbook_tools.RAGBOOK_TOOL_NAMES),
        "db": web_mod.DB_PATH,
        "model_loaded": web_mod._model is not None,
    })


# ---------- 核心替换点：/api/ask 走 V2 内核 ----------

def _extract_hits_from_turn(messages: list[dict]) -> list[dict]:
    """从本轮消息里提取最后一次检索工具的 hits（前端引用块的数据来源）。

    工具观测是 JSON 字符串（ragbook_tools._fmt_hits 的输出），
    取**最后一次** search_book / lookup_section 的结果。
    """
    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        try:
            data = json.loads(msg.get("content") or "")
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("hits"), list) and data["hits"]:
            # 观测里的 hit 已是 _hits_clean 口径（snippet），无需再清洗
            return [{
                "score": h.get("score", 0),
                "book": data.get("book", ""),
                "heading_path": h.get("heading_path", ""),
                "source": h.get("source", ""),
                "snippet": h.get("snippet", ""),
            } for h in data["hits"]]
    return []


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = web_mod._parse_json_body()
    query = (data.get("query") or "").strip()
    sid_in = data.get("session_id")
    book_id = data.get("book") or None

    if not query:
        return jsonify({"error": "query 不能为空"}), 400

    # 登录校验 + 会话归属校验（2026-12-28 加用户模块）
    user = web_mod.users_mod.effective_user()
    if not user:
        return jsonify({"error": "请先登录"}), 401
    if sid_in:
        owner = web_mod.get_session_owner(sid_in)
        if owner is None:
            return jsonify({"error": "会话不存在"}), 404
        if not web_mod.users_mod.can_continue_session(user, owner):
            return jsonify({"error": "没有权限继续这个会话"}), 403

    book = web_mod._resolve_book(book_id)
    if book is None:
        return jsonify({"error": "没有可用的书（先跑 parse.py + index.py）"}), 503
    book_id = book["id"]

    sid = web_mod.get_or_create_session(sid_in, book=book_id, user_id=user["id"])

    # 当前数据源 = 请求指定的书（switch_book 可在会话中途改）
    ragbook_tools.set_current_book(book_id)

    # 完整历史进内核（旧内核只带 4 条）—— 上限 HISTORY_CAP 防超长
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in web_mod.get_messages(sid)
        if m["role"] in ("user", "assistant")
    ][-HISTORY_CAP:]

    t0 = time.time()

    # ── 登记这次运行（停止 + 进度的前提）────────────────────────────
    # task_id 由前端生成并带过来 —— /api/ask 是阻塞的，响应回来之前
    # 前端拿不到任何 id，就没法拉进度、也没法喊停。
    task = TASKS.create(session_id=sid, meta={"book": book_id},
                        task_id=data.get("task_id") or None)

    def on_progress(event: dict) -> None:
        """内核的进度回调（后台 ticker 线程调用）。只存快照。"""
        task.set_progress(event)

    try:
        loop = ConversationLoop(
            llm=_llm(),
            tools=ToolRunner(verbose=False, stop_signal=task.stop_signal),
            controller=LoopController(max_turns=MAX_TURNS, verbose=False,
                                      stop_signal=task.stop_signal),
            max_context_tokens=100000,
            on_progress=on_progress,
            progress_threshold_s=PROGRESS_THRESHOLD_S,
            stop_signal=task.stop_signal,
        )
        result = loop.run(
            query,
            system_prompt=_system_prompt(book_id),
            initial_messages=history,
        )
    except Exception as e:
        return jsonify({"error": f"内核执行失败: {e}"}), 500
    finally:
        TASKS.finish(task.task_id)
    llm_ms = int((time.time() - t0) * 1000)

    answer = (result.get("final_response") or "").strip() or "（内核未返回正文）"
    hits = _extract_hits_from_turn(result.get("messages") or [])

    web_mod.add_message(sid, "user", query)
    web_mod.add_message(sid, "assistant", answer, hits=hits, llm_ms=llm_ms)
    web_mod.auto_title_if_new(sid, query)

    return jsonify({
        "session_id": sid,
        "answer": answer,
        "hits": hits,
        "search_ms": 0,
        "llm_ms": llm_ms,
        "book": book_id,
        "intent": "agent",
        "intent_src": "kernel",
        "agent_stats": {
            "api_calls": result.get("api_calls", 0),
            "tool_calls": result.get("tool_calls", 0),
            "exit_reason": result.get("exit_reason", ""),
        },
    })


@app.route("/api/progress", methods=["GET"])
def api_progress():
    """拉取在跑任务的进度（前端轮询）。"""
    return jsonify({
        "tasks": TASKS.snapshot(),
        "threshold_s": PROGRESS_THRESHOLD_S,
    })


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """喊停一次运行（协作式：内核在下一个检查点停下）。

    Args:
        task_id: 要停哪次运行（前端生成，ask 时带过来的）
        session_id: 可选 —— 不给 task_id 时，停该会话最近一次运行
    """
    data = web_mod._parse_json_body()
    task_id = data.get("task_id") or request.args.get("task_id")
    session_id = data.get("session_id") or request.args.get("session_id")

    entry = None
    if task_id:
        entry = TASKS.get(task_id)
    elif session_id:
        entry = TASKS.latest_for_session(session_id)

    if entry is None:
        return jsonify({
            "ok": False,
            "error": "找不到这次运行（可能已经结束了）",
            "active": TASKS.active_count(),
        }), 404

    entry.stop(STOP_REASON)
    return jsonify({
        "ok": True,
        "task_id": entry.task_id,
        "stopped": True,
        "elapsed_s": entry.elapsed_s(),
    })


if __name__ == "__main__":
    web_mod.init_db()
    print(f"ragbook agent kernel: port={PORT} model={MODEL} tools={len(tool_runner._TOOL_SCHEMAS)}")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
