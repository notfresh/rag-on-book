#!/usr/bin/env python3
"""
用户模块 + 会话归属的测试。

跑：python3 test_users.py（在 rag-on-book 仓根目录）
或：python3 -m pytest test_users.py

**用临时 DB，不碰生产数据。** 测之前把 RAGBOOK_DB_PATH / RAGBOOK_USERS_DB_PATH
指到 tmp 目录，跑完删掉。
"""

import os
import sys
import tempfile
import shutil

# ---- 必须在 import web 之前设好环境变量（web.py 读它们决定 DB 路径）----
_TMP = tempfile.mkdtemp(prefix="users_test_")
os.environ["RAGBOOK_DB_PATH"] = os.path.join(_TMP, "sessions.db")
os.environ["RAGBOOK_USERS_DB_PATH"] = os.path.join(_TMP, "users.db")
os.environ["SECRET_KEY"] = "test-secret-not-real"
os.environ.pop("ADMIN_PASSWORD", None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import users as users_mod   # noqa: E402
import web                  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  {detail}")


def test_password():
    print("\n[密码]")
    h = users_mod.hash_password("hello123")
    check("hash 格式对", h.startswith("pbkdf2$"), h[:30])
    check("正确密码通过", users_mod.verify_password("hello123", h))
    check("错误密码拒绝", not users_mod.verify_password("wrong", h))
    check("空密码拒绝", not users_mod.verify_password("", h))
    check("垃圾串不崩", not users_mod.verify_password("x", "garbage"))
    # 同一密码两次 hash 不同（salt 随机）
    check("salt 随机（两次 hash 不同）", users_mod.hash_password("x") != users_mod.hash_password("x"))


def test_users():
    print("\n[用户 CRUD]")
    # ⚠️ **不假设 id 从 1 开始** —— web.py 启动时 ensure_admin() 会先建一个
    # admin（id=1），所以这里建的用户 id 是 2、3。
    # 断言的是"相对顺序"（admin 先建 → id 更小），不是绝对值。
    admin = users_mod.create_user("admin_t", "pw123456", is_admin=True)
    bob = users_mod.create_user("bob", "pw123456")
    check("admin 建出来了", admin["id"] >= 1, str(admin))
    check("bob 的 id 比 admin 大", bob["id"] > admin["id"], str(bob))
    check("admin 标记对", admin["is_admin"] is True)
    check("普通用户不是 admin", bob["is_admin"] is False)
    # 重名
    try:
        users_mod.create_user("bob", "another")
        check("重名被拒", False)
    except ValueError:
        check("重名被拒", True)
    # 空用户名
    try:
        users_mod.create_user("", "x")
        check("空用户名被拒", False)
    except ValueError:
        check("空用户名被拒", True)
    # 认证
    check("正确凭据登录成功", users_mod.authenticate("bob", "pw123456") is not None)
    check("错误密码登录失败", users_mod.authenticate("bob", "wrong") is None)
    check("不存在用户登录失败", users_mod.authenticate("nobody", "pw123456") is None)
    # 删用户
    check("删用户成功", users_mod.delete_user(bob["id"]))
    check("删后查不到", users_mod.get_user(bob["id"]) is None)


def test_permissions():
    print("\n[权限判断]")
    admin = {"id": 1, "username": "admin", "is_admin": True}
    bob = {"id": 2, "username": "bob", "is_admin": False}
    nobody = None

    # 存量会话 = user_id 0
    check("admin 能看无归属会话", users_mod.can_see_session(admin, 0))
    check("普通用户看不到无归属会话", not users_mod.can_see_session(bob, 0))
    check("未登录看不到任何会话", not users_mod.can_see_session(nobody, 0))
    check("未登录看不到别人的会话", not users_mod.can_see_session(nobody, 2))

    check("普通用户能看到自己的", users_mod.can_see_session(bob, 2))
    check("普通用户看不到别人的", not users_mod.can_see_session(bob, 3))
    check("admin 能看别人的", users_mod.can_see_session(admin, 3))

    # 删除
    check("admin 能删任何人的", users_mod.can_delete_session(admin, 3))
    check("admin 能删无归属的", users_mod.can_delete_session(admin, 0))
    check("普通用户能删自己的", users_mod.can_delete_session(bob, 2))
    check("普通用户不能删别人的", not users_mod.can_delete_session(bob, 3))
    check("普通用户不能删无归属的", not users_mod.can_delete_session(bob, 0))

    # 延续（继续聊）
    check("admin 能延续无归属会话", users_mod.can_continue_session(admin, 0))
    check("普通用户不能延续无归属会话", not users_mod.can_continue_session(bob, 0))
    check("普通用户能延续自己的", users_mod.can_continue_session(bob, 2))
    check("普通用户不能延续别人的", not users_mod.can_continue_session(bob, 3))

    # 徽章文案
    check("无归属标签", users_mod.owner_label(0) == "未归属")
    check("按用户名标签", users_mod.owner_label(2, [{"id": 2, "username": "bob"}]) == "bob")
    check("查不到用户时的兜底", users_mod.owner_label(99) == "用户 99")


def test_session_ownership():
    print("\n[会话归属]")
    bob = {"id": 2, "username": "bob", "is_admin": False}
    admin = {"id": 1, "username": "admin", "is_admin": True}

    # 新建会话归属创建者
    sid = web.get_or_create_session(None, book="ddia", user_id=bob["id"])
    check("新会话归属创建者", web.get_session_owner(sid) == 2)

    # 别人的会话（模拟存量）
    legacy = web.get_or_create_session(None, book="ddia", user_id=0)
    check("无归属会话 owner=0", web.get_session_owner(legacy) == 0)

    # 列表过滤
    bob_list = web.list_sessions(user=bob)
    check("普通用户列表不含无归属会话",
          all(s["user_id"] != 0 for s in bob_list),
          str([s["user_id"] for s in bob_list]))
    check("普通用户列表含自己的会话",
          any(s["id"] == sid for s in bob_list))

    admin_list = web.list_sessions(user=admin)
    check("admin 列表含无归属会话",
          any(s["id"] == legacy for s in admin_list))
    check("admin 列表含所有会话", len(admin_list) >= len(bob_list))

    # 未登录 → 空列表
    check("未登录列表为空", web.list_sessions(user=None) == [])

    # owner_label 出现在列表项里
    item = next(s for s in admin_list if s["id"] == legacy)
    check("列表项带 owner_label", item["owner_label"] == "未归属", item.get("owner_label"))

    # 已存在的会话不改归属（admin 延续别人的会话不该过户）
    web.get_or_create_session(sid, book="ddia", user_id=1)   # 假装 admin 传
    check("已存在会话不改归属", web.get_session_owner(sid) == 2)


def test_api_guard():
    print("\n[API 鉴权]")
    c = web.app.test_client()

    # 没登录 → 401
    r = c.get("/api/sessions")
    check("未登录读会话 401", r.status_code == 401, str(r.status_code))

    r = c.get("/api/session/nonexistent")
    check("未登录读单个会话 401", r.status_code == 401, str(r.status_code))

    r = c.delete("/api/sessions/nonexistent")
    check("未登录删会话 401", r.status_code == 401, str(r.status_code))

    # 登录
    users_mod.create_user("apiuser", "pw123456")
    r = c.post("/api/login", json={"username": "apiuser", "password": "pw123456"})
    check("登录 200", r.status_code == 200, r.get_data(as_text=True)[:80])
    check("登录返回 user", r.get_json().get("user", {}).get("username") == "apiuser")

    # 错密码
    c2 = web.app.test_client()
    r = c2.post("/api/login", json={"username": "apiuser", "password": "wrong"})
    check("错密码 401", r.status_code == 401)

    # 登录后能读自己的
    r = c.get("/api/sessions")
    check("登录后读会话 200", r.status_code == 200)

    # 普通用户看不到别人的会话
    bob = users_mod.create_user("apiuser2", "pw123456")
    bob_sid = web.get_or_create_session(None, book="ddia", user_id=bob["id"])
    r = c.get(f"/api/session/{bob_sid}")
    check("普通用户读别人会话 403", r.status_code == 403, str(r.status_code))

    # 普通用户不能删别人的
    r = c.delete(f"/api/sessions/{bob_sid}")
    check("普通用户删别人会话 403", r.status_code == 403, str(r.status_code))

    # 普通用户看不到无归属会话
    legacy = web.get_or_create_session(None, book="ddia", user_id=0)
    r = c.get(f"/api/session/{legacy}")
    check("普通用户读无归属会话 403", r.status_code == 403, str(r.status_code))
    r = c.get("/api/sessions")
    ids = [s["id"] for s in r.get_json()["sessions"]]
    check("普通用户列表不含无归属", legacy not in ids)

    # admin 能删别人的
    admin = users_mod.create_user("apiadmin", "pw123456", is_admin=True)
    c3 = web.app.test_client()
    c3.post("/api/login", json={"username": "apiadmin", "password": "pw123456"})
    r = c3.get(f"/api/session/{legacy}")
    check("admin 读无归属会话 200", r.status_code == 200, str(r.status_code))
    r = c3.delete(f"/api/sessions/{bob_sid}")
    check("admin 删别人会话 200", r.status_code == 200, str(r.status_code))
    check("admin 删后确实没了", web.get_session_owner(bob_sid) is None)

    # 普通用户不能建用户
    r = c.post("/api/users", json={"username": "x", "password": "y"})
    check("普通用户建用户 403", r.status_code == 403, str(r.status_code))

    # admin 能建用户
    r = c3.post("/api/users", json={"username": "newbie", "password": "pw123456"})
    check("admin 建用户 200", r.status_code == 200, r.get_data(as_text=True)[:80])

    # 登出
    c3.post("/api/logout")
    r = c3.get("/api/sessions")
    check("登出后 401", r.status_code == 401, str(r.status_code))


def test_share_guard():
    print("\n[分享鉴权]")
    c = web.app.test_client()
    me = users_mod.create_user("shareuser", "pw123456")
    c.post("/api/login", json={"username": "shareuser", "password": "pw123456"})

    # 别人的会话不能分享
    other = users_mod.create_user("shareother", "pw123456")
    other_sid = web.get_or_create_session(None, book="ddia", user_id=other["id"])
    web.add_message(other_sid, "user", "hello")
    web.add_message(other_sid, "assistant", "hi")
    msgs = web.get_messages(other_sid)
    r = c.post("/api/share", json={"session_id": other_sid,
                                   "message_ids": [m["id"] for m in msgs]})
    check("分享别人会话 403", r.status_code == 403, str(r.status_code))

    # 自己的可以
    own_sid = web.get_or_create_session(None, book="ddia", user_id=me["id"])
    web.add_message(own_sid, "user", "hello")
    web.add_message(own_sid, "assistant", "hi")
    msgs = web.get_messages(own_sid)
    r = c.post("/api/share", json={"session_id": own_sid,
                                   "message_ids": [m["id"] for m in msgs]})
    check("分享自己会话 200", r.status_code == 200, r.get_data(as_text=True)[:100])
    check("分享返回 token", bool((r.get_json() or {}).get("token")))


def main():
    print("=" * 60)
    print("用户模块测试（临时 DB，不碰生产数据）")
    print("=" * 60)
    try:
        test_password()
        test_users()
        test_permissions()
        test_session_ownership()
        test_api_guard()
        test_share_guard()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    print("\n" + "=" * 60)
    print(f"通过 {PASS}  失败 {FAIL}")
    print("=" * 60)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
