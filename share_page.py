#!/usr/bin/env python3
"""分享页渲染：把一份分享快照变成**只读** HTML。

为什么不复用 INDEX_HTML 那套 SPA：
  分享页要的是「一篇文章」，不是「又一个聊天界面」。复用 SPA 要给它加一堆
  readonly 条件分支（隐藏输入框/侧栏/目录/工具条/会话管理），
  而且以后每次改前端都得回来确认分享页没被带崩。
  这里只有一个模板函数，零前端状态、零路由分支。

关于 md()/escape() 这两个 6 行渲染 helper 在 INDEX_HTML 里也有一份：
  没有抽成共享常量，是因为 INDEX_HTML 是 ~30KB 的 raw 字符串，
  切它做拼接有把 JS 转义搞坏的风险（改坏了主页面全挂），
  收益只是省 6 行。按"存量少改"优先，这里独立一份，规则极小且稳定。
  真要统一，等哪天重排前端再一起做。
"""

import html as _html
import time


def _esc(s: str) -> str:
    return _html.escape(str(s or ""), quote=False)


def _hits_html(hits) -> str:
    """引用列表：只显示「章节 › 小节」，不做原文抽屉（分享页不连原文 API）。"""
    if not hits:
        return ""
    groups = []
    seen = {}
    for i, h in enumerate(hits):
        parts = (h.get("heading_path") or "").split(" > ")
        sec = " › ".join(parts[:2]) if len(parts) >= 2 else (parts[0] if parts else "其他")
        if sec not in seen:
            seen[sec] = {"items": 0, "idx": []}
            groups.append(sec)
        seen[sec]["items"] += 1
        seen[sec]["idx"].append(i + 1)
    rows = "".join(
        f'<li><span class="sec">{_esc(sec)}</span>'
        f'<span class="cnt">{len(seen[sec]["idx"])} 条</span></li>'
        for sec in groups
    )
    return (f'<div class="hits"><div class="hits-head">📎 引用 {len(hits)} 条 · '
            f'{len(groups)} 节</div><ul>{rows}</ul></div>')


def render_page(share: dict) -> str:
    """分享页整页 HTML。share 来自 shares.get()。"""
    title = share.get("title") or "读书问答"
    book = share.get("book") or ""
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(share.get("created_at") or time.time()))

    turns = []
    for m in share.get("payload") or []:
        role = m.get("role")
        if role == "user":
            turns.append(
                f'<div class="turn user"><div class="q-label">问</div>'
                f'<div class="q">{_esc(m.get("content"))}</div></div>'
            )
        else:
            # 正文交给 marked 渲染（见页尾脚本），这里只放原文，避免二次转义
            turns.append(
                f'<div class="turn asst"><div class="a-label">答</div>'
                f'<div class="a" data-md>{_esc(m.get("content"))}</div>'
                f'{_hits_html(m.get("hits"))}</div>'
            )
    body = "".join(turns) or '<div class="empty">这份分享没有内容。</div>'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="robots" content="noindex,nofollow">
<title>{_esc(title)} · 读书问答分享</title>
<script src="https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js"></script>
<style>
  :root {{
    --bg:#0b0d10; --surface:#12151a; --surface-2:#171b22;
    --line:#222832; --line-soft:#1b202a;
    --fg:#e6e8ec; --fg-dim:#a8b0bd; --fg-faint:#6f7885;
    --accent:#e8a33d; --accent-soft:#2a2114;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
    font:15px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
    -webkit-font-smoothing:antialiased; }}
  .wrap {{ max-width:760px; margin:0 auto; padding:32px 20px 64px; }}
  header {{ border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:28px; }}
  h1 {{ font-size:19px; margin:0 0 6px; font-weight:600; line-height:1.4; }}
  .meta {{ font-size:12.5px; color:var(--fg-faint); }}
  .badge {{ display:inline-block; font-size:11.5px; color:var(--accent);
    background:var(--accent-soft); border-radius:5px; padding:1px 7px; margin-left:6px; }}
  .turn {{ margin:0 0 26px; }}
  .q-label, .a-label {{ font-size:11.5px; color:var(--fg-faint); letter-spacing:.08em; margin-bottom:5px; }}
  .q {{ background:var(--surface-2); border:1px solid var(--line-soft); border-radius:10px;
    padding:11px 14px; white-space:pre-wrap; word-break:break-word; }}
  .a {{ font-size:14.8px; }}
  .a h1,.a h2,.a h3 {{ margin:16px 0 8px; line-height:1.35; font-weight:600; }}
  .a h1 {{ font-size:18px; }} .a h2 {{ font-size:16.5px; }} .a h3 {{ font-size:15px; }}
  .a p {{ margin:8px 0; }}
  .a ul,.a ol {{ margin:8px 0; padding-left:22px; }}
  .a li {{ margin:4px 0; }}
  .a code {{ background:var(--surface-2); padding:1.5px 5px; border-radius:4px; font-size:13px; }}
  .a pre {{ background:var(--surface); border:1px solid var(--line-soft); padding:12px 14px;
    border-radius:8px; overflow-x:auto; }}
  .a pre code {{ background:transparent; padding:0; }}
  .a blockquote {{ border-left:2px solid var(--accent); padding:2px 0 2px 12px;
    margin:10px 0; color:var(--fg-dim); }}
  .a a {{ color:var(--accent); }}
  .hits {{ margin-top:14px; border-top:1px solid var(--line-soft); padding-top:10px; }}
  .hits-head {{ font-size:12.5px; color:var(--fg-dim); margin-bottom:6px; }}
  .hits ul {{ list-style:none; margin:0; padding:0; }}
  .hits li {{ font-size:12.5px; color:var(--fg-dim); padding:3px 0;
    display:flex; justify-content:space-between; gap:12px; }}
  .hits .sec {{ min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .hits .cnt {{ color:var(--fg-faint); flex-shrink:0; }}
  footer {{ margin-top:36px; padding-top:16px; border-top:1px solid var(--line);
    font-size:12px; color:var(--fg-faint); text-align:center; }}
  .empty {{ color:var(--fg-faint); text-align:center; padding:40px 0; }}
  @media (max-width:560px) {{ .wrap {{ padding:22px 15px 48px; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{_esc(title)}<span class="badge">只读快照</span></h1>
    <div class="meta">{('《' + _esc(book) + '》 · ') if book else ''}分享于 {when}</div>
  </header>
  {body}
  <footer>这是一份对话快照，内容不会再变化 · 无法在原会话里继续</footer>
</div>
<script>
  if (window.marked) marked.setOptions({{ breaks:true, gfm:true, headerIds:true, headerPrefix:'h-', mangle:false }});
  document.querySelectorAll('[data-md]').forEach(function (el) {{
    var raw = el.textContent;
    if (!window.marked || !window.DOMPurify) return;   // 降级：保留纯文本
    el.innerHTML = DOMPurify.sanitize(marked.parse(raw), {{ ADD_ATTR: ['target', 'id'] }});
  }});
</script>
</body>
</html>"""
