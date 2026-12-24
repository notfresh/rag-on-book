#!/usr/bin/env python3
"""
calibrate_ocr_book.py — 新书进库前的「版面体检」

做一件事：**主动探测一本 PaddleOCR-VL 版面 JSON 的结构，把下结论要用的证据摆出来，
最后给出一份可直接写进 book.json 的参数建议。**

为什么需要这一步：ocr_parser.py 顶部的常量（BODY_X_MAX / CENTER_X_MIN / CENTER_X_MAX /
CONTINUE_MIN_LEN …）是照着第一本书的版面拟合出来的，换书不能照搬。这个脚本负责在
新书上重新测量，测完再改常量 —— 而不是凭感觉调参然后猜哪里错了。

产出三样：
  1. 人看的报告（stdout，分节打印）
  2. 建议参数（末尾 JSON，可贴进 book.json 的 meta.ocr_layout）
  3. --out 时可另存一份 Markdown

用法：
  python3 calibrate_ocr_book.py --book huang-renxun
  python3 calibrate_ocr_book.py --book huang-renxun --out docs/huang-calibration.md
  python3 calibrate_ocr_book.py path/to/ocr-layout.json      # 还没进 books/ 的裸文件

注意：本脚本**只读**，不产出 parsed.jsonl，不动向量库。
"""

import argparse
import collections
import json
import os
import re
import sys

import books as books_mod
import ocr_parser as O

# 结构关键词候选：书名/出版社不同，这套词表要跟着扩。
REGION_WORDS = ("前言", "序言", "序", "推荐序", "导读", "导读手册", "引言",
                "后记", "尾声", "结语", "致谢", "附录", "译后记", "编后记", "跋")

# 「第N部分 / 第N卷 / Part I」—— 卷标记的几种常见形态
PART_PATTERNS = (
    ("中文数字部分", re.compile(r"^第[一二三四五六七八九十百零]+部分$")),
    ("中文数字卷", re.compile(r"^第[一二三四五六七八九十百零]+卷$")),
    ("阿拉伯数字部分", re.compile(r"^第\s*\d+\s*部分$")),
    ("英文 Part", re.compile(r"^Part\s+[IVXLC\d]+$", re.I)),
)

# 「第N章」的几种形态 —— 用来判断换一本书会不会塌
CHAPTER_FORMS = (
    ("整行恰好「第N章」", re.compile(r"^\s*第\s*(\d+)\s*章\s*$")),
    ("章号+章名同行", re.compile(r"^\s*第\s*(\d+)\s*章[\s　:：]+(\S.*)$")),
    ("带 # 前缀（heading 块）", re.compile(r"^\s*#{1,6}\s*第\s*(\d+)\s*章\s*$")),
    ("英文 Chapter N", re.compile(r"^\s*Chapter\s+(\w+)\s*$", re.I)),
    ("罗马数字章号", re.compile(r"^\s*(?:第)?\s*([IVXLC]+)\s*章?\s*$")),
)

REPORT_LINES = []


# --------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------
def out(line=""):
    print(line)
    REPORT_LINES.append(line)


def head(title):
    out()
    out("=" * 68)
    out(title)
    out("=" * 68)


def sub(title):
    out()
    out(f"-- {title} --")


# --------------------------------------------------------------------------
# 读取原始版面
# --------------------------------------------------------------------------
def load_raw(path):
    """读原始 JSON 成扁平块列表：page / label / content / bbox。

    刻意不复用 ocr_parser.load_pages —— 那一层已经把 label 归一化、把多行拆开了，
    体检要看的是**未加工**的原始块。
    """
    raw = json.load(open(path, encoding="utf-8"))
    blocks = []
    for pi, pg in enumerate(raw):
        for b in (pg.get("prunedResult") or {}).get("parsing_res_list") or []:
            blocks.append({
                "page": pi,
                "label": b.get("block_label") or "",
                "content": b.get("block_content") or "",
                "bbox": b.get("block_bbox") or [],
            })
    return blocks


def resolve_source(args):
    """--book 走 manifest；否则当成裸文件路径。返回 (标签, 路径)。"""
    if args.book:
        book = books_mod.get_book(args.book)
        rel = (book.get("ocr_json") or "").strip()
        if not rel:
            sys.exit(f"[{args.book}] manifest 里没有 ocr_json 字段，指不到源文件")
        path = os.path.join(books_mod.book_dir(args.book), rel)
        return args.book, path
    return os.path.basename(args.path), args.path


# --------------------------------------------------------------------------
# 各项体检
# --------------------------------------------------------------------------
def check_basic(blocks):
    head("① 基本事实")
    pages = max(b["page"] for b in blocks) + 1
    labels = collections.Counter(b["label"] for b in blocks)
    out(f"页数        {pages}")
    out(f"原始块数    {len(blocks)}")
    for label, n in labels.most_common():
        out(f"  {label or '(空)':<18}{n:>6}")
    out()
    out(f"ocr_parser 当前会当标题处理的标签: {O.HEADING_LABELS}")
    # table 有专门分支（拆成文本行），text 是默认分支，其余标签必须有归属
    special = set(O.HEADING_LABELS) | {"text", "table"}
    unknown = [k for k in labels if k and k not in special]
    if unknown:
        out(f"⚠ 这些标签 ocr_parser 没有专门分支，会落到 text 分支: {unknown}")
    else:
        out("✔ 所有块标签都在 ocr_parser 的处理范围内，没有意外标签")
    return pages, labels


def check_layout_bands(blocks):
    """x0 分布 → 版面分几带 → 建议 BODY_X_MAX / CENTER_X_MIN / CENTER_X_MAX。"""
    head("② 版面分带（决定 BODY_X_MAX / CENTER_X_MIN / CENTER_X_MAX）")
    xs = sorted(b["bbox"][0] for b in blocks
                if b["label"] == "text" and len(b["bbox"]) == 4)
    if not xs:
        out("没有可用的 text 块 bbox，跳过")
        return None

    sub("x0 分位数（text 块）")
    for q in (0, 5, 10, 25, 50, 75, 90, 95, 100):
        idx = min(len(xs) - 1, int(len(xs) * q / 100))
        out(f"  p{q:<3} = {xs[idx]}")

    # 用「大间隔」把 x0 切成若干带 —— 简单规则，不用聚类
    GAP = 30
    segs = []
    cur = [xs[0]]
    for v in xs[1:]:
        if v - cur[-1] > GAP:
            segs.append(cur)
            cur = [v]
        else:
            cur.append(v)
    segs.append(cur)

    # 带内会挂着零星离群点（版权行、表格标题之类各一两个）。判据用「离众数 ±CORE_TOL 以内」，
    # 不要用分位数：正文带的尾部（缩进到 140~148）是**正常正文**，用分位数会被当成离群点砍掉。
    CORE_TOL = 20

    def core(seg):
        mode = collections.Counter(seg).most_common(1)[0][0]
        kept = [v for v in seg if abs(v - mode) <= CORE_TOL]
        dropped = sorted({v for v in seg if abs(v - mode) > CORE_TOL})
        return min(kept), max(kept), dropped

    texts = [b for b in blocks if b["label"] == "text" and len(b["bbox"]) == 4]
    sub(f"按 x0 间隔 >{GAP}px 切出的版面带")
    for i, seg in enumerate(segs, 1):
        lo, hi, dropped = core(seg)
        sample = next((b["content"].strip()[:38] for b in texts
                       if lo <= b["bbox"][0] <= hi and b["content"].strip()), "")
        tail = f"   (密集区外另有点 x0={dropped[:4]})" if dropped else ""
        out(f"  带{i}: x0 {lo:>4}~{hi:<4}  块数 {len(seg):>4}  例: {sample}{tail}")

    body = max(segs, key=len)                       # 块最多的一带 = 正文列
    body_lo, body_hi, _ = core(body)
    suggested = {"BODY_X_MAX": body_hi}
    middle = [s for s in segs if s is not body and s[0] > body_hi]
    if middle:
        c_lo, c_hi, _ = core(middle[0])
        suggested["CENTER_X_MIN"] = c_lo
        suggested["CENTER_X_MAX"] = c_hi

    sub("建议值 vs 当前值")
    for k, v in suggested.items():
        cur_v = getattr(O, k)
        if cur_v == v:
            verdict = "✔ 与当前一致"
        elif abs(cur_v - v) <= 6:
            verdict = f"✔ 等价（当前 {cur_v} 与建议 {v} 相差 {abs(cur_v - v)}px，落在同一带，余量不同而已）"
        else:
            verdict = f"⚠ 当前 {cur_v} 与建议 {v} 差 {abs(cur_v - v)}px，需要复核"
        out(f"  {k:<16} 建议 {v:<6} {verdict}")
    if "CENTER_X_MIN" not in suggested:
        out("  CENTER_X_MIN/MAX  没探测到独立的居中带 —— 这本书可能没有居中排版")
    return suggested


def check_reading_order(blocks):
    head("③ 阅读顺序（决定要不要重排）")
    by_page = collections.defaultdict(list)
    for b in blocks:
        if len(b["bbox"]) == 4:
            by_page[b["page"]].append(b)
    bad, checked = [], 0
    for page, bs in sorted(by_page.items()):
        ys = [b["bbox"][1] for b in bs]
        if len(ys) < 2:
            continue
        checked += 1
        # 允许 5px 抖动
        if any(ys[i + 1] < ys[i] - 5 for i in range(len(ys) - 1)):
            bad.append(page)
    out(f"参与检查的页: {checked}")
    out(f"y 坐标非单调的页: {len(bad)}  {bad[:12]}")
    if not bad:
        out("✔ 页内块顺序 = 阅读顺序，无需重排")
    else:
        out("⚠ 有页内块顺序错乱，ocr_parser 直接按数组顺序会读错 —— 需要在 load_pages 加重排")


def iter_lines(blocks, labels=None):
    """按物理行扫描。

    必须逐行，不能把块内多行拼起来：ocr_parser 的 _build_items 是按 \\n 拆行的，
    「第1章」和「求学生涯…」在很多书里是同块的两行 —— 拼起来扫会把它们误判成
    「章号+章名同行」，然后给出"整本书会塌"的错误警报。
    """
    for b in blocks:
        if labels is not None and b["label"] not in labels:
            continue
        for line in b["content"].split("\n"):
            line = line.strip()
            if line:
                yield b, line


def check_chapter_forms(blocks):
    head("④ 「第N章」形态盘点（决定章节识别会不会塌）")
    hits = collections.Counter()
    samples = collections.defaultdict(list)
    scan_labels = ("text",) + tuple(O.HEADING_LABELS)
    for b, text in iter_lines(blocks, scan_labels):
        if len(text) > 100:
            continue
        for name, rx in CHAPTER_FORMS:
            if rx.match(text):
                hits[name] += 1
                if len(samples[name]) < 2:
                    samples[name].append(text[:46])
    if not hits:
        out("⚠ 一种章号形态都没匹配到 —— 这本书可能不用「第N章」，需要单独设计规则")
        return {"forms": {}, "layout": "none"}
    for name, n in hits.most_common():
        mark = "  (ocr_parser 认)" if name in ("整行恰好「第N章」", "带 # 前缀（heading 块）") else "  ⚠ ocr_parser 不认"
        out(f"  {name:<22}{n:>4} 次{mark}")
        for s in samples[name]:
            out(f"      例: {s}")

    sub("结论")
    same_line = hits.get("章号+章名同行", 0)
    standalone = hits.get("整行恰好「第N章」", 0) + hits.get("带 # 前缀（heading 块）", 0)
    if same_line and not standalone:
        out("✘ 章号与章名同行 —— 现有 CHAPTER_RE 要求整行恰好是「第N章」，会一个都匹配不到，")
        out("  整本书会塌成一个区域。必须改 CHAPTER_RE + _resolve_chapter_titles。")
        layout = "same_line"
    elif same_line > standalone:
        out(f"✘ 两种形态并存，但同行形态是主流（{same_line} vs {standalone}）—— 按同行形态设计规则。")
        layout = "same_line"
    elif same_line:
        out(f"⚠ 少量同行形态（{same_line} 处，多是目录页/章节列表），主体仍是章号独立成行（{standalone} 处）。")
        out("  按独立成行的规则走即可，同行那几条通常落在目录页、不进正文流。")
        layout = "mixed"
    else:
        out("✔ 章号独立成行，现有 CHAPTER_RE 可直接用；章名靠 _resolve_chapter_titles 取下一行短文本。")
        out("  注意这条依赖「章名在章号的下一行 / 同块下一行」，新书要抽页确认。")
        layout = "standalone"
    return {"forms": dict(hits), "layout": layout}


def check_part_forms(blocks):
    head("⑤ 卷 / 部 标记盘点")
    found = collections.Counter()
    samples = collections.defaultdict(list)
    for b, text in iter_lines(blocks):
        if len(text) > 40:
            continue
        for name, rx in PART_PATTERNS:
            if rx.match(text):
                found[name] += 1
                if len(samples[name]) < 3:
                    samples[name].append(text)
    if not found:
        out("没有卷标记 —— 这本书是平铺的章，part 字段全为空即可")
        return {}
    for name, n in found.most_common():
        out(f"  {name:<16}{n:>3} 次   例: {samples[name]}")
    out()
    out(f"ocr_parser 当前 PART_RE = {O.PART_RE.pattern}")
    cur_ok = sum(n for name, n in found.items() if "中文数字部分" in name)
    out(f"当前 PART_RE 能吃到的: {cur_ok} / {sum(found.values())}")
    if cur_ok < sum(found.values()):
        out("⚠ 有 PART_RE 吃不下的卷标记，需要扩正则或在 manifest 里配词表")
    return dict(found)


def check_region_words(blocks):
    head("⑥ 附属区域词扫描（前置 / 后记 / 致谢 / 导读 …）")
    hits = collections.Counter()
    for b, text in iter_lines(blocks):
        # 标题常带 markdown 井号（'# 后记' / '## 致谢'）——复用 ocr_parser 的清洗，别自己写一套
        text = O._clean_title(text)
        # 上限放宽到 40：'CHEERS 湛庐 The Thinking Machine 导读手册' 这类带出版社前缀的有 30+ 字
        if not text or len(text) > 40:
            continue
        for w in REGION_WORDS:
            # 也认结尾：'CHEERS 湛庐 The Thinking Machine 导读手册' 这种带出版社前缀的标题
            if text == w or text.startswith(w) or text.endswith(w):
                hits[text] += 1          # 存全文，显示时才截断 —— 否则关键词被切掉、下面的标记判断会错
    if not hits:
        out("没扫到候选区域标题")
    else:
        for t, n in hits.most_common(20):
            mark = "  ✔ 已支持" if t in ("后记", "致谢") or "导读手册" in t else "  ⚠ 需确认"
            out(f"  {t[:26]:<28}{n:>3} 次{mark}")
    out()
    out("ocr_parser 现写死的区域词: '后记' / '致谢' / 含'导读手册'")
    out("换出版社这些词很可能不一样（尾声/附录/推荐序/译后记…）—— 以上命中项要人工确认。")
    return dict(hits)


def check_terminal_puncts(blocks):
    head("⑦ 行尾字符分布（决定 TERMINAL_RE）")
    tails = collections.Counter()
    for b in blocks:
        if b["label"] != "text":
            continue
        for line in b["content"].split("\n"):
            line = line.strip()
            if line:
                tails[line[-1]] += 1
    total = sum(tails.values())
    out(f"text 行数 {total}")
    for ch, n in tails.most_common(15):
        shown = ch if ch.strip() else "(空白)"
        # 必须用 search：TERMINAL_RE 是 $ 锚定的，match() 只从开头比，永远不命中
        mark = "✔" if O.TERMINAL_RE.search(ch) else " "
        out(f"  {mark} {shown:<6}{n:>6}  {n * 100 // max(total, 1):>2}%")
    out()
    out(f"ocr_parser 当前 TERMINAL_RE = {O.TERMINAL_RE.pattern}")
    out("打 ✔ 的是当前规则认作段落终止的字符。若顶部高频字符没打 ✔，说明 TERMINAL_RE 要扩。")


def check_cross_page(blocks):
    head("⑧ 跨页续接候选（决定 CONTINUE_MIN_LEN）")
    by_page = collections.defaultdict(list)
    for b in blocks:
        if b["label"] == "text":
            by_page[b["page"]].append(b)
    cand, lens = 0, []
    for page in sorted(by_page)[:-1]:
        lines = [l.strip() for b in by_page[page] for l in b["content"].split("\n") if l.strip()]
        if not lines:
            continue
        last = lines[-1]
        if not O.TERMINAL_RE.search(last):
            cand += 1
            lens.append(len(last))
    out(f"末行不以终止标点结尾的页: {cand}")
    if lens:
        lens.sort()
        out(f"这些末行长度: 最小 {lens[0]} / 中位 {lens[len(lens)//2]} / 最大 {lens[-1]}")
        out(f"当前 CONTINUE_MIN_LEN = {O.CONTINUE_MIN_LEN}")
        short = sum(1 for n in lens if n < O.CONTINUE_MIN_LEN)
        out(f"其中短于阈值、会被护栏挡掉的: {short} 条 —— 这些是居中标题/版权行，挡住是对的")
        out("若「短行」占比很高（>40%），说明这本书的标题行/正文行长度和当前书差别大，阈值要重看。")


def check_misc(blocks):
    head("⑨ 其他")
    multi = sum(1 for b in blocks if b["label"] == "text" and "\n" in b["content"].strip())
    tables = sum(1 for b in blocks if b["label"] == "table")
    figs = sum(1 for b in blocks if b["label"] == "figure_title")
    headers = sum(1 for b in blocks if b["label"] in ("header", "header_image"))
    out(f"多行 text 块      {multi}    （ocr_parser 会按 \\n 拆成多个 item）")
    out(f"table 块          {tables}   （会展开成文本行，表格结构不进检索块）")
    out(f"figure_title 块   {figs}    （被排除，不当标题）")
    out(f"页眉/页眉图       {headers}")


# --------------------------------------------------------------------------
def suggest(params):
    head("⑩ 建议参数（可写进 books/<id>/book.json 的 meta.ocr_layout）")
    out(json.dumps(params, ensure_ascii=False, indent=2))
    out()
    out("把这份 JSON 贴进 manifest 后，还需让 ocr_parser 读它覆盖内置默认值 ——")
    out("在那之前请手工改 ocr_parser.py 顶部常量。")


def main():
    ap = argparse.ArgumentParser(description="PaddleOCR 版面体检：探测一本书的版面事实，给出参数建议")
    ap.add_argument("path", nargs="?", default=None, help="裸 ocr-layout.json 路径（不用 --book 时）")
    ap.add_argument("--book", default=None, help="书 id（从 manifest 的 ocr_json 找源文件）")
    ap.add_argument("--out", default=None, help="另存一份 Markdown 报告")
    args = ap.parse_args()

    if not args.book and not args.path:
        ap.error("给 --book 或一个 json 路径")

    label, path = resolve_source(args)
    if not os.path.exists(path):
        sys.exit(f"源文件不存在: {path}")

    out(f"# OCR 版面体检：{label}")
    out(f"源文件: {path}")

    blocks = load_raw(path)
    if not blocks:
        sys.exit("没读到任何版面块，检查 JSON 结构")

    pages, labels = check_basic(blocks)
    bands = check_layout_bands(blocks) or {}
    check_reading_order(blocks)
    chapter = check_chapter_forms(blocks)
    parts = check_part_forms(blocks)
    regions = check_region_words(blocks)
    check_terminal_puncts(blocks)
    check_cross_page(blocks)
    check_misc(blocks)

    params = dict(bands)
    params["ocr_json"] = os.path.relpath(path, books_mod.book_dir(args.book)) if args.book else path
    params["pages"] = pages
    params["chapter_forms"] = chapter.get("forms", {})
    params["chapter_layout"] = chapter.get("layout", "unknown")
    params["part_forms"] = parts or {}
    params["region_words_seen"] = list(regions)[:12]
    suggest(params)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(REPORT_LINES) + "\n")
        print(f"\n报告已写入: {args.out}")


if __name__ == "__main__":
    main()
