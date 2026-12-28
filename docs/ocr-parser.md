# OCR 书的解析器（`ocr_parser.py`）

把 PaddleOCR-VL 的**版面 JSON** 解析成检索块，并产出带定位链的 `parsed.jsonl`。

本文只讲"解析"这一段。切块口径和向量化在别的文件，见下面的[职责分工](#职责分工)。

---

## 数据源

| | |
|---|---|
| 输入 | `books/<id>/source/ocr-layout.json`（PaddleOCR-VL-1.6 输出） |
| 参照 | 同名的 `*.md` 是 PaddleOCR 自己拼的整页文本，**只作人肉对照，解析全程不读它** |
| 实测样本 | 《黄仁勋：英伟达之芯》，301 页 |

之所以只认 JSON：`.md` 是各页 `markdown.text` 直接拼接的结果，丢掉了 `block_label` 和 `block_bbox`。没有 bbox 就分不清「正文 / 居中标题 / 跨页续接」，段落边界只能靠猜。

### 版面事实（实测，不是假设）

```
页数                        301
原始块数                    1645
  text                     1521
  paragraph_title            80
  doc_title                  25
  table                       8
  number                      6
  figure_title                3
  header                      1
  header_image                1
归一化后 items              1708   (表格按行展开、多行 text 按行拆分、空块丢弃)
  kind=text                1573
  kind=heading              110
  kind=chapter_open          23
  kind=part_marker            2
```

三条关键结论：

1. **页内块顺序 = 阅读顺序**。301 页逐页验证 `block_bbox` 的 y 坐标单调递增，零违例。所以不需要做重排，直接按 `parsing_res_list` 顺序走。
2. **`bbox.x0` 能区分版面角色**。正文块 `x0 <= 150`，居中块（标题 / 引文 / 版权行）落在 `190~215`。这是区分"段落头"和"居中标题"的唯一可靠依据。
3. **`第N章` 有两种形态**，必须都认：
   - `text` 块整行恰好是「第N章」—— 第 1~11、15~18、20~22 章
   - `paragraph_title` 块形如「##### 第N章」—— 第 12、13、14、19、23 章

   只匹配 heading 会漏 18 章，只匹配 text 会漏 5 章。

---

## 新书上手：先跑校准，再改常量

`ocr_parser.py` 顶部的常量是**照着某本书的版面拟合**出来的。换一本书，开本、版心、字号、
出版社的叫法都会变，参数不能照搬 —— 但也不需要凭感觉试。

```bash
cd /root/projects/rag-on-book
.venv/bin/python3 calibrate_ocr_book.py --book <新书id>
# 还没进 books/ 的裸文件：
.venv/bin/python3 calibrate_ocr_book.py /path/to/ocr-layout.json
# 想留档：
.venv/bin/python3 calibrate_ocr_book.py --book <新书id> --out /tmp/校准报告.md
```

它只读不写，跑完给出十项体检，最后吐一份可贴进 `book.json` 的 `meta.ocr_layout` 参数建议：

| 体检项 | 决定了什么 |
|---|---|
| ① 块标签分布 | 有没有 ocr_parser 不认识的标签 |
| ② x0 版面带 | `BODY_X_MAX` / `CENTER_X_MIN` / `CENTER_X_MAX` |
| ③ 页内 y 单调性 | 要不要重排 |
| ④ 「第N章」形态 | 章节识别会不会**整本塌掉** |
| ⑤ 卷 / 部 标记 | `PART_RE` 够不够用 |
| ⑥ 附属区域词 | 后记/致谢/导读这些词认不认得出 |
| ⑦ 行尾字符分布 | `TERMINAL_RE` 要不要扩 |
| ⑧ 跨页续接候选 | `CONTINUE_MIN_LEN` 合不合适 |
| ⑨ table / figure / 页眉 | 杂项计数 |

**④ 是最要命的一项。** 如果新书是「第1章 求学生涯」这种章号章名同行的排版，
现有 `CHAPTER_RE` 要求整行**恰好**是「第N章」，会一个都匹配不上 ——
整本书会塌成一个区域，而且不报错，只是检索质量悄悄变差。校准脚本会把这种情况标红。

> ⚠️ 脚本给的是**建议**，不是结论。②的版面带是纯几何推导，看不出"这一带到底是标题还是引文"，
> 需要配合每带打印的实例文本人工确认。

---

## 规则 profile：换书换配置，不改代码

校准量出来的东西，加上因书而异的语义规则，全部集中在 `ocr_parser.py` 顶部的 `PROFILES` 表里。
解析逻辑（段落合并、章节分组、定位链、切块调用）对任何书都一样，**没有一处 `if book_id == ...`**。

每本书在自己 `book.json` 里选一个 profile：

```json
{ "meta": { "ocr_layout": { "profile": "nvidia-way" } } }
```

不写就是 `default`。

| profile | 对应书 | 关键差异 |
|---|---|---|
| `default` | 黄仁勋：英伟达之芯 | 章＝「第N章」独立成行、章名在下一行；卷＝`第一部分`；收尾区域＝后记 |
| `nvidia-way` | 英伟达之道 | 章＝纯数字同行 `### 01 痛苦与磨难`；卷带副标题；收尾区域＝结语；过滤水印块；丢弃参考文献/脚注 |
| `go-interpreter` | 用Go语言自制解释器 | **页眉按 y 切**（y<160 整块丢，跨带剥前缀）；小节＝`N.M` 编号标题；代码块独立成段；丢水印/目录；封底整页丢；标题 CJK 空格归一 |

一个 profile 是个普通 dict，字段与含义：

| 字段 | 作用 |
|---|---|
| `body_x_max` / `center_x_min` / `center_x_max` | 版面三分带的阈值 |
| `continue_min_len` / `chapter_title_max_len` | 跨页续接下限、章标题长度上限 |
| `terminal_re` | 段落终止标点（决定要不要跨页续接） |
| `chapter_re` | 章标记正则。**若带命名分组 `(?P<title>…)`，章名直接从同行取**，不去下一行猜 |
| `chapter_scan` | `both`＝正文行和标题块都扫章标记；`heading`＝只扫标题块（防止正文里的"3 个方法"被当成第 3 章） |
| `part_re` / `part_group` | 卷标记正则，以及从哪个分组取卷名（`None`＝用整行） |
| `heading_labels` / `number_labels` | 哪些块标签算标题、哪些是编号（导读序号） |
| `ignore_heading_re` | 脏标题过滤（盗版水印、`※` 之类冒充小节名的块） |
| `skip_labels` | 整类丢弃的块标签。**丢弃数量会在 parse 时打印**，不允许静默消失 |
| `afterword_words` / `afterword_label` | 收尾区域的触发词和它在定位链/文件名里的叫法 |

### 可选规则（没配 = 老行为，老书零影响）

这几项只在 `go-interpreter` 里用，全部走 `prof.get(...)` 取，**没配的 profile 走原逻辑**，
所以加它们不影响 `default` / `nvidia-way` 的产出（回归验证：4 本老书 parsed.jsonl 字节级不变）。

| 字段 | 作用 | 用它的书 |
|---|---|---|
| `header_band_y` | **页眉带 y 上限**。`y0 < 阈值` 且 `y1 <= 阈值` → 整块丢（页眉/页码）；`y1 > 阈值` → OCR 把页眉和正文/代码粘成一块，剥前缀 | go-interpreter |
| `running_head_re` | 上面那个「页眉+代码粘连」的页眉前缀正则 | go-interpreter |
| `drop_block_re` | 整块丢弃（水印、目录点线） | go-interpreter |
| `code_labels` | 哪些标签是代码块（独立成段，不跟正文合并） | go-interpreter |
| `section_re` | 小节编号标题正则（`N.M` / `N.M.K`）—— 从**正文 text 块**里认小节 | go-interpreter |
| `section_title_max_len` | 小节名长度上限（太长的不是标题） | go-interpreter |
| `junk_section_re` | 假标题（`• 项目符号` / `—— 署名` / `2. 步骤项`） | go-interpreter |
| `junk_heading_re` | 假标题块（OCR 把代码标识符 `len` 误标成标题） | go-interpreter |
| `skip_page_ranges` | 整页丢弃（封底/广告页） | go-interpreter |
| `front_matter_words` | 前置区域重置词。本书「致谢」(p6) 在「前言」(p7) **之前**，没有重置词的话前言会被吞进致谢 | go-interpreter |
| `chapter_title_from_heading` | 章名从紧随其后的 `doc_title` 块取（本书第 3 章：裸「第3章」+ 独立 doc_title「求 值」） | go-interpreter |
| `cjk_space_titles` | 标题里的 CJK 空格归一（「求 值」→「求值」） | go-interpreter |

**页眉必须按 y 切，不能按 x**：本书页眉左右随奇偶页互换（偶数页「第N章 章名」在左，
奇数页「N.M 小节名」在右）。按 x 分带会把页眉正文混在一起 —— 实测 500 个页眉块。

新增一本书＝跑一遍校准 + 在 `PROFILES` 里加一条 dict。改完之后：

```bash
.venv/bin/python3 parse.py --book <新书>     # 先看结构对不对
.venv/bin/python3 parse.py --book <老书>     # 回归：老书产出必须字节级不变
```

## 职责分工

三段流水线，改哪段就只动哪个文件：

```
PaddleOCR 版面 JSON
     │
     ▼  ocr_parser.py            版面 → 段落 → 章节/小节 → 定位链
  parsed.jsonl / outline.json / chapters/*.md
     │
     ▼  parse.py::chunk_text     段落 → 检索块（口径单一来源）
  块 = 累计拼接到 MAX_TOKENS(480) 上限内
     │
     ▼  index.py                bge 向量化 → Milvus Lite
  books/<id>/vector/book_chunks.db
```

| 想改什么 | 改哪里 |
|---|---|
| **换一本书**（重新标定版面参数） | 先跑 `calibrate_ocr_book.py` 出建议，再改 `ocr_parser.py` 顶部常量 |
| 段落切分规则、章节识别、定位链 | `ocr_parser.py` |
| 块大小、拼接策略 | `parse.py`（`MAX_TOKENS` / `chunk_text`） |
| embedding 模型、向量库 | `index.py` |

`ocr_parser.parse_ocr_book(book, chunker)` **接收 chunker 作为参数**，自己绝不实现切块。这样 OCR 书和普通 chapter 书切出来的是同一套规则，不会分叉。

分派入口在 `parse.py`：manifest 里 `kind: "ocr_book"` 走 `parse_ocr_book`。

---

## 解析流水线

按调用顺序，每一步一个函数：

| 步骤 | 函数 | 作用 |
|---|---|---|
| 1 | `load_pages(path)` | 读 JSON，返回按页分组的块列表 |
| 2 | `_build_items(pages)` | 归一化：块 → 语义元素流，`kind` ∈ `text` / `heading` / `chapter_open` / `part_marker`；表格转文本行 |
| 3 | `_resolve_chapter_titles(items)` | 给 `chapter_open` 找回章标题（章号后紧跟的那行短文本） |
| 4 | `_build_paragraphs(items)` | 把逐行块合并成自然段，含跨页续接 |
| 5 | `_detect_boundaries(items)` | 定位 `第N章` 与 `第X部分`，得到章/卷边界表 |
| 6 | `_part_of_page(items)` | 页号 → 所属卷 |
| 7 | `_guide_articles(items, boundaries)` | 切出「湛庐导读手册」的各篇文章 |
| 8 | `_group_sections(paras, boundaries, guide_articles)` | **单遍流式**分配段落 → 章 / 小节 |
| 9 | `_region_of` / `_guide_article_of` | 判定段落属于正文 / 前置 / 后记 / 致谢 / 导读 |
| 10 | `_write_chapter_md(...)` | 每章写一份 `chapters/*.md`，供"点引用看原文" |
| 11 | `parse_ocr_book(...)` | 汇总：调 chunker 切块、拼定位链、写 `parsed.jsonl` + `outline.json` |

⚠️ 第 8 步必须**单遍流式**。早期版本按页匹配标题，遇到"同页出现多个标题"就会把后一个标题的内容错分到前一个小节名下。改这里请保持单遍。

---

## 切分规则

### 常量（改这里就够）

```python
BODY_X_MAX = 150            # 正文块 x0 上限
CENTER_X_MIN = 190          # 居中块 x0 区间（标题 / 引文 / 版权行）
CENTER_X_MAX = 215
CHAPTER_TITLE_MAX_LEN = 80  # 章标题行长度上限，超过就不当标题
CONTINUE_MIN_LEN = 15       # 跨页续接：前段长度下限
```

### 正则

```python
TERMINAL_RE = re.compile(r'[。！？；：…”"』」）]$')      # 段落终止标点
CHAPTER_RE  = re.compile(r'^\s*#{0,6}\s*第\s*(\d+)\s*章\s*$')
PART_RE     = re.compile(r'^第([一二三四五六七八九十])部分$')
```

`CHAPTER_RE` 的 `#{0,6}` 就是为兼容 `第N章` 的两种形态。

### 段落合并判据

两行合成一段，**同时**满足：

1. 前一行不以终止标点结尾（`TERMINAL_RE` 不匹配）
2. 前一行是单行块
3. 前一行长度 `>= CONTINUE_MIN_LEN`

第 3 条是护栏：居中标题和版权行通常很短，放任合并会把它们粘到正文里去。

> **注意**：跨页续接的判据是**段落级连续性**，与 bbox 右边界无关。
> 曾经在"右边界 gap"上钻了很久，那是伪问题 —— bbox 只用来分版面角色（正文列 / 缩进段头 / 右侧跨栏），不用来判是否续接。

### 小节标题的识别标签

小节级标题来自 `doc_title`（渲染成 `#`）和 `paragraph_title`（渲染成 `#####`）。

**`doc_title` 是小节标题，不是章标题。** 23 个章标题全部来自正文列短文本，实测没有一个来自 `doc_title`。这一点容易搞反 —— 反了会导致整章内容挂到上一个小节名下。

排除标签：`number` / `figure_title` / `header`（页码、图注、页眉，都不是标题）。

---

## 定位器

每个块带分层定位，编码时只把 `heading_path` 拼到正文前面做 embedding 增强，**定位字段本身不进正文**。

| 字段 | 含义 | 例 |
|---|---|---|
| `book` | 书 id | `huang-renxun` |
| `part` | **卷**（不是区域） | `第一部分` |
| `chapter` | 章号（字符串） | `12` |
| `chapter_title` | 章标题全文 | `千载难逢的机会：周五晚上做决定…` |
| `section` | 小节标题 | `布莱恩·卡坦扎罗，唯一一位拥有文学学位的工程师` |
| `heading_path` | 供 embedding 的前缀 | `第12章 … > 布莱恩·卡坦扎罗，…` |
| `source` | 原文回溯地址（含页码锚点） | `chapters/ch12.md#p128-130` |
| `chunk_idx` | 该章内的块序号 | `0` |

### 两条语义约定

**`part` 只表示卷。** 正文章节归到 `第一部分` / `第二部分`；前置、后记、致谢、导读**一律为空**。不这么定的话，`part` 会同时承载"卷"和"区域"两种语义，查询时没法区分。这与 DDIA 那边的惯例一致（术语表 `part=""`）。

**`source` 的锚点是页码**，形如 `#p128-130`。前端"点击引用 → 展开原文"会解析它去定位，所以锚点格式不能随意改。

---

## 产出

| 文件 | 内容 |
|---|---|
| `books/<id>/parsed.jsonl` | 真相源，一行一个检索块 |
| `books/<id>/outline.json` | 目录树，`items[].kind` ∈ `chapter` / `region` / `guide` |
| `books/<id>/chapters/*.md` | 每章一份 Markdown，供原文抽屉 |

`outline.json` 里附属内容（前置 / 后记 / 致谢 / 6 篇导读）**也放在 `items` 里**，用 `kind` 区分渲染方式 —— 因为前端 `web.py::renderOutline()` 只遍历 `items`，另开一个 `extras` 字段前端根本看不到。

同理，前端统计章数时**只能数 `kind=="chapter"`**，`items` 的长度是 32 不是 23。

---

## 实测数据

以下为当前两本 OCR 书的实测值（重算方法见文末）：

| 指标 | 黄仁勋：英伟达之芯 (`default`) | 英伟达之道 (`nvidia-way`) |
|---|---|---|
| 检索块 | 677 | 508 |
| 总 token | 222,085 | 约 143K |
| 平均 token/块 | 328（含 heading_path 前缀） | 283 |
| 自然段 | 1425 | 1314 |
| 其中跨页合并 | 148 | 119 |
| 章 | 23 | 14 |
| 卷 | 2 | 4 |
| 小节 | 103 | 73（另有结语 48） |
| 章节 Markdown | 32 份 | 17 份 |
| 丢弃块 | — | 参考文献 129 / 脚注 50 / 脏标题 4 |

两本合计 1185 块，各自独立向量库，互不串。

---

## 已知限制

1. **约 19 处"文本形态的小节标题"没有提升为 `section`。** 例如 p56「台积电，跨越太平洋的合作蓝图」。原因是 PaddleOCR 把它们标成了普通正文块，没有 heading 标记。这些文字**都还在正文里，内容不丢**，只是不能按小节检索。
   没有强行提升：p197 那种跨页截断的残句、p275 的对联、p54 的编者注，长得和真标题一模一样，提升的误判成本高于收益。

2. **脚注会被误判成小节标题。** 已知样本：第 3 章出现了 `1英寸≈2.54厘米。——编者注`。修的话要在 `_build_items` 的 heading 分支（`label in HEADING_LABELS`）加一条"含「编者注」或以「——编者注」结尾的不算标题"的规则，然后重跑 parse + reindex。

3. **`table` 块没有独立的 `kind`。** 它被 `_table_rows` 拆成「名：说明」的文本行，以 `kind="text"` 混进正文流（8 张表 → 42 行）。这么做是为了保住致谢章那几张人物关系表的真实信息，但代价是**表格结构（行列、合并单元格）不进检索块**，只剩文字。

4. **《英伟达之道》丢弃了整类块：参考文献 129 条、脚注 50 条。** 它们混在正文流里会把段落切断并挤占检索块，所以按 `skip_labels` 整类丢弃。丢弃数量在 parse 时打印，不会静默消失。代价是**脚注里的补充信息检索不到**。

5. **《英伟达之道》有 2 页块顺序错乱（p108、p226）**，JSON 的 `parsing_res_list` 顺序即阅读顺序这一假设在那两页不成立。影响局部段落顺序，不影响内容完整性。

---

## 怎么复跑与验证

```bash
cd /root/projects/rag-on-book

# 只解析（不碰向量库）
.venv/bin/python3 parse.py --book huang-renxun

# 解析 + 重建向量库
.venv/bin/python3 parse.py  --book huang-renxun
.venv/bin/python3 index.py  --book huang-renxun --full
```

重算本文的统计数据：

```python
import sys, json, collections
sys.path.insert(0, "/root/projects/rag-on-book")
import ocr_parser as O, parse as P

pages = O.load_pages("books/huang-renxun/source/ocr-layout.json")
items = O._build_items(pages)
paras = O._build_paragraphs(items)

print("页数", len(pages))
print("items", len(items), collections.Counter(i["kind"] for i in items))
print("段落", len(paras))
print("跨页合并", sum(1 for p in paras if len(p.get("pages") or []) > 1))

recs = [json.loads(l) for l in open("books/huang-renxun/parsed.jsonl", encoding="utf-8")]
toks = [P.estimate_tokens(r["content"] + " " + (r.get("heading_path") or "")) for r in recs]
print("块", len(recs), "平均token", sum(toks)//len(toks), "最大", max(toks))
```

> 本文所有数字都是从当前代码和当前 `parsed.jsonl` 重算出来的。**改了规则就顺手重算一遍并更新本文**，别让文档变成第二个真相源。
