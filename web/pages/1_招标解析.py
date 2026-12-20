"""页面 1：招标解析（上传 → 解析 → 需求点审核 → 章节结构浏览）。

2026-09-15：解析与分析统一走 ``web.common`` 的**后台任务**机制——
长任务不再因页面切换/交互而中断（此前同步跑在按钮回调里，任何交互都会
终止脚本，表现为"莫名其妙结束了"），且侧边栏可看到全局任务状态。
需求点审核支持**筛选 + 批量确认**：几百条待复核逐条点击不可操作。

2026-09-15（FR-032/FR-033）：新增**章节结构概览**（标题推断结果 + 每章需求数）
与**需求点卡片视图**（表格适合批量改，卡片适合逐条读原文）；
页码/章节均来自解析与落库字段，识别不足时**显式提示**（D38：定位必须真实）。
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.requirement import LEVELS, REVIEW_EXTRACT_FALLBACK  # noqa: E402
from web.common import (  # noqa: E402
    empty_state,
    export_button,
    get_pipeline,
    highlight_hits,
    is_running,
    location_text,
    render_sidebar,
    require_project,
    set_flash,
    set_project,
    show_flash,
    start_task,
    step_bar,
    watch_task,
)

#: 审核表格单次最多渲染行数（避免数百行导致编辑器卡顿）
MAX_EDITOR_ROWS = 200

#: 卡片视图单次最多渲染条数
MAX_CARD_ROWS = 60

#: 章节结构识别下限（低于该值提示"结构识别有限"，与后端 MIN_EXPECTED_TITLES 一致）
MIN_EXPECTED_TITLES = 5

_SOURCE_LABELS = {"LLM": "LLM", "规则兜底": "规则兜底", "⚠ 占位": "⚠ 占位"}

_FLOW_STEPS = ["招标解析", "需求审核", "方案生成", "合规检查"]


def _human_page(page: int | None) -> int | None:
    """MinerU 的 ``page_idx`` 为 0 基，展示时转成"第 N 页"的人类页码。"""
    return (page + 1) if isinstance(page, int) and page >= 0 else None


def _highlight(text: str, keywords: list[str], max_hits: int = 12) -> str:
    """兼容别名：命中词高亮已上移到 ``web.common.highlight_hits``（FR-027 各页共用）。"""
    return highlight_hits(text, keywords, max_hits)


def _chapter_rows(blocks, requirements) -> list[dict]:
    """构建章节结构表：标题（含层级/页码）+ 该章需求数。

    需求数与章节的关联来自 ``requirement.source_heading_path``（由 FR-018 推断填充），
    没有路径的需求统一计入"（未识别章节）"——不猜、不合并到别的章。
    """
    counter: Counter[str] = Counter()
    for req in requirements:
        path = req.source_heading_path or []
        counter[path[-1].strip() if path else "（未识别章节）"] += 1

    rows: list[dict] = []
    for block in blocks:
        if block["block_type"] != "title":
            continue
        try:
            path = json.loads(block["heading_path"] or "[]")
        except json.JSONDecodeError:
            path = []
        title = (block["content"] or "").strip()
        rows.append({
            "层级": len(path) or 1,
            "章节标题": ("　" * max(0, (len(path) or 1) - 1)) + title,
            "页码": _human_page(block["page_number"]),
            "本章需求数": counter.get(title, 0),
        })
    return rows


def _sample_parsed_raw() -> dict:
    """内置示例招标文件（MinerU 输出格式），用于无 API 环境下演示完整流程。"""
    return {
        "content_list": [
            {"type": "text", "text": "项目名称：智慧城市数据中台建设项目", "page_idx": 0},
            {"type": "text", "text": "招标人：某市大数据管理局", "page_idx": 0},
            {"type": "title", "text": "第一章 投标须知", "page_idx": 1},
            {"type": "text", "text": "投标文件必须在2026年10月1日9:00前递交，逾期不予受理。", "page_idx": 1},
            {"type": "title", "text": "第二章 技术要求", "page_idx": 2},
            {"type": "text", "text": "系统必须支持不少于1000个并发用户访问。", "page_idx": 2},
            {"type": "text", "text": "系统应支持多租户管理，各租户数据逻辑隔离。", "page_idx": 2},
            {"type": "text", "text": "投标人须具备CMMI3级及以上认证。", "page_idx": 3},
            {"type": "text", "text": "可以采用云原生方式部署，也可以采用传统虚拟化部署。", "page_idx": 3},
            {"type": "text", "text": "系统响应时间不得超过3秒（95分位）。", "page_idx": 4},
            {"type": "text", "text": "系统架构采用分层设计，支持横向扩展。", "page_idx": 4},
            {"type": "title", "text": "第三章 评分标准", "page_idx": 5},
            {"type": "text", "text": "技术方案完整性 0-15分；实施方案可行性 0-10分。", "page_idx": 5},
            {"type": "table", "table_body": "<table><tr><td>评分项</td><td>分值</td></tr></table>",
             "page_idx": 5},
        ],
        "markdown": "",
        "images": {},
        "metadata": {},
    }


def _save_reviews(pipeline, requirements, edited_rows) -> int:
    """保存人工复核结果（等级改动 + 复核标记）。"""
    by_id = {req.req_id: req for req in requirements}
    updated = 0
    for row in edited_rows:
        req = by_id.get(row.get("需求ID"))
        if req is None:
            continue
        level_changed = row.get("等级") != req.mandatory_level
        still_pending = bool(row.get("选择"))
        if level_changed:
            pipeline.review_requirement(row["需求ID"], row["等级"])
        if still_pending != req.needs_review or (still_pending and not level_changed):
            pipeline.db.execute(
                "UPDATE requirements SET needs_review = ?, review_reason = ? WHERE id = ?",
                (1 if still_pending else 0,
                 req.review_reason if still_pending else None,
                 row["需求ID"]),
            )
        if level_changed or still_pending != req.needs_review:
            updated += 1
    return updated


def _bulk_review(pipeline, req_ids: list[str], level: str | None) -> int:
    """批量确认：清除待复核标记；指定 level 时同时回写等级。占位项不参与批量。"""
    updated = 0
    for req_id in req_ids:
        if level:
            pipeline.review_requirement(req_id, level)
        else:
            pipeline.db.execute(
                "UPDATE requirements SET needs_review = 0, review_reason = NULL, "
                "status = 'reviewed' WHERE id = ?",
                (req_id,),
            )
        updated += 1
    return updated


def _source_of(req) -> str:
    if req.is_placeholder:
        return "⚠ 占位"
    return "规则兜底" if req.review_reason == REVIEW_EXTRACT_FALLBACK else "LLM"


# --------------------------------------------------------------------------- #
st.set_page_config(page_title="招标解析", page_icon="📄", layout="wide")
render_sidebar()
show_flash()

st.title("📄 招标解析")
st.caption("上传招标文件 → 解析结构化内容 → 提取需求点（响应点）")
step_bar(_FLOW_STEPS, "需求审核")

pipeline = get_pipeline()


# ----------------------------- 后台任务定义 -------------------------------- #
def _start_analyze_task(project_id: str) -> None:
    """解析完成后自动接续：需求分析（同样在后台执行）。"""
    def _worker(emit):
        analysis = pipeline.step_analyze(project_id, progress=emit)
        return {"project_id": project_id,
                "summary": analysis.summary(),
                "failed_chunks": analysis.failed_chunks,
                "fallback_chunks": analysis.fallback_chunks,
                "scoring": pipeline.scoring_status(project_id)}
    start_task("analyze", "需求分析", _worker)


def _on_parse_done(task: dict) -> None:
    if task.get("status") != "done":
        return
    project_id = task["result"]
    set_project(project_id)
    st.session_state["last_parse_project"] = project_id
    _start_analyze_task(project_id)


def _on_analyze_done(task: dict) -> None:
    if task.get("status") != "done":
        return
    st.session_state["last_summary"] = task["result"]["summary"]
    st.session_state["last_analyze_note"] = task["result"]


# ----------------------------- 1. 上传与解析 -------------------------------- #
col_a, col_b = st.columns([3, 1])
with col_a:
    uploaded = st.file_uploader("选择招标文件", type=["pdf", "doc", "docx"])
with col_b:
    use_sample = st.checkbox("使用内置示例（演示用）", value=False,
                             help="未上传文件时勾选此项，可用示例内容体验完整流程；"
                                  "已上传文件时以上传文件为准")

running = is_running("parse") or is_running("analyze")
if not uploaded and not use_sample:
    st.info("请先**上传招标文件**（PDF / doc / docx）；如只想体验流程，可勾选「使用内置示例」。")

if st.button("① 解析招标文件", type="primary", disabled=running,
             help="解析与分析在后台执行，期间可切换页面，完成后回到本页查看结果"):
    if not uploaded and not use_sample:
        st.warning("尚未选择文件——请先上传招标文件，或勾选「使用内置示例」后再解析。")
    else:
        upload_dir = PROJECT_ROOT / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        # 文件落盘放在主线程（上传句柄仅在主线程有效），耗时的解析交给后台
        if uploaded:
            target = upload_dir / uploaded.name
            target.write_bytes(uploaded.getbuffer())
            parsed_raw = None
        else:
            target = upload_dir / "sample_tender.txt"
            target.write_text("（内置示例）", encoding="utf-8")
            parsed_raw = _sample_parsed_raw()

        def _parse_worker(emit):
            emit("调用 MinerU 解析", 0, 0)
            return pipeline.step_parse(target, parsed_raw=parsed_raw)

        start_task("parse", "解析招标文件", _parse_worker)
        st.rerun()

# 任务监视：运行中自动刷新并中断本页；完成后回调处理结果
task_finished = [
    watch_task("parse", on_finished=_on_parse_done),
    watch_task("analyze", on_finished=_on_analyze_done),
]
for task in task_finished:
    if task and task.get("status") == "error":
        st.error(f"{task.get('label')}失败：{task.get('error')}")

parsed_project = st.session_state.get("last_parse_project")
if parsed_project and not is_running("analyze"):
    st.success(f"解析完成：项目 `{parsed_project}`")

# 分析完成提示（含兜底/失败计数，可手动关闭）
note = st.session_state.get("last_analyze_note")
if note and not is_running("analyze"):
    summary = note["summary"]
    failed, fallback = note["failed_chunks"], note["fallback_chunks"]
    if failed:
        st.error(f"分析完成，但有 **{failed}** 个分片彻底失败（已生成待补录占位项）——"
                 "需求清单可能不完整，请到下方审核区处理，或重新解析。")
    elif fallback:
        st.warning(f"分析完成：共 {summary['total']} 条需求；其中 **{fallback}** 个分片"
                   "由规则兜底抽取（未经语义判断），请重点复核。")
    else:
        st.success(f"分析完成：项目 {note['project_id']}，"
                   f"共提取 {summary['total']} 条需求。")
    # 评分标准三态（FR-020，实证 #18：只显示"0 项"无法区分真没评分还是没找到）
    scoring = note.get("scoring") or {}
    if scoring.get("status") == "no_hit":
        hits = "、".join(f"{kw}×{n}" for kw, n in (scoring.get("hint_hits") or {}).items())
        st.info(f"📋 评分标准：**未定位到评分相关章节**（已扫描 {scoring.get('scanned_blocks', 0)} 块；"
                f"关键词命中：{hits or '无'}）——本文档可能确实没有评分标准，无需担心。")
    elif scoring.get("status") == "no_items":
        st.warning("📋 评分标准：**命中评分关键词但未解析出结构化评分项**——"
                   "建议人工翻阅原文确认评分标准章节，并核对系统提取配置。")
    elif scoring.get("status") == "ok":
        st.success(f"📋 评分标准：已提取 **{scoring.get('items_count', 0)}** 项"
                   "（可在「③ 合规检查」的模拟评标中使用）。")
    if st.button("知道了", key="dismiss_analyze_note"):
        st.session_state.pop("last_analyze_note", None)
        st.rerun()
        st.rerun()

summary = st.session_state.get("last_summary")
if summary:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("需求总数", summary["total"])
    c2.metric("MUST", summary["MUST"])
    c3.metric("SHOULD", summary["SHOULD"])
    c4.metric("待复核", summary["needs_review"])

st.divider()

# ----------------------------- 2. 需求点审核 -------------------------------- #
st.subheader("② 需求点审核")
project_id = require_project()
if not project_id:
    empty_state(
        "还没有选择项目",
        "本系统的第一步是**解析招标文件**：上传 PDF/Word（或勾选内置示例），"
        "系统会解析出结构化内容并自动提取需求点（响应点）。",
        page="parse", label="→ 去「① 招标解析」上传并解析",
    )
    st.stop()

requirements = pipeline.load_requirements(project_id)
if not requirements:
    empty_state(
        "该项目暂无需求点",
        "解析可能未执行完成，或解析结果为空。请回到「① 招标解析」重新解析；"
        "解析后本页会列出所有需求点，并按章节分组供逐条核对。",
        page="parse", label="→ 去「① 招标解析」重新解析",
    )
    st.stop()

pending = [r for r in requirements if r.needs_review]
if pending:
    st.warning(
        f"有 **{len(pending)}** 条需求待人工复核（无关键词命中 / 等级冲突 / 规则兜底）。"
        "未处理完将**阻断**方案生成。可用下方**筛选 + 批量确认**提高效率。"
    )
else:
    st.success("所有需求点已完成复核，可以进入方案生成。")

# 提取质量兜底提示（实证 #14：长文档分块提取失败曾静默丢需求）
placeholders = [r for r in requirements if r.is_placeholder]
fallbacks = [r for r in requirements if r.review_reason == REVIEW_EXTRACT_FALLBACK]
if placeholders:
    st.error(
        f"⚠ 有 **{len(placeholders)}** 个分片**需求提取失败**（模型输出截断或调用异常），"
        "系统已生成占位项。请人工核对这些分片的原文并补录响应点——"
        "这是防止漏响应废标的人工兜底，**占位项不支持批量确认**，须逐条处理后才会放行生成。"
    )
if fallbacks:
    st.warning(
        f"有 **{len(fallbacks)}** 条需求由**规则兜底**抽取（未经语义判断，仅关键词命中），"
        "请重点复核其等级与完整性。"
    )

# --------------------- 章节结构概览（FR-032，UX-1） ------------------------- #
blocks = pipeline.db.get_document_blocks(project_id)
chapter_rows = _chapter_rows(blocks, requirements)
title_count = len(chapter_rows)

with st.expander(f"📑 章节结构（共识别 **{title_count}** 个章节标题）", expanded=False):
    if not chapter_rows:
        st.warning(
            "**未识别到章节标题**：需求点将只有页码、没有章节路径。"
            "可回到「① 招标解析」重新解析（解析器已启用标题推断），"
            "若仍识别不到，请人工核对原文档的标题格式。"
        )
    else:
        if title_count < MIN_EXPECTED_TITLES:
            st.warning(
                f"仅识别到 {title_count} 个章节标题（低于 {MIN_EXPECTED_TITLES} 个），"
                "**章节定位可能不完整**——请以原文为准人工核对，勿完全依赖路径推断。"
            )
        st.dataframe(chapter_rows, width="stretch", hide_index=True)
        st.caption("说明：层级与页码来自解析结果（标题推断见《04_详细设计说明书》§1.2）；"
                   "「本章需求数」按需求点的章节路径归集，未识别路径的计入“（未识别章节）”。")
        export_button(
            "⬇ 导出章节结构",
            ["层级", "章节标题", "页码", "本章需求数"],
            [[r["层级"], r["章节标题"].strip(), r["页码"], r["本章需求数"]] for r in chapter_rows],
            "章节结构", "export_chapters", project_id=project_id,
        )

# --------------------- 关键词分析（FR-041，关键词透明度） ------------------- #
#: 词表配置（唯一来源：config/config.yaml requirement_classification.levels）
_LEVEL_WORDS: dict[str, str] = {
    word: level
    for level, words in pipeline.config.requirement_classification.levels.items()
    for word in words
}
#: 需求点命中词榜（词 → 出现次数）
_kw_counter: Counter[str] = Counter(
    kw for req in requirements for kw in (req.mandatory_keywords or []))
_TOP_KEYWORDS = [kw for kw, _ in _kw_counter.most_common(20)]

with st.expander("🔑 关键词分析（命中词榜 + 词表规模）", expanded=False):
    lv1, lv2, lv3 = st.columns(3)
    lv1.metric("MUST 词数", len(pipeline.config.requirement_classification.levels.get("MUST", [])))
    lv2.metric("SHOULD 词数", len(pipeline.config.requirement_classification.levels.get("SHOULD", [])))
    lv3.metric("MAY 词数", len(pipeline.config.requirement_classification.levels.get("MAY", [])))
    st.caption("词库唯一来源是 `config/config.yaml` 的 `requirement_classification.levels`；"
               "修改后必须跑 `pytest tests/test_classifier.py`（100 条分级回归，D27 门禁）。"
               "界面**不提供在线改写**，避免绕过回归门禁。")
    if not _kw_counter:
        st.info("当前需求点没有记录到命中关键词（可能为评分驱动通道生成，或词表未命中）。")
    else:
        st.dataframe(
            [{"命中词": kw, "所属等级": _LEVEL_WORDS.get(kw, "—"), "命中需求数": n}
             for kw, n in _kw_counter.most_common(15)],
            width="stretch", hide_index=True,
        )
        export_button(
            "⬇ 导出命中词榜（xlsx）",
            ["命中词", "所属等级", "命中需求数"],
            [[kw, _LEVEL_WORDS.get(kw, "—"), n] for kw, n in _kw_counter.most_common(50)],
            "命中词榜", "export_keyword_hits", project_id=project_id,
        )
        st.caption("说明：命中词由**规则引擎判定时回填**（裁决词排第一，其余按长度降序，"
                   "拦截词内部与被否定的命中不计入）——这就是每条需求「为什么被判成这个等级」的证据。")

# ----------------------------- 筛选器 --------------------------------------- #
st.markdown("**筛选**（筛选结果同时作用于下方表格与批量操作）")
f1, f2, f3, f4 = st.columns(4)
with f1:
    only_pending = st.checkbox("只看待复核", value=len(pending) > 20)
with f2:
    source_filter = st.selectbox("来源", ["全部", *_SOURCE_LABELS.keys()])
with f3:
    category_filter = st.selectbox(
        "分类", ["全部"] + sorted({r.category for r in requirements}))
with f4:
    keyword = st.text_input("关键词搜索（描述/原文）", value="", placeholder="如：并发 / 保证金")
kw_filter = st.multiselect(
    "按**命中词**筛选（规则引擎判定证据）", _TOP_KEYWORDS,
    help="只看命中了所选关键词的需求点；榜单见上方「🔑 关键词分析」",
)

filtered = requirements
if only_pending:
    filtered = [r for r in filtered if r.needs_review]
if source_filter != "全部":
    filtered = [r for r in filtered if _source_of(r) == source_filter]
if category_filter != "全部":
    filtered = [r for r in filtered if r.category == category_filter]
if kw_filter:
    filtered = [r for r in filtered
                if any(kw in (r.mandatory_keywords or []) for kw in kw_filter)]
if keyword.strip():
    key = keyword.strip()
    filtered = [r for r in filtered if key in (r.description or "") or key in r.source_text]

st.caption(f"筛选结果：**{len(filtered)}** / {len(requirements)} 条")

# 分布概览：一眼看出"重灾区"在哪（等级 + 分类 + 待复核）
_lvl_counts = Counter(r.mandatory_level for r in filtered)
_cat_counts = Counter(r.category for r in filtered)
d1, d2, d3, d4 = st.columns(4)
d1.metric("MUST", _lvl_counts.get("MUST", 0))
d2.metric("SHOULD", _lvl_counts.get("SHOULD", 0))
d3.metric("MAY", _lvl_counts.get("MAY", 0))
d4.metric("待复核", sum(1 for r in filtered if r.needs_review))
if _cat_counts:
    st.caption("分类分布：" + "　".join(f"{k} **{v}**" for k, v in _cat_counts.most_common()))

# 排序：专家复核常按"等级优先"或"原文顺序"两条路径
_LEVEL_ORDER = {"MUST": 0, "SHOULD": 1, "MAY": 2}
_sort_key = st.selectbox(
    "排序方式（仅影响展示顺序，不改变数据）",
    ["原文顺序（页码）", "等级（MUST → MAY）", "分类", "需求ID"],
    key="requirement_sort",
)
_sorters = {
    "原文顺序（页码）": lambda r: (r.source_page if r.source_page is not None else 10**6,
                                r.req_id),
    "等级（MUST → MAY）": lambda r: (_LEVEL_ORDER.get(r.mandatory_level, 9), r.req_id),
    "分类": lambda r: (r.category or "", r.req_id),
    "需求ID": lambda r: r.req_id,
}
filtered = sorted(filtered, key=_sorters[_sort_key])

# ----------------------------- 批量操作 ------------------------------------- #
non_placeholder_ids = [r.req_id for r in filtered if not r.is_placeholder]
with st.container(border=True):
    st.markdown(f"**批量确认**（作用于全部 {len(non_placeholder_ids)} 条筛选结果；"
                "⚠ 占位项不参与批量，须逐条处理）")
    b1, b2, b3 = st.columns([2, 2, 3])
    with b1:
        bulk_level = st.selectbox("批量目标等级", list(LEVELS), key="bulk_level")
    with b2:
        do_level = st.button("设为该等级并确认", type="primary")
    with b3:
        do_confirm = st.button("仅确认（保持现等级，清除待复核）")

    if do_level or do_confirm:
        if not non_placeholder_ids:
            st.info("筛选结果为空（或全部为占位项），未执行任何操作。")
        else:
            level = bulk_level if do_level else None
            changed = _bulk_review(pipeline, non_placeholder_ids, level)
            st.success(f"已批量确认 {changed} 条需求"
                       + (f"（等级 → {bulk_level}）" if level else "（保持原等级）"))
            st.rerun()

# ----------------------------- 明细：双视图（FR-033） ----------------------- #
def _location_of(req) -> str:
    return location_text(_human_page(req.source_page), req.source_heading_path)


view = st.radio(
    "查看方式", ["📋 表格（批量修改）", "🗂 卡片（逐条读原文）"],
    horizontal=True, key="requirement_view",
    help="表格适合批量确认与改等级；卡片适合逐条核对原文与章节定位",
)

# 导出（两种视图都可用；导出的是**当前筛选结果**，便于留档）
export_button(
    "⬇ 导出当前筛选结果（xlsx）",
    ["需求ID", "等级", "分类", "需求描述", "原文", "定位", "策略", "来源", "复核原因", "待复核"],
    [[r.req_id, r.mandatory_level, r.category,
      r.description or "", r.source_text or "", _location_of(r),
      r.response_strategy, _source_of(r), r.review_reason or "",
      "是" if r.needs_review else "否"] for r in filtered],
    "需求清单", "export_requirements", project_id=project_id,
)

if view.startswith("📋"):
    # 分页（代替"只看前 200 条"的硬截断）：几百条待复核也能逐页改完
    page_size = st.selectbox("每页条数", [50, 100, 200], index=1, key="req_page_size")
    total_pages = max(1, math.ceil(len(filtered) / page_size))
    page_no = st.selectbox(f"页码（共 {total_pages} 页，合计 {len(filtered)} 条）",
                           list(range(1, total_pages + 1)), key="req_page_no")
    page_start = (page_no - 1) * page_size
    page_items = filtered[page_start:page_start + page_size]
    st.caption(f"当前显示第 {page_start + 1}–{page_start + len(page_items)} 条"
               f"（共 {len(filtered)} 条；导出始终是**全部筛选结果**）")

    rows = [
        {
            "选择": req.needs_review,
            "需求ID": req.req_id,
            "等级": req.mandatory_level,
            "分类": req.category,
            "需求描述": req.description or (req.source_text[:60] if req.source_text else ""),
            "命中词": "、".join((req.mandatory_keywords or [])[:6]),
            "定位": _location_of(req),
            "原文": req.source_text,
            "策略": req.response_strategy,
            "来源": _source_of(req),
            "复核原因": req.review_reason or "",
        }
        for req in page_items
    ]

    edited = st.data_editor(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "选择": st.column_config.CheckboxColumn("需复核", help="勾选表示仍需人工复核"),
            "等级": st.column_config.SelectboxColumn("等级", options=list(LEVELS), required=True),
            "来源": st.column_config.TextColumn("来源", disabled=True,
                                                help="LLM 提取 / 规则兜底 / 提取失败占位"),
            "命中词": st.column_config.TextColumn("命中词", disabled=True,
                                                  help="规则引擎判定时实际命中的关键词"
                                                       "（第一个是决定等级的裁决词）"),
            "定位": st.column_config.TextColumn("定位", disabled=True,
                                                help="章节路径 + 页码（来自解析结果）"),
            "复核原因": st.column_config.TextColumn("复核原因", disabled=True),
            "原文": st.column_config.TextColumn("原文", width="large"),
        },
        key=(f"requirement_editor_{only_pending}_{source_filter}_{category_filter}"
             f"_{_sort_key}_{page_no}_{page_size}"),
    )

    if st.button("③ 保存本页复核结果"):
        changed = _save_reviews(pipeline, requirements, edited)
        if changed:
            set_flash(f"已更新 {changed} 条需求点（本页）", "✅")
            st.rerun()
        else:
            st.info("本页没有需要保存的改动")
else:
    shown = filtered[:MAX_CARD_ROWS]
    if len(filtered) > MAX_CARD_ROWS:
        st.caption(f"⚠ 卡片视图仅显示前 {MAX_CARD_ROWS} 条（表格视图可翻页看全部，导出不受限制）。")
    for req in shown:
        badge = "⚠ 占位" if req.is_placeholder else (
            "规则兜底" if req.review_reason == REVIEW_EXTRACT_FALLBACK else "LLM")
        hits = req.mandatory_keywords or []
        with st.container(border=True):
            head, meta = st.columns([3, 2])
            with head:
                st.markdown(f"**{req.req_id}** ｜ `{req.mandatory_level}` ｜ {req.category}")
                st.write(req.description or (req.source_text[:80] if req.source_text else "（无描述）"))
            with meta:
                st.caption(f"位置：{_location_of(req)}")
                st.caption(f"策略：{req.response_strategy} ｜ 来源：{badge}")
                if req.needs_review:
                    st.caption(f"🔴 待复核（{req.review_reason or '未注明原因'}）")
            if hits:                           # FR-041：命中词标签（裁决词排第一）
                st.markdown(
                    "命中：" + " ".join(f":red-background[{kw}]" for kw in hits[:8])
                    + (f"　`裁决词：{hits[0]}`" if hits else "")
                )
            with st.expander("查看原文（命中词已高亮）"):
                st.markdown(_highlight(req.source_text or "（无原文）", hits))

            # 逐条操作（卡片视图也要能干活，不能只是"看"）
            a1, a2, a3 = st.columns([1, 1, 3])
            with a1:
                new_level = st.selectbox(
                    "改等级", list(LEVELS),
                    index=list(LEVELS).index(req.mandatory_level)
                    if req.mandatory_level in LEVELS else 0,
                    key=f"card_level_{req.req_id}", label_visibility="collapsed")
            with a2:
                if st.button("✔ 确认该条", key=f"card_ok_{req.req_id}"):
                    pipeline.review_requirement(req.req_id, new_level)
                    set_flash(f"已确认 {req.req_id}（等级 {new_level}）", "✔")
                    st.rerun()
            with a3:
                if req.needs_review:
                    st.caption("🔴 尚未确认：确认后即解除硬门禁阻断。")

    st.caption("提示：卡片视图适合逐条核对原文与定位；需要成批改等级请切回 **表格** 视图"
               "（支持翻页与批量确认）。")
