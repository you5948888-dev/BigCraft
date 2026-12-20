"""页面 4：知识库管理（概览 / 上传与分块预览 / 目录导入 / 内容浏览与删除 / 检索测试 / 重置）。"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge.freshness import DEFAULT_WARN_DAYS, scan_freshness  # noqa: E402
from src.knowledge.knowledge_manager import KB_NAMES  # noqa: E402
from web.common import (  # noqa: E402
    get_pipeline,
    is_running,
    render_sidebar,
    start_task,
    watch_task,
)

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads" / "kb"
SUPPORTED_TYPES = ["json", "txt", "md", "pdf", "doc", "docx"]

#: 文档类型标签的通用候选（与 kb 目录中的预置文件 stem 合并后供选择）
DOC_TYPE_PRESETS: dict[str, list[str]] = {
    "company": ["qualifications", "cases", "tech_stack", "personnel"],
    "project": ["historical_bid", "cases", "won", "lost"],
    "industry": ["standard", "regulation", "policy"],
    "template": ["outline", "section_template", "default_outline"],
    "material": ["architecture", "diagram", "terminology"],
    "rule": ["compliance_rules", "scoring_rules", "taboo_words"],
}

_CUSTOM_OPTION = "自定义…"
_EMPTY_OPTION = "（留空 = 使用知识库 ID）"


def doc_type_options(kb_id: str) -> list[str]:
    """该知识库的文档类型标签候选：预置文件 stem ∪ 通用候选。"""
    discovered: set[str] = set(DOC_TYPE_PRESETS.get(kb_id, []))
    kb_dir = PROJECT_ROOT / "knowledge_base" / kb_id
    if kb_dir.is_dir():
        discovered |= {
            p.stem for p in kb_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".")
        }
    return [_EMPTY_OPTION, *sorted(discovered), _CUSTOM_OPTION]

st.set_page_config(page_title="知识库管理", page_icon="📚", layout="wide")
render_sidebar()

st.title("📚 知识库管理")
st.caption("6 个独立知识库：企业 / 项目案例 / 行业 / 模板 / 素材 / 规则")

pipeline = get_pipeline()
km = pipeline.knowledge
db = pipeline.db


# --------------------------------------------------------------------------- #
# 后台任务（2026-09-15）：解析预览 / 确认入库 / 目录导入均可能耗时数分钟，
# 一律后台执行——切换页面不中断，侧边栏可看全局状态。
# --------------------------------------------------------------------------- #
def _on_preview_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["kb_preview"] = task["result"]


def _on_ingest_done(task: dict) -> None:
    if task.get("status") == "done":
        result = task["result"]
        st.session_state["kb_flash"] = (
            f"已入库 {result['count']} 条到 {KB_NAMES.get(result['kb_id'], result['kb_id'])}")
        st.session_state.pop("kb_preview", None)


def _on_dir_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["kb_flash"] = f"已从目录导入 {task['result']} 条"


def _on_reset_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["kb_flash"] = f"知识库 {KB_NAMES.get(task['result'], '')} 已重置"


for _task in (watch_task("kb_preview", on_finished=_on_preview_done),
              watch_task("kb_ingest", on_finished=_on_ingest_done),
              watch_task("kb_import_dir", on_finished=_on_dir_done),
              watch_task("kb_reset", on_finished=_on_reset_done)):
    if _task and _task.get("status") == "error":
        st.error(f"{_task.get('label')}失败：{_task.get('error')}")

_flash = st.session_state.pop("kb_flash", None)
if _flash:
    st.success(_flash)

tab_overview, tab_upload, tab_dir, tab_browse, tab_search, tab_danger = st.tabs(
    ["📊 概览", "⬆️ 上传与分块预览", "📁 目录导入", "📂 内容浏览与删除", "🔍 检索测试", "⚙️ 重置"]
)

# ═══════════════════════════════════════════════════════════════════════════ #
# ① 概览
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_overview:
    try:
        stats = km.list_knowledge_bases()
        st.dataframe(
            [{"知识库": s["name"], "ID": s["kb_id"], "条目数": s["count"]} for s in stats],
            width="stretch", hide_index=True,
        )
        indexed = db.list_kb_documents()
        st.caption(f"索引表记录：{len(indexed)} 条来源文件")
        if indexed:
            st.dataframe(
                [{"知识库": r["kb_id"], "来源文件": r["source_file"],
                  "格式": r["file_format"], "分块数": r["chunk_count"],
                  "导入时间": r["ingested_at"]} for r in indexed],
                width="stretch", hide_index=True,
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"读取知识库失败：{exc}")

    # ---------------------- 内容时效告警（FR-043 / C21） ------------------ #
    st.divider()
    st.markdown("##### ⏰ 内容时效（借鉴 Loopio/AutogenAI“内容新鲜度”）")
    st.caption("扫描知识库 JSON 数据源中标注了 `valid_until` 的条目"
               "（资质证书/案例授权等）——**用过期资质投标 = 废标风险**。")
    try:
        freshness = scan_freshness()
    except Exception as exc:  # noqa: BLE001
        freshness = None
        st.caption(f"时效扫描不可用：{exc}")
    if freshness is not None:
        f1, f2, f3 = st.columns(3)
        f1.metric("已过期", len(freshness.expired),
                  delta="必须处理" if freshness.expired else "无",
                  delta_color="inverse" if freshness.expired else "normal")
        f2.metric(f"临期（≤{DEFAULT_WARN_DAYS} 天）", len(freshness.expiring_soon))
        f3.metric("状态正常", freshness.ok_count)
        if freshness.expired:
            st.error("以下条目**已过期**，禁止用于任何投标响应，请立即替换：")
            st.dataframe([i.to_dict() for i in freshness.expired],
                         width="stretch", hide_index=True)
        if freshness.expiring_soon:
            st.warning("以下条目即将过期，请安排换证/更新后重新入库：")
            st.dataframe([i.to_dict() for i in freshness.expiring_soon],
                         width="stretch", hide_index=True)
        if not freshness.expired and not freshness.expiring_soon and freshness.dated_items:
            st.success("所有标注有效期的条目均在有效范围内。")
        st.caption("说明：当前扫描**入库源 JSON 文件**中结构化的 `valid_until` 字段；"
                   "通过本页上传的非结构化文档（PDF/Word）暂不参与时效检查。"
                   "替换/更新条目后请重新入库（预览 → 确认入库）。")

# ═══════════════════════════════════════════════════════════════════════════ #
# ② 上传与分块预览（解析→预览→确认入库，预览不写库）
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_upload:
    st.caption("先解析成**分块**并预览效果，确认无误再入库——预览阶段不写入向量库与索引表。")

    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        kb_up = st.selectbox("目标知识库", list(KB_NAMES.keys()),
                             format_func=lambda k: KB_NAMES[k], key="up_kb")
    with c2:
        upload = st.file_uploader("选择文件", type=SUPPORTED_TYPES, key="up_file")
    with c3:
        tag_options = doc_type_options(kb_up)
        tag_choice = st.selectbox(
            "文档类型标签（可选）", tag_options, key="up_doc_type_tag",
            help="用于检索时按类型过滤；候选来自该库的预置数据，也可自定义",
        )

    doc_type_in = ""
    if tag_choice == _CUSTOM_OPTION:
        doc_type_in = st.text_input("自定义标签", value="", key="up_doc_type_custom",
                                    placeholder="如：资质证书 / 历史标书 / 安全标准")
    elif tag_choice != _EMPTY_OPTION:
        doc_type_in = tag_choice

    st.caption(f"本次将使用的文档类型标签：`{doc_type_in or kb_up}`"
               f"（留空时回退为知识库 ID）")

    if st.button("① 解析并预览分块", type="primary",
                 disabled=is_running("kb_preview")):
        if not upload:
            st.warning("请先上传文件（JSON / TXT / MD / PDF / Word）。")
        else:
            # 文件落盘在主线程（上传句柄仅主线程有效），解析转后台
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            saved = UPLOAD_DIR / upload.name
            saved.write_bytes(upload.getbuffer())

            def _preview_worker(emit, kb_id=kb_up, path=saved, doc_type=doc_type_in):
                emit("解析分块", 0, 0)
                data = pipeline.ingestor.preview_file(kb_id, path, doc_type)
                return {"kb_id": kb_id, "path": str(path),
                        "doc_type": doc_type, "data": data}

            start_task("kb_preview", "解析并预览分块", _preview_worker)
            st.rerun()

    preview = st.session_state.get("kb_preview")
    if preview:
        data = preview["data"]
        st.divider()
        st.subheader("分块预览")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("分块数", data["chunk_count"])
        m2.metric("总字符", data["total_chars"])
        m3.metric("平均长度", data["avg_chars"])
        m4.metric("内容块", data.get("blocks") or "—")
        st.caption(f"来源文件：`{data['source_file']}`（{data['file_format']}）"
                   f" → 目标知识库：**{KB_NAMES.get(preview['kb_id'], preview['kb_id'])}**")

        if not data["chunks"]:
            st.warning("未解析出任何分块——请检查文件内容是否为空。")
        else:
            st.dataframe(
                [{"序号": c["序号"], "字符数": c["字符数"], "章节路径": c["章节路径"],
                  "页码": c["页码"], "内容预览": c["内容预览"]}
                 for c in data["chunks"]],
                width="stretch", hide_index=True,
            )
            idx = st.selectbox("查看完整分块内容",
                               [c["序号"] for c in data["chunks"]],
                               format_func=lambda i: f"第 {i} 块", key="kb_preview_idx")
            chunk = data["chunks"][idx - 1]
            with st.expander(f"第 {chunk['序号']} 块全文（{chunk['字符数']} 字）", expanded=True):
                st.text(chunk["内容预览"])
                st.caption(f"ID：{chunk['ID']}")

            b1, b2 = st.columns([1, 4])
            with b1:
                if st.button("② 确认入库", type="primary",
                             disabled=is_running("kb_ingest")):
                    def _ingest_worker(emit, item=dict(preview)):
                        emit("写入向量库", 0, 0)
                        count = pipeline.ingestor.ingest_file(
                            item["kb_id"], item["path"], item["doc_type"])
                        return {"count": count, "kb_id": item["kb_id"]}

                    start_task("kb_ingest", "写入向量库", _ingest_worker)
                    st.rerun()
            with b2:
                if st.button("放弃本次预览"):
                    st.session_state.pop("kb_preview", None)
                    st.rerun()

# ═══════════════════════════════════════════════════════════════════════════ #
# ③ 目录批量导入
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_dir:
    kb_id = st.selectbox("目标知识库", list(KB_NAMES.keys()),
                         format_func=lambda k: KB_NAMES[k], key="dir_kb")
    directory = st.text_input("目录路径（相对项目根目录）", value=f"knowledge_base/{kb_id}",
                              key="dir_path")
    if st.button("开始导入目录", disabled=is_running("kb_import_dir")):
        target = PROJECT_ROOT / directory
        if not directory.strip():
            st.warning("请先填写目录路径。")
        elif not target.is_dir():
            st.warning(f"目录不存在：`{directory}`——请确认路径后重试。")
        else:
            def _dir_worker(emit, kb=kb_id, path=target):
                emit("批量导入", 0, 0)
                return pipeline.ingestor.ingest_directory(kb, path)

            start_task("kb_import_dir", "批量导入目录", _dir_worker)
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════ #
# ④ 内容浏览与删除（按来源文件）
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_browse:
    kb_view = st.selectbox("选择知识库", list(KB_NAMES.keys()),
                           format_func=lambda k: KB_NAMES[k], key="view_kb")
    try:
        rows = db.list_kb_documents(kb_view)
        if not rows:
            st.info("该知识库暂无索引记录（可用上方「上传与分块预览」或「目录导入」添加）。")
        else:
            st.dataframe(
                [{"来源文件": r["source_file"], "格式": r["file_format"],
                  "类型": r["doc_type"], "分块数": r["chunk_count"],
                  "导入时间": r["ingested_at"]} for r in rows],
                width="stretch", hide_index=True,
            )
            target_file = st.selectbox("选择要删除的来源文件",
                                       [r["source_file"] for r in rows], key="del_file")
            st.caption("删除会同时移除该来源在向量库中的全部分块与索引记录，不可恢复。")
            confirm = st.text_input(f"输入 {target_file} 以确认删除", key="del_confirm")
            if st.button("删除该来源", disabled=confirm != target_file):
                removed = km.delete_by_source(kb_view, target_file)
                db.delete_kb_document(kb_view, target_file)
                st.success(f"已删除 {target_file}：向量 {removed} 条 + 索引记录")
                st.rerun()
    except Exception as exc:  # noqa: BLE001
        st.error(f"读取失败：{exc}")

# ═══════════════════════════════════════════════════════════════════════════ #
# ⑤ 检索测试
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_search:
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        query = st.text_input("查询内容", value="安全 等保 加密", key="search_q")
    with col2:
        top_k = st.number_input("返回条数", min_value=1, max_value=20, value=5)
    with col3:
        kb_scope = st.selectbox("范围", ["智能选库", *list(KB_NAMES.keys())],
                                format_func=lambda k: "智能选库" if k == "智能选库" else KB_NAMES[k],
                                key="search_scope")

    if st.button("执行检索"):
        if not query.strip():
            st.warning("请先输入查询内容。")
        else:
            try:
                if kb_scope == "智能选库":
                    chunks = km.smart_search(query, top_k=int(top_k))
                else:
                    chunks = km.search(kb_scope, query, top_k=int(top_k))
                if not chunks:
                    st.info("未检索到内容（知识库可能为空）。")
                else:
                    st.dataframe(
                        [{"知识库": KB_NAMES.get(c.kb_id, c.kb_id), "相似度": c.score,
                          "来源": c.metadata.get("source_file", ""),
                          "内容": (c.content or "")[:120]}
                         for c in chunks],
                        width="stretch", hide_index=True,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"检索失败：{exc}")

# ═══════════════════════════════════════════════════════════════════════════ #
# ⑥ 危险操作
# ═══════════════════════════════════════════════════════════════════════════ #
with tab_danger:
    st.warning("重置将清空该知识库的全部向量数据，且不可恢复。")
    kb_reset = st.selectbox("选择要重置的知识库", list(KB_NAMES.keys()),
                            format_func=lambda k: KB_NAMES[k], key="reset_kb")
    confirm = st.text_input(f"输入 {kb_reset} 以确认", key="reset_confirm")
    if st.button("执行重置", disabled=confirm != kb_reset or is_running("kb_reset")):
        def _reset_worker(emit, kb=kb_reset):
            emit("清空向量数据", 0, 0)
            km.reset(kb)
            return kb

        start_task("kb_reset", "重置知识库", _reset_worker)
        st.rerun()
