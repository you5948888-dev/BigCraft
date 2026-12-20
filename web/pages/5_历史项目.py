"""页面 5：历史项目（列表 / 详情 / 生成结果 / 章节 / 时间线 / 删除）。

2026-09-17（本次改造）：
- **删除项目搬到明处且做扎实**：原实现埋在页尾折叠框里，且只删部分表、不删产物文件；
  现在提供「影响面预览 → 可选是否删文件 → 二次确认（勾选 + 输入项目 ID）→ 如实回显删了什么」，
  并由后端 `pipeline.delete_project` 在**单事务**内级联清理（含 `bid_sections`），
  **操作日志保留**（审计留痕）。
- **列表可用性**：搜索（名称/ID/招标人）、状态筛选、排序（创建时间/最近活动/名称/需求数）、
  点击行即切换当前项目、导出清单。
- **生成结果总览**：每个文档最新版本的状态/字数/章节数/人工修改数/失败章节数，
  支持下载、重新导出、**失败文档一键重试**（生成是重点，这里直接可操作）。
- **测试残留清理**：一键列出"空壳/测试项目"并批量删除（需输入 CLEAN 确认）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web.common import (  # noqa: E402
    SESSION_PROJECT_KEY,
    SECTION_STATUS_LABELS,
    STATUS_LABELS,
    TASK_STATUS_LABELS,
    actionable_error,
    danger_confirm,
    empty_state,
    export_button,
    export_workbook_button,
    get_pipeline,
    human_bytes,
    is_running,
    render_sidebar,
    section_attention_rows,
    sections_to_rows,
    set_flash,
    set_project,
    show_flash,
    start_task,
    status_label,
    watch_task,
)

#: 操作类型 → 中文名与图标（操作时间线用；未登记的 action 原样显示）
ACTION_LABELS = {
    "parse": "📥 解析招标文件",
    "extract": "🧠 需求提取与分析",
    "generate": "📝 方案生成",
    "check": "✅ 合规检查",
    "review": "👤 人工复核需求",
    "edit_section": "✍️ 章节人工修改",
    "regenerate_section": "🔁 单章重新生成",
    "reexport": "📄 重新导出 Word",
    "assemble": "📚 合并分册标书",
    "package": "📦 打包产物",
    "edit_outline": "📐 编辑章节大纲",
    "reset_outline": "↩ 恢复默认大纲",
    "scoring_coverage": "🎯 评分点覆盖校验",
    "ingest": "📚 知识库入库",
    "delete": "🗑 删除项目",
}

#: 生成中/分析中（"进行中"口径）
RUNNING_STATUSES = ("parsing", "analyzing", "generating")

st.set_page_config(page_title="历史项目", page_icon="📊", layout="wide")
render_sidebar()
show_flash()

st.title("📊 历史项目")
st.caption("查看历史项目、生成结果与全部操作留痕；删除项目在此处（不可恢复，请谨慎操作）")


def _on_regen_done(task: dict) -> None:
    """重新生成结束（后台执行，可自由切页）。"""
    if task.get("status") == "done":
        st.session_state["hist_regen_result"] = task["result"]


@st.dialog("⚠️ 删除项目（不可恢复）")
def _delete_dialog(project_id: str, project_name: str, overview: dict) -> None:
    """删除确认弹窗：先看清影响面，再两关确认。"""
    st.markdown(f"**{project_name}**　`{project_id}`")
    usage = overview.get("usage") or {}
    data_rows = [[table, count] for table, count in usage.items() if count]
    if data_rows:
        st.dataframe([{"数据表": t, "记录数": c} for t, c in data_rows],
                     width="stretch", hide_index=True)
    st.caption(f"产物文件：**{overview.get('artifact_files', 0)}** 个，"
               f"占用 **{human_bytes(overview.get('artifact_bytes', 0))}**"
               f"（`{overview.get('artifact_dir', '')}`）")
    remove_files = st.checkbox("同时删除产物文件（docx/xlsx）", value=True,
                               help="不勾选则只删数据库记录，文件留在磁盘上供人工留档")
    st.warning("删除后**无法恢复**；操作日志会保留（审计留痕）。")

    if danger_confirm(project_id, key=f"del_{project_id}"):
        if st.button("🗑 确认永久删除", type="primary", key=f"del_btn_{project_id}"):
            result = get_pipeline().delete_project(project_id, remove_files=remove_files)
            total = sum(int(v) for v in (result.get("counts") or {}).values())
            set_flash(f"已删除项目 {project_id}（数据库 {total} 行，"
                      f"文件 {result.get('files_removed', 0)} 个）", "🗑")
            st.session_state.pop("hist_selected", None)
            if st.session_state.get(SESSION_PROJECT_KEY) == project_id:
                st.session_state.pop(SESSION_PROJECT_KEY, None)
            st.rerun()


pipeline = get_pipeline()
db = pipeline.db

projects = db.list_projects()
if not projects:
    empty_state(
        "暂无历史项目",
        "每个招标文件解析后都会创建一个项目，这里可以回看它的需求、生成产物、"
        "检查记录与全部操作留痕。请先到「① 招标解析」上传一份招标文件。",
        page="parse", label="→ 去「① 招标解析」创建项目",
    )
    st.stop()

# --------------------------------------------------------------------------- #
# ① 项目列表：搜索 / 筛选 / 排序 / 统计 / 导出 / 点选
# --------------------------------------------------------------------------- #
st.subheader("① 项目列表")

f1, f2, f3 = st.columns([2, 1.4, 1])
keyword = f1.text_input("搜索（项目名称 / 项目ID / 招标人）", key="hist_keyword",
                        placeholder="输入关键词后回车")
status_filter = f2.multiselect(
    "状态筛选", options=list(STATUS_LABELS), format_func=status_label,
    key="hist_status_filter", placeholder="全部状态",
)
sort_by = f3.selectbox("排序", ["最近创建", "最近活动", "项目名称", "需求数"],
                       key="hist_sort")


def _project_activity(project_id: str) -> str:
    row = db.query_one(
        "SELECT created_at FROM operation_logs WHERE project_id = ? "
        "ORDER BY created_at DESC LIMIT 1", (project_id,))
    return (row["created_at"] if row else "") or ""


def _project_req_count(project_id: str) -> int:
    row = db.query_one("SELECT COUNT(*) AS c FROM requirements WHERE project_id = ?",
                       (project_id,))
    return int(row["c"]) if row else 0


records = []
for row in projects:
    records.append({
        "id": row["id"],
        "name": row["name"] or "（未命名）",
        "buyer": row["buyer_name"] or "",
        "status": row["status"] or "created",
        "created_at": row["created_at"] or "",
        "activity": _project_activity(row["id"]),
        "reqs": _project_req_count(row["id"]),
    })

if keyword:
    needle = keyword.strip().lower()
    records = [r for r in records
               if needle in r["name"].lower() or needle in r["id"].lower()
               or needle in r["buyer"].lower()]
if status_filter:
    records = [r for r in records if r["status"] in status_filter]

sort_keys = {
    "最近创建": lambda r: r["created_at"],
    "最近活动": lambda r: r["activity"] or r["created_at"],
    "项目名称": lambda r: r["name"],
    "需求数": lambda r: r["reqs"],
}
records.sort(key=sort_keys[sort_by], reverse=(sort_by != "项目名称"))

running = sum(1 for r in records if r["status"] in RUNNING_STATUSES)
m1, m2, m3, m4 = st.columns(4)
m1.metric("项目数", len(records))
m2.metric("已完成", sum(1 for r in records if r["status"] == "completed"))
m3.metric("进行中", running)
m4.metric("需求点合计", sum(r["reqs"] for r in records))

table_rows = [
    {
        "项目ID": r["id"],
        "项目名称": r["name"],
        "招标人": r["buyer"],
        "状态": status_label(r["status"]),
        "需求数": r["reqs"],
        "最近活动": (r["activity"] or "")[:19] or "—",
        "创建时间": (r["created_at"] or "")[:19],
    }
    for r in records
]

if not table_rows:
    st.info("没有符合当前搜索/筛选条件的项目，请调整条件。")
else:
    st.caption("提示：**点击表格中的某一行**即可切换当前项目（详情在下方）。")
    event = st.dataframe(
        table_rows, width="stretch", hide_index=True, key="hist_table",
        on_select="rerun", selection_mode="single-row",
    )
    picked_rows = list(getattr(getattr(event, "selection", None), "rows", []) or [])
    if picked_rows:
        picked_id = table_rows[picked_rows[0]]["项目ID"]
        if picked_id != st.session_state.get("hist_selected"):
            st.session_state["hist_selected"] = picked_id
            set_project(picked_id)
            st.rerun()

    export_button(
        "⬇ 导出项目清单（xlsx）",
        ["项目ID", "项目名称", "招标人", "状态", "需求数", "最近活动", "创建时间"],
        [[r["项目ID"], r["项目名称"], r["招标人"], r["状态"], r["需求数"],
          r["最近活动"], r["创建时间"]] for r in table_rows],
        "项目清单", "export_project_list",
    )

ids = [r["id"] for r in records]
labels = {r["id"]: f"{r['name']} · {r['id']} · {status_label(r['status'])}" for r in records}
current = st.session_state.get("hist_selected") or st.session_state.get(SESSION_PROJECT_KEY)
if current not in ids:
    current = ids[0] if ids else None
chosen = st.selectbox("或在此直接选择项目", ids, index=ids.index(current) if current in ids else 0,
                      format_func=lambda pid: labels.get(pid, pid), key="hist_select")
if chosen and chosen != st.session_state.get("hist_selected"):
    st.session_state["hist_selected"] = chosen
    set_project(chosen)
    st.rerun()

# --------------------------------------------------------------------------- #
# ② 危险区：批量清理测试残留（列表级操作）
# --------------------------------------------------------------------------- #
with st.expander("🧹 批量清理测试残留项目（删除前请确认）"):
    st.caption("候选口径：**没有需求点、也没有生成任务**的项目（通常是测试或误建）。"
               "删除同样会级联清理数据与产物，且不可恢复。")
    junk = []
    for r in records:
        row = db.query_one(
            "SELECT (SELECT COUNT(*) FROM requirements WHERE project_id = ?) AS reqs, "
            "(SELECT COUNT(*) FROM generation_tasks WHERE project_id = ?) AS tasks",
            (r["id"], r["id"]))
        if row and not row["reqs"] and not row["tasks"]:
            junk.append(r)
    if not junk:
        st.success("没有发现空壳/测试项目。")
    else:
        st.warning(f"发现 **{len(junk)}** 个空壳项目："
                   + "、".join(f"`{r['id']}`" for r in junk[:8])
                   + ("…" if len(junk) > 8 else ""))
        edited = st.data_editor(
            [{"删除": True, "项目ID": r["id"], "项目名称": r["name"],
              "状态": status_label(r["status"])} for r in junk],
            width="stretch", hide_index=True, key="junk_editor",
            column_config={"删除": st.column_config.CheckboxColumn("删除", help="取消勾选可保留")},
        )
        targets = [row["项目ID"] for row in edited if row["删除"]]
        st.caption(f"将删除 **{len(targets)}** 个项目。")
        typed = st.text_input("输入 CLEAN 以确认批量删除", key="junk_confirm")
        if st.button(f"🧹 删除选中的 {len(targets)} 个项目",
                     disabled=not targets or typed.strip() != "CLEAN"):
            removed = 0
            for project_id in targets:
                result = pipeline.delete_project(project_id, remove_files=True)
                removed += 1 if result.get("deleted") else 0
            set_flash(f"已清理 {removed} 个空壳项目", "🧹")
            st.session_state.pop("hist_selected", None)
            st.rerun()

# --------------------------------------------------------------------------- #
# ②c 危险区：批量删除任意项目（多选 → 影响面汇总 → 双重确认）
#     此前批量删除只覆盖"空壳项目"；要删任意一批项目只能逐个开弹窗。
# --------------------------------------------------------------------------- #
with st.expander("🗑 批量删除项目（任意项目 · 双重确认）"):
    st.caption("适用于一次性清理多个项目（不限空壳）。删除会**级联清理数据与产物文件**，"
               "不可恢复；操作日志保留（审计留痕）。建议先点下方「💾 立即备份数据库」。")
    if not records:
        st.caption("暂无项目。")
    else:
        options = {f"{r['name']}（{r['id']}）": r["id"] for r in records}
        picked = st.multiselect("选择要删除的项目", list(options),
                                default=None, key="batch_del_pick")
        targets = [options[p] for p in picked]
        if not targets:
            st.caption("尚未选择项目。")
        else:
            total_files = total_bytes = 0
            for pid in targets:
                ov = pipeline.project_overview(pid)
                total_files += int(ov.get("artifact_files", 0))
                total_bytes += int(ov.get("artifact_bytes", 0))
            st.warning(f"将删除 **{len(targets)}** 个项目，涉及产物文件 **{total_files}** 个"
                       f"（{human_bytes(total_bytes)}）。")
            keep_files = st.checkbox("保留产物文件（只删数据库记录，文件留在磁盘供人工留档）",
                                     key="batch_del_keep_files")
            ok1 = st.checkbox("我确认了解：批量删除不可恢复", key="batch_del_ack")
            typed = st.text_input("输入 DELETE 以确认", key="batch_del_confirm")
            if st.button(f"🗑 批量删除选中的 {len(targets)} 个项目", type="primary",
                         disabled=not (ok1 and typed.strip() == "DELETE")):
                done = failed = 0
                for pid in targets:
                    result = pipeline.delete_project(pid, remove_files=not keep_files)
                    done += 1 if result.get("deleted") else 0
                    failed += 0 if result.get("deleted") else 1
                set_flash("批量删除完成：成功 "
                          + str(done) + " 个" + (f"，失败 {failed} 个" if failed else ""),
                          "🗑")
                st.session_state.pop("hist_selected", None)
                if st.session_state.get(SESSION_PROJECT_KEY) in targets:
                    st.session_state.pop(SESSION_PROJECT_KEY, None)
                st.rerun()

if not chosen:
    st.stop()

# --------------------------------------------------------------------------- #
# ② 运维：磁盘卫生与数据库备份（FR-059，批次 4-2）
#   实测（2026-09-17）：产物目录 75 个里 **65 个是孤立的**（项目已删、目录残留，84 个文件）
#   ——靠人记是记不住的，故做成"自检 + 一键清理"；备份同理（此前全靠手工 Copy-Item）。
# --------------------------------------------------------------------------- #
with st.expander("🧹 磁盘卫生与数据库备份（运维）"):
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**孤立产物目录**")
        orphans = pipeline.output_orphans()
        if not orphans:
            st.success("产物目录无孤立项（每个目录都能对上一个项目）。")
        else:
            files = sum(item["files"] for item in orphans)
            size = sum(item["bytes"] for item in orphans)
            st.warning(f"发现 **{len(orphans)}** 个孤立产物目录"
                       f"（{files} 个文件 / {human_bytes(size)}）——"
                       "这些目录没有对应项目（早期删除不清文件或演示残留），可安全清理。")
            st.dataframe(
                [{"目录": item["name"], "文件数": item["files"],
                  "占用": human_bytes(item["bytes"]),
                  "样例": "、".join(item["samples"])} for item in orphans],
                width="stretch", hide_index=True)
            confirmed = st.checkbox("我确认这些目录不再需要（清理不可恢复）",
                                    key="orphan_confirm")
            if st.button(f"🧹 清理 {len(orphans)} 个孤立目录", disabled=not confirmed,
                         key="orphan_clean_btn"):
                result = pipeline.cleanup_output_orphans()
                set_flash(f"已清理 {result['directories']} 个目录、{result['files']} 个文件"
                          f"（{human_bytes(result['bytes'])}）", "🧹")
                st.rerun()
    with m2:
        backups = pipeline.list_database_backups()
        st.markdown(f"**数据库备份**（当前 {len(backups)} 个）")
        st.caption("用 SQLite 在线备份 API（不用停服务、不受 WAL 影响），默认保留最新 10 个；"
                   "建议在**导入真实资料、批量删除、切换模型**之前先点一次。")
        if st.button("💾 立即备份数据库", key="backup_btn"):
            payload = pipeline.backup_database()
            set_flash(f"已备份：{Path(payload['path']).name}"
                      f"（{human_bytes(payload['bytes'])}）", "💾")
            st.rerun()
        if backups:
            st.dataframe(
                [{"备份文件": item["name"], "大小": human_bytes(item["bytes"]),
                  "时间": item["created_at"]} for item in backups],
                width="stretch", hide_index=True)
        else:
            st.caption("还没有备份。")

    # 5-1b（D72）：章节历史快照的"占用可见 + 手动兜底裁剪"。
    #   此前 purge 只有测试在调（配置 keep 形同虚设，D72 取证发现）——
    #   现在四个写路径已自动裁剪；这里让占用可查、并保留一次手动清理入口。
    st.divider()
    keep = int(pipeline.config.generation.section_history_keep or 0)
    total_versions = pipeline.section_version_count(chosen)
    v1, v2 = st.columns([3, 1])
    with v1:
        st.markdown(f"**章节历史快照**（当前项目共 **{total_versions}** 条）")
        st.caption("人工保存 / 单章重生成 / 整篇重生成 / 回滚都会自动留档，写入后"
                   f"按配置自动裁剪到每章最近 **{keep or '∞'}** 条（0 = 不裁剪）；"
                   "快照是纯文本，占用很小。")
    with v2:
        if st.button("🧹 立即裁剪历史", key="trim_history_btn",
                     help=f"按配置保留每章最近 {keep} 条，清理更早的快照（当前稿不受影响）"):
            removed = pipeline.purge_section_history(chosen)
            set_flash("已裁剪章节历史快照 "
                      + (f"{removed} 条" if removed else "（没有超出保留条数的快照）"), "🧹")
            st.rerun()

selected = chosen
st.divider()

# --------------------------------------------------------------------------- #
# ③ 项目详情
# --------------------------------------------------------------------------- #
project = db.get_project(selected)
overview = pipeline.project_overview(selected)
documents = pipeline.document_status(selected)
sections_total = sum(int(d["sections_count"] or 0) for d in documents)
attention = pipeline.sections_needing_attention(selected)

st.subheader(f"② 项目详情 · {project['name'] if project else selected}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("状态", status_label(project["status"]) if project else "—")
c2.metric("需求点", overview["usage"].get("requirements", 0))
c3.metric("待复核", db.count_pending_reviews(selected))
c4.metric("已生成文档", len(documents))
c5.metric("章节数", sections_total)
st.caption(f"项目ID：`{selected}`　|　招标人：{project['buyer_name'] or '—' if project else '—'}"
           f"　|　产物：{overview['artifact_files']} 个文件 / "
           f"{human_bytes(overview['artifact_bytes'])}")

if attention:
    actionable_error(
        f"有 {len(attention)} 个章节需要人工处理（生成失败或正文偏薄）",
        "到「② 方案生成 → 章节编辑」可**单章重新生成**或手工补写，"
        "改完点「重新导出 Word」即可进入成品。",
        page="generate",
    )

tabs = st.tabs(["📄 生成结果", "✍️ 章节", "✅ 检查记录", "🕒 操作时间线", "🗑 危险操作"])

# ------------------------------ 生成结果 ------------------------------------ #
with tabs[0]:
    if not documents:
        empty_state("该项目还没有生成任何文档",
                    "到「② 方案生成」选择文档类型并生成；完成后这里会出现每个文档的"
                    "状态、字数、章节数与下载入口。",
                    page="generate", label="→ 去「② 方案生成」")
    else:
        doc_rows = [
            {
                "文档": d["name"],
                "编号": d["doc_type"],
                "版本": f"v{d['version']}",
                "状态": TASK_STATUS_LABELS.get(d["status"], d["status"]),
                "字数": d["word_count"],
                "章节数": d["sections_count"],
                "人工修改": d["edited_sections"],
                "失败章节": d["failed_sections"],
                "文件": "✅ 存在" if d["output_exists"] else "❌ 缺失",
                "错误": d["error"][:60],
            }
            for d in documents
        ]
        st.dataframe(doc_rows, width="stretch", hide_index=True)
        export_button(
            "⬇ 导出生成结果清单（xlsx）",
            ["文档", "编号", "版本", "状态", "字数", "章节数", "人工修改", "失败章节", "文件", "错误"],
            [[r["文档"], r["编号"], r["版本"], r["状态"], r["字数"], r["章节数"],
              r["人工修改"], r["失败章节"], r["文件"], r["错误"]] for r in doc_rows],
            "生成结果清单", "export_hist_docs", project_id=selected,
        )

        failed_docs = [d["doc_type"] for d in documents if d["status"] != "completed"]
        d1, d2, d3 = st.columns([1, 1, 2])
        with d1:
            if st.button(f"🔁 重试失败文档（{len(failed_docs)}）",
                         disabled=not failed_docs or is_running("hist_regen")):
                docs = list(failed_docs)
                start_task("hist_regen", f"重试 {len(docs)} 个文档",
                           lambda emit: pipeline.step_generate(selected, docs, progress=emit))
                st.rerun()
        with d2:
            reexport_target = st.selectbox(
                "重新导出（按库中章节）", [d["doc_type"] for d in documents],
                format_func=lambda k: k, key="hist_reexport_doc", label_visibility="collapsed")
        with d3:
            if st.button("📄 按当前章节重新导出该文档"):
                try:
                    path = pipeline.reexport_document(selected, reexport_target)
                    set_flash(f"已重新导出：{Path(path).name}", "📄")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    actionable_error(f"重新导出失败：{exc}",
                                     "确认该文档成功生成过（存在输出路径）后重试。")

        st.markdown("**下载产物**")
        for d in documents:
            path = Path(d["output_file"]) if d["output_file"] else None
            if path and path.exists():
                st.download_button(
                    f"⬇ {d['doc_type']} {d['name']}（v{d['version']}）",
                    data=path.read_bytes(), file_name=path.name,
                    key=f"dl_{selected}_{d['doc_type']}_{d['version']}")

        # 交付形态（FR-053）：合并成一本标书 + 打包；历史项目页也能直接出交付物
        st.divider()
        st.markdown("**交付：分册合并与打包**")
        e1, e2 = st.columns([1, 1])
        with e1:
            include_inner = st.checkbox("并入内部材料", value=False, key="hist_assemble_inner")
            if st.button("📚 合并成一本标书", key="hist_assemble_btn"):
                try:
                    st.session_state["assemble_result"] = pipeline.assemble_bid(
                        selected, include_inner=include_inner)
                    set_flash("已生成分册标书", "📚")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    actionable_error(f"合并失败：{exc}", "确认该项目已有落库章节后重试。")
        with e2:
            if st.button("📦 打包全部产物（zip）", key="hist_package_btn"):
                try:
                    st.session_state["package_path"] = pipeline.package_outputs(selected)
                    set_flash("已打包全部产物", "📦")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    actionable_error(f"打包失败：{exc}", "确认该项目已有产物文件后重试。")
        assembly = st.session_state.get("assemble_result") or {}
        for volume in assembly.get("volumes") or []:
            path = Path(volume["path"])
            if path.exists():
                st.download_button(f"⬇ {volume['name']}（{volume['word_count']:,} 字）",
                                   data=path.read_bytes(), file_name=path.name,
                                   key=f"hist_dl_vol_{volume['name']}")
        package_path = st.session_state.get("package_path")
        if package_path and Path(package_path).exists():
            st.download_button(f"⬇ 下载产物包（{Path(package_path).name}）",
                               data=Path(package_path).read_bytes(),
                               file_name=Path(package_path).name, key="hist_dl_package")

        finished = watch_task("hist_regen", on_finished=_on_regen_done)
        if finished and finished.get("status") == "error":
            actionable_error(
                f"重新生成失败：{finished.get('error')}",
                "若因“存在待复核需求”被拦截，请先到「① 招标解析」完成复核；"
                "单文档失败不影响其他文档。", page="parse")
        regen = st.session_state.get("hist_regen_result")
        if regen:
            set_flash(f"重新生成完成：成功 {len(regen.get('succeeded') or [])}，"
                      f"失败 {len(regen.get('failed') or [])}", "📝")
            st.session_state.pop("hist_regen_result", None)

# --------------------------------------------------------------------------- #
# 投标结果与反馈学习（FR-017 最小闭环 + C31 优质章节回流）
#   说清定位：**标记式/计数式**闭环，不做模型训练——记录结果 → 中标章节回流到
#   项目案例库（带 from_won_bid 标记）→ 检索时加权，让中标的写法更容易被参考到。
# --------------------------------------------------------------------------- #
st.subheader("🏁 投标结果与反馈学习")
st.caption("记录中标/未中标 → **中标项目自动回流优质章节**到项目案例库"
           "（带 `from_won_bid` 标记，检索时按 `knowledge.won_bid_boost` 加权）。")

stats = pipeline.bid_result_stats()
r1, r2, r3, r4 = st.columns(4)
r1.metric("已记录结果", stats["total"])
r2.metric("中标", stats["won"])
r3.metric("未中标", stats["lost"])
r4.metric("中标率", f"{stats['win_rate']}%" if stats["total"] else "—")

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        result_label = st.radio("本次结果", ["中标", "未中标"],
                                key="bid_result_radio", horizontal=True)
    with c2:
        bid_score = st.number_input("得分（可选）", min_value=0.0, max_value=100.0,
                                    value=0.0, step=0.5, key="bid_score")
    with c3:
        bid_feedback = st.text_input(
            "复盘反馈（可选）", key="bid_feedback",
            placeholder="例如：技术分领先 5 分，商务分因业绩数量偏少失分")
    b1, b2 = st.columns([1, 2])
    with b1:
        if st.button("💾 记录投标结果", type="primary", key="save_bid_result"):
            payload = pipeline.record_bid_result(
                selected, "won" if result_label == "中标" else "lost",
                score=bid_score or None, feedback=bid_feedback)
            message = f"已记录：{result_label}"
            if payload["harvested_sections"]:
                message += (f"；**已回流 {payload['harvested_sections']} 条章节**"
                            "到项目案例库（检索加权已生效）")
            set_flash(message, "🏁")
            st.rerun()
    with b2:
        if st.button("♻️ 手动回流优质章节（只回流人工修改过的）", key="harvest_btn"):
            count = pipeline.harvest_won_sections(selected, only_edited=True)
            set_flash(f"已回流 {count} 条人工修改过的章节" if count
                      else "没有人工修改过的章节可回流", "♻️")
            st.rerun()

history = pipeline.bid_result_history(selected)
if history:
    st.dataframe(
        [{"时间": item["recorded_at"], "结果": item["result_label"],
          "得分": item["score"] if item["score"] is not None else "—",
          "反馈": (item["feedback"] or "")[:60]} for item in history],
        width="stretch", hide_index=True)
else:
    st.caption("还没有记录过投标结果。记录中标结果后，本项目章节会自动回流到项目案例库。")

st.divider()

# ------------------------------- 章节 --------------------------------------- #
with tabs[1]:
    saved_docs = pipeline.generated_doc_types(selected)
    if not saved_docs:
        empty_state("还没有已落库的章节",
                    "生成任意文档后，章节正文会存入数据库（可查、可改、可重新导出）。",
                    page="generate", label="→ 去「② 方案生成」")
    else:
        pick = st.selectbox("查看哪个文档的章节", saved_docs, key="hist_sections_doc")
        sections = pipeline.load_document_sections(selected, pick)
        counts: dict[str, int] = {}
        for section in sections:
            key = section.gen_status or "ok"
            counts[key] = counts.get(key, 0) + 1
        st.caption("　".join(
            f"{SECTION_STATUS_LABELS.get(k, k)}：**{v}**" for k, v in counts.items())
            + f"　|　人工修改：**{db.count_edited_sections(selected, pick)}**")
        st.dataframe(sections_to_rows(sections), width="stretch", hide_index=True)
        export_button(
            "⬇ 导出章节清单（xlsx）",
            ["层级", "章节标题", "字数", "状态", "引用数"],
            [[r["层级"], r["章节标题"], r["字数"], r["状态"], r["引用数"]]
             for r in sections_to_rows(sections)],
            f"章节清单_{pick}", "export_hist_sections", project_id=selected,
        )
        attention_docs = [a for a in attention if a["doc_type"] == pick]
        if attention_docs:
            st.warning(f"该文档有 {len(attention_docs)} 个章节需要人工处理：")
            # 6-1c（D74）：同页2——清单每行可**直达**章节编辑位（跨页跳转前先切项目）
            for att_idx, item in enumerate(attention_docs):
                r1, r2 = st.columns([5, 1])
                with r1:
                    st.markdown(f"**{item.get('title', '')}**（{item.get('chars', 0)} 字）"
                                f"　·　{item.get('issue', '')}")
                    if item.get("meta_evidence"):
                        st.caption(f"证据：{item['meta_evidence']}")
                with r2:
                    if st.button("✏ 去修改", key=f"goto_att_{att_idx}"):
                        set_project(selected)
                        st.session_state["edit_doc_type"] = item.get("doc_type")
                        st.session_state["open_section_id"] = item.get("section_id")
                        st.switch_page("pages/2_方案生成.py")
            st.caption("到「② 方案生成 → 章节编辑」可直接**单章重新生成**（不用重跑整篇）。")

# ----------------------------- 检查记录 ------------------------------------- #
with tabs[2]:
    checks = db.query(
        "SELECT * FROM compliance_checks WHERE project_id = ? ORDER BY created_at DESC",
        (selected,))
    if not checks:
        empty_state("该项目暂无合规检查记录",
                    "生成方案后到「③ 合规检查」执行检查，结果会留档在这里。",
                    page="check", label="→ 去「③ 合规检查」")
    else:
        check_rows = [
            {"时间": c["created_at"], "需求总数": c["total_reqs"],
             "完全响应": c["fully_responded"], "部分响应": c["partially"],
             "未响应": c["not_responded"], "响应率(%)": c["response_rate"],
             "关键缺口": len(c["critical_gaps"] or "[]")} for c in checks
        ]
        st.dataframe(check_rows, width="stretch", hide_index=True)
        export_button(
            "⬇ 导出检查记录（xlsx）",
            ["时间", "需求总数", "完全响应", "部分响应", "未响应", "响应率(%)", "关键缺口"],
            [[r["时间"], r["需求总数"], r["完全响应"], r["部分响应"], r["未响应"],
              r["响应率(%)"], r["关键缺口"]] for r in check_rows],
            "检查记录", "export_hist_checks", project_id=selected,
        )

# ---------------------------- 操作时间线 ------------------------------------ #
with tabs[3]:
    st.caption("解析 → 分析 → 生成 → 检查 → 人工修改，全部留痕；"
               "用于复盘“什么时候做了什么、花了多久”，也便于向领导/审计交记录。")
    logs = db.query_operation_logs(selected, limit=200)
    if not logs:
        st.info("该项目暂无操作记录。")
    else:
        for row in logs:
            mark = "✅" if (row["status"] or "success") == "success" else "❌"
            line = f"{mark} **{ACTION_LABELS.get(row['action'], row['action'])}** ｜ {row['created_at']}"
            if row["duration_sec"]:
                line += f" ｜ 耗时 {float(row['duration_sec']):.1f}s"
            st.markdown(line)
            if row["detail"]:
                st.caption(f"　{str(row['detail'])[:300]}")
            if row["error_msg"]:
                st.caption(f"　错误：{row['error_msg']}")
        export_button(
            "⬇ 导出操作日志（xlsx）",
            ["时间", "操作", "状态", "耗时(秒)", "详情", "错误"],
            [[row["created_at"], ACTION_LABELS.get(row["action"], row["action"]),
              row["status"], row["duration_sec"], row["detail"] or "", row["error_msg"] or ""]
             for row in logs],
            "操作日志", "export_operation_logs", project_id=selected,
        )

# ------------------------------ 危险操作 ------------------------------------ #
with tabs[4]:
    st.error("删除项目会**永久移除**该项目的需求、章节、生成任务、检查记录与产物文件，"
             "**无法恢复**（操作日志保留，便于审计）。")
    usage = overview["usage"]
    st.dataframe(
        [{"数据表": table, "记录数": count} for table, count in usage.items()],
        width="stretch", hide_index=True)
    st.caption(f"产物文件：**{overview['artifact_files']}** 个，"
               f"占用 **{human_bytes(overview['artifact_bytes'])}**")

    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("🗑 删除该项目…", type="primary", key="open_delete_dialog"):
            _delete_dialog(selected, project["name"] if project else selected, overview)
    with col_b:
        export_workbook_button(
            "⬇ 导出该项目全部数据（多工作表 xlsx）",
            [
                ("项目信息", ["字段", "值"],
                 [["项目ID", selected], ["项目名称", project["name"] if project else ""],
                  ["状态", status_label(project["status"]) if project else ""],
                  ["招标人", project["buyer_name"] if project else ""],
                  ["创建时间", project["created_at"] if project else ""]]),
                ("生成结果", ["文档", "编号", "版本", "状态", "字数", "章节数", "失败章节"],
                 [[d["name"], d["doc_type"], d["version"], d["status"], d["word_count"],
                   d["sections_count"], d["failed_sections"]] for d in documents]),
                ("需处理章节", ["文档", "章节", "字数", "问题"],
                 [[a["doc_type"], a["title"], a["chars"], a["issue"]] for a in attention]),
                ("操作日志", ["时间", "操作", "状态", "耗时(秒)", "详情"],
                 [[row["created_at"], ACTION_LABELS.get(row["action"], row["action"]),
                   row["status"], row["duration_sec"], row["detail"] or ""]
                  for row in db.query_operation_logs(selected, limit=500)]),
            ],
            "项目全量数据", "export_project_workbook", project_id=selected,
        )
    st.caption(f"目标目录：`{overview['artifact_dir']}`")
