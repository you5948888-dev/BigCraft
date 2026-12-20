"""页面 2：方案生成（多选文档类型 → 生成 → 下载 → 章节级人工修改）。

2026-09-15：生成与自动合规检查改为**后台任务**（``web.common.start_task``）。
此前同步跑在按钮回调里，耗时数分钟的生成过程**一旦切换页面/交互即被终止**；
现在任务在后台线程执行，可自由切页，侧边栏可见全局状态，回到本页看结果。

2026-09-15（FR-034/FR-035）：
- **文档粒度进度**：``step_generate(progress=...)`` 上报"正在生成第几个文档"，
  配合进度条，长任务不再是黑盒（借鉴易标"工作流可见"）；
- **章节级编辑与重新导出**：章节正文已落库（``bid_sections``），
  可直接改一段并重新导出 Word（**不重跑 LLM**，借鉴易标"语义化修改生成结果"）；
  人工修改过的章节会被标记，重生成时不会静默覆盖（原文另存新版本）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import FULL_DOC_TYPES  # noqa: E402
from web.common import (  # noqa: E402
    SECTION_STATUS_LABELS,
    TASK_STATUS_LABELS,
    actionable_error,
    actionable_warning,
    cancel_checker,
    doc_type_options,
    empty_state,
    export_button,
    get_pipeline,
    highlight_hits,
    is_running,
    render_sidebar,
    require_project,
    set_flash,
    show_flash,
    start_task,
    step_bar,
    watch_task,
)

st.set_page_config(page_title="方案生成", page_icon="📝", layout="wide")
render_sidebar()
show_flash()

st.title("📝 方案生成")
st.caption("选择文档类型 → 一键生成（单项失败不影响其他文档）")
step_bar(["招标解析", "需求审核", "方案生成", "合规检查"], "方案生成")

pipeline = get_pipeline()
project_id = require_project()
if not project_id:
    empty_state(
        "还没有选择项目",
        "方案生成需要先解析招标文件并提取需求点。请先到「① 招标解析」上传文件并完成解析。",
        page="parse", label="→ 去「① 招标解析」",
    )
    st.stop()


# ----------------------------- 后台任务定义 -------------------------------- #
def _on_generate_done(task: dict) -> None:
    """生成结束：保存结果；若勾选了自动检查则**接续**启动检查任务。"""
    if task.get("status") != "done":
        return
    st.session_state["gen_result"] = task["result"]
    st.session_state["gen_docs"] = pipeline.last_generated(project_id)
    succeeded = (task["result"] or {}).get("succeeded") or []
    if st.session_state.get("auto_check_pending") and succeeded:
        _start_check_task()


def _start_check_task() -> None:
    def _worker(emit):
        emit("检查响应完整性", 0, 0)
        return pipeline.step_check(project_id, use_llm=True)
    start_task("check", "合规检查", _worker)


def _on_check_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["check_auto_report"] = task["result"]


def _on_probe_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["probe_results"] = task["result"]


def _on_regen_section_done(task: dict) -> None:
    if task.get("status") == "done":
        set_flash("章节已重新生成（点「重新导出 Word」即可进入成品）", "🔁")
    elif task.get("status") == "error":
        st.session_state["regen_section_error"] = task.get("error")


generating = is_running("generate") or is_running("check")

# --------------------------------------------------------------------------- #
# 生成环境与依赖状态（D58：生成依赖外部服务，"配置 ≠ 服务端事实"必须可见）
# --------------------------------------------------------------------------- #
with st.expander("⚙️ 生成环境与依赖状态（模型 / 并发 / 检索）", expanded=False):
    settings = pipeline.generation_settings(project_id)
    s1, s2, s3 = st.columns(3)
    s1.markdown(f"**质量档模型**：`{settings['quality_model']}`")
    s1.caption(f"用于逐章写作（`section_writing`）；端点 `{settings['base_url']}`")
    s2.markdown(f"**快速档模型**：`{settings['fast_model']}`")
    s2.caption(f"网关故障时自动降级到此档（开关：{settings['gateway_fallback_to_fast']}）")
    s3.markdown(f"**并发 / 超时**：`{settings['workers']}` 并发 ｜ "
                f"`{settings['doc_timeout_sec']}s` 单文档看门狗")
    s3.caption(f"档位熔断冷却：{settings['gateway_cooldown_sec']}s"
               + (f"；当前熔断中：{settings['tier_status']}" if settings["tier_status"] else ""))

    last_rag = settings.get("rag_last_degraded")
    # C24/FR-031：知识库无真实资料 + 示例数据是否参与生成（生成前就说清）
    if settings.get("knowledge_is_placeholder"):
        if settings.get("exclude_example_data"):
            st.caption("📚 知识库数据：**当前无真实资料**（企业库为示例数据）→ 生成时**已排除示例数据**，"
                       "因此“引用为空”是**数据原因**而非检索故障。导入真实资料后重新生成即可补齐引用。")
        else:
            actionable_warning(
                "知识库**当前无真实资料**，且配置为**允许示例数据参与生成**",
                "生成的资质/业绩可能来自示例文件（引用会标注“⚠ 示例数据”）。"
                "正式使用前请把 `config.yaml: knowledge.exclude_example_data` 改回 `true`。")
    if last_rag is True:
        actionable_warning("上一次生成时**知识库检索不可用**（已降级，引用为空是服务原因）",
                           "修复 Embedding 端点后对本项目重新生成即可补齐引用。")
    elif last_rag is False:
        st.caption("检索状态：上一次生成成功命中知识库（引用可用）。")

    if st.button("🔍 一键自检模型端点（文本 / 多模态 / 向量）",
                 disabled=is_running("probe"), key="probe_btn"):
        start_task("probe", "模型端点自检",
                   lambda emit: (emit("探测三个端点", 0, 3), pipeline.probe_dependencies())[1])
        st.rerun()
    probe_task = watch_task("probe", on_finished=_on_probe_done)
    if probe_task and probe_task.get("status") == "error":
        actionable_error(f"自检失败：{probe_task.get('error')}",
                         "自检只读探测；若网络受限，可先跳过，用实际生成结果判断。")
    probe_results = st.session_state.get("probe_results")
    if probe_results:
        st.dataframe(
            [{"端点": r["name"], "模型": r["model_name"], "状态": "✅ 可用" if r["ok"] else "❌ 不可用",
              "维度": r.get("dimension") or "—", "说明": r["detail"][:70]}
             for r in probe_results],
            width="stretch", hide_index=True)
        unavailable = [r["name"] for r in probe_results if not r["ok"]]
        if unavailable:
            actionable_warning(f"以下端点当前不可用：{'、'.join(unavailable)}",
                               "向量端点不可用 → 生成无知识库引用（会如实提示）；"
                               "文本端点不可用 → 生成必然失败，请先修好服务。")
        else:
            st.success("三个端点均可用。")

# ----------------------------- 生成前检查 ---------------------------------- #
pending = pipeline.pending_reviews(project_id)
if pending:
    actionable_error(
        f"已阻断生成：存在 {len(pending)} 条待人工复核的需求",
        "硬门禁规则：宁可让专家多审 10 条，不可静默漏 1 条废标要求。"
        "请在需求审核页用「筛选 + 批量确认」处理完，再回来生成。",
        page="parse",
    )
    st.stop()

# --------------------------------------------------------------------------- #
# 章节大纲（FR-050 / D61，批次 3-1）：技术标结构 = 评分结构，必须让人能改
#   大纲按**项目**落库（不污染全局模板）；保存后点生成即按此结构逐章生成。
# --------------------------------------------------------------------------- #
with st.expander("📐 章节大纲（可编辑：技术标结构 = 评分结构）", expanded=False):
    outline_source = pipeline.outline_source(project_id)
    st.caption(
        "当前来源：" + ("**项目自定义**（生成将严格按此结构）"
                        if outline_source == "custom" else "**默认模板**（未自定义，编辑保存后生效）")
        + "　｜　规则：**只有末级章节会生成正文**（有子章节的父节点只作层级标题）")
    outline_items = pipeline.load_outline(project_id)
    edited_outline = st.data_editor(
        [{"层级": int(item.get("level") or 1), "章节标题": item.get("title") or ""}
         for item in outline_items],
        width="stretch", hide_index=True, num_rows="dynamic", key="outline_editor",
        column_config={
            "层级": st.column_config.SelectboxColumn(
                "层级", options=[1, 2, 3], required=True,
                help="1=一级章节；2=二级；3=三级（末级才会写正文）"),
            "章节标题": st.column_config.TextColumn(
                "章节标题", required=True, width="large",
                help="清空标题即删除该章节；新增行请同时填层级与标题"),
        },
    )
    ob1, ob2, ob3 = st.columns([1, 1, 3])
    with ob1:
        if st.button("💾 保存大纲", type="primary", key="save_outline_btn"):
            try:
                count = pipeline.save_outline(project_id, [dict(row) for row in edited_outline])
                set_flash(f"大纲已保存（{count} 个章节）——重新生成即按此结构", "📐")
                st.rerun()
            except ValueError as exc:
                actionable_error(f"大纲无法保存：{exc}", "至少保留一个带标题的章节。")
    with ob2:
        if st.button("↩ 恢复默认大纲", key="reset_outline_btn"):
            if pipeline.reset_outline(project_id):
                set_flash("已恢复默认大纲", "↩")
                st.rerun()
            st.info("当前就是默认大纲，无需恢复")
    with ob3:
        st.caption("建议：把评分标准里的高分项直接写成一级章节标题——"
                   "检查页的「🎯 评分点覆盖」会按这个结构核对覆盖率。")

# --------------------------------------------------------------------------- #
# 暗标模式（FR-057，批次 4-1）：生成前置开关
#   放在"生成按钮"之前——暗标是**招标要求**，忘了切就要整本返工。
# --------------------------------------------------------------------------- #
blind = pipeline.blind_summary(project_id)
bt1, bt2 = st.columns([1, 3])
with bt1:
    blind_on = st.toggle("🕶 暗标模式", value=blind["enabled"], key="blind_toggle",
                         help="开启后：生成时不注入公司资料；正文受“不得出现公司名/人名/标识”约束；"
                              "导出时自动清空文档属性（作者/公司等），并做一次暗标自查反向验收")
    if blind_on != blind["enabled"]:
        pipeline.set_blind_mode(project_id, blind_on)
        st.rerun()
with bt2:
    if blind_on:
        names_hint = ("　｜　已配置公司名：" + "、".join(blind["company_names"])
                      + "（自查会比对正文与文档属性）"
                      if blind["names_configured"] else
                      "　｜　⚠ 未配置 `blinding.company_names` → 自查**无法比对公司名**，"
                      "请填好后重跑")
        st.caption(f"暗标已开启：正文不得出现投标人身份信息；"
                   f"不受约束的文档：{'、'.join(blind['exclude_names']) or '（无）'}（需署名的文档）。"
                   + names_hint)
    else:
        st.caption("暗标未开启：按常规生成（注入公司资质/案例）。"
                   "若本标要求暗标，请先打开左侧开关再生成——生成后再切需重生成正文。")

options = doc_type_options()
default = [k for k in FULL_DOC_TYPES if k in options][:1]

selected = st.multiselect(
    "文档类型（默认仅技术方案；可多选或全选）",
    options=list(options.keys()),
    default=default,
    format_func=lambda k: f"{k} {options[k]}",
)

col1, col2 = st.columns([1, 3])
auto_check = st.checkbox("生成完成后自动执行合规检查", value=True,
                         help="生成结束立即用双重策略检查响应完整性，无需再到「3 合规检查」页")

with col1:
    if st.button("① 生成选中文档", type="primary",
                 disabled=not selected or generating):
        st.session_state["auto_check_pending"] = auto_check
        st.session_state.pop("check_auto_report", None)
        docs = list(selected)
        start_task("generate", f"生成 {len(docs)} 种文档",
                   lambda emit: pipeline.step_generate(
                       project_id, docs, progress=emit,
                       cancel_check=cancel_checker("generate")))
        st.rerun()
with col2:
    if st.button("② 一键生成全部 16 种", disabled=generating):
        st.session_state["auto_check_pending"] = auto_check
        st.session_state.pop("check_auto_report", None)
        start_task("generate", "生成全部 16 种文档",
                   lambda emit: pipeline.step_generate(
                       project_id, list(FULL_DOC_TYPES), progress=emit,
                       cancel_check=cancel_checker("generate")))
        st.rerun()

# ----------------------------- 任务监视 ------------------------------------ #
for task in (watch_task("generate", on_finished=_on_generate_done),
             watch_task("check", on_finished=_on_check_done)):
    if task and task.get("status") == "error":
        error_text = str(task.get("error") or "")
        if "gateway" in error_text or "504" in error_text or "timeout" in error_text:
            actionable_error(
                f"{task.get('label')}失败：{error_text}",
                "模型服务网关过载/超时。系统已自动用 fast 档降级生成失败章节"
                "（FR-042）；若仍失败，请**等待几分钟**让服务恢复，再单独重试"
                "失败的文档（其他文档不受影响）。",
            )
        else:
            actionable_error(
                f"{task.get('label')}失败：{error_text}",
                "单文档失败不影响其他文档；可先下载已成功的文档，"
                "再单独重试失败的文档（或到「⑤ 历史项目」重新生成）。",
            )

# ----------------------------- 生成结果 ------------------------------------ #
result = st.session_state.get("gen_result")
if result:
    st.divider()
    st.subheader("生成结果")
    succeeded = result.get("succeeded") or []
    failed = result.get("failed") or []

    c1, c2, c3 = st.columns(3)
    c1.metric("成功", len(succeeded))
    c2.metric("失败", len(failed))
    docs = st.session_state.get("gen_docs") or {}
    total_words = sum(int(getattr(d, "word_count", 0) or 0) for d in docs.values())
    c3.metric("合计字数", total_words or "—")

    # FR-055：本次生成的 token 与（可选）费用——生成成本不再是黑盒
    usage = result.get("usage") or {}
    if usage.get("total_tokens"):
        cost = usage.get("cost_estimate")
        st.caption(
            f"本次生成消耗：**{usage['total_tokens']:,}** token"
            f"（输入 {usage.get('input_tokens', 0):,} / 输出 {usage.get('output_tokens', 0):,}，"
            f"调用 {usage.get('calls', 0)} 次）"
            + (f"　｜　估算费用 **¥{cost}**" if cost is not None
               else "　｜　估算费用：**未配置单价**（在 `config.yaml: llm.pricing` 填好即自动估算）")
        )
    if result.get("cancelled"):
        actionable_warning("本次生成被**用户中止**",
                           "已完成的文档与章节均已保留；未完成的文档可在上方"
                           "「🔁 重试失败的 N 个文档」中单独重跑。")

    if result.get("rag_degraded"):
        actionable_warning(
            "本次生成时**知识库检索失败**（Embedding/网关服务异常，已重试仍失败）",
            "生成的文档**没有知识库引用**（溯源面板为空是服务原因，不是内容原因）。"
            "请等知识库/模型服务恢复后，对本文档**重新生成**即可补齐引用。",
        )
    if result.get("example_excluded"):
        st.caption(
            f"📚 其中 **{result['example_excluded']}** 条命中的知识库条目来自**示例数据**，"
            "已按 `knowledge.exclude_example_data` **排除**（知识库当前无真实资料）——"
            "引用为空是**数据原因**，不是检索故障。")

    rows = [
        {
            "文档": options.get(doc_type, doc_type),
            "编号": doc_type,
            "状态": "✅ 成功" if doc_type in succeeded else "❌ 失败",
            "字数": getattr(docs.get(doc_type), "word_count", "") if docs.get(doc_type) else "",
            "章节数": getattr(docs.get(doc_type), "sections_count", "") if docs.get(doc_type) else "",
            "输出": (detail or {}).get("output") or "",
            "错误": (detail or {}).get("error") or "",
        }
        for doc_type, detail in (result.get("results") or {}).items()
    ]
    st.dataframe(rows, width="stretch", hide_index=True)
    export_button(
        "⬇ 导出生成结果清单（xlsx）",
        ["文档", "编号", "状态", "字数", "章节数", "输出文件", "错误"],
        [[r["文档"], r["编号"], r["状态"], r["字数"], r["章节数"], r["输出"], r["错误"]]
         for r in rows],
        "生成结果", "export_generated", project_id=project_id,
    )

    # ------------------- 失败文档重试 + 需处理章节（D58） ------------------- #
    if failed:
        fc1, fc2 = st.columns([1, 3])
        with fc1:
            if st.button(f"🔁 重试失败的 {len(failed)} 个文档", disabled=generating,
                         key="retry_failed_docs"):
                retry_docs = list(failed)
                st.session_state["auto_check_pending"] = False
                start_task("generate", f"重试 {len(retry_docs)} 个文档",
                           lambda emit: pipeline.step_generate(
                               project_id, retry_docs, progress=emit,
                               cancel_check=cancel_checker("generate")))
                st.rerun()
        with fc2:
            st.caption("失败隔离：只重跑失败的文档，已成功的产物不受影响。")

    attention = pipeline.sections_needing_attention(project_id)
    if attention:
        actionable_warning(
            f"有 {len(attention)} 个章节需要人工处理（生成失败或正文偏薄）",
            "在页面下方「章节编辑」可**单章重新生成**（不重跑整篇）或手工补写，"
            "改完点「重新导出 Word」即进入成品。")
        with st.expander(f"查看需处理章节清单（{len(attention)}）", expanded=False):
            # 6-1c（D74）：清单要能**一键定位**——此前是纯表格（看得到、够不着），
            # 用户还得在下方几十个章节折叠面板里自己找。
            for att_idx, item in enumerate(attention):
                att_row1, att_row2 = st.columns([5, 1])
                with att_row1:
                    st.markdown(
                        f"**{item.get('doc_type', '')} {item.get('title', '')}**"
                        f"（{item.get('chars', 0)} 字）　·　{item.get('issue', '')}")
                    if item.get("meta_evidence"):
                        st.caption(f"证据：{item['meta_evidence']}")
                with att_row2:
                    if st.button("✏ 定位到该章", key=f"goto_att_{att_idx}"):
                        if item.get("doc_type") in pipeline.generated_doc_types(project_id):
                            st.session_state["edit_doc_type"] = item["doc_type"]
                        st.session_state["open_section_id"] = item.get("section_id")
                        st.rerun()

    # --------------------------- 在线预览 ---------------------------------- #
    viewable = [dt for dt in succeeded
                if docs.get(dt) is not None and docs[dt].content.strip()]
    if viewable:
        st.subheader("在线预览")
        st.caption("生成内容直接在页面查看；正式排版以下载的 Word/Excel 为准。")
        tabs = st.tabs([f"{options.get(dt, dt)}" for dt in viewable])
        for tab, dt in zip(tabs, viewable):
            with tab:
                doc = docs[dt]
                st.caption(f"输出文件：`{doc.output_path}` · 约 {doc.word_count} 字 · "
                           f"{doc.sections_count} 个章节")
                for section in doc.sections:
                    if section.title:
                        st.markdown(f"**{section.title}**")
                    body = (section.content or "").strip()
                    if body:
                        st.markdown(body)
                    else:
                        st.caption("（本章节无正文）")

    # ----------------------------- 下载 ------------------------------------ #
    st.subheader("下载")
    for doc_type in succeeded:
        output = (result["results"][doc_type] or {}).get("output")
        path = Path(output) if output else None
        if path and path.exists():
            st.download_button(
                f"下载 {options.get(doc_type, doc_type)}",
                data=path.read_bytes(),
                file_name=path.name,
                key=f"dl_{doc_type}",
            )

    # --------------- 交付形态：合并成一本标书 + 打包（FR-053） --------------- #
    st.divider()
    st.subheader("📚 交付：合并成一本标书")
    st.caption("按分册（商务标 / 技术标 / 资格标）合并为 Word，含封面、目录域、页眉页脚与页码；"
               "内容取自**数据库中的章节**（含人工修改），不重跑 LLM。分册口径见 "
               "`config.yaml: bid_volumes`。")
    dl1, dl2 = st.columns([1, 1])
    with dl1:
        include_inner = st.checkbox("把内部材料（模拟评标报告 / 投标策略建议书）也并入",
                                    value=False, key="assemble_inner")
        if st.button("📚 生成分册标书", type="primary", key="assemble_btn"):
            try:
                st.session_state["assemble_result"] = pipeline.assemble_bid(
                    project_id, include_inner=include_inner)
                set_flash("已生成分册标书（可在下方下载）", "📚")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                actionable_error(f"合并失败：{exc}",
                                 "先确认至少有一个文档已生成并落库章节，再重试。")
    with dl2:
        if st.button("📦 打包全部产物（zip）", key="package_btn"):
            try:
                st.session_state["package_path"] = pipeline.package_outputs(project_id)
                set_flash("已打包全部产物", "📦")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                actionable_error(f"打包失败：{exc}", "确认该项目已有产物文件后重试。")

    assembly = st.session_state.get("assemble_result")
    if assembly:
        if assembly.get("volumes"):
            for volume in assembly["volumes"]:
                path = Path(volume["path"])
                cols = st.columns([3, 2])
                with cols[0]:
                    st.markdown(f"**{volume['name']}**：{len(volume['docs'])} 个文档 ｜ "
                                f"{volume['word_count']:,} 字"
                                + (f" ｜ ⚠ 未并入 {len(volume['missing'])} 个表格/表单类文档"
                                   if volume["missing"] else ""))
                with cols[1]:
                    if path.exists():
                        st.download_button(f"⬇ 下载 {volume['name']}", data=path.read_bytes(),
                                           file_name=path.name,
                                           key=f"dl_vol_{volume['name']}")
            if assembly.get("empty_volumes"):
                st.caption("空册（该册内没有已生成文档）：" + "、".join(assembly["empty_volumes"]))
            if assembly.get("skipped_inner"):
                st.caption("未并入（内部材料）：" + "、".join(assembly["skipped_inner"]))
        else:
            st.warning("没有任何分册生成成功——请先生成至少一种文档。")

        # FR-057 反向验收：暗标项目的导出物**自动自查**（合并的每一册都查）
        blind_report = assembly.get("blind_check")
        if blind_report:
            if blind_report["passed"] and blind_report.get("complete"):
                st.success(f"🕶 暗标自查**通过**：{blind_report['checked_files']} 个文件"
                           "（正文 + 文档属性 + 隐藏文字）未发现亮标风险")
            elif blind_report["passed"]:
                st.warning(
                    f"🕶 暗标自查：{blind_report['checked_files']} 个文件未检出 critical，"
                    "但**比对不完整**——未配置 `blinding.company_names`（投标人公司名），"
                    "公司名那一层没有查，请填写后重跑")
            else:
                st.error(f"🕶 暗标自查**未通过**：{blind_report['critical_count']} 条 critical 风险"
                         f"（{blind_report['checked_files']} 个文件）——必须处理后再提交")
            for report in blind_report["reports"]:
                severe = [f for f in report["findings"] if f["severity"] == "critical"]
                if not severe:
                    continue
                with st.expander(f"⚠ {report['file']}：{len(severe)} 条 critical"):
                    for finding in severe:
                        st.markdown(f"- **{finding['layer']}**：{finding['message']}")
                        if finding.get("evidence"):
                            st.caption(f"证据：{finding['evidence'][:150]}")
                        if finding.get("suggestion"):
                            st.caption(f"建议：{finding['suggestion']}")
            if blind_report.get("hint"):
                st.warning(blind_report["hint"])

    package_path = st.session_state.get("package_path")
    if package_path and Path(package_path).exists():
        st.download_button(f"⬇ 下载产物包（{Path(package_path).name}）",
                           data=Path(package_path).read_bytes(),
                           file_name=Path(package_path).name, key="dl_package")

    # --------------------------- 自动合规检查 ------------------------------- #
    report = st.session_state.get("check_auto_report")
    if report is not None or is_running("check"):
        st.divider()
        st.subheader("合规检查（自动）")
        if report is None:                       # 后台仍在校验（进度见上方/侧边栏）
            st.info("合规检查在后台执行中，完成后自动显示结果。")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("需求总数", report.total_requirements)
            m2.metric("完全响应", report.fully_responded)
            m3.metric("响应率", f"{report.response_rate}%")
            m4.metric("MUST 缺口", len(report.critical_gaps),
                      delta="需补齐" if report.critical_gaps else "无",
                      delta_color="inverse" if report.critical_gaps else "normal")
            if report.critical_gaps:
                st.error("关键缺口（MUST 级未完全响应）：" +
                         "、".join(report.critical_gaps))
            with st.expander("查看整体评估与逐条结果"):
                st.write(report.overall_assessment)
                st.dataframe(
                    [{"需求": r["req_id"], "状态": r["response_status"],
                      "来源": r["source"], "问题": r.get("issue", ""),
                      "建议": r.get("suggestion", "")}
                     for r in report.check_results],
                    width="stretch", hide_index=True)

# --------------------------------------------------------------------------- #
# 章节级编辑与重新导出（FR-035 / C22；借鉴易标"语义化修改生成结果"）
#   章节正文已落库（bid_sections）——改一段不必重跑整篇 LLM，也不会因切换页面丢失
# --------------------------------------------------------------------------- #
st.divider()
st.subheader("✍️ 章节编辑（人工修改，不重跑 LLM）")

saved_doc_types = pipeline.generated_doc_types(project_id)
if not saved_doc_types:
    empty_state(
        "还没有已生成的章节",
        "生成任意一种文档后，其章节正文会落入数据库，这里即可逐节修改并重新导出 Word。",
    )
else:
    # 5-1c（D72）：页 3 检查发现 → 本页章节编辑的联动跳转。
    # 必须在 selectbox（key="edit_doc_type"）创建**之前**改它的值（Streamlit 规则）。
    jump = st.session_state.pop("jump_to_section", None)
    if jump and jump.get("doc_type") in saved_doc_types:
        if st.session_state.get("edit_doc_type") != jump["doc_type"]:
            st.session_state["edit_doc_type"] = jump["doc_type"]
        st.session_state["open_section_id"] = jump.get("section_id")
    names = doc_type_options()
    edit_doc = st.selectbox(
        "选择要编辑的文档",
        saved_doc_types,
        format_func=lambda k: f"{k} {names.get(k, '')}",
        key="edit_doc_type",
    )
    sections = pipeline.load_document_sections(project_id, edit_doc)
    edited_count = pipeline.db.count_edited_sections(project_id, edit_doc)
    supports_regen = pipeline.supports_section_regen(edit_doc)
    status_counts: dict[str, int] = {}
    for section in sections:
        key = section.gen_status or "ok"
        status_counts[key] = status_counts.get(key, 0) + 1
    st.caption(f"共 {len(sections)} 个章节；其中 **{edited_count}** 个已人工修改。"
               + "　".join(f"{SECTION_STATUS_LABELS.get(k, k)}：**{v}**"
                           for k, v in status_counts.items())
               + "　修改只影响该章节，重新导出时其他章节保持原样。")
    if not supports_regen:
        st.caption("提示：该文档为**整篇生成**，不支持单章重生成；如需改进请重新生成该文档。")

    finished_regen = watch_task("regen_section", on_finished=_on_regen_section_done)
    regen_error = st.session_state.pop("regen_section_error", None)
    if regen_error:
        actionable_error(
            f"单章重生成失败：{regen_error}",
            "模型网关或检索服务可能异常；可在上方「生成环境与依赖状态」做一次端点自检，"
            "恢复后重试（其他章节不受影响）。")

    # FR-026/027：章节级引用溯源（响应了哪些需求点 + 引用了哪些知识库条目）
    citation_rows = {row["section_id"]: row
                     for row in pipeline.citation_report(project_id, edit_doc)["sections"]}

    # 5-1c（D72）：跳转目标章节本次渲染自动展开（pop 一次性，rerun 后恢复默认收起）
    open_section_id = st.session_state.pop("open_section_id", None)
    if open_section_id:
        st.info("⬇ 已按「③ 合规检查」的发现定位到对应章节（下方已展开）。")

    for section in sections:
        label = section.title or f"（无标题章节 {section.section_id[-4:]}）"
        status_badge = SECTION_STATUS_LABELS.get(section.gen_status or "ok", "")
        trace = citation_rows.get(section.section_id) or {}
        trace_badge = (f"🔗 响应 {len(trace.get('responding', []))} 条需求"
                       f" ｜ 引用 {len(trace.get('citations', []))} 条知识库条目")
        chars = len(section.content or "")
        thin_mark = ("　·　⚠️ 正文偏薄"
                     if chars < 200 and (section.gen_status or "ok") != "failed" else "")
        with st.expander(f"{status_badge} {label}　·　{chars} 字{thin_mark}　·　{trace_badge}",
                         expanded=(section.section_id == open_section_id)):
            note_key = f"note_{section.section_id}"
            if supports_regen:
                st.text_input(
                    "补充要求（可选，**仅本次重新生成生效**）", key=note_key,
                    placeholder="例如：补上 99.99% 可用性承诺与压测方案；字数不少于 800 字")
            text = st.text_area("章节正文（Markdown/纯文本）", value=section.content or "",
                                height=260, key=f"ta_{section.section_id}")
            b1, b2, b3 = st.columns([1, 1, 3])
            with b1:
                if st.button("💾 保存本章", key=f"save_{section.section_id}"):
                    if pipeline.update_section(section.section_id, text):
                        set_flash("章节已保存（点「重新导出 Word」后进成品）", "💾")
                        st.rerun()
                    else:
                        st.info("内容无变化")
            with b2:
                if supports_regen and st.button(
                        "🔁 重新生成本章", key=f"regen_{section.section_id}",
                        disabled=is_running("regen_section"),
                        help="只重写这一章（重新检索知识库 + 注入补充要求），不重跑整篇"):
                    note = st.session_state.get(note_key, "")
                    start_task(
                        "regen_section", f"重新生成章节「{label}」",
                        lambda emit, sid=section.section_id, note=note: (
                            emit("重新生成章节", 0, 1),
                            pipeline.regenerate_section(
                                project_id, sid, note=note,
                                cancel_check=cancel_checker("regen_section")))[1])
                    st.rerun()
            with b3:
                st.caption(f"章节 ID：`{section.section_id}`")

            # ---------- 章节历史：差异对比 + 一键回滚（FR-056） ----------
            history = pipeline.section_history(section.section_id, limit=20)
            with st.expander(f"🕘 历史版本（{len(history)}）", expanded=False):
                if not history:
                    st.caption("暂无历史快照——快照会在**人工保存 / 单章重新生成 / 整篇重新生成之前**"
                               "自动留存（内容未变不重复留档）。")
                else:
                    latest = history[0]
                    diff = pipeline.section_diff(section.section_id)
                    if diff.get("available"):
                        st.caption(f"最近留档：第 {latest['revision']} 版"
                                   f"（{latest['source_label']}，{latest['created_at']}）"
                                   f"｜与当前正文相比 +{diff['added']} / -{diff['removed']} 行，"
                                   f"{diff['chars_before']} → {diff['chars_after']} 字")
                        st.code("\n".join(diff["lines"]) or "（无差异）", language="diff")
                        if diff.get("truncated"):
                            st.caption("差异过长已截断（仅显示前 400 行）。")
                    st.dataframe(
                        [{"版本": f"第 {item['revision']} 版", "来源": item["source_label"],
                          "字数": item["chars"], "时间": item["created_at"],
                          "人工修改": "是" if item["edited_by_human"] else "否",
                          "摘要": (item["preview"] or "")[:60]}
                         for item in history],
                        width="stretch", hide_index=True)
                    hc1, hc2 = st.columns([1, 3])
                    with hc1:
                        if st.button("↩ 回滚到最近留档",
                                     key=f"rollback_{section.section_id}"):
                            rolled = pipeline.rollback_section(latest["version_id"])
                            set_flash(f"已回滚到第 {rolled['revision']} 版"
                                      f"（{rolled['chars']} 字）；回滚前的稿子已另存一版", "↩")
                            st.rerun()
                    with hc2:
                        st.caption("回滚只改**这一章**的正文；回滚前的当前稿会自动留档"
                                   "（回滚也可撤销）。回落后点下方「重新导出 Word」进成品。")

            # ---------- 引用溯源面板（FR-026/FR-027） ----------
            with st.expander("🔗 引用溯源（响应需求点 + 知识库出处）"):
                responding = trace.get("responding") or []
                citations = trace.get("citations") or []
                if not responding and not citations:
                    st.caption("本章节暂无溯源信息（生成于引用溯源功能上线前，"
                               "或该章节不承载需求点/未命中知识库）。重新生成后即可见。")
                if responding:
                    st.markdown("**响应的需求点**（定位与原文均可回溯）")
                    for item in responding:
                        with st.expander(f"{item['req_id']}（{item['level']}）· {item['location']}"):
                            st.write(item["description"] or "（无描述）")
                            if item.get("source_text"):
                                st.markdown(highlight_hits(
                                    item["source_text"], item.get("keywords") or []))
                if citations:
                    st.markdown("**知识库出处**（生成本章时注入 Prompt 的检索条目）")
                    for citation in citations:
                        score = citation.get("score")
                        score_text = f"相关度 {score}" if score is not None else "相关度未知"
                        example_flag = "　⚠ **示例数据**（不可作为投标依据）" \
                            if citation.get("example") else ""
                        st.caption(f"`{citation.get('ref', '')}` ｜ "
                                   f"{citation.get('source', '')} ｜ {score_text}{example_flag}")
                        st.write(citation.get("snippet", ""))
                if not citations and responding:
                    st.caption("本章未命中知识库条目（或该文档生成时未启用知识库检索）。")

    st.divider()
    if st.button("📄 按当前章节重新导出 Word", type="primary"):
        try:
            path = pipeline.reexport_document(project_id, edit_doc)
            st.success(f"已重新导出：`{path}`")
            st.session_state["reexport_path"] = path
        except Exception as exc:  # noqa: BLE001 - 导出失败给出可行动指引
            actionable_error(
                f"重新导出失败：{exc}",
                "请确认该文档已成功生成过（存在输出路径）；若仍失败，"
                "可回到本页顶部重新生成该文档。",
            )
    path = st.session_state.get("reexport_path")
    if path and Path(path).exists():
        st.download_button("⬇ 下载重新导出的 Word", data=Path(path).read_bytes(),
                           file_name=Path(path).name, key="dl_reexport")

    # FR-057：暗标项目的"重新导出"会自动清空文档属性并自查结果（改完再查一次）
    blind_state = pipeline.blind_status(project_id)
    if blind_state:
        if blind_state["passed"]:
            st.success(f"🕶 暗标自查通过（{blind_state['checked_files']} 个文件）："
                       "正文与文档属性均未发现亮标风险。")
        else:
            st.error(f"🕶 暗标自查未通过：{blind_state['critical_count']} 条 critical 风险，"
                     "请到「③ 合规检查 → 🕶 暗标自查」查看明细并处理。")
