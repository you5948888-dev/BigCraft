"""页面 3：合规检查（响应完整性 + 合规规则 + 模拟评标）。"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checker.consistency_checker import ConsistencyChecker  # noqa: E402
from src.checker.dark_bid_checker import DarkBidChecker  # noqa: E402
from src.checker.format_checker import FormatChecker  # noqa: E402
from src.checker.rejection_checker import (  # noqa: E402
    DIMENSION_LABELS,
    RejectionChecker,
)
from src.models.proposal import (  # noqa: E402
    RESPONSE_FULLY,
    RESPONSE_NOT,
    RESPONSE_PARTIALLY,
)
from web.common import (  # noqa: E402
    actionable_error,
    empty_state,
    export_button,
    export_workbook_button,
    get_pipeline,
    is_running,
    location_text,
    render_sidebar,
    require_project,
    start_task,
    step_bar,
    watch_task,
)

#: 合规发现 → 通用处理建议（按类别给出"下一步怎么做"，D41）
FINDING_ADVICE = {
    "taboo": "改写该处表述（删除竞品名称/负面措辞，改为中性描述）后重新检查",
    "rule": "对照规则库要求补齐该条款的响应内容，或在偏离表中说明",
    "format": "按招标文件格式要求补齐（章节完整性/字数/编号），再重新导出",
}
SEVERITY_LABEL = {"critical": "🔴 严重", "major": "🟠 警告", "minor": "🟡 提示"}


def _render_rejection_section(project_id: str, pipeline) -> None:
    """废标风险检查区块（FR-023/021/022/040，全部零 LLM）。"""
    st.divider()
    st.subheader("🚫 废标风险检查")
    st.caption("四项确定性检查：**8 维度废标核验**（MUST 需求驱动）· "
               "**一致性**（金额/日期/工期）· **格式比对**（读回 docx vs config）· "
               "**暗标自查**（四层探测）。")

    # 6-1（D74）："发现 → 修复"联动跳转的映射：废标核验按 req_id、
    # 一致性/查重/错别字按章节标题——**复用 5-1c 的机制**（jump_to_section），
    # 不引入新机制。page_link 式引导要用户再点一次，这里按钮直达。
    section_ids: dict[str, tuple[str, str]] = {}     # req_id → (doc_type, section_id)
    title_map: dict[str, tuple[str, str]] = {}       # 章节标题 → (doc_type, section_id)
    for doc_type in pipeline.generated_doc_types(project_id):
        for section in pipeline.load_document_sections(project_id, doc_type):
            if section.title:
                title_map.setdefault(section.title.strip(), (doc_type, section.section_id))
            for req_id in section.responding_req_ids:
                section_ids.setdefault(req_id, (doc_type, section.section_id))

    def _jump(label: str, key: str, doc_type: str, sid: str) -> None:
        if st.button(label, key=key):
            st.session_state["jump_to_section"] = {"doc_type": doc_type,
                                                   "section_id": sid}
            st.switch_page("pages/2_方案生成.py")

    configured_names = pipeline.blind_company_names()
    blind_state = pipeline.blind_summary(project_id)
    company_input = st.text_input(
        "投标人公司名（暗标自查用，多个用逗号分隔）", key="dark_bid_names",
        value="，".join(configured_names),
        help="暗标文件中出现公司名即“亮标”，会被认定无效；不填则跳过公司名扫描层。"
             "已配置 `blinding.company_names` 时自动带入（可临时修改）")
    if configured_names:
        st.caption(f"已从 `config.yaml: blinding.company_names` 带入 {len(configured_names)} 个公司名："
                   + "、".join(configured_names))
    if blind_state["enabled"]:
        st.caption("🕶 本项目已开启**暗标模式**：生成时未注入公司资料、导出时已清空文档属性；"
                   "下面的自查用于**反向验收**——出现 critical 必须回到「② 方案生成」"
                   "改章节并重新导出后再查一次。")

    # FR-060（批次 4-3）：检查项**可勾选**——耗时项可按需跳过，
    # 未执行项在报告中**显式标注"未执行"**（绝不显示为"通过"）。
    CHECK_ITEMS: tuple[tuple[str, str], ...] = (
        ("rejection", "8 维度废标核验"),
        ("consistency", "一致性校验"),
        ("format", "格式比对"),
        ("darkbid", "暗标（亮标）自查"),
        ("typo", "错别字与用字规范（C26）"),
        ("duplication", "查重与原创性（FR-016）"),
    )
    check_columns = st.columns(len(CHECK_ITEMS))
    selected_checks: list[str] = []
    for column, (key, label) in zip(check_columns, CHECK_ITEMS):
        with column:
            if st.checkbox(label, value=True, key=f"check_sel_{key}"):
                selected_checks.append(key)
    st.caption("未勾选的检查**不会执行**，并在结果与导出报告中标注“本次未执行”（不会显示为通过）。")

    if st.button("执行废标风险检查", type="primary",
                 disabled=is_running("rejection_check") or not selected_checks):
        requirements = pipeline.load_requirements(project_id, include_placeholders=False)
        sections = pipeline.load_sections(project_id)

        def _worker(emit):
            total = max(len(selected_checks), 1)
            done = 0
            rejection = consistency = fmt = dark = typo = duplication = None
            docx = pipeline.latest_document_path(project_id)

            if "rejection" in selected_checks:
                emit("废标核验（MUST 驱动）", done, total)
                rejection = RejectionChecker().check(requirements, sections).to_dict()
                done += 1
            if "consistency" in selected_checks:
                emit("一致性校验", done, total)
                consistency = ConsistencyChecker().check(sections).to_dict()
                done += 1
            if "format" in selected_checks and docx:
                emit("格式比对", done, total)
                fmt = FormatChecker(pipeline.config).check(docx).to_dict()
                done += 1
            if "darkbid" in selected_checks and docx:
                emit("暗标自查", done, total)
                names = [n.strip() for n in
                         company_input.replace("，", ",").split(",") if n.strip()]
                dark = DarkBidChecker().check(docx, names).to_dict()
                done += 1
            if "typo" in selected_checks:
                emit("错别字与用字规范", done, total)
                typo = pipeline.typo_report(project_id, doc_type=None)
                done += 1
            if "duplication" in selected_checks:
                emit("查重与原创性", done, total)
                duplication = pipeline.duplication_report(project_id, doc_type=None)
                done += 1
            return {"rejection": rejection, "consistency": consistency,
                    "format": fmt, "darkbid": dark, "typo": typo,
                    "duplication": duplication, "docx": docx,
                    "selected": list(selected_checks),
                    "skipped": [label for key, label in CHECK_ITEMS
                                if key not in selected_checks]}

        start_task("rejection_check", "废标风险检查", _worker)
        st.rerun()

    finished = watch_task("rejection_check", on_finished=lambda task: (
        st.session_state.update({"rejection_result": task.get("result")})
        if task.get("status") == "done" else None))
    if finished and finished.get("status") == "error":
        actionable_error(f"废标检查失败：{finished.get('error')}",
                         "请重试；若持续失败请查看应用日志（logs/）。")

    result = st.session_state.get("rejection_result")
    if not result:
        st.caption("尚未执行。废标核验需要已有需求点；格式比对与暗标自查还需要已生成的 Word 文档。")
        return

    rejection = result.get("rejection")
    consistency = result.get("consistency")
    fmt = result.get("format") or {}
    dark = result.get("darkbid") or {}
    typo = result.get("typo") or {}
    duplication = result.get("duplication") or {}
    skipped = result.get("skipped") or []

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    if rejection:
        m1.metric("MUST 条款缺失", rejection["critical"],
                  delta="需处理" if rejection["critical"] else "通过",
                  delta_color="inverse" if rejection["critical"] else "normal")
    else:
        m1.metric("MUST 条款缺失", "未执行")
    if consistency:
        m2.metric("一致性问题", consistency["total"],
                  delta="需处理" if consistency["total"] else "通过",
                  delta_color="inverse" if consistency["total"] else "normal")
    else:
        m2.metric("一致性问题", "未执行")
    format_failures = [i for i in fmt.get("items", []) if not i.get("passed")]
    m3.metric("格式不符项", len(format_failures) if fmt else "未执行",
              delta="需处理" if format_failures else ("通过" if fmt else None),
              delta_color="inverse" if format_failures else "normal")
    dark_critical = len([f for f in dark.get("findings", []) if f["severity"] == "critical"])
    m4.metric("亮标风险", dark_critical if dark else "未执行",
              delta="需处理" if dark_critical else ("通过" if dark else None),
              delta_color="inverse" if dark_critical else "normal")
    # FR-061（C26）：错别字/用字规范（词表驱动，不是语法纠错——报告里写明词表条数）
    typo_total = int(typo.get("total") or 0)
    m5.metric("错别字/用字", typo_total if typo else "未执行",
              delta="需核对" if typo_total else ("通过" if typo else None),
              delta_color="inverse" if typo_total else "normal")
    # FR-016：查重与原创性（字符串相似度；相似 ≠ 抄袭，需人工确认）
    duplication_total = int(duplication.get("total") or 0)
    m6.metric("重复段落", duplication_total if duplication else "未执行",
              delta=f"重复率 {duplication.get('duplicate_ratio', 0)}%"
              if duplication_total else ("通过" if duplication else None),
              delta_color="inverse" if duplication_total else "normal")

    if skipped:
        st.warning("本次**未执行**的检查项（不计入结论，也不等同于通过）：" + "、".join(skipped))

    # --- 评分点覆盖（FR-051，批次 3-1；零 LLM，纯规则核对） ---
    coverage = pipeline.scoring_coverage(project_id)
    with st.expander(
            f"🎯 评分点覆盖（{coverage['total_items']} 项，分值覆盖率 {coverage['coverage_rate']}%）",
            expanded=bool(coverage["missing"])):
        if not coverage["total_items"]:
            st.info("该项目未提取到评分标准——无法做覆盖核对。"
                    "这不等于“没有问题”：请人工确认招标文件里是否真的没有评分表。")
        else:
            cm1, cm2, cm3, cm4 = st.columns(4)
            cm1.metric("评分项", coverage["total_items"])
            cm2.metric("已覆盖（标题承接）", coverage["covered"])
            cm3.metric("疑似覆盖（正文提及）", coverage["partial"])
            cm4.metric("未覆盖", coverage["missing"],
                       delta="需补写" if coverage["missing"] else "通过",
                       delta_color="inverse" if coverage["missing"] else "normal")
            st.caption(f"分值覆盖：**{coverage['covered_score']} / {coverage['total_score']} 分**"
                       "（口径：章节标题直接承接 = 满分，仅正文提及 = 半分——"
                       "这是**提示性校验，不是评分预测**，最终以评标专家判断为准）")
            cov_rows = [
                {
                    "评分项": item["section_name"],
                    "分值": item["max_score"],
                    "状态": item["status_label"],
                    "命中章节": "、".join(item["matched_sections"]) or "—",
                    "命中关键词": "、".join(item["matched_keywords"]) or "—",
                    "证据": item["evidence"][:90],
                }
                for item in coverage["items"]
            ]
            st.dataframe(cov_rows, width="stretch", hide_index=True)
            export_button(
                "⬇ 导出评分点覆盖报告（xlsx）",
                ["评分项", "分值", "状态", "命中章节", "命中关键词", "证据"],
                [[r["评分项"], r["分值"], r["状态"], r["命中章节"], r["命中关键词"], r["证据"]]
                 for r in cov_rows],
                "评分点覆盖报告", "export_scoring_coverage", project_id=project_id,
            )
            gaps = sorted([i for i in coverage["items"] if i["status"] == "missing"],
                          key=lambda i: -i["max_score"])
            if gaps:
                st.warning("以下评分点在正文中**未找到承接**（按分值从大到小，先补最值钱的）：")
                for item in gaps[:10]:
                    st.markdown(
                        f"- **{item['section_name']}**（{item['max_score']} 分）→ "
                        "建议在「② 方案生成 → 章节大纲」里新增/改一个**直接承接该评分点的章节标题**，"
                        "再生成该章（标题承接才算满分）")
                if len(gaps) > 10:
                    st.caption(f"（另有 {len(gaps) - 10} 项未覆盖，见导出报告）")

            # ---------------------------------------------------------------- #
            # FR-058（批次 4-1）：把"发现缺口"直接接上"生成动作"
            #   此前只报缺口，专家要自己判断"该补哪一章"，再到另一页搬运。
            #   补章 = 复用单章生成能力（同一套需求映射 + RAG + Prompt），
            #   新章节落库并**同步写入项目大纲**（否则整篇重生成时它会消失）。
            # ---------------------------------------------------------------- #
            fillable = sorted([i for i in coverage["items"]
                               if i["status"] in ("missing", "partial")],
                              key=lambda i: -i["max_score"])
            if fillable:
                st.divider()
                st.markdown("**➕ 一键补章**：把选中的评分点直接生成为一个新章节"
                            "（不覆盖已有章节；自动写入项目大纲）")
                gap_names = [item["section_name"] for item in fillable]
                scores = {item["section_name"]: item["max_score"] for item in fillable}
                f1, f2 = st.columns([2, 3])
                with f1:
                    gap_name = st.selectbox(
                        "选择要补的评分点", gap_names, key="fill_gap_name",
                        format_func=lambda name: f"{name}（{scores.get(name, 0)} 分）")
                with f2:
                    gap_note = st.text_input(
                        "补充要求（可选，会注入这一章的 Prompt）", key="fill_gap_note",
                        placeholder="例如：用“架构图说明 + 分层职责 + 高可用设计”三节展开")
                if st.button("➕ 生成该章节", type="primary",
                             disabled=is_running("fill_gap"), key="fill_gap_btn"):
                    start_task("fill_gap", f"补章「{gap_name}」",
                               lambda emit: (emit("生成补章", 0, 1),
                                             pipeline.fill_scoring_gap(
                                                 project_id, gap_name,
                                                 note=gap_note))[1])
                    st.rerun()
                filled = watch_task("fill_gap", on_finished=lambda task: (
                    st.session_state.update({"fill_gap_result": task.get("result")})
                    if task.get("status") == "done" else None))
                if filled and filled.get("status") == "error":
                    actionable_error(
                        f"补章失败：{filled.get('error')}",
                        "可先用「② 方案生成 → 章节编辑」的单章重生成，或手工补写该章。")
                gap_result = st.session_state.get("fill_gap_result")
                if gap_result:
                    st.success(
                        f"已生成章节「{gap_result['title']}」（{gap_result['chars']} 字）："
                        f"分值覆盖率 {gap_result['coverage_before']['rate']}% → "
                        f"**{gap_result['coverage_after']['rate']}%**"
                        + ("；已同步写入项目大纲" if gap_result["outline_updated"] else ""))
                    st.caption("到「② 方案生成 → 章节编辑」可继续润色，"
                               "点「重新导出 Word」即进入成品。")

                # 5-1c（D72）：疑似覆盖的评分点——除了补新章，也可直接改已有章节
                partial_items = [i for i in fillable if i["status"] == "partial"
                                 and i["matched_sections"]]
                if partial_items:
                    st.divider()
                    st.markdown("**✏ 或直接修改已有章节**（疑似覆盖 = 正文提及了但标题未承接，"
                                "改章节标题或补强正文即可拿满）")
                    title_map: dict[str, tuple[str, str]] = {}
                    for doc_type in pipeline.generated_doc_types(project_id):
                        for section in pipeline.load_document_sections(project_id, doc_type):
                            if section.title:
                                title_map.setdefault(section.title.strip(),
                                                     (doc_type, section.section_id))
                    for item in partial_items[:8]:
                        first_hit = item["matched_sections"][0]
                        target = title_map.get(str(first_hit).strip())
                        if target and st.button(
                                f"「{item['section_name']}」→ 修改章节「{first_hit}」",
                                key=f"jump_partial_{item['section_name']}"):
                            st.session_state["jump_to_section"] = {
                                "doc_type": target[0], "section_id": target[1]}
                            st.switch_page("pages/2_方案生成.py")

    # --- 废标核验 ---
    if rejection is None:
        st.caption("🚫 废标核验：本次未执行（未勾选）。")
    elif rejection["critical"]:
        st.error(f"发现 **{rejection['critical']}** 条 MUST 级条款缺失（废标级）——必须补齐：")
        for finding in rejection["findings"]:
            if finding["severity"] != "critical":
                continue
            with st.container(border=True):
                st.markdown(f"**{finding['req_id']}** ｜ "
                            f"{DIMENSION_LABELS.get(finding['dimension'], finding['dimension'])}")
                st.write(finding["message"])
                st.caption(f"需求定位：{finding['location'] or '未定位'} ｜ "
                           f"要求：{finding['evidence']}")
                st.info(f"**处理建议**：{finding['suggestion']}")
                # 6-1a（D74）：废标级发现必须一步到改稿位（此前只告诉人"该补"，还得自己找）
                target = section_ids.get(finding["req_id"])
                if target:
                    _jump("✏ 去修改响应章节", f"jump_rej_{finding['req_id']}", *target)
    else:
        st.success("所有 MUST 级需求均已在生成正文中响应。")
    if rejection and rejection.get("dimension_matrix"):
        st.dataframe(
            [{"维度": DIMENSION_LABELS.get(dim, dim), "强制要求条数": count}
             for dim, count in rejection["dimension_matrix"].items()],
            width="stretch", hide_index=True)
        st.caption("以上是招标要求在各维度的分布（按需求点归类）——"
                   "专家可按维度集中核对，避免在条文海里遗漏。")

    # --- 一致性 ---
    if consistency is None:
        st.caption("💰 一致性校验：本次未执行（未勾选）。")
    else:
        with st.expander(f"💰 一致性校验（{consistency['total']} 处）",
                         expanded=bool(consistency["total"])):
            if not consistency["findings"]:
                st.success("未发现金额/日期/工期不一致。")
            for cons_idx, finding in enumerate(consistency["findings"]):
                with st.container(border=True):
                    st.markdown(f"**{finding['check_type']}** ｜ {finding['message']}")
                    if finding["evidence"]:
                        st.caption(f"证据：{finding['evidence']}")
                    st.caption(f"位置：{finding['section_title']} ｜ 建议：{finding['suggestion']}")
                    # 6-1b（D74）：金额/日期/工期的承诺值就在对应章节里改
                    target = title_map.get(str(finding["section_title"]).strip())
                    if target:
                        _jump("✏ 去修改该章节", f"jump_cons_{cons_idx}", *target)

    # --- 格式 ---
    if fmt:
        with st.expander(f"📄 格式比对（{len(format_failures)} 项不符）",
                         expanded=bool(format_failures)):
            st.dataframe(
                [{"检查项": i["item"], "期望": i["expected"],
                  "实际": i["actual"], "结果": "✅" if i["passed"] else "❌"}
                 for i in fmt.get("items", [])],
                width="stretch", hide_index=True)
    elif "格式比对" in skipped:
        st.caption("📄 格式比对：本次未执行（未勾选或尚无导出的 Word）。")

    # --- 暗标 ---
    if dark:
        with st.expander(f"🕶 暗标（亮标）自查（{len(dark.get('findings', []))} 条发现）",
                         expanded=bool(dark.get("findings"))):
            if dark.get("stats", {}).get("image_count"):
                st.caption(f"图片数量：{dark['stats']['image_count']} 张（印章/签名需人工核对）")
            for finding in dark.get("findings", []):
                with st.container(border=True):
                    st.markdown(f"**{finding['layer']}** ｜ "
                                f"{'🔴' if finding['severity'] == 'critical' else '🟠' if finding['severity'] == 'warning' else 'ℹ️'} "
                                f"{finding['message']}")
                    if finding.get("evidence"):
                        st.caption(f"证据：{finding['evidence'][:160]}")
                    if finding.get("suggestion"):
                        st.caption(f"建议：{finding['suggestion']}")
    elif "暗标（亮标）自查" in skipped:
        st.caption("🕶 暗标自查：本次未执行（未勾选或尚无导出的 Word）。")

    # --- 错别字与用字规范（FR-061 / C26） ---
    if typo:
        with st.expander(f"🔤 错别字与用字规范（{typo_total} 处）",
                         expanded=bool(typo_total)):
            st.caption(f"检查范围：**{typo.get('doc_type')}**，"
                       f"{typo.get('checked_sections', 0)} 个章节；"
                       "检查项：词表命中 + 3 项字符级规则（重复标点 / 标点前空格 / 中文后半角标点）")
            if not typo_total:
                st.success("未发现词表收录的错别字与用字规范问题。")
            else:
                severity_label = {"critical": "🔴 严重", "major": "🟠 警告", "minor": "🟡 提示"}
                st.dataframe(
                    [{"类型": f["kind"], "级别": severity_label.get(f["severity"], f["severity"]),
                      "问题": f["message"], "章节": f["section_title"],
                      "段落": f["paragraph"], "上下文": f["evidence"][:70]}
                     for f in typo.get("findings", [])],
                    width="stretch", hide_index=True)
                for typo_idx, finding in enumerate(typo.get("findings", [])[:20]):
                    with st.container(border=True):
                        st.markdown(f"**{finding['message']}**")
                        st.caption(f"位置：{finding['section_title']} · 第 {finding['paragraph']} 段"
                                   f"　｜　建议：{finding['suggestion']}")
                        st.caption(f"上下文：{finding['evidence']}")
                        # 6-1（D74）：错别字与查重同模式——章节标题定位后一键去改
                        target = title_map.get(str(finding["section_title"]).strip())
                        if target:
                            _jump("✏ 去修改该章节", f"jump_typo_{typo_idx}", *target)
                if typo_total > 20:
                    st.caption(f"（仅展示前 20 条，其余见导出报告；共 {typo_total} 处）")
            st.warning(typo.get("scope_note", ""))
    elif "错别字与用字规范（C26）" in skipped:
        st.caption("🔤 错别字检查：本次未执行（未勾选）。")

    # --- 查重与原创性（FR-016） ---
    if duplication:
        with st.expander(f"🧬 查重与原创性（{duplication_total} 处，重复率 "
                         f"{duplication.get('duplicate_ratio', 0)}%）",
                         expanded=bool(duplication_total)):
            st.caption(f"检查范围：**{duplication.get('doc_type')}**，"
                       f"{duplication.get('checked_paragraphs', 0)} 个段落 / "
                       f"{duplication.get('total_chars', 0):,} 字；"
                       f"外部比对文本 {duplication.get('kb_texts', 0)} 条（知识库素材/历史标书，不含示例数据）")
            if not duplication_total:
                st.success("未发现相似度超过阈值的段落。")
            else:
                # 6-1d（D74）：查重发现从 dataframe 改为卡片——每条可**直达对应章节**
                # （复制粘贴后忘改的段落，定位到就能改，不用在整篇里搜证据片段）
                for dup_idx, f in enumerate(duplication.get("findings", [])):
                    with st.container(border=True):
                        kind_label = "内部重复" if f["kind"] == "internal" else "与知识库相似"
                        st.markdown(f"**{kind_label}** ｜ 相似度 **{f['similarity']:.0%}**")
                        st.caption(f"章节：{f['section_title']} ｜ 对比对象：{f['counterpart']}")
                        st.caption(f"证据：{f['evidence'][:80]}")
                        target = title_map.get(str(f["section_title"]).strip())
                        if target:
                            _jump("✏ 去修改该章节", f"jump_dup_{dup_idx}", *target)
            st.warning(duplication.get("scope_note", ""))
    elif "查重与原创性（FR-016）" in skipped:
        st.caption("🧬 查重与原创性：本次未执行（未勾选）。")

    # --- 导出（FR-025：汇总页 + 明细页） ---
    export_workbook_button(
        "⬇ 导出废标风险检查报告（汇总+明细）",
        [
            ("汇总", ["检查项", "结果", "数量"],
             [["MUST 条款缺失",
               "未执行" if rejection is None else ("不通过" if rejection["critical"] else "通过"),
               "" if rejection is None else rejection["critical"]],
              ["一致性问题", "未执行" if consistency is None else "见明细",
               "" if consistency is None else consistency["total"]],
              ["格式不符", "未执行" if not fmt else "见明细",
               "" if not fmt else len(format_failures)],
              ["亮标风险", "未执行" if not dark else ("不通过" if dark_critical else "通过"),
               "" if not dark else dark_critical],
              ["错别字/用字", "未执行" if not typo else "见明细",
               "" if not typo else typo_total],
              ["查重与原创性", "未执行" if not duplication else "见明细",
               "" if not duplication else f"{duplication_total} 处 / 重复率 "
               f"{duplication.get('duplicate_ratio', 0)}%"],
              ["未执行项", "未执行", "、".join(skipped)]]),
            ("废标核验", ["需求ID", "维度", "消息", "定位", "建议"],
             [[f["req_id"], DIMENSION_LABELS.get(f["dimension"], f["dimension"]),
               f["message"], f["location"], f["suggestion"]]
              for f in (rejection or {}).get("findings", [])]),
            ("一致性", ["类型", "严重度", "消息", "证据", "位置", "建议"],
             [[f["check_type"], f["severity"], f["message"], f["evidence"],
               f["section_title"], f["suggestion"]]
              for f in (consistency or {}).get("findings", [])]),
            ("格式比对", ["检查项", "期望", "实际", "结果"],
             [[i["item"], i["expected"], i["actual"], "通过" if i["passed"] else "不符"]
              for i in fmt.get("items", [])]),
            ("暗标自查", ["层级", "严重度", "发现", "证据", "建议"],
             [[f["layer"], f["severity"], f["message"], f["evidence"], f["suggestion"]]
              for f in dark.get("findings", [])]),
            ("错别字", ["类型", "级别", "问题", "章节", "段落", "上下文", "建议"],
             [[f["kind"], f["severity"], f["message"], f["section_title"],
               f["paragraph"], f["evidence"], f["suggestion"]]
              for f in typo.get("findings", [])]),
            ("查重与原创性", ["类型", "相似度", "章节", "对比对象", "证据", "建议"],
             [[("内部重复" if f["kind"] == "internal" else "与知识库相似"),
               f"{f['similarity']:.2f}", f["section_title"], f["counterpart"],
               f["evidence"], f["suggestion"]]
              for f in duplication.get("findings", [])]),
        ],
        "废标风险检查报告", "export_rejection_report", project_id=project_id,
    )

STATUS_LABEL = {
    RESPONSE_FULLY: "✅ 完全响应",
    RESPONSE_PARTIALLY: "⚠️ 部分响应",
    RESPONSE_NOT: "❌ 未响应",
}

st.set_page_config(page_title="合规检查", page_icon="✅", layout="wide")
render_sidebar()

st.title("✅ 合规检查")
st.caption("双重检查策略：关键词快速扫描 + LLM 深度语义检查")
step_bar(["招标解析", "需求审核", "方案生成", "合规检查"], "合规检查")

pipeline = get_pipeline()
project_id = require_project()
if not project_id:
    st.stop()


def _on_check_done(task: dict) -> None:
    if task.get("status") == "done":
        st.session_state["check_report"] = task["result"]


use_llm = st.checkbox("启用 LLM 深度语义检查（关闭则仅用关键词扫描）", value=True)

if st.button("① 执行检查", type="primary", disabled=is_running("check_manual")):
    start_task("check_manual", "合规检查",
               lambda emit: pipeline.step_check(project_id, use_llm=use_llm))
    st.rerun()

# 后台任务监视：可自由切页，完成后回到本页看结果
for task in (watch_task("check_manual", on_finished=_on_check_done),):
    if task and task.get("status") == "error":
        actionable_error(
            f"检查失败：{task.get('error')}",
            "若提示“尚无已生成的方案正文”，请先到「② 方案生成」生成文档；"
            "若是模型服务超时，可稍后重试（LLM 深度检查可先关闭以快速得到关键词结果）。",
        )

report = st.session_state.get("check_report")
if not report:
    empty_state(
        "还没有检查结果",
        "合规检查会逐条判断「招标文件的每条要求，投标文件是否都响应了」，并给出"
        "问题定位与处理建议。请先点击上方「① 执行检查」；若尚未生成正文，"
        "请先到「② 方案生成」生成方案。",
        page="generate", label="→ 去「② 方案生成」",
    )
    _render_rejection_section(project_id, pipeline)      # 无响应报告时也可跑废标检查
    st.stop()

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("需求总数", report.total_requirements)
c2.metric("完全响应", report.fully_responded)
c3.metric("响应率", f"{report.response_rate}%")
c4.metric("MUST 级缺口", len(report.critical_gaps))

st.progress(
    min(1.0, (report.fully_responded / report.total_requirements)
        if report.total_requirements else 0.0)
)

if report.critical_gaps:
    granular = next((r.get("suggestion") for r in report.check_results
                     if r.get("req_id") in report.critical_gaps and r.get("suggestion")), "")
    actionable_error(
        f"以下 MUST 级需求未达完全响应（{len(report.critical_gaps)} 条），必须补齐后方可提交",
        "优先处理 MUST 级：在「② 方案生成」对应章节补充响应内容后重新检查。"
        + (f"系统建议：{granular}" if granular else ""),
        page="generate",
    )
else:
    st.success("未发现 MUST 级响应缺口。")

# ------------------------- 逐条结果：三段式卡片（FR-036） ------------------- #
st.subheader("逐条检查结果")
st.caption("每条按「**问题 → 定位 → 建议**」呈现；定位来自需求点与已落库章节，"
           "找不到正文时明确写“未定位”，不做猜测。")

requirements = {r.req_id: r for r in
                pipeline.load_requirements(project_id, include_placeholders=False)}
section_index: dict[str, tuple[str, str, int]] = {}
section_ids: dict[str, str] = {}      # 5-1c（D72）：需求点 → 响应它的章节 id（联动跳转用）
for doc_type in pipeline.generated_doc_types(project_id):
    for section in pipeline.load_document_sections(project_id, doc_type):
        for req_id in section.responding_req_ids:
            section_index.setdefault(req_id, (doc_type, section.title or section.section_id,
                                              len(section.kb_citations or [])))
            section_ids.setdefault(req_id, section.section_id)

problems = [item for item in report.check_results
            if item.get("response_status") != RESPONSE_FULLY]

# 筛选：一条条看几十上百条不现实，先按"最要紧的维度"收窄（等级/状态/来源）
_STATUS_OPTIONS = {"完全响应": RESPONSE_FULLY, "部分响应": RESPONSE_PARTIALLY,
                   "未响应": RESPONSE_NOT}
_all_sources = sorted({str(i.get("source") or "—") for i in report.check_results})
cf1, cf2, cf3 = st.columns([1, 1, 1])
level_filter = cf1.multiselect("等级", ["MUST", "SHOULD", "MAY"],
                               key="check_level_filter", placeholder="全部等级")
status_filter = cf2.multiselect("响应状态", list(_STATUS_OPTIONS),
                                key="check_status_filter", placeholder="全部状态")
source_filter = cf3.multiselect("判定来源", _all_sources, key="check_source_filter",
                                placeholder="全部来源")
only_problems = st.checkbox(
    f"只看未完全响应（{len(problems)} 条）", value=bool(problems), key="check_only_problems")

items = report.check_results
if only_problems:
    items = problems
if level_filter:
    items = [i for i in items if i.get("mandatory_level") in level_filter]
if status_filter:
    wanted = {_STATUS_OPTIONS[s] for s in status_filter}
    items = [i for i in items if i.get("response_status") in wanted]
if source_filter:
    items = [i for i in items if str(i.get("source") or "—") in source_filter]
st.caption(f"当前显示 **{len(items)}** / {len(report.check_results)} 条"
           "（导出始终是全部结果）")
if not items:
    st.success("当前筛选条件下没有需要处理的条目。")

for item in items:
    req_id = item.get("req_id") or ""
    req = requirements.get(req_id)
    status = STATUS_LABEL.get(item.get("response_status"), item.get("response_status"))
    loc = location_text(req.source_page + 1 if req and req.source_page is not None else None,
                        req.source_heading_path if req else None,
                        fallback="需求点未定位（可能为评分驱动通道生成）")
    hit = section_index.get(req_id)
    with st.container(border=True):
        head, meta = st.columns([3, 2])
        with head:
            st.markdown(f"**{req_id}** ｜ {status} ｜ "
                        f"`{item.get('mandatory_level') or (req.mandatory_level if req else '')}`")
            st.write(item.get("issue") or "（未给出问题描述）")
        with meta:
            st.caption(f"定位：{loc}")
            st.caption(f"判定来源：{item.get('source')}"
                       + (f" ｜ 关键词匹配率：{item.get('keyword_ratio')}"
                          if item.get("keyword_ratio") is not None else ""))
            if hit:
                cite_note = f" ｜ 知识库引用 {hit[2]} 条" if hit[2] else ""
                st.caption(f"响应正文：{hit[0]} / {hit[1]}{cite_note}"
                           "（溯源详情见「② 方案生成」章节编辑区的引用溯源面板）")
                # 5-1c（D72）：检查发现 → 章节编辑的联动跳转（此前只告诉人"去改"，
                # 还得自己切页、自己找章节——现在一步到位）
                jump_sid = section_ids.get(req_id)
                if jump_sid and st.button("✏ 去修改该章节", key=f"jump_{req_id}"):
                    st.session_state["jump_to_section"] = {
                        "doc_type": hit[0], "section_id": jump_sid}
                    st.switch_page("pages/2_方案生成.py")
        advice = item.get("suggestion")
        if not advice and item.get("response_status") != RESPONSE_FULLY:
            advice = ("在对应章节补充对该条的明确响应（写明承诺值/做法），"
                      "避免只做概括性描述。")
        if advice:
            st.info(f"**处理建议**：{advice}")
            with st.expander("📋 复制建议文本（可粘贴到章节里对照修改）"):
                st.code(advice, language=None)
                if hit:
                    st.caption(f"对应章节：{hit[0]} / {hit[1]} ——"
                               "到「② 方案生成 → 章节编辑」可直接改或🔁重新生成该章。")

# 导出（FR-039）
export_button(
    "⬇ 导出检查报告（xlsx）",
    ["需求ID", "等级", "响应状态", "判定来源", "关键词匹配率", "问题", "建议", "定位", "响应章节"],
    [[item.get("req_id"), item.get("mandatory_level"),
      STATUS_LABEL.get(item.get("response_status"), item.get("response_status")),
      item.get("source"), item.get("keyword_ratio"), item.get("issue") or "",
      item.get("suggestion") or "",
      location_text((requirements.get(item.get("req_id")).source_page + 1)
                    if requirements.get(item.get("req_id")) else None,
                    (requirements.get(item.get("req_id")).source_heading_path)
                    if requirements.get(item.get("req_id")) else None),
      " / ".join(str(x) for x in section_index.get(item.get("req_id"), ("", "", 0)))]
     for item in report.check_results],
    "合规检查报告", "export_check_report", project_id=project_id,
)

with st.expander("查看逐条结果表格（便于整体浏览）"):
    st.dataframe(
        [{
            "需求ID": item.get("req_id"),
            "等级": item.get("mandatory_level"),
            "响应状态": STATUS_LABEL.get(item.get("response_status"), item.get("response_status")),
            "判定来源": item.get("source"),
            "关键词匹配率": item.get("keyword_ratio"),
            "问题/建议": item.get("issue") or item.get("suggestion") or "",
        } for item in report.check_results],
        width="stretch", hide_index=True,
    )

st.subheader("整体评价")
st.info(report.overall_assessment or "（无）")

with st.expander("合规规则检查（禁忌词 / 规则库）"):
    sections = pipeline.load_sections(project_id)
    if not sections:
        empty_state(
            "尚无已生成的章节正文",
            "合规规则检查（禁忌词、规则库、格式完整性）作用于已生成的正文，"
            "请先在「② 方案生成」生成方案。",
            page="generate", label="→ 去「② 方案生成」",
        )
    else:
        compliance = pipeline.compliance.check_all(sections)
        if compliance.findings:
            for finding in compliance.findings:
                with st.container(border=True):
                    st.markdown(
                        f"**{SEVERITY_LABEL.get(finding.severity, finding.severity)}** ｜ "
                        f"{finding.category} ｜ `{finding.rule_id or '—'}`"
                    )
                    st.write(finding.message)
                    if finding.evidence:
                        st.caption(f"证据（原文片段）：{finding.evidence[:200]}")
                    advice = FINDING_ADVICE.get(finding.category)
                    if advice:
                        st.caption(f"处理建议：{advice}")
            export_button(
                "⬇ 导出台规发现清单（xlsx）",
                ["严重程度", "类别", "规则ID", "说明", "证据", "处理建议"],
                [[SEVERITY_LABEL.get(f.severity, f.severity), f.category, f.rule_id,
                  f.message, f.evidence, FINDING_ADVICE.get(f.category, "")]
                 for f in compliance.findings],
                "合规规则发现", "export_compliance_findings", project_id=project_id,
            )
        else:
            st.success("未发现合规问题。")

# 报告路径下同样提供废标风险检查（与空状态路径共用渲染逻辑）
_render_rejection_section(project_id, pipeline)
