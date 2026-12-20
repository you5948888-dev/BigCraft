"""查重（FR-016）与投标结果反馈学习（FR-017 最小闭环 + C31 回流）。

两块都属于"把系统从'能生成'做成'能闭环'"：

1. **FR-016 查重与原创性**：此前完全没有——技术标大段照抄素材库或其他标书只能靠人工通读；
   现用确定性算法（字符 4-gram + Jaccard）补上，**阈值保守、明确不做语义改写检测**；
2. **FR-017 反馈学习（最小闭环）**：记录中标/未中标 → 中标项目章节**回流**到项目案例库
   （带 `from_won_bid` 标记）→ 检索时按 `knowledge.won_bid_boost` 加权。
   诚实定位：**标记式/计数式闭环，不做模型训练**。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.checker.duplication_checker import DuplicationChecker, similarity
from src.knowledge.knowledge_manager import RetrievedChunk
from src.knowledge.rag_retriever import RAGRetriever
from src.models.proposal import BidSection

#: 一段"可被复制粘贴"的长段落（≥60 字）
PARAGRAPH = ("本项目采用分层解耦的总体架构，自上而下划分为接入层、应用层、数据层与基础设施层，"
             "各层之间通过标准接口通信，保证系统具备良好的可扩展性与可维护性。")


def _sections(*contents: str) -> list[BidSection]:
    return [BidSection(section_id=f"S{index:03d}", title=f"章节{index}", level=1, content=content)
            for index, content in enumerate(contents, start=1)]


# --------------------------------------------------------------------------- #
# FR-016 查重
# --------------------------------------------------------------------------- #
def test_similarity_is_symmetric_and_bounded() -> None:
    """相似度定义：同文 = 1，无关文本接近 0。"""
    assert similarity(PARAGRAPH, PARAGRAPH) == 1.0
    assert similarity(PARAGRAPH, "完全不相干的一句话，讲的是别的事情与别的方法。") < 0.2


def test_internal_duplicate_is_detected(config) -> None:
    """跨章节的"复制粘贴后忘改"必须被查出来（这是最典型的雷同场景）。"""
    report = DuplicationChecker(config).check(_sections(PARAGRAPH, PARAGRAPH))

    assert report.total == 1
    finding = report.findings[0]
    assert finding.kind == "internal"
    assert finding.similarity >= 0.9
    assert finding.section_title == "章节1"
    assert "章节2" in finding.counterpart
    assert report.duplicate_ratio > 0


def test_slight_rewrite_below_threshold_is_not_reported(config) -> None:
    """阈值保守（默认 0.75）：改了较多内容的段落**不报**——宁可少报，不要误伤。"""
    rewritten = ("本项目采用分层解耦的总体架构，划分为接入、应用、数据与基础设施四层，"
                 "层间以标准接口通信，从而保证扩展性与维护性。")
    report = DuplicationChecker(config).check(_sections(PARAGRAPH, rewritten))

    assert report.total == 0
    assert report.duplicate_ratio == 0.0


def test_short_paragraphs_and_headings_are_skipped(config) -> None:
    """短段落（"详见附件"）与标题行不参与比对——否则会产出大量噪音。"""
    report = DuplicationChecker(config).check(_sections("详见附件。", "# 章节标题", PARAGRAPH))

    assert report.checked_paragraphs == 1


def test_external_texts_comparison_reports_source(config) -> None:
    """与知识库素材比对：命中要指出**来源文件**（"抄了哪份素材"）。"""
    report = DuplicationChecker(config).check(
        _sections(PARAGRAPH),
        external_texts=[{"source": "历史标书-某项目.md", "text": PARAGRAPH}])

    assert report.total == 1
    assert report.findings[0].kind == "external"
    assert "历史标书-某项目.md" in report.findings[0].counterpart


def test_report_states_its_own_limits(config) -> None:
    """报告必须写明"相似 ≠ 抄袭、不做语义检测"，避免被当成抄袭判定。"""
    payload = DuplicationChecker(config).check(_sections(PARAGRAPH, PARAGRAPH)).to_dict()

    assert "不做语义改写检测" in payload["scope_note"]
    assert payload["threshold"] == config.compliance.duplication_threshold


def test_pipeline_duplication_report_excludes_example_kb(pipeline, project: str) -> None:
    """项目级查重：知识库比对文本**不含示例数据**（不能拿示例当"被抄对象"）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections(PARAGRAPH, PARAGRAPH))

    payload = pipeline.duplication_report(project, doc_type="DOC-06")

    assert payload["total"] == 1
    assert payload["kb_texts"] == 0        # 素材库/项目库为空（示例数据不算）


# --------------------------------------------------------------------------- #
# FR-017 投标结果反馈学习（最小闭环）
# --------------------------------------------------------------------------- #
@pytest.fixture()
def pipeline(config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


@pytest.fixture()
def project(pipeline) -> str:
    return pipeline.db.create_project("反馈学习测试项目", "feedback.pdf")


def test_record_bid_result_writes_row_and_stats(pipeline, project: str) -> None:
    """结果落库 + 统计口径正确（中标率）。"""
    pipeline.record_bid_result(project, "lost", score=88.5, feedback="业绩分偏低", harvest=False)
    payload = pipeline.record_bid_result(project, "won", score=92.0, harvest=True)

    stats = pipeline.bid_result_stats()
    assert stats["total"] == 2 and stats["won"] == 1 and stats["win_rate"] == 50.0
    history = pipeline.bid_result_history(project)
    assert history[0]["result_label"] == "✅ 中标" and history[0]["score"] == 92.0
    assert payload["result"] == "won"


def test_record_bid_result_rejects_unknown_result(pipeline, project: str) -> None:
    """结果只能是 won/lost——不猜、不留脏数据。"""
    with pytest.raises(ValueError, match="won / lost"):
        pipeline.record_bid_result(project, "maybe")


def test_harvest_won_sections_marks_and_stores(pipeline, project: str,
                                               monkeypatch) -> None:
    """中标章节回流：写入项目案例库，且带 `from_won_bid` / 非示例标记（检索据此加权）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections(PARAGRAPH))
    captured: list[dict] = []
    monkeypatch.setattr(pipeline.knowledge, "ingest",
                        lambda kb_id, documents, batch_size=100: (
                            captured.extend(documents), len(documents))[1])

    count = pipeline.harvest_won_sections(project)

    assert count == 1
    document = captured[0]
    assert document["metadata"]["from_won_bid"] is True
    assert document["metadata"]["is_example"] is False
    assert "中标项目" in document["metadata"]["source_file"]
    assert PARAGRAPH[:20] in document["text"]


def test_harvest_only_edited_sections(pipeline, project: str, monkeypatch) -> None:
    """`only_edited=True` 只回流**人工修改过**的章节（人工打磨过的质量更高）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections(PARAGRAPH, PARAGRAPH))
    first_id = f"{project}-DOC-06-v1-S001"
    pipeline.update_section(first_id, PARAGRAPH + "人工补充：我方额外提供年度巡检。")
    captured: list[dict] = []
    monkeypatch.setattr(pipeline.knowledge, "ingest",
                        lambda kb_id, documents, batch_size=100: (
                            captured.extend(documents), len(documents))[1])

    count = pipeline.harvest_won_sections(project, only_edited=True)

    assert count == 1
    assert "年度巡检" in captured[0]["text"]


def test_won_bid_entries_are_ranked_higher(config) -> None:
    """检索加权：中标回流条目在相似度接近时**排到前面**（FR-017 的"学习"就体现在这里）。"""
    class _StubKM:
        def search_across(self, kb_ids, query, top_k: int = 5):
            return [
                RetrievedChunk(kb_id="project", content="普通素材", distance=0.30),
                RetrievedChunk(kb_id="project", content="中标方案回流", distance=0.32,
                               metadata={"from_won_bid": True}),
            ]

        def smart_search(self, query, context: str = "", top_k: int = 5):
            return self.search_across([], query, top_k)

    retriever = RAGRetriever(config, knowledge_manager=_StubKM())
    chunks = retriever.retrieve_chunks("方案", kb_ids=["project"])

    assert [c.content for c in chunks] == ["中标方案回流", "普通素材"]


def test_boost_can_be_disabled_by_config(config) -> None:
    """`won_bid_boost: 0` 时退回纯相似度排序（配置驱动，不改代码）。"""
    from dataclasses import replace

    class _StubKM:
        def search_across(self, kb_ids, query, top_k: int = 5):
            return [
                RetrievedChunk(kb_id="project", content="普通素材", distance=0.30),
                RetrievedChunk(kb_id="project", content="中标方案回流", distance=0.32,
                               metadata={"from_won_bid": True}),
            ]

        def smart_search(self, query, context: str = "", top_k: int = 5):
            return self.search_across([], query, top_k)

    disabled = replace(config, knowledge=replace(config.knowledge, won_bid_boost=0.0))
    retriever = RAGRetriever(disabled, knowledge_manager=_StubKM())

    assert [c.content for c in retriever.retrieve_chunks("方案", kb_ids=["project"])] == \
        ["普通素材", "中标方案回流"]


def test_pipeline_duplication_report_logs_operation(pipeline, project: str) -> None:
    """查重结果进操作时间线（谁在何时查了、结果如何）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections(PARAGRAPH))
    pipeline.duplication_report(project, doc_type="DOC-06")

    logs = pipeline.db.query_operation_logs(project, limit=5)
    assert any(log["action"] == "duplication_check" for log in logs)


def test_duplication_checker_handles_empty_sections(config) -> None:
    """没有章节时如实返回空报告（不抛异常、不报"通过"以外的结论）。"""
    report = DuplicationChecker(config).check([])

    assert report.total == 0 and report.duplicate_ratio == 0.0
