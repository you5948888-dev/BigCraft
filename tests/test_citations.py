"""引用溯源测试（FR-026/FR-027，批次 3）。

核心链路：RAG 检索命中 → ``BaseGenerator.retrieve`` 单入口采集 →
工厂挂到文档与章节 → 落库 ``bid_sections.kb_citations`` → ``citation_report`` 溯源报告。
"""

from __future__ import annotations

import pytest

from src.config import AppConfig
from src.generator import DocumentFactory, GenerationContext, PromptBuilder
from src.generator.generators.base import SimpleDocumentGenerator
from src.knowledge.knowledge_manager import RetrievedChunk
from src.knowledge.rag_retriever import RAGRetriever
from src.models.proposal import BidSection
from src.models.requirement import RequirementPoint


# --------------------------------------------------------------------------- #
# 桩件
# --------------------------------------------------------------------------- #
class _StubKM:
    """假知识库：返回固定命中。"""

    def search_across(self, kb_ids, query, top_k=5):  # noqa: ANN001
        return [
            RetrievedChunk(kb_id="company", content="我方具备CMMI3级认证。",
                           metadata={"source_file": "qualifications.json"},
                           distance=0.2),
            RetrievedChunk(kb_id="material", content="分层架构支持横向扩展。",
                           metadata={"source_file": "architecture.md"},
                           distance=0.3),
        ]

    def smart_search(self, query, context="", top_k=5):  # noqa: ANN001
        return self.search_across(None, query, top_k)


class _StubRAG:
    """假检索器：retrieve_with_citations 返回固定文本与引用。"""

    CITATIONS = [
        {"kb_id": "company", "source": "qualifications.json", "score": 0.8,
         "snippet": "我方具备CMMI3级认证。", "ref": "kb://company/qualifications.json#abc12345"},
    ]

    def retrieve_with_citations(self, query, kb_ids=None, context="", top_k=None):  # noqa: ANN001
        return "（参考内容）", list(self.CITATIONS)

    def retrieve(self, query, kb_ids=None, context="", top_k=None) -> str:  # noqa: ANN001
        text, _ = self.retrieve_with_citations(query, kb_ids=kb_ids, context=context)
        return text


class _StubLLM:
    """假 LLM：返回两章 Markdown。"""

    def call(self, task_type, system_prompt, user_prompt, tier=None) -> str:  # noqa: ANN001
        return "# 总体方案\n采用分层架构。\n# 性能保障\n支持1000并发。"


# --------------------------------------------------------------------------- #
# FR-026：检索 → 引用清单
# --------------------------------------------------------------------------- #
def test_retrieve_with_citations_builds_entries(config: AppConfig) -> None:
    retriever = RAGRetriever(config, _StubKM())

    text, citations = retriever.retrieve_with_citations("公司资质")

    assert "company" in text and "CMMI" in text          # 文本格式与旧 retrieve 一致
    assert len(citations) == 2
    first = citations[0]
    assert first["kb_id"] == "company"
    assert first["source"] == "qualifications.json"
    assert first["score"] == pytest.approx(0.8)
    assert first["ref"].startswith("kb://company/qualifications.json#")
    assert len(first["ref"].split("#")[1]) == 8          # 内容摘要哈希，稳定可追溯


def test_retrieve_delegates_and_stays_compatible(config: AppConfig) -> None:
    """旧 ``retrieve()`` 接口不变（文本相同），引用只是附带产出。"""
    retriever = RAGRetriever(config, _StubKM())

    text = retriever.retrieve("公司资质")

    assert "CMMI" in text


# --------------------------------------------------------------------------- #
# FR-026：单入口采集 → 工厂挂载 → 章节携带引用
# --------------------------------------------------------------------------- #
def test_factory_attaches_citations_to_sections(config, tmp_path: Path) -> None:
    """生成器里所有 self.retrieve() 的命中都进引用清单，工厂挂到章节上。

    用 DOC-02（CompanyIntroGenerator，走 SimpleDocumentGenerator 通用链路）验证。
    """
    factory = DocumentFactory(config, llm_router=_StubLLM(),
                              prompt_builder=PromptBuilder(),
                              rag_retriever=_StubRAG())
    context = GenerationContext(project_id="P1", output_dir=tmp_path,
                                requirements=[RequirementPoint(
                                    req_id="P-REQ-001", source_text="系统必须支持并发。",
                                    mandatory_level="MUST")])

    doc = factory.generate("DOC-02", context)

    assert doc.error_message is None
    assert doc.kb_citations, "文档级引用必须存在"
    assert doc.sections, "应有章节"
    for section in doc.sections:
        assert section.kb_citations, f"章节 {section.title} 应携带引用"


# --------------------------------------------------------------------------- #
# 持久化：kb_citations 随章节落库并可读回
# --------------------------------------------------------------------------- #
def test_citations_persist_round_trip(config, tmp_db) -> None:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    pid = pipeline.db.create_project("溯源项目", "c.pdf")
    sections = [BidSection(
        section_id="", title="总体方案", level=1, content="采用分层架构。",
        responding_req_ids=[f"{pid}-REQ-001"],
        kb_citations=[{"kb_id": "company", "source": "a.json", "score": 0.8,
                       "snippet": "CMMI3", "ref": "kb://company/a.json#x"}],
    )]
    pipeline.db.insert_bid_sections(pid, "DOC-06", 1, sections)

    loaded = pipeline.load_document_sections(pid, "DOC-06")

    assert loaded[0].kb_citations[0]["ref"] == "kb://company/a.json#x"
    assert loaded[0].responding_req_ids == [f"{pid}-REQ-001"]


# --------------------------------------------------------------------------- #
# FR-026：citation_report 溯源报告
# --------------------------------------------------------------------------- #
def test_citation_report_structure(config, tmp_db) -> None:
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    pid = pipeline.db.create_project("溯源项目2", "c2.pdf")
    req = RequirementPoint(req_id=f"{pid}-REQ-001", source_text="系统必须支持并发。",
                           description="并发要求", mandatory_level="MUST",
                           source_page=2, source_heading_path=["第二章", "2.1 性能"])
    pipeline.db.insert_requirements(pid, [req])
    pipeline.db.insert_bid_sections(pid, "DOC-06", 1, [BidSection(
        section_id="", title="性能保障", level=1, content="支持1000并发。",
        responding_req_ids=[req.req_id],
        kb_citations=[{"kb_id": "material", "source": "arch.md", "score": 0.7,
                       "snippet": "分层架构", "ref": "kb://material/arch.md#y"}],
    )])

    report = pipeline.citation_report(pid, "DOC-06")

    assert report["doc_type"] == "DOC-06"
    row = report["sections"][0]
    assert row["title"] == "性能保障"
    entry = row["responding"][0]
    assert entry["req_id"] == req.req_id
    assert "第二章" in entry["location"] and "第 3 页" in entry["location"]   # 0 基 → 人类页码
    assert entry["keywords"] is not None
    assert row["citations"][0]["ref"] == "kb://material/arch.md#y"
    assert report["kb_source_counts"] == {"arch.md": 1}


def test_citation_report_without_citations_is_honest(config, tmp_db) -> None:
    """未命中知识库的章节 citations 为空——如实呈现，不造假出处（D38）。"""
    from src.pipeline import BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    pid = pipeline.db.create_project("无引用项目", "c3.pdf")
    pipeline.db.insert_bid_sections(pid, "DOC-06", 1, [BidSection(
        section_id="", title="概述", level=1, content="概述内容。")])

    report = pipeline.citation_report(pid, "DOC-06")

    assert report["sections"][0]["citations"] == []
    assert report["kb_source_counts"] == {}

# --------------------------------------------------------------------------- #
# FR-044（实证 #21）：检索失败不再静默——重试一次 + rag_degraded 标记贯通
# 背景：2026-09-17 实测 Embedding 端点 502 → 检索静默失败 → 溯源为空且
# 无法区分"真没命中"和"服务挂了"。
# --------------------------------------------------------------------------- #
class _FlakyRAG:
    """第一次抛异常（模拟瞬时 502），第二次正常——验证重试可救回。"""

    def __init__(self) -> None:
        self.calls = 0

    def retrieve_with_citations(self, query, kb_ids=None, context="", top_k=None):  # noqa: ANN001
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Error code: 502 in query")
        return "（参考内容）", [_StubRAG.CITATIONS[0]]


class _DeadRAG:
    """始终失败——验证 rag_degraded 标记。"""

    def retrieve_with_citations(self, query, kb_ids=None, context="", top_k=None):  # noqa: ANN001
        raise RuntimeError("Error code: 502 in query")


def test_retrieve_retries_once_on_transient_failure(config, monkeypatch) -> None:
    """瞬时 502 → 自动重试一次并成功采集引用。"""
    from src.generator.generators.base import SimpleDocumentGenerator

    flaky = _FlakyRAG()
    gen = SimpleDocumentGenerator(config, llm_router=_StubLLM(),
                                  prompt_builder=PromptBuilder(), rag_retriever=flaky)
    monkeypatch.setattr("src.generator.generators.base.time.sleep", lambda s: None)

    text = gen.retrieve("公司资质")

    assert text == "（参考内容）"                       # 重试成功，返回正常参考文本
    assert flaky.calls == 2                            # 恰好重试一次
    assert gen._citations and "CMMI" in gen._citations[0]["snippet"]
    assert gen._rag_degraded is False


def test_retrieve_marks_degraded_when_retry_also_fails(config, monkeypatch) -> None:
    """重试仍失败 → 置降级标记（工厂会写进文档与操作日志）。"""
    from src.generator.generators.base import SimpleDocumentGenerator

    gen = SimpleDocumentGenerator(config, llm_router=_StubLLM(),
                                  prompt_builder=PromptBuilder(), rag_retriever=_DeadRAG())
    monkeypatch.setattr("src.generator.generators.base.time.sleep", lambda s: None)

    text = gen.retrieve("公司资质")

    assert text == "（无可用参考内容）"
    assert gen._rag_degraded is True
    assert gen._citations == []


def test_factory_propagates_rag_degraded_flag(config, tmp_path: Path) -> None:
    """降级标记必须贯通到 GeneratedDocument（页 2 据此提示）。"""
    factory = DocumentFactory(config, llm_router=_StubLLM(),
                              prompt_builder=PromptBuilder(),
                              rag_retriever=_DeadRAG())
    context = GenerationContext(project_id="P1", output_dir=tmp_path)

    doc = factory.generate("DOC-02", context)

    assert doc.rag_degraded is True
    assert doc.kb_citations == []


def test_factory_resets_degraded_flag_per_document(config, tmp_path: Path) -> None:
    """降级标记按文档独立（上一个文档失败不影响下一个）。"""
    factory = DocumentFactory(config, llm_router=_StubLLM(),
                              prompt_builder=PromptBuilder(),
                              rag_retriever=_StubRAG())
    context = GenerationContext(project_id="P1", output_dir=tmp_path)

    doc = factory.generate("DOC-02", context)

    assert doc.rag_degraded is False
    assert doc.kb_citations
