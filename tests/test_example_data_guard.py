"""示例数据隔离（C24/FR-031 的可执行部分）。

**要解决的问题**：知识库里目前**没有真实资料**（企业库文件带 `_example: true`）。
此前这些示例资质会被检索出来、注进 Prompt、写进标书——**生成结果看起来完全正常**，
却把"示例资质"当成了"我方资质"（实证 #19 的风险，直到真实成稿复核才被看见）。

**本批次的处置**（三段，全部可验证）：

1. **摄取时打标**：`_example` → 向量库元数据 `is_example`；
2. **检索时默认排除**：`knowledge.exclude_example_data: true`（默认值）→
   宁可"引用为空"（如实），也不写示例资质；并**统计被排除条数**，页面如实说明；
3. **若显式允许**（演示用）：引用带 `example: true` + Prompt 里加"不得作为我方资质写入"标注。

⚠ 注意：元数据只在**重建索引**后才存在（老索引没有 `is_example`）→ 换版本后需 `run.py kb-rebuild`。
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from src.knowledge.ingestion import KnowledgeIngestor
from src.knowledge.knowledge_manager import RetrievedChunk
from src.knowledge.rag_retriever import EXAMPLE_INJECT_NOTE, RAGRetriever


def _chunk(source: str, example: bool, content: str = "内容",
           distance: float = 0.1) -> RetrievedChunk:
    """构造检索命中：`score` 是 `1 - distance`，故 distance 越小越相关。"""
    return RetrievedChunk(kb_id="company", content=content, distance=distance,
                          metadata={"source_file": source, "is_example": example})


# --------------------------------------------------------------------------- #
# 1. 摄取打标
# --------------------------------------------------------------------------- #
def test_ingestion_marks_example_records(config, tmp_path: Path) -> None:
    """`_example: true` 必须变成向量库元数据 `is_example`，且内部 `_` 字段不进元数据。"""
    path = tmp_path / "qualifications.json"
    path.write_text(json.dumps([
        {"id": "Q-001", "name": "ISO27001", "_example": True, "_note": "示例数据"},
        {"id": "Q-002", "name": "CMMI5 认证"},
    ], ensure_ascii=False), encoding="utf-8")

    documents = KnowledgeIngestor(config).build_documents("company", path)

    assert len(documents) == 2
    first, second = documents
    assert first["metadata"]["is_example"] is True
    assert second["metadata"]["is_example"] is False
    assert "_note" not in first["metadata"] and "_example" not in first["metadata"]


def test_ingestion_marks_file_level_example(config, tmp_path: Path) -> None:
    """文件顶层写 `_example` 时，文件内所有条目都算示例数据。"""
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"_example": True, "id": "C-001", "name": "某某案例"},
                               ensure_ascii=False), encoding="utf-8")

    documents = KnowledgeIngestor(config).build_documents("company", path)

    assert documents and documents[0]["metadata"]["is_example"] is True


# --------------------------------------------------------------------------- #
# 2. 检索侧默认排除（+ 如实统计）
# --------------------------------------------------------------------------- #
class _StubKnowledgeManager:
    """检索器替身：只提供检索入口，行为由测试注入。"""

    def search_across(self, kb_ids, query, top_k: int = 5) -> list[RetrievedChunk]:
        return []

    def smart_search(self, query, context: str = "", top_k: int = 5) -> list[RetrievedChunk]:
        return []


def _retriever_with(config, chunks: list[RetrievedChunk], **overrides) -> RAGRetriever:
    stub = _StubKnowledgeManager()
    retriever = RAGRetriever(config, knowledge_manager=stub)
    stub.search_across = lambda kb_ids, query, top_k=5: list(chunks)     # type: ignore[method-assign]
    stub.smart_search = lambda query, context="", top_k=5: list(chunks)  # type: ignore[method-assign]
    if overrides:
        retriever.exclude_example = overrides.get("exclude_example", retriever.exclude_example)
    return retriever


def test_retrieval_excludes_example_data_by_default(config) -> None:
    """默认配置下：示例数据**不参与生成**，且被排除的条数可被如实报告。"""
    retriever = _retriever_with(config, [_chunk("qualifications.json", True),
                                         _chunk("compliance_rules.json", False)])

    chunks = retriever.retrieve_chunks("资质")

    assert [c.metadata["source_file"] for c in chunks] == ["compliance_rules.json"]
    assert retriever.last_excluded_example == 1


def test_retrieval_can_include_example_for_demo(config) -> None:
    """显式允许示例数据（演示检索链路）时：条目返回，但引用必须带 `example` 标注。"""
    retriever = _retriever_with(config, [_chunk("qualifications.json", True)],
                               exclude_example=False)

    text, citations = retriever.retrieve_with_citations("资质")

    assert len(citations) == 1
    assert citations[0]["example"] is True
    assert EXAMPLE_INJECT_NOTE in text          # Prompt 里明确禁止当作真实资质使用
    assert retriever.last_excluded_example == 0


def test_default_config_excludes_example_data(config) -> None:
    """默认必须是"排除"——这是"知识库无真实资料"下的安全默认值。"""
    assert config.knowledge.exclude_example_data is True


def test_exclusion_happens_before_threshold_fallback(config) -> None:
    """排除必须发生在**阈值兜底之前**，否则"低于阈值则保留前 N 条"会把示例数据捡回来。"""
    low = RetrievedChunk(kb_id="company", content="示例资质", distance=0.9,
                         metadata={"source_file": "qualifications.json", "is_example": True})
    retriever = _retriever_with(config, [low])

    assert retriever.retrieve_chunks("资质") == []
    assert retriever.last_excluded_example == 1


# --------------------------------------------------------------------------- #
# 3. 结果贯通：工厂把"排除条数"带进生成结果
# --------------------------------------------------------------------------- #
def test_factory_transfers_example_excluded(config) -> None:
    """生成器累计的"被排除示例条数"必须出现在文档对象上（供页面/日志如实说明）。"""
    from src.generator.document_factory import DocumentFactory
    from src.models.proposal import GeneratedDocument

    class _FakeGenerator:
        doc_type = "DOC-06"
        key = "tech_proposal"
        name = "技术投标方案"
        _citations: list = []
        _rag_degraded = False
        _example_excluded = 3

        def generate(self, context):
            # 真实生成器在检索过程中累计"被排除示例条数"，这里模拟同一行为
            self._example_excluded = 3
            return GeneratedDocument(doc_type=self.doc_type, name=self.name,
                                     output_path="", sections=[])

    factory = DocumentFactory(config)
    factory.create = lambda doc_type: _FakeGenerator()      # type: ignore[method-assign]
    from src.generator.generators.base import GenerationContext

    document = factory.generate("DOC-06", GenerationContext(project_id="p"))

    assert document.example_excluded == 3


def test_disabling_guard_requires_config_change(config) -> None:
    """改配置即可切换（原则 1：不改代码）——`exclude_example_data=false` 时保留示例条目。"""
    permissive = replace(config.knowledge, exclude_example_data=False)
    stub = _StubKnowledgeManager()
    retriever = RAGRetriever(replace(config, knowledge=permissive), knowledge_manager=stub)
    stub.smart_search = lambda query, context="", top_k=5: [_chunk("a.json", True)]  # type: ignore[method-assign]

    assert len(retriever.retrieve_chunks("资质")) == 1
