"""全交付物完整性：**16 种文档都能真的产出文件**（作品集/验收级要求）。

**为什么需要这条**：此前只有零星几种 Generator 有"真的生成一次"的测试
（投标函、服务承诺函等），其余只验证了"工厂能创建实例"。
对"功能完善"而言，**"注册了"不等于"跑得通"**——模板缺变量、导出器不匹配、
依赖参数没传等问题只有真跑一次才会暴露。

本文件用**替身 LLM + 替身检索器**（不联网、不加载嵌入模型）把 16 种文档各生成一遍，
断言：文档成功、产出文件存在且非空、章节/表格有内容。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.generator.document_factory import DocumentFactory
from src.models.requirement import RequirementPoint


class _StubRetriever:
    """替身检索器：不加载嵌入模型、不访问向量库。"""

    last_excluded_example = 0

    def retrieve_with_citations(self, query: str, kb_ids=None, context: str = "",
                                top_k=None) -> tuple[str, list]:
        return "（无可用参考内容）", []

    def retrieve(self, query: str, kb_ids=None, context: str = "", top_k=None) -> str:
        return "（无可用参考内容）"


@pytest.fixture()
def pipeline(config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


@pytest.fixture()
def project_with_requirements(pipeline) -> str:
    """建项目 + 写入需求点（生成上下文需要有内容，否则文档会"无题可答"）。"""
    project_id = pipeline.db.create_project("完整性测试项目", "complete.pdf",
                                            buyer_name="某某招标人")
    pipeline.db.insert_requirements(project_id, [
        RequirementPoint(req_id="REQ-001", source_text="系统必须支持不少于 1000 并发用户访问。",
                         description="支持 1000 并发", category="性能需求",
                         mandatory_level="MUST", has_numeric=True, numeric_detail="≥1000 并发"),
        RequirementPoint(req_id="REQ-002", source_text="系统应支持多租户管理。",
                         description="多租户管理", category="功能需求", mandatory_level="SHOULD"),
    ])
    return project_id


def test_all_16_documents_can_be_generated(pipeline, project_with_requirements: str,
                                           fake_router, tmp_path: Path) -> None:
    """16 种交付文档逐个生成：必须产出**真实文件**（docx/xlsx），而不是只创建对象。"""
    pipeline.factory.deps["llm_router"] = fake_router
    pipeline.factory.deps["rag_retriever"] = _StubRetriever()
    context = pipeline.build_generation_context(project_with_requirements)
    context.output_dir = tmp_path

    doc_types = list(pipeline.config.bid_document_types().keys())
    assert len(doc_types) == 16

    failed: list[str] = []
    for doc_type in doc_types:
        if doc_type == "DOC-15":
            # 真实依赖：模拟评标报告要评估**已落库的技术标章节**——
            # 因此先生成 DOC-06 并落库，再**重新构造上下文**（这正是真实使用顺序）。
            from src.generator.document_factory import BatchResult

            tech = pipeline.factory.generate("DOC-06", context)
            batch = BatchResult()
            batch.documents["DOC-06"] = tech
            pipeline._persist_sections(project_with_requirements, batch, 1)
            context = pipeline.build_generation_context(project_with_requirements)
            context.output_dir = tmp_path

        document = pipeline.factory.generate(doc_type, context)
        if not document.ok:
            failed.append(f"{doc_type}: {document.error_message}")
            continue
        path = Path(document.output_path or "")
        if not path.exists() or path.stat().st_size == 0:
            failed.append(f"{doc_type}: 产出文件缺失或为空（{document.output_path}）")
            continue
        # 内容非空：正文类文档看章节，表格类（偏离表，xlsx）以表格行为载体、无章节概念
        if not document.sections and not document.responding_req_ids \
                and path.suffix != ".xlsx":
            failed.append(f"{doc_type}: 未产出任何章节正文（产出文件：{path.name}）")

    assert not failed, "以下文档生成失败：\n" + "\n".join(failed)


def test_every_generator_declares_identity(pipeline) -> None:
    """每个 Generator 都要有 doc_type / key / name / 输出格式——避免"注册了但信息缺失"。"""
    problems: list[str] = []
    for doc_type in pipeline.config.bid_document_types():
        generator = pipeline.factory.create(doc_type)
        if not generator.doc_type or not generator.key or not generator.name:
            problems.append(f"{doc_type}: 缺少 doc_type/key/name")
        if generator.output_format not in ("docx", "xlsx"):
            problems.append(f"{doc_type}: 输出格式异常 {generator.output_format}")

    assert not problems, "；".join(problems)


def test_declared_prompt_templates_all_exist(pipeline) -> None:
    """声明了 Prompt 模板的文档，模板必须**真实存在**（避免"声明了却没有模板"到运行时才炸）。"""
    from src.generator.prompt_builder import PromptBuilder

    available = set(PromptBuilder().list_templates())
    missing: list[str] = []
    for doc_type in pipeline.config.bid_document_types():
        template = pipeline.factory.create(doc_type).prompt_template
        if template and template not in available:
            missing.append(f"{doc_type}→{template}")

    assert not missing, f"以下文档声明的模板不存在：{missing}"


def test_llm_free_documents_are_explicit(pipeline) -> None:
    """**不调 LLM** 的文档是刻意设计（纯模板/规则拼装），此处显式锁定，防止悄悄变多。

    当前三种：DOC-01 投标函（模板填充）、DOC-05 服务承诺函（按数值型需求承诺）、
    DOC-11 资质证明附件（从知识库取资质，无 LLM 生成）。
    """
    llm_free = {
        doc_type for doc_type in pipeline.config.bid_document_types()
        if pipeline.factory.create(doc_type).prompt_template == ""
    }

    assert llm_free == {"DOC-01", "DOC-05", "DOC-11"}
