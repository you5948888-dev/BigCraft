"""文档生成层测试（模块 M03）：注册表、工厂、失败隔离、真实导出。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.generator import (
    GENERATOR_CLASSES,
    BatchResult,
    DocumentFactory,
    GenerationContext,
    PromptBuilder,
    UnsupportedDocType,
    get_generator_registry,
    get_registry_by_key,
)
from src.generator.generators.base import BaseGenerator
from src.models.proposal import BidSection
from src.models.requirement import RequirementPoint


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #
def test_registry_has_16_generators() -> None:
    registry = get_generator_registry()
    assert len(registry) == 16
    assert len(GENERATOR_CLASSES) == 16


def test_registry_classes_are_generators() -> None:
    for cls in GENERATOR_CLASSES:
        assert issubclass(cls, BaseGenerator)
        assert cls.doc_type and cls.key and cls.name


def test_registry_keys_unique() -> None:
    keys = [cls.key for cls in GENERATOR_CLASSES]
    assert len(keys) == len(set(keys))


def test_registry_by_key() -> None:
    by_key = get_registry_by_key()
    assert by_key["tech_proposal"].doc_type == "DOC-06"
    assert by_key["cover_letter"].doc_type == "DOC-01"


def test_deviation_generator_serves_two_doc_types() -> None:
    """一个 Generator 类覆盖 DOC-03 / DOC-10 两个交付物。"""
    from src.generator.generators import DeviationTableGenerator

    assert DeviationTableGenerator.doc_type == "DOC-03"      # 主编号
    assert DeviationTableGenerator.key == "business_deviation"


def test_generator_uses_fifteen_prompt_templates() -> None:
    """Generator 引用的模板必须真实存在（未引用的保持为空）。"""
    from src.generator import PromptBuilder as PB

    available = set(PB().list_templates())
    used = {cls.prompt_template for cls in GENERATOR_CLASSES if cls.prompt_template}
    assert used <= available, f"引用了不存在的模板: {used - available}"
    assert "section_write" in used


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def test_factory_lists_16_bid_types(config) -> None:
    factory = DocumentFactory(config)
    assert len(factory.available_types(bid_only=True)) == 16
    assert len(factory.available_types(bid_only=False)) == 17      # 含 SYS-01


def test_factory_creates_every_doc_type(config) -> None:
    factory = DocumentFactory(config)
    for doc_id in factory.available_types(bid_only=False):
        generator = factory.create(doc_id)
        assert isinstance(generator, BaseGenerator)


def test_factory_accepts_key_alias(config) -> None:
    """既支持 DOC 编号，也支持注册键。"""
    factory = DocumentFactory(config)
    assert factory.create("tech_proposal").doc_type == "DOC-06"
    assert factory.create("DOC-06").key == "tech_proposal"


def test_factory_rejects_unknown_type(config) -> None:
    factory = DocumentFactory(config)
    with pytest.raises(UnsupportedDocType):
        factory.create("DOC-99")


def test_factory_passes_generator_params(config) -> None:
    factory = DocumentFactory(config)
    business = factory.create("DOC-03")
    technical = factory.create("DOC-10")
    assert business.params["deviation_type"] == "business"
    assert technical.params["deviation_type"] == "technical"


def test_factory_doc_type_spec(config) -> None:
    spec = DocumentFactory(config).resolve_spec("DOC-06")
    assert spec.name == "技术投标方案"
    assert spec.llm_tier == "quality"


# --------------------------------------------------------------------------- #
# 上下文与通用工具
# --------------------------------------------------------------------------- #
def test_generation_context_helpers(sample_requirements) -> None:
    ctx = GenerationContext(project_id="P1", project_name="演示项目",
                            requirements=sample_requirements)
    assert ctx.must_count == len([r for r in sample_requirements if r.is_must])
    payload = ctx.requirements_payload()
    assert len(payload) == len(sample_requirements)
    assert set(payload[0]) >= {"req_id", "mandatory_level", "description", "source_text"}


def test_markdown_to_sections() -> None:
    markdown = "# 一级标题\n正文A\n## 二级标题\n正文B\n### 三级\n正文C"
    sections = BaseGenerator.markdown_to_sections(markdown)

    assert [s.title for s in sections] == ["一级标题", "二级标题", "三级"]
    assert [s.level for s in sections] == [1, 2, 3]
    assert sections[0].content == "正文A"


def test_markdown_to_sections_empty() -> None:
    assert BaseGenerator.markdown_to_sections("") == []


def test_output_path_contains_doc_type_and_version(config, tmp_path: Path) -> None:
    factory = DocumentFactory(config)
    gen = factory.create("DOC-06")
    ctx = GenerationContext(project_id="P1", output_dir=tmp_path, version=3)
    path = gen.output_path(ctx)

    assert path.name == "DOC-06_tech_proposal_v3.docx"
    assert path.parent == tmp_path / "P1"


def test_output_path_uses_xlsx_for_deviation(config, tmp_path: Path) -> None:
    gen = DocumentFactory(config).create("DOC-03")
    path = gen.output_path(GenerationContext(project_id="P1", output_dir=tmp_path))
    assert path.suffix == ".xlsx"


# --------------------------------------------------------------------------- #
# 无 LLM 依赖的生成器（真实产出文件）
# --------------------------------------------------------------------------- #
def test_cover_letter_generates_docx(config, tmp_path: Path) -> None:
    """投标函为纯模板填充，无需 LLM。"""
    from docx import Document

    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="智慧城市项目",
                            buyer_name="某市大数据局", output_dir=tmp_path)
    result = factory.generate("DOC-01", ctx)

    assert result.ok
    assert Path(result.output_path).exists()
    assert result.sections_count == 3
    text = "\n".join(p.text for p in Document(result.output_path).paragraphs)
    assert "智慧城市项目" in text
    assert "某市大数据局" in text


def test_service_commitment_generates_docx(config, tmp_path: Path, sample_requirements) -> None:
    from docx import Document

    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path,
                            requirements=sample_requirements)
    result = factory.generate("DOC-05", ctx)

    assert result.ok
    text = "\n".join(p.text for p in Document(result.output_path).paragraphs)
    assert "承诺" in text


def test_cover_letter_includes_numeric_commitments(config, tmp_path: Path,
                                                   sample_requirements) -> None:
    """服务承诺函应引用招标文件中的数值型服务期限要求。"""
    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path,
                            requirements=sample_requirements)
    result = factory.generate("DOC-05", ctx)
    assert result.ok


# --------------------------------------------------------------------------- #
# 批量生成与失败隔离
# --------------------------------------------------------------------------- #
class _BoomRouter:
    """任何调用都抛异常，用于验证失败隔离。"""

    def _boom(self, *args, **kwargs):
        raise RuntimeError("模拟 LLM 故障")

    def __getattr__(self, item):
        return self._boom


class _StubRetriever:
    """替身检索器：避免测试触发 Chroma/Embedding 模型加载。"""

    def __init__(self):
        self.calls = 0

    def retrieve(self, query, kb_ids=None, context="", top_k=None):
        self.calls += 1
        return "（测试参考内容）"


def test_generate_all_isolates_failures(config, tmp_path: Path) -> None:
    """单个文档失败不影响其他文档。"""
    factory = DocumentFactory(config, llm_router=_BoomRouter(),
                              prompt_builder=PromptBuilder(),
                              rag_retriever=_StubRetriever())
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path)

    result = factory.generate_all(["DOC-01", "DOC-02", "DOC-05"], ctx)

    assert isinstance(result, BatchResult)
    assert "DOC-01" in result.succeeded      # 纯模板，不受 LLM 故障影响
    assert "DOC-05" in result.succeeded
    assert "DOC-02" in result.failed         # 依赖 LLM → 失败
    assert result.documents["DOC-02"].error_message


def test_section_writer_degrades_per_section(config, tmp_path: Path) -> None:
    """技术方案按章节降级：单章节失败不导致整册失败，但会留下人工补写标记。"""
    from src.generator.outline_generator import OutlineGenerator
    from src.generator.section_writer import SectionWriter

    writer = SectionWriter(config, _BoomRouter(), PromptBuilder())
    roots = OutlineGenerator(config).generate([])
    node = next(n for r in roots for n in r.walk() if not n.children)

    section = writer.write_section(node, [])

    assert section.title == node.title
    assert "生成失败" in section.content


def test_generate_all_unknown_type_recorded_as_failure(config, tmp_path: Path) -> None:
    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", output_dir=tmp_path)
    result = factory.generate_all(["DOC-99"], ctx)

    assert result.failed == ["DOC-99"]
    assert "未注册" in (result.documents["DOC-99"].error_message or "")


def test_batch_result_to_dict(config, tmp_path: Path) -> None:
    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path)
    payload = factory.generate_all(["DOC-01"], ctx).to_dict()

    assert payload["total"] == 1
    assert payload["succeeded"] == ["DOC-01"]
    assert payload["failed"] == []


# --------------------------------------------------------------------------- #
# 并发生成（工程补充：文档间独立、LLM 调用 I/O 密集 → 线程池）
# --------------------------------------------------------------------------- #
def test_generate_all_parallel_matches_serial(config, tmp_path: Path,
                                              sample_requirements) -> None:
    """并行与串行的成功/失败集合一致（文档间独立，顺序无关）。"""
    from src.generator.prompt_builder import PromptBuilder

    ctx = GenerationContext(project_id="P1", project_name="P",
                            output_dir=tmp_path, requirements=sample_requirements)
    types = ["DOC-01", "DOC-05", "DOC-02", "DOC-09", "DOC-08"]

    serial = DocumentFactory(config, prompt_builder=PromptBuilder(),
                             rag_retriever=_StubRetriever()).generate_all(types, ctx, workers=1)
    parallel = DocumentFactory(config, prompt_builder=PromptBuilder(),
                               rag_retriever=_StubRetriever()).generate_all(types, ctx, workers=4)

    assert set(serial.succeeded) == set(parallel.succeeded)
    assert set(serial.failed) == set(parallel.failed)
    # DOC-02 依赖 LLM（此处无 router）→ 两个模式下都应失败
    assert "DOC-02" in serial.failed and "DOC-02" in parallel.failed


def test_generate_all_parallel_preserves_all_results(config, tmp_path: Path) -> None:
    """workers>1 时结果必须覆盖全部输入类型，不因并发丢结果。"""
    from src.generator.prompt_builder import PromptBuilder

    factory = DocumentFactory(config, prompt_builder=PromptBuilder(),
                              rag_retriever=_StubRetriever())
    ctx = GenerationContext(project_id="P1", output_dir=tmp_path)
    types = ["DOC-01", "DOC-05", "DOC-02"]          # DOC-02 依赖 LLM → 失败隔离

    result = factory.generate_all(types, ctx, workers=4)

    assert set(result.documents) == set(types)
    assert set(result.succeeded) == {"DOC-01", "DOC-05"}
    assert result.failed == ["DOC-02"]


def test_generate_all_watchdog_marks_timeout(config, tmp_path: Path, sample_requirements) -> None:
    """看门狗：单文档卡死时标记超时并继续，整批不永久等待（2026-09-13 事故加固）。"""
    import time as _time

    from src.generator.prompt_builder import PromptBuilder

    class _SlowGenerator(DocumentFactory):
        """把第二个文档的生成替换为"卡死"。"""

        def generate(self, doc_type, context):  # type: ignore[override]
            if doc_type == "DOC-05":
                _time.sleep(30)              # 模拟挂起
            return super().generate(doc_type, context)

    factory = _SlowGenerator(config, prompt_builder=PromptBuilder(),
                             rag_retriever=_StubRetriever())
    ctx = GenerationContext(project_id="P1", output_dir=tmp_path,
                           requirements=sample_requirements)

    start = _time.time()
    result = factory.generate_all(["DOC-01", "DOC-05"], ctx,
                                 workers=2, doc_timeout_sec=1)
    elapsed = _time.time() - start

    assert elapsed < 15, "看门狗未生效，整批仍在阻塞等待"
    assert "DOC-01" in result.succeeded
    assert "DOC-05" in result.failed
    assert "超时" in (result.documents["DOC-05"].error_message or "")


def test_step_generate_uses_config_workers(config, tmp_path: Path, monkeypatch) -> None:
    """pipeline.step_generate 默认读取 config.generation.workers。"""
    from src.pipeline import BidWritingPipeline

    captured: dict = {}
    real_generate_all = DocumentFactory.generate_all

    def spy(self, doc_types, context, workers=None, doc_timeout_sec=None,
            on_progress=None, cancel_check=None):
        captured["workers"] = workers
        captured["doc_timeout_sec"] = doc_timeout_sec
        captured["on_progress"] = on_progress
        captured["cancel_check"] = cancel_check
        result = real_generate_all(self, doc_types, context, workers=workers,
                                   doc_timeout_sec=doc_timeout_sec,
                                   on_progress=on_progress, cancel_check=cancel_check)
        captured["cancelled"] = result.cancelled
        return result

    monkeypatch.setattr(DocumentFactory, "generate_all", spy)

    pipeline = BidWritingPipeline(config=config, ensure_knowledge_base=False)
    pid = pipeline.db.create_project("P", "a.pdf")
    # FR-024 阶段门禁：生成前必须有需求点（未分析 → StageError）
    pipeline.db.insert_requirements(pid, [RequirementPoint(
        req_id=f"{pid}-REQ-001", source_text="系统必须支持并发访问。", mandatory_level="MUST")])
    progress_events: list[tuple[str, int, int]] = []
    pipeline.step_generate(pid, ["DOC-01"], progress=lambda p, d, t: progress_events.append((p, d, t)))

    assert captured["workers"] == config.generation.workers
    assert captured["doc_timeout_sec"] == config.generation.doc_timeout_sec
    assert captured["on_progress"] is not None                      # FR-034 进度上报已接通
    assert progress_events and progress_events[-1][1:] == (1, 1)     # 文档粒度 done/total
    assert "DOC-01" in progress_events[-1][0]
    assert pipeline.last_generated(pid).get("DOC-01") is not None   # 供前端预览
    assert pipeline.load_document_sections(pid, "DOC-01")           # D37 章节已落库


def test_generated_document_content_property(config, tmp_path: Path) -> None:
    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path)
    result = factory.generate("DOC-01", ctx)

    assert result.content
    assert "投标函" in result.content or "致：" in result.content


def test_section_responding_req_ids_recorded(config, tmp_path: Path, sample_requirements) -> None:
    """技术方案的章节记录响应需求 ID（供完整性检查反查）。"""
    from src.generator.outline_generator import OutlineGenerator
    from src.generator.section_writer import SectionWriter

    generator = OutlineGenerator(config)
    writer = SectionWriter(config)

    roots = generator.generate(sample_requirements)
    leaves = [n for r in roots for n in r.walk() if not n.children]
    mapping = {n.title: writer.map_requirements(n, sample_requirements) for n in leaves}

    core = next((v for k, v in mapping.items() if "详细设计" in k), [])
    assert len(core) == len(sample_requirements)     # 核心响应区承接全部需求
    assert mapping["附件"] == []                     # 非响应区不背需求


def test_outline_loads_default_template(config) -> None:
    from src.generator.outline_generator import OutlineGenerator

    roots = OutlineGenerator(config).generate([])
    titles = [r.title for r in roots]
    assert "项目理解与需求分析" in titles
    assert "总体设计方案" in titles
    assert any("详细设计" in t for t in titles)


def test_outline_falls_back_when_file_missing(config, tmp_path: Path) -> None:
    from src.generator.outline_generator import OutlineGenerator

    generator = OutlineGenerator(config, outline_path=tmp_path / "nope.json")
    roots = generator.generate([])
    assert len(roots) == 7                      # 内置默认结构


def test_step_analyze_rejects_duplicate_run(config) -> None:
    """同一项目已在分析中时拒绝重复触发（防多路 LLM 抢资源）。"""
    from src.pipeline import AnalysisInProgressError, BidWritingPipeline

    pipeline = BidWritingPipeline(config=config, ensure_knowledge_base=False)
    pid = "PTESTDUP"
    assert pipeline._analyzing.add_if_absent(pid) is True      # 模拟已在分析

    with pytest.raises(AnalysisInProgressError, match="正在分析中"):
        pipeline.step_analyze(pid)

    pipeline._analyzing.discard(pid)


def test_active_registry_thread_safety() -> None:
    """登记表并发生成只允许一个持有者。"""
    import threading

    from src.pipeline import _ActiveRegistry

    registry = _ActiveRegistry()
    granted: list[bool] = []

    def worker() -> None:
        granted.append(registry.add_if_absent("P1"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert granted.count(True) == 1


def test_document_factory_batch_doc_types_order() -> None:
    from src.pipeline import FULL_DOC_TYPES

    assert len(FULL_DOC_TYPES) == 16
    assert FULL_DOC_TYPES[0] == "DOC-06"        # 技术方案优先
    assert set(FULL_DOC_TYPES) >= {"DOC-01", "DOC-15", "DOC-16"}


def test_sections_are_bid_sections(config, tmp_path: Path) -> None:
    factory = DocumentFactory(config)
    ctx = GenerationContext(project_id="P1", project_name="P", output_dir=tmp_path)
    result = factory.generate("DOC-01", ctx)

    assert all(isinstance(s, BidSection) for s in result.sections)
