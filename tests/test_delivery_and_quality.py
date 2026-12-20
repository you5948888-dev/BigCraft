"""批次 3-1 / 3-2 / 3-3 测试（2026-09-17）。

覆盖三件事（对应用户"全做"的三个批次）：

- **3-2 交付形态**：分册合并成"一本标书"（FR-053）——从**数据库章节**合并、
  分册归类、缺失文档如实报告、内部材料默认不并入、zip 打包；
- **3-1 生成质量**：大纲可视化编辑并按编辑后大纲生成（FR-050）、
  评分点覆盖校验（FR-051，零 LLM）、章节字数目标（FR-052）；
- **3-3 运行保障**：协作式取消（FR-054）、token 用量与成本估算（FR-055）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.models.proposal import BidSection


@pytest.fixture()
def pipeline(config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


@pytest.fixture()
def project(pipeline) -> str:
    return pipeline.db.create_project("交付与质量测试项目", "delivery.pdf")


@pytest.fixture()
def offline_rag(monkeypatch):
    """离线化检索（测试不该依赖内网 Embedding）。"""
    from src.knowledge.rag_retriever import RAGRetriever

    monkeypatch.setattr(
        RAGRetriever, "retrieve_with_citations",
        lambda self, query, kb_ids=None, context="": ("（无可用参考内容）", []))


def _sections(prefix: str, count: int = 2) -> list[BidSection]:
    return [BidSection(section_id=f"{prefix}-S{i}", title=f"{prefix} 章节{i}",
                       level=2, content=f"{prefix} 正文{'内容' * 60}")
            for i in range(1, count + 1)]


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-2 交付形态：分册合并 + 打包（FR-053）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_assemble_builds_volumes_from_database(pipeline, project: str, tmp_path: Path) -> None:
    """按分册合并：文档进对应册、封面/目录/页眉齐全、结果如实回报。"""
    from docx import Document

    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections("技术"))
    pipeline.db.insert_bid_sections(project, "DOC-01", 1, _sections("商务"))

    result = pipeline.assemble_bid(project)
    volumes = {v["name"]: v for v in result["volumes"]}

    assert "技术标" in volumes and "商务标" in volumes
    assert volumes["技术标"]["docs"] == ["DOC-06"]
    assert volumes["商务标"]["docs"] == ["DOC-01"]
    assert "资格标" in result["empty_volumes"]           # 没有文档 → 不产出空册
    assert result["skipped_inner"]                       # 内部材料默认不并入

    tech_path = Path(volumes["技术标"]["path"])
    assert tech_path.exists() and tech_path.name == "标书_技术标.docx"
    doc = Document(str(tech_path))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "DOC-06" in text and "技术投标方案" in text     # 文档标题
    assert "技术 章节1" in text                            # 章节内容已并入
    assert "TOC" in doc.element.xml                       # 目录域在位
    assert doc.sections[0].header.paragraphs[0].text      # 页眉（项目名）


def test_assemble_reports_missing_and_inner_option(pipeline, project: str) -> None:
    """表格/表单类文档**如实报告**未并入；内部材料可显式要求并入。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections("技术"))
    pipeline.db.insert_bid_sections(project, "DOC-15", 1, _sections("内部"))

    result = pipeline.assemble_bid(project)
    tech = next(v for v in result["volumes"] if v["name"] == "技术标")
    assert "DOC-07" in tech["missing"]                   # 未生成 → 如实列出，不编内容

    with_inner = pipeline.assemble_bid(project, include_inner=True)
    assert any(v["name"].startswith("内部") for v in with_inner["volumes"])
    assert with_inner["skipped_inner"] == []


def test_package_outputs_zips_artifacts(pipeline, project: str) -> None:
    """打包：zip 内含全部产物，且不把 zip 自身装进去。"""
    import zipfile

    from src.pipeline import DEFAULT_OUTPUT_DIR

    target = DEFAULT_OUTPUT_DIR / project
    target.mkdir(parents=True, exist_ok=True)
    (target / "DOC-06_技术.docx").write_bytes(b"x" * 128)
    (target / "DOC-01_投标函.docx").write_bytes(b"y" * 64)
    try:
        path = pipeline.package_outputs(project)
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    finally:
        for file in target.glob("*"):
            file.unlink()
        target.rmdir()

    assert sorted(names) == ["DOC-01_投标函.docx", "DOC-06_技术.docx"]


def test_package_refuses_empty_dir(pipeline, project: str) -> None:
    with pytest.raises(ValueError, match="产物目录"):
        pipeline.package_outputs(project)


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-1A 大纲编辑（FR-050）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_outline_roundtrip_flat_items() -> None:
    """扁平条目 ↔ 大纲树：层级、父子、空标题剔除、顺序都对。"""
    from src.generator.outline_generator import items_to_nodes, nodes_to_items

    items = [{"title": "项目理解", "level": 1}, {"title": "背景理解", "level": 2},
             {"title": "   ", "level": 2}, {"title": "总体设计", "level": 1}]
    nodes = items_to_nodes(items)

    assert [n.title for n in nodes] == ["项目理解", "总体设计"]
    assert [c.title for c in nodes[0].children] == ["背景理解"]      # 空标题被剔除
    assert nodes_to_items(nodes) == [
        {"title": "项目理解", "level": 1},
        {"title": "背景理解", "level": 2},
        {"title": "总体设计", "level": 1},
    ]


def test_default_outline_is_available(pipeline, project: str) -> None:
    """未自定义时给出默认模板大纲（供页面首屏展示与"恢复默认"）。"""
    items = pipeline.load_outline(project)

    assert items and all(item["title"] for item in items)
    assert pipeline.outline_source(project) == "default"


def test_save_load_reset_outline(pipeline, project: str) -> None:
    """保存 → 生成时按自定义大纲 → 恢复默认（不动全局模板文件）。"""
    count = pipeline.save_outline(project, [
        {"title": "一、需求理解", "level": 1},
        {"title": "二、技术方案", "level": 1},
        {"title": "3.1 架构设计", "level": 2},
    ])

    assert count == 3
    assert pipeline.outline_source(project) == "custom"
    assert [i["title"] for i in pipeline.load_outline(project)] == [
        "一、需求理解", "二、技术方案", "3.1 架构设计"]
    actions = [row["action"] for row in pipeline.db.query_operation_logs(project)]
    assert "edit_outline" in actions                         # 留痕

    assert pipeline.reset_outline(project) == 1
    assert pipeline.outline_source(project) == "default"


def test_save_outline_rejects_empty(pipeline, project: str) -> None:
    with pytest.raises(ValueError, match="不能为空"):
        pipeline.save_outline(project, [{"title": "  ", "level": 1}])


def test_generation_uses_custom_outline(pipeline, project: str, monkeypatch,
                                        offline_rag) -> None:
    """**按编辑后大纲生成**：章节标题 = 自定义大纲的末级标题。"""
    from src.models.requirement import RequirementPoint

    pipeline.db.insert_requirements(project, [RequirementPoint(
        req_id=f"{project}-REQ-001", source_text="系统必须支持并发访问。",
        mandatory_level="MUST")])
    pipeline.save_outline(project, [
        {"title": "甲、项目理解", "level": 1},
        {"title": "乙、技术方案", "level": 1},
    ])
    monkeypatch.setattr(pipeline.llm_router, "write_section",
                        lambda system, user: "按自定义大纲生成的正文" * 10)

    result = pipeline.step_generate(project, ["DOC-06"])
    sections = pipeline.load_document_sections(project, "DOC-06")

    assert result["succeeded"] == ["DOC-06"]
    assert [s.title for s in sections] == ["甲、项目理解", "乙、技术方案"]


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-1B 评分点覆盖校验（FR-051）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_scoring_coverage_three_states() -> None:
    """标题承接=已覆盖；仅正文提及=疑似覆盖；都没命中=未覆盖，且**按分值加权**。"""
    from src.analyzer.scoring_analyzer import ScoringItem
    from src.checker.scoring_coverage import ScoringCoverageChecker

    items = [
        ScoringItem(section_name="总体架构", max_score=10, scoring_factors=["架构合理性"]),
        ScoringItem(section_name="实施进度安排", max_score=5, scoring_factors=["进度计划"]),
        ScoringItem(section_name="售后服务网点", max_score=5, scoring_factors=["网点覆盖"]),
    ]
    sections = [
        BidSection(section_id="S1", title="总体架构", level=2,
                   content="本章说明架构设计。"),
        BidSection(section_id="S2", title="第三章 项目执行", level=2,
                   content="本章给出实施进度安排与进度计划表，明确各阶段里程碑。"),
    ]
    report = ScoringCoverageChecker().check(items, sections)

    by_name = {i.section_name: i for i in report.items}
    assert by_name["总体架构"].status == "covered"
    assert by_name["实施进度安排"].status == "partial"
    assert by_name["售后服务网点"].status == "missing"
    assert (report.covered, report.partial, report.missing) == (1, 1, 1)
    # 10 分满分 + 5 分半分 = 12.5 / 20 = 62.5%
    assert report.total_score == 20 and report.covered_score == 12.5
    assert report.coverage_rate == 62.5
    assert report.gap_items()[0].section_name == "售后服务网点"


def test_scoring_coverage_reports_position(pipeline, project: str) -> None:
    """覆盖率报告落操作日志（可复盘"哪次检查发现了缺口"）。"""
    from src.analyzer.scoring_analyzer import ScoringItem

    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections("技术"))
    pipeline._scoring[project] = [ScoringItem(section_name="技术方案完整性", max_score=15)]

    payload = pipeline.scoring_coverage(project, doc_type="DOC-06")

    assert payload["total_items"] == 1
    assert payload["checked_sections"] == 2
    actions = [row["action"] for row in pipeline.db.query_operation_logs(project)]
    assert "scoring_coverage" in actions


def test_scoring_coverage_without_items_is_honest() -> None:
    """没有评分项时返回空报告（不编造覆盖率）。"""
    from src.checker.scoring_coverage import ScoringCoverageChecker

    report = ScoringCoverageChecker().check([], [BidSection(
        section_id="S1", title="任意", level=1, content="内容")])

    assert report.total_items == 0 and report.coverage_rate == 0.0
    assert report.to_dict()["items"] == []


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-1C 章节字数目标（FR-052）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_word_guidance_injected_into_prompt(config) -> None:
    """字数目标作为"补充要求"注入 Prompt；人工备注与其合并。"""
    from src.generator.section_writer import SectionWriter

    writer = SectionWriter(config)
    guidance = writer._word_guidance("补上可用性承诺")

    assert f"{config.generation.section_target_words} 字" in guidance
    assert "补上可用性承诺" in guidance
    assert "不得为凑字数堆砌空话" in guidance


def test_attention_uses_configured_min_words(pipeline, project: str) -> None:
    """偏薄判定使用配置阈值（而非硬编码），并在提示里写清期望字数。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="太短的一章", level=1, content="太短"),
    ])

    items = pipeline.sections_needing_attention(project)

    assert items and items[0]["min_words"] == pipeline.config.generation.section_min_words
    assert "正文偏薄" in items[0]["issue"]
    assert str(items[0]["chars"]) in items[0]["issue"]


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-3A 协作式取消（FR-054）
# ═══════════════════════════════════════════════════════════════════════════ #
def test_context_cancel_check_raises() -> None:
    """检查点：context 上的 cancel_check 命中即抛 GenerationCancelled。"""
    from src.generator.generators.base import GenerationCancelled, GenerationContext

    context = GenerationContext(project_id="P1", extra={"cancel_check": lambda: True})
    with pytest.raises(GenerationCancelled):
        context.ensure_not_cancelled()

    GenerationContext(project_id="P1").ensure_not_cancelled()          # 无检查点 → 通过
    GenerationContext(project_id="P1",
                      extra={"cancel_check": lambda: False}).ensure_not_cancelled()


def test_cancelled_generation_keeps_result_honest(pipeline, project: str,
                                                  offline_rag) -> None:
    """取消：结果标记 cancelled、失败原因写明"被取消"、项目状态退回可重试。"""
    from src.models.requirement import RequirementPoint

    pipeline.db.insert_requirements(project, [RequirementPoint(
        req_id=f"{project}-REQ-001", source_text="系统必须支持并发访问。",
        mandatory_level="MUST")])

    result = pipeline.step_generate(project, ["DOC-06"],
                                    cancel_check=lambda: True)

    assert result["cancelled"] is True
    assert result["succeeded"] == []
    assert "取消" in (result["results"]["DOC-06"]["error"] or "")
    status = pipeline.db.get_project(project)["status"]
    assert status == "parsed"                 # 全部失败 → 退回可重试状态


# ═══════════════════════════════════════════════════════════════════════════ #
# 3-3B token 用量与成本（FR-055）
# ═══════════════════════════════════════════════════════════════════════════ #
class _FakeResponse:
    """最小响应替身（langchain 的 usage_metadata 形态）。"""

    def __init__(self, prompt: int, completion: int) -> None:
        self.content = "内容"
        self.usage_metadata = {"input_tokens": prompt, "output_tokens": completion}


def _llm_config(pricing: dict | None = None):
    from src.config import LLMConfig, ModelConfig

    return LLMConfig(
        models={"fast": ModelConfig(model_name="deepseek-flash", temperature=0.1,
                                    max_tokens=1024, supports_temperature=True)},
        routing={"section_writing": "fast"}, retry_times=1, retry_delay_sec=0.01,
        request_timeout_sec=30, json_fallback_to_fast=True, api_key="k",
        base_url="http://x/v1", pricing=pricing or {},
    )


def test_usage_accumulates_by_tier() -> None:
    """按档位累计 token；未配置单价时**只统计 token、不估费用**（不猜价格）。"""
    from src.llm.llm_client import LLMClient

    client = LLMClient(_llm_config())
    client._record_usage("fast", _FakeResponse(1000, 200))
    client._record_usage("fast", _FakeResponse(500, 100))

    snapshot = client.usage_snapshot()

    assert snapshot["input_tokens"] == 1500
    assert snapshot["output_tokens"] == 300
    assert snapshot["total_tokens"] == 1800
    assert snapshot["calls"] == 2
    assert snapshot["cost_estimate"] is None                 # 无单价 → 不估
    assert snapshot["pricing_configured"] is False
    assert client.usage_snapshot(reset=True)["total_tokens"] == 1800
    assert client.usage_snapshot()["total_tokens"] == 0      # 已清零


def test_usage_cost_uses_configured_pricing() -> None:
    """配置了单价才估算费用（口径：元 / 千 token）。"""
    from src.llm.llm_client import LLMClient

    client = LLMClient(_llm_config({"deepseek-flash": {"input": 1.0, "output": 2.0}}))
    client._record_usage("fast", _FakeResponse(1000, 500))

    snapshot = client.usage_snapshot()

    assert snapshot["pricing_configured"] is True
    assert snapshot["cost_estimate"] == pytest.approx(2.0)    # 1*1 + 0.5*2


def test_usage_delta_for_single_generation() -> None:
    """两次快照之差 = 本次生成用量（页面"本次消耗"口径）。"""
    from src.pipeline import _usage_delta

    before = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150,
              "calls": 1, "cost_estimate": 0.1, "currency": "CNY",
              "pricing_configured": True}
    after = {"input_tokens": 600, "output_tokens": 250, "total_tokens": 850,
             "calls": 4, "cost_estimate": 0.6, "currency": "CNY",
             "pricing_configured": True}

    delta = _usage_delta(before, after)

    assert delta["total_tokens"] == 700 and delta["calls"] == 3
    assert delta["cost_estimate"] == pytest.approx(0.5)


def test_pipeline_llm_usage_available(pipeline) -> None:
    """pipeline 暴露累计用量（页面生成环境面板用）。"""
    snapshot = pipeline.llm_usage()

    assert {"input_tokens", "output_tokens", "total_tokens", "cost_estimate"} <= set(snapshot)
