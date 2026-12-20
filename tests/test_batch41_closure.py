"""批次 4-1：生成-检查-交付闭环（FR-056~FR-059 + 实证 #26）。

覆盖四件事：

1. **FR-056 章节版本历史**：覆盖式更新之前先留快照（人工修改 / 单章重生成 /
   整篇重生成），支持差异对比与一键回滚——"误改不可恢复"是第三轮就判定、
   却漏排批次的隐患；
2. **FR-057 暗标生成与导出**：生成期不注入公司资料（Prompt 约束）、导出期清空
   文档属性，并用既有自查器反向验收；
3. **FR-058 评分缺口一键补章**：把"发现缺口"接上"生成动作"（复用单章生成能力）；
4. **FR-059 磁盘卫生与备份**：孤立产物自检清理 + 数据库在线备份。

另含 **实证 #26** 的回归守卫：``extra_instruction`` 曾"传了但模板没引用"
（字数目标与单章补充要求被静默丢弃），这里用渲染结果直接守住。
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import BlindingConfig
from src.database.db_manager import new_id
from src.generator.document_factory import BatchResult, DocumentFactory
from src.generator.generators.base import (
    BLIND_COMPANY_NOTICE,
    BaseGenerator,
    GenerationContext,
)
from src.generator.prompt_builder import PromptBuilder
from src.models.proposal import BidSection, GeneratedDocument


@pytest.fixture()
def pipeline(config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


@pytest.fixture()
def project(pipeline) -> str:
    return pipeline.db.create_project("闭环测试项目", "closure.pdf")


@pytest.fixture()
def blind_config(config):
    """带公司名 + 默认开启暗标的配置（不改真实 config.yaml）。"""
    return replace(config, blinding=BlindingConfig(
        company_names=["某某科技有限公司"], default_mode=True,
        exclude_docs=["DOC-01", "DOC-02", "DOC-12"], anonymized_label="投标文件"))


@pytest.fixture()
def blind_pipeline(blind_config, tmp_db):
    from src.pipeline import BidWritingPipeline

    return BidWritingPipeline(config=blind_config, db_manager=tmp_db,
                              ensure_knowledge_base=False)


def _sections() -> list[BidSection]:
    return [
        BidSection(section_id="", title="总体技术方案", level=1,
                   content="本项目采用分层架构，支持横向扩展。",
                   responding_req_ids=["P-REQ-001"]),
        BidSection(section_id="", title="性能保障", level=2,
                   content="系统支持不少于 1000 并发用户。",
                   responding_req_ids=["P-REQ-002"]),
    ]


def _batch(sections: list[BidSection]) -> BatchResult:
    result = BatchResult()
    result.documents["DOC-06"] = GeneratedDocument(
        doc_type="DOC-06", name="技术投标方案", output_path="",
        word_count=sum(len(s.content or "") for s in sections),
        sections_count=len(sections), sections=sections)
    return result


# --------------------------------------------------------------------------- #
# FR-056 章节版本历史
# --------------------------------------------------------------------------- #
def test_snapshot_is_skipped_when_content_unchanged(pipeline, project: str) -> None:
    """内容没变就不重复留快照（否则"每保存一次多一版"，历史很快变成噪音）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"

    first = pipeline.db.snapshot_bid_section(section_id, source="edit")
    second = pipeline.db.snapshot_bid_section(section_id, source="edit")

    assert first > 0
    assert second == 0
    assert pipeline.section_version_count(project) == 1


def test_doc_regen_snapshots_before_overwrite(pipeline, project: str) -> None:
    """整篇重生成是覆盖式的 → 落库前必须先把旧内容留档（每章一条）。"""
    pipeline._persist_sections(project, _batch(_sections()), 1)
    assert pipeline.section_version_count(project) == 0        # 首次生成无需留档

    pipeline._persist_sections(project, _batch(_sections()), 1)

    assert pipeline.section_version_count(project) == 2
    history = pipeline.section_history(f"{project}-DOC-06-v1-S001")
    assert history[0]["source"] == "doc_regen"
    assert history[0]["source_label"] == "整篇重新生成"


def test_manual_edit_and_rollback_restore_exact_content(pipeline, project: str) -> None:
    """人工修改 → 留痕 → 一键回滚：正文必须逐字回到原稿（不是"差不多"）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"
    original = pipeline.load_document_sections(project, "DOC-06")[0].content

    pipeline.update_section(section_id, "人工改写：本项目采用微服务架构。")

    history = pipeline.section_history(section_id)
    assert [item["source"] for item in history] == ["edit"]
    assert history[0]["chars"] == len(original)

    diff = pipeline.section_diff(section_id)
    assert diff["available"] and diff["changed"]
    assert diff["added"] >= 1 and diff["removed"] >= 1

    result = pipeline.rollback_section(diff["version_id"])

    assert result["chars"] == len(original)
    assert pipeline.load_document_sections(project, "DOC-06")[0].content == original
    # 回滚本身也可撤销：当前稿（人工改写那份）已另存一版
    assert result["kept_snapshot_id"] > 0
    assert len(pipeline.section_history(section_id)) == 2


def test_section_regen_snapshots_previous_version(pipeline, project: str,
                                                  monkeypatch) -> None:
    """单章重生成前同样留档（它最容易被用来"反复抽卡"而盖掉满意的那一版）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"

    class _FakeGenerator:
        supports_section_regen = True
        doc_type = "DOC-06"
        key = "tech_proposal"
        name = "技术投标方案"
        _citations: list = []
        _rag_degraded = False

        def regenerate_section(self, context, section, note=""):
            return BidSection(section_id=section.section_id, title=section.title,
                              level=section.level, content="重生成后的正文",
                              gen_status="regenerated")

    monkeypatch.setattr(DocumentFactory, "create",
                        lambda self, doc_type: _FakeGenerator())

    pipeline.regenerate_section(project, section_id)

    history = pipeline.section_history(section_id)
    assert history[0]["source"] == "regen"
    assert pipeline.load_document_sections(project, "DOC-06")[0].content == "重生成后的正文"


def test_history_purge_is_idempotent_fallback(config, tmp_db, project: str) -> None:
    """手动裁剪是**幂等的兜底**（5-1a 之后写路径已自动裁剪）——再调不误删、返回 0。"""
    from src.pipeline import BidWritingPipeline

    tight = replace(config, generation=replace(config.generation,
                                               section_history_keep=2))
    pipeline = BidWritingPipeline(config=tight, db_manager=tmp_db,
                                 ensure_knowledge_base=False)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"
    for index in range(5):
        pipeline.update_section(section_id, f"第 {index} 次修改")

    removed = pipeline.purge_section_history(project)

    assert removed == 0                       # 写路径已自动裁剪，没有超限快照可清
    history = pipeline.section_history(section_id)
    assert len(history) == 2
    assert history[0]["revision"] > history[-1]["revision"]      # 留下的是最新的


def test_history_trim_hooked_into_write_paths(config, tmp_db, project: str) -> None:
    """5-1a（D72）：写路径必须**自动**裁剪——配置 keep 必须生效，不许只靠手动调 purge。

    背景（D72 取证）：``purge_section_history`` 此前只有测试在调，
    ``section_history_keep: 20`` 形同虚设、快照随编辑无限增长（实证 #26 同款）。
    """
    from src.pipeline import BidWritingPipeline

    tight = replace(config, generation=replace(config.generation,
                                               section_history_keep=2))
    pipeline = BidWritingPipeline(config=tight, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"

    for index in range(6):
        pipeline.update_section(section_id, f"第 {index} 次人工修改")

    history = pipeline.section_history(section_id)
    assert len(history) <= 2                                  # 写路径自动裁剪生效
    assert history[0]["revision"] > history[-1]["revision"]   # 留下的是最新的


def test_history_trim_after_rollback(config, tmp_db, project: str) -> None:
    """5-1a（D72）：回滚本身也写快照（source=rollback）——回滚路径同样要自动收敛。"""
    from src.pipeline import BidWritingPipeline

    tight = replace(config, generation=replace(config.generation,
                                               section_history_keep=2))
    pipeline = BidWritingPipeline(config=tight, db_manager=tmp_db,
                                  ensure_knowledge_base=False)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = f"{project}-DOC-06-v1-S001"
    pipeline.update_section(section_id, "第一次修改")
    pipeline.update_section(section_id, "第二次修改")
    latest = pipeline.section_history(section_id)[0]

    pipeline.rollback_section(latest["version_id"])

    assert len(pipeline.section_history(section_id)) <= 2


def test_diff_reports_when_no_history(pipeline, project: str) -> None:
    """没有历史快照时如实说明（而不是返回空差异让人误以为"没改过"）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())

    diff = pipeline.section_diff(f"{project}-DOC-06-v1-S001")

    assert diff["available"] is False
    assert "没有历史快照" in diff["reason"]


# --------------------------------------------------------------------------- #
# 实证 #26：extra_instruction 必须真的进 Prompt
# --------------------------------------------------------------------------- #
def test_extra_instruction_reaches_prompt() -> None:
    """回归守卫（实证 #26）：字数目标与单章补充要求必须出现在渲染后的 Prompt 里。

    背景：``extra_instruction`` 曾"传了但模板没引用"——Jinja2 的 StrictUndefined
    只校验缺失变量、不校验多余变量，于是字数目标（FR-052）与单章重生成的补充要求
    被**静默丢弃**，且没有任何测试能发现。
    """
    system_prompt, user_prompt = PromptBuilder().build(
        "section_write", section_title="总体架构", section_level=1,
        heading_path="总体架构", requirements=[], knowledge_context="（无）",
        company_info="（无）",
        extra_instruction="本章目标篇幅约 900 字；补上 99.99% 可用性承诺")

    assert "900 字" in user_prompt
    assert "99.99%" in user_prompt
    assert system_prompt                     # system 侧仍正常渲染


def test_word_guidance_carries_note_and_blind(pipeline) -> None:
    """补充要求拼装：字数目标 + 暗标约束 + 人工备注，三者都要在里面。"""
    from src.generator.section_writer import SectionWriter

    writer = SectionWriter(pipeline.config)
    guidance = writer._word_guidance("补上 99.99% 可用性承诺", blind=True)

    assert "99.99%" in guidance
    assert "暗标" in guidance
    assert "字" in guidance


# --------------------------------------------------------------------------- #
# 实证 #28：无对应招标要求的章节必须"建设性降级"，且过程性说明要能被查出来
# --------------------------------------------------------------------------- #
def test_prompt_gives_constructive_fallback_without_requirements() -> None:
    """空需求章节不能只给空列表——要给出**建设性降级指令**（按行业标准做法写全）。

    背景（实证 #28）：真实成稿 11 章里有 4 章是"由于未提供…无法生成"的**拒写说明**，
    根因是该章没有映射到任何招标要求条目，模型按"不得编造"规则拒绝产出正文。
    """
    builder = PromptBuilder()
    _, empty_prompt = builder.build(
        "section_write", section_title="售后服务方案", section_level=1,
        heading_path="售后服务方案", requirements=[], knowledge_context="（无）",
        company_info="（无）", extra_instruction="")
    _, filled_prompt = builder.build(
        "section_write", section_title="总体架构", section_level=1,
        heading_path="总体架构",
        requirements=[{"req_id": "REQ-001", "mandatory_level": "MUST",
                       "description": "支持 1000 并发", "source_text": "系统必须支持…",
                       "has_numeric": True, "numeric_detail": "≥1000 并发",
                       "response_strategy": "exceed"}],
        knowledge_context="（无）", company_info="（无）", extra_instruction="")

    assert "没有直接对应的招标要求条目" in empty_prompt
    assert "不得拒写" in empty_prompt
    assert "行业标准做法" in empty_prompt
    assert "没有直接对应的招标要求条目" not in filled_prompt
    assert "REQ-001" in filled_prompt


def test_prompt_forbids_process_commentary() -> None:
    """写作规则必须明令**只输出正式正文**（禁止"由于未提供…无法生成"这类说明）。"""
    _, prompt = PromptBuilder().build(
        "section_write", section_title="培训方案", section_level=1,
        heading_path="培训方案", requirements=[], knowledge_context="（无）",
        company_info="（无）", extra_instruction="")

    assert "只输出正式正文" in prompt
    assert "过程性说明" in prompt


def test_pipeline_flags_meta_commentary_sections(pipeline, project: str) -> None:
    """生成后检测：正文里的"拒写说明"必须出现在"需人工处理章节"里（不报错≠没问题）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="实施方案", level=1,
                   content="由于当前任务输入中未提供具体的招标要求列表，且无可用参考内容，"
                           "无法生成实质性响应段落。"),
        BidSection(section_id="", title="总体架构", level=1,
                   content="本方案采用分层架构，" + "服务化拆分。" * 120),
    ])

    attention = pipeline.sections_needing_attention(project, "DOC-06")

    assert len(attention) == 1
    item = attention[0]
    assert item["title"] == "实施方案"
    assert item["meta_hit"] == "未提供"
    assert "过程性说明" in item["issue"]
    assert item["issues"] and item["severity"] == "warning"


def test_attention_reports_thin_sections_still(pipeline, project: str) -> None:
    """不能因为新增"过程性说明"检测而漏掉原本的"正文偏薄"提示。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="培训方案", level=1, content="略。")])

    attention = pipeline.sections_needing_attention(project, "DOC-06")

    assert len(attention) == 1
    assert "正文偏薄" in attention[0]["issue"]
    assert attention[0]["meta_hit"] == ""


# --------------------------------------------------------------------------- #
# FR-057 暗标生成与导出
# --------------------------------------------------------------------------- #
def test_blind_scope_excludes_signed_documents(blind_pipeline, project: str) -> None:
    """投标函/企业简介/人员介绍天然要署名 → 默认不受暗标约束（否则生成出错误内容）。"""
    from src.generator.generators.company_intro import CompanyIntroGenerator
    from src.generator.generators.cover_letter import CoverLetterGenerator
    from src.generator.generators.technical_proposal import TechnicalProposalGenerator

    context = GenerationContext(project_id=project, blind_mode=True)

    assert TechnicalProposalGenerator(blind_pipeline.config).blind_applies(context) is True
    assert CompanyIntroGenerator(blind_pipeline.config).blind_applies(context) is False
    assert CoverLetterGenerator(blind_pipeline.config).blind_applies(context) is False


def test_blind_mode_replaces_company_info_with_constraint(blind_pipeline,
                                                          monkeypatch) -> None:
    """暗标下不注入公司资料，改为注入约束声明（且不触发公司库检索）。"""
    from src.generator.generators.technical_proposal import TechnicalProposalGenerator

    calls: list[str] = []
    monkeypatch.setattr(BaseGenerator, "retrieve",
                        lambda self, query, kb_ids=None, context="": calls.append(query) or "（参考）")
    generator = TechnicalProposalGenerator(blind_pipeline.config)
    context = GenerationContext(project_id="p", company_info="某某科技有限公司：一级资质",
                                blind_mode=True)

    assert generator.resolve_company_info(context) == BLIND_COMPANY_NOTICE

    context.blind_mode = False
    assert generator.resolve_company_info(context) == "某某科技有限公司：一级资质"


def test_blind_generation_prompt_forbids_identity(blind_pipeline, monkeypatch,
                                                  tmp_path: Path) -> None:
    """暗标生成：章节 Prompt 必须带"不得出现公司名"的硬约束。"""
    from src.generator.generators.technical_proposal import TechnicalProposalGenerator

    monkeypatch.setattr(BaseGenerator, "retrieve",
                        lambda self, query, kb_ids=None, context="": "（参考）")
    fake = _CapturingLLM()
    generator = TechnicalProposalGenerator(blind_pipeline.config, llm_router=fake,
                                           prompt_builder=PromptBuilder())
    context = GenerationContext(
        project_id="p", project_name="某项目", blind_mode=True, output_dir=tmp_path,
        extra={"outline": [{"title": "总体架构", "level": 1}], "cancel_check": None})

    generator.generate(context)

    prompt = fake.prompts[-1]
    assert "暗标" in prompt
    assert "公司名称" in prompt
    assert "某某科技有限公司" not in prompt        # 公司资料确实没进 Prompt


def test_export_anonymizes_document_properties(config, tmp_path: Path) -> None:
    """暗标导出：文档属性（作者/最后修改者）必须被清空，否则暗标审查直接亮标。"""
    from src.output.docx_exporter import DocxExporter

    exporter = DocxExporter(config)

    doc = exporter.new_document()
    doc.core_properties.author = "某某科技有限公司"
    doc.core_properties.last_modified_by = "张三"
    cleared = exporter.apply_anonymization(doc)

    assert "author" in cleared and "last_modified_by" in cleared
    assert doc.core_properties.author == ""
    assert doc.core_properties.last_modified_by == ""

    path = exporter.export(sections=_sections(), project_name="某项目",
                           output_path=tmp_path / "blind.docx", anonymize=True)
    from docx import Document

    assert Document(path).core_properties.author == ""


def test_blind_check_detects_company_name_in_export(blind_pipeline,
                                                    project: str,
                                                    tmp_path: Path) -> None:
    """反向验收：导出文件里出现公司名 → 自查必须报 critical（不通过）。"""
    from docx import Document

    path = tmp_path / "leak.docx"
    doc = Document()
    doc.add_paragraph("本投标人为某某科技有限公司，具备一级资质。")
    doc.save(str(path))
    task_id = blind_pipeline.db.create_generation_task(project, "DOC-06", 1)
    blind_pipeline.db.finish_generation_task(task_id, output_file=str(path))

    report = blind_pipeline.blind_check(project, "DOC-06")

    assert report["checked_files"] == 1
    assert report["critical_count"] >= 1
    assert report["passed"] is False
    assert report["reports"][0]["findings"][0]["layer"] == "company_name"


def test_blind_check_reports_missing_company_names(blind_config, tmp_db,
                                                   project: str) -> None:
    """未配置公司名时如实说明"比对不完整"，不假装通过。"""
    from src.pipeline import BidWritingPipeline

    config = replace(blind_config, blinding=replace(blind_config.blinding,
                                                    company_names=[]))
    pipeline = BidWritingPipeline(config=config, db_manager=tmp_db,
                                  ensure_knowledge_base=False)

    report = pipeline.blind_check(project)

    assert report["names_configured"] is False
    assert report["complete"] is False          # "没检出" ≠ "查全了"
    assert "无法自动比对公司名" in report["hint"]


def test_blind_check_complete_only_with_company_names(blind_pipeline,
                                                      project: str,
                                                      tmp_path: Path) -> None:
    """配了公司名且文件干净 → 才算"完整比对通过"（页面据此区分"通过"与"通过但不完整"）。"""
    from docx import Document

    path = tmp_path / "clean.docx"
    doc = Document()
    doc.add_paragraph("本方案采用分层架构，支持横向扩展。")
    doc.save(str(path))
    task_id = blind_pipeline.db.create_generation_task(project, "DOC-06", 1)
    blind_pipeline.db.finish_generation_task(task_id, output_file=str(path))

    report = blind_pipeline.blind_check(project, "DOC-06")

    assert report["passed"] is True
    assert report["complete"] is True


def test_blind_mode_toggle_is_persisted(blind_pipeline, project: str) -> None:
    """未显式开关的项目跟随配置默认；开关一次后以**项目设置**为准（换页/重启仍生效）。"""
    assert blind_pipeline.db.get_project(project)["blind_mode"] is None   # 未设置
    assert blind_pipeline.is_blind(project) is True                       # 跟随配置默认

    blind_pipeline.set_blind_mode(project, False)

    assert blind_pipeline.db.get_project(project)["blind_mode"] == 0
    assert blind_pipeline.is_blind(project) is False                      # 项目设置优先
    assert blind_pipeline.blind_summary(project)["enabled"] is False


# --------------------------------------------------------------------------- #
# FR-058 评分缺口一键补章
# --------------------------------------------------------------------------- #
class _FakeFillGenerator:
    """补章用的生成器替身：记录补充要求并返回一章正文。"""

    supports_section_regen = True
    doc_type = "DOC-06"
    key = "tech_proposal"
    name = "技术投标方案"
    _citations: list = []
    _rag_degraded = False

    def __init__(self) -> None:
        self.notes: list[str] = []

    def regenerate_section(self, context, section, note=""):
        self.notes.append(note)
        return BidSection(section_id=section.section_id, title=section.title,
                          level=section.level,
                          content="针对系统架构完整性要求，我方方案如下：" + "层次清晰。" * 30,
                          responding_req_ids=["R-1"], gen_status="ok")


def _persist_scoring(pipeline, project: str) -> None:
    from src.analyzer.scoring_analyzer import ScoringItem

    pipeline._persist_scoring(project, [
        ScoringItem(section_name="系统架构完整性", max_score=20,
                    scoring_factors=["分层设计", "高可用"], source_text="架构完整得 20 分"),
        ScoringItem(section_name="实施方案", max_score=10,
                    scoring_factors=["进度计划"], source_text="方案完整得 10 分"),
    ])


def test_fill_scoring_gap_creates_chapter_and_updates_coverage(pipeline, project: str,
                                                              monkeypatch) -> None:
    """补章后：新章节落库、覆盖率上升、大纲同步（否则整篇重生成时这一章会消失）。"""
    _persist_scoring(pipeline, project)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="项目背景理解", level=1, content="背景说明。")])
    fake = _FakeFillGenerator()
    monkeypatch.setattr(DocumentFactory, "create", lambda self, doc_type: fake)

    result = pipeline.fill_scoring_gap(project, "系统架构完整性",
                                       doc_type="DOC-06")

    assert result["coverage_after"]["rate"] > result["coverage_before"]["rate"]
    assert result["outline_updated"] is True
    titles = [section.title for section in pipeline.load_document_sections(project, "DOC-06")]
    assert "系统架构完整性" in titles
    assert "分层设计" in fake.notes[0]              # 评分要素自动进了补充要求
    assert "系统架构完整性" in [item["title"] for item in pipeline.load_outline(project)]


def test_fill_scoring_gap_inserts_before_appendix(pipeline, project: str,
                                                 monkeypatch) -> None:
    """补章插在"附件"之前——补的内容不该排在附件后面。"""
    _persist_scoring(pipeline, project)
    monkeypatch.setattr(DocumentFactory, "create",
                        lambda self, doc_type: _FakeFillGenerator())
    pipeline.save_outline(project, [{"title": "详细设计方案", "level": 1},
                                    {"title": "附件", "level": 1}])

    pipeline.fill_scoring_gap(project, "系统架构完整性", doc_type="DOC-06")

    titles = [item["title"] for item in pipeline.load_outline(project)]
    assert titles == ["详细设计方案", "系统架构完整性", "附件"]


def test_fill_scoring_gap_rejects_duplicate_and_unknown(pipeline, project: str) -> None:
    """重名或未知评分项一律拒绝（不静默产出重复章节）。"""
    _persist_scoring(pipeline, project)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="系统架构完整性", level=1, content="已有章节。")])

    with pytest.raises(ValueError, match="同名章节"):
        pipeline.fill_scoring_gap(project, "系统架构完整性")
    with pytest.raises(ValueError, match="评分项不存在"):
        pipeline.fill_scoring_gap(project, "不存在的评分项")


# --------------------------------------------------------------------------- #
# FR-059 磁盘卫生与备份
# --------------------------------------------------------------------------- #
def test_output_orphans_and_cleanup(pipeline, tmp_path: Path, monkeypatch) -> None:
    """孤立产物（项目已删、目录残留）可被自查并清理——实测曾积累 70 个。"""
    import src.pipeline as pipeline_module

    output_dir = tmp_path / "output"
    (output_dir / new_id()).mkdir(parents=True)               # 无归属 → 孤立
    kept = pipeline.db.create_project("有归属的项目", "x.pdf")
    (output_dir / kept).mkdir()
    (output_dir / kept / "标书_技术标.docx").write_bytes(b"x")
    monkeypatch.setattr(pipeline_module, "DEFAULT_OUTPUT_DIR", output_dir)

    orphans = pipeline.output_orphans()

    assert len(orphans) == 1 and orphans[0]["files"] == 0
    result = pipeline.cleanup_output_orphans()
    assert result["directories"] == 1
    assert not (output_dir / orphans[0]["name"]).exists()
    assert (output_dir / kept).exists()                       # 有归属的目录不能碰


def test_backup_database_creates_readable_snapshot(pipeline, tmp_path: Path,
                                                   monkeypatch) -> None:
    """备份是"能打开的完整库"，不是考不出来的文件副本。"""
    import src.pipeline as pipeline_module

    backup_dir = tmp_path / "backups"
    monkeypatch.setattr(pipeline_module, "BACKUP_DIR", backup_dir)

    payload = pipeline.backup_database(retain=5)

    assert Path(payload["path"]).exists()
    conn = sqlite3.connect(payload["path"])
    try:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert "projects" in tables and "bid_section_versions" in tables
    assert len(pipeline.list_database_backups()) == 1


def test_backup_pruning_keeps_latest(pipeline, tmp_path: Path, monkeypatch) -> None:
    """按保留策略裁剪旧备份（默认留 10 个，避免备份把磁盘吃满）。"""
    import src.pipeline as pipeline_module

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    for index in range(4):
        (backup_dir / f"bidcraft_2026010{index}_000000.db").write_bytes(b"old")
    monkeypatch.setattr(pipeline_module, "BACKUP_DIR", backup_dir)

    removed = pipeline._prune_backups(retain=2)

    assert removed == 2
    assert len(list(backup_dir.glob("bidcraft_*.db"))) == 2


# --------------------------------------------------------------------------- #
class _CapturingLLM:
    """记录 Prompt 的 LLM 替身（用于断言 Prompt 内容）。"""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def write_section(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(user_prompt)
        return "## 总体架构\n本方案采用分层架构设计。"
