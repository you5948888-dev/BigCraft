"""章节持久化 / 人工修改 / 重新导出 / 操作时间线（FR-035、FR-037）。

背景（D37）：此前章节正文只存在于**运行期内存**与导出的 docx 中——
服务一重启就没了，人工改的内容也无处可存。现在 ``bid_sections`` 落库，
**结构化章节成为唯一事实源、docx 只是导出物**：
- 改一段不必重跑整篇 LLM（借鉴易标"语义化修改生成结果"）；
- 重新导出读库生成 Word，人工改动不会被覆盖。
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
    return pipeline.db.create_project("章节测试项目", "sections.pdf")


def _sections() -> list[BidSection]:
    return [
        BidSection(section_id="", title="总体技术方案", level=1,
                   content="本项目采用分层架构，支持横向扩展。",
                   responding_req_ids=["P-REQ-001"]),
        BidSection(section_id="", title="性能保障", level=2,
                   content="系统支持不少于 1000 并发用户。",
                   responding_req_ids=["P-REQ-002"]),
    ]


# --------------------------------------------------------------------------- #
# 落库与读取
# --------------------------------------------------------------------------- #
def test_sections_are_persisted(pipeline, project: str) -> None:
    """章节写入后可读回，且 ID 含项目/文档/版本，便于定位与人工修改。"""
    saved = pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())

    assert saved == 2
    loaded = pipeline.load_document_sections(project, "DOC-06")
    assert [s.title for s in loaded] == ["总体技术方案", "性能保障"]
    assert loaded[0].section_id == f"{project}-DOC-06-v1-S001"
    assert loaded[0].responding_req_ids == ["P-REQ-001"]


def test_persist_is_idempotent_per_version(pipeline, project: str) -> None:
    """同版本重复落库先清空再写（重生成不该产生重复章节）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections()[:1])

    assert len(pipeline.load_document_sections(project, "DOC-06")) == 1


def test_load_returns_latest_version_by_default(pipeline, project: str) -> None:
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections()[:1])
    pipeline.db.insert_bid_sections(project, "DOC-06", 2, _sections())

    assert len(pipeline.load_document_sections(project, "DOC-06")) == 2
    assert len(pipeline.load_document_sections(project, "DOC-06", version=1)) == 1


def test_generated_doc_types_lists_only_persisted(pipeline, project: str) -> None:
    assert pipeline.generated_doc_types(project) == []
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    assert pipeline.generated_doc_types(project) == ["DOC-06"]


# --------------------------------------------------------------------------- #
# 人工修改（不重跑 LLM）
# --------------------------------------------------------------------------- #
def test_update_section_marks_human_edit(pipeline, project: str) -> None:
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = pipeline.load_document_sections(project, "DOC-06")[0].section_id

    changed = pipeline.update_section(section_id, "人工改写后的正文：采用微服务架构。")

    assert changed == 1
    assert pipeline.load_document_sections(project, "DOC-06")[0].content.startswith("人工改写")
    assert pipeline.db.count_edited_sections(project, "DOC-06") == 1


def test_update_section_logs_operation(pipeline, project: str) -> None:
    """人工修改必须留痕（审计与复盘）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = pipeline.load_document_sections(project, "DOC-06")[0].section_id
    pipeline.update_section(section_id, "改过的正文")

    actions = [row["action"] for row in pipeline.db.query_operation_logs(project)]
    assert "edit_section" in actions


def test_unknown_section_returns_zero(pipeline, project: str) -> None:
    assert pipeline.update_section("NOT-EXIST-v1-S001", "x") == 0


# --------------------------------------------------------------------------- #
# 重新导出（读库 → docx）
# --------------------------------------------------------------------------- #
def test_reexport_document_reads_database(pipeline, project: str, tmp_path: Path) -> None:
    """重新导出必须使用库中（含人工修改）的内容，而不是内存缓存。"""
    output = tmp_path / "reexport.docx"
    pipeline.db.create_generation_task(project, "DOC-06", version=1)
    pipeline.db.finish_generation_task(
        pipeline.db.query_one(
            "SELECT id FROM generation_tasks WHERE project_id = ?", (project,))["id"],
        output_file=str(output), word_count=1, sections_count=1,
    )
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    section_id = pipeline.load_document_sections(project, "DOC-06")[0].section_id
    pipeline.update_section(section_id, "人工修改：本次承诺 99.99% 可用性。")

    path = Path(pipeline.reexport_document(project, "DOC-06"))

    assert path.exists() and path.stat().st_size > 0
    assert path == output                                  # 沿用原输出路径
    from docx import Document

    text = "\n".join(p.text for p in Document(str(path)).paragraphs)
    assert "99.99%" in text                                # 人工修改已进正文
    assert "分层架构" not in text                          # 旧内容已被替换


def test_reexport_without_sections_raises(pipeline, project: str) -> None:
    with pytest.raises(ValueError, match="尚无已落库的章节"):
        pipeline.reexport_document(project, "DOC-06")


def test_reexport_updates_task_stats(pipeline, project: str, tmp_path: Path) -> None:
    output = tmp_path / "stats.docx"
    task_id = pipeline.db.create_generation_task(project, "DOC-06", version=1)
    pipeline.db.finish_generation_task(task_id, output_file=str(output),
                                       word_count=0, sections_count=0)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())

    pipeline.reexport_document(project, "DOC-06")

    row = pipeline.db.query_one(
        "SELECT word_count, sections_count FROM generation_tasks WHERE id = ?", (task_id,))
    assert row["sections_count"] == 2
    assert row["word_count"] > 0


# --------------------------------------------------------------------------- #
# 操作时间线（FR-037）
# --------------------------------------------------------------------------- #
def test_query_operation_logs_orders_newest_first(pipeline, project: str) -> None:
    pipeline.db.log_operation("parse", project_id=project, detail="a.pdf")
    pipeline.db.log_operation("generate", project_id=project, detail="DOC-06",
                              duration_sec=12.5)

    logs = pipeline.db.query_operation_logs(project)

    assert [row["action"] for row in logs][0] == "generate"
    assert float(logs[0]["duration_sec"]) == pytest.approx(12.5)


def test_query_operation_logs_limit(pipeline, project: str) -> None:
    for index in range(5):
        pipeline.db.log_operation("check", project_id=project, detail=str(index))
    assert len(pipeline.db.query_operation_logs(project, limit=3)) == 3


# --------------------------------------------------------------------------- #
# 项目状态闭环（2026-09-17 实证 #23）
#
# 缺陷：只有 run_full 写终态，Web 端分步走会永久停在 analyzing/generating
# （实测库里 54 个项目卡在 generating、7 个卡在 analyzing、0 个 completed）。
# --------------------------------------------------------------------------- #
def _status(pipeline, project_id: str) -> str:
    row = pipeline.db.query_one("SELECT status FROM projects WHERE id = ?", (project_id,))
    return row["status"]


def _add_requirement(pipeline, project_id: str) -> None:
    """满足 FR-024 阶段门禁：生成前必须有需求点。"""
    from src.models.requirement import RequirementPoint

    pipeline.db.insert_requirements(project_id, [RequirementPoint(
        req_id=f"{project_id}-REQ-001", source_text="系统必须支持并发访问。",
        mandatory_level="MUST")])


def test_project_status_completed_after_generate(pipeline, project: str) -> None:
    """生成成功 → 项目状态必须写回 completed（否则前端永远显示"生成中"）。"""
    _add_requirement(pipeline, project)

    result = pipeline.step_generate(project, ["DOC-01"])

    assert result["succeeded"] == ["DOC-01"]
    assert _status(pipeline, project) == "completed"


def test_project_status_falls_back_when_all_docs_fail(
        pipeline, project: str, monkeypatch) -> None:
    """全部文档失败 → 退回 parsed（可重试），而不是假装完成或永久 generating。"""
    from src.generator.document_factory import BatchResult, DocumentFactory
    from src.models.proposal import GeneratedDocument

    def fake_generate_all(self, doc_types, context, workers=None,
                          doc_timeout_sec=None, on_progress=None, cancel_check=None):
        result = BatchResult()
        for doc_type in doc_types:
            result.documents[doc_type] = GeneratedDocument(
                doc_type=doc_type, name=doc_type, error_message="LLM 不可用")
        return result

    monkeypatch.setattr(DocumentFactory, "generate_all", fake_generate_all)
    _add_requirement(pipeline, project)

    pipeline.step_generate(project, ["DOC-01"])

    assert _status(pipeline, project) == "parsed"


def test_stderr_sink_tolerates_closed_stream(monkeypatch) -> None:
    """日志 sink 不得因框架关闭捕获流而抛错（否则会吞掉 pytest 摘要输出）。"""
    import sys

    from src.pipeline import _stderr_sink

    class _ClosedStream:
        def write(self, message: str) -> None:      # noqa: ARG002
            raise ValueError("I/O operation on closed file.")

    monkeypatch.setattr(sys, "stderr", _ClosedStream())
    _stderr_sink("测试日志")                        # 不应抛异常

    monkeypatch.setattr(sys, "stderr", None)
    _stderr_sink("无 stderr 时同样静默")             # 不应抛异常
