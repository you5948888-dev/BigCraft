"""生成增强与项目删除（D58，2026-09-17）。

背景：用户要求"生成这一块是重点"，并指出**历史项目页没有删除**（原实现埋在页尾、
只删部分表、不删产物文件）。本文件守住三件事：

1. **项目删除**：级联清理含 ``bid_sections``、**单事务**、可连带删除产物文件，
   且**只允许删除 data/output 下的子目录**（防误删）；
2. **单章重生成**：不重跑整篇——只更新目标章节、标记 ``regenerated``、
   **不污染人工修改标记**，并留操作日志；
3. **生成可观测**：文档状态总览、需人工处理章节清单（失败/偏薄）、生成参数快照。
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
    return pipeline.db.create_project("生成增强测试项目", "gen.pdf")


@pytest.fixture()
def offline_rag(monkeypatch):
    """离线化检索：避免测试触碰内网 Embedding（生成增强的测试不该依赖外部服务）。"""
    from src.knowledge.rag_retriever import RAGRetriever

    monkeypatch.setattr(
        RAGRetriever, "retrieve_with_citations",
        lambda self, query, kb_ids=None, context="": ("（无可用参考内容）", []))


def _sections() -> list[BidSection]:
    return [
        BidSection(section_id="", title="总体架构", level=1, content="正文" * 200),
        BidSection(section_id="", title="技术路线", level=1, content="正文" * 200),
    ]


# --------------------------------------------------------------------------- #
# ① 项目删除
# --------------------------------------------------------------------------- #
def test_delete_project_cascades_all_child_tables(pipeline, project: str) -> None:
    """级联清理：需求/评分/任务/检查/章节/解析块全部删除，项目本身消失。"""
    from src.models.requirement import RequirementPoint

    pipeline.db.insert_requirements(project, [RequirementPoint(
        req_id=f"{project}-REQ-001", source_text="系统必须支持并发访问。",
        mandatory_level="MUST")])
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    task_id = pipeline.db.create_generation_task(project, "DOC-06", version=1)
    pipeline.db.finish_generation_task(task_id, output_file="x.docx",
                                       word_count=10, sections_count=2)

    result = pipeline.delete_project(project, remove_files=False)

    assert result["deleted"] is True
    assert result["counts"]["bid_sections"] == 2          # 原实现漏掉的那张表
    assert result["counts"]["projects"] == 1
    assert pipeline.db.get_project(project) is None
    for table, column in (("requirements", "project_id"),
                          ("generation_tasks", "project_id"),
                          ("bid_sections", "project_id")):
        row = pipeline.db.query_one(
            f"SELECT COUNT(*) AS c FROM {table} WHERE {column} = ?", (project,))
        assert row["c"] == 0, f"{table} 未清理干净"


def test_delete_project_keeps_operation_logs(pipeline, project: str) -> None:
    """操作日志保留（审计留痕）：删项目不该把"谁删了它"的证据一起删掉。"""
    pipeline.db.log_operation("parse", project_id=project, detail="a.pdf")

    pipeline.delete_project(project, remove_files=False)

    rows = pipeline.db.query("SELECT * FROM operation_logs WHERE project_id = ?", (project,))
    assert [row["action"] for row in rows] == ["parse"]
    delete_log = pipeline.db.query_one(
        "SELECT detail FROM operation_logs WHERE action = 'delete' ORDER BY id DESC LIMIT 1")
    assert delete_log and project in (delete_log["detail"] or "")


def test_delete_unknown_project_is_noop(pipeline) -> None:
    """删除不存在的项目 → 明确返回"没删"，而不是静默成功。"""
    result = pipeline.delete_project("NOT-EXIST", remove_files=False)
    assert result["deleted"] is False and "不存在" in result["reason"]


def test_delete_project_removes_artifacts(pipeline, project: str,
                                          tmp_path: Path, monkeypatch) -> None:
    """可选删除产物文件：目录内的 docx 一并清理，并回报文件数与字节数。"""
    import src.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "DEFAULT_OUTPUT_DIR", tmp_path)
    target = tmp_path / project
    target.mkdir(parents=True, exist_ok=True)
    (target / "DOC-06_v1.docx").write_bytes(b"x" * 2048)

    result = pipeline.delete_project(project, remove_files=True)

    assert result["files_removed"] == 1
    assert result["bytes_removed"] == 2048
    assert not target.exists()


def test_remove_output_dir_refuses_outside_paths(tmp_path: Path) -> None:
    """安全约束：只允许删除 data/output 的直接子目录，避免误删任意路径。"""
    from src.pipeline import _remove_output_dir

    outside = tmp_path / "someone-elses-folder"
    outside.mkdir()
    (outside / "keep.txt").write_text("不要删我", encoding="utf-8")

    removed, size = _remove_output_dir(outside)

    assert (removed, size) == (0, 0)
    assert (outside / "keep.txt").exists()


def test_project_overview_reports_usage_and_artifacts(pipeline, project: str,
                                                      tmp_path: Path, monkeypatch) -> None:
    """删除前的影响面预览：记录数 + 产物文件占用。"""
    import src.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "DEFAULT_OUTPUT_DIR", tmp_path)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    target = tmp_path / project
    target.mkdir(parents=True, exist_ok=True)
    (target / "a.docx").write_bytes(b"y" * 1024)

    overview = pipeline.project_overview(project)

    assert overview["usage"]["bid_sections"] == 2
    assert overview["usage"]["operation_logs（保留）"] >= 0
    assert overview["artifact_files"] == 1
    assert overview["artifact_bytes"] == 1024


# --------------------------------------------------------------------------- #
# ② 单章重新生成
# --------------------------------------------------------------------------- #
def test_supports_section_regen_by_doc_type(pipeline) -> None:
    """逐章生成的文档支持单章重生成；整篇单 Prompt 生成的不支持（不伪造能力）。"""
    assert pipeline.supports_section_regen("DOC-06") is True
    assert pipeline.supports_section_regen("DOC-01") is False
    assert pipeline.supports_section_regen("DOC-NOT-EXIST") is False


def test_regenerate_section_updates_only_target(pipeline, project: str,
                                                monkeypatch, offline_rag) -> None:
    """只改目标章节：内容被替换、状态标 regenerated、不动人工修改标记。"""
    from src.models.requirement import RequirementPoint

    pipeline.db.insert_requirements(project, [RequirementPoint(
        req_id=f"{project}-REQ-001", source_text="系统必须支持并发访问。",
        mandatory_level="MUST")])
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    sections = pipeline.load_document_sections(project, "DOC-06")
    target_id = sections[0].section_id

    monkeypatch.setattr(pipeline.llm_router, "write_section",
                        lambda system, user: "重写后的正文" * 20)

    rewritten = pipeline.regenerate_section(project, target_id, note="补上可用性承诺")

    assert "重写后的正文" in rewritten.content
    assert rewritten.gen_status == "regenerated"
    rows = {row["id"]: row for row in pipeline.db.get_bid_sections(project, "DOC-06")}
    assert rows[target_id]["gen_status"] == "regenerated"
    assert rows[target_id]["edited_by_human"] == 0        # AI 产出 ≠ 人工成果
    assert "正文" * 200 in (rows[sections[1].section_id]["content"] or "")  # 另一章未动


def test_regenerate_section_writes_operation_log(pipeline, project: str,
                                                  monkeypatch, offline_rag) -> None:
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    target_id = pipeline.load_document_sections(project, "DOC-06")[0].section_id
    monkeypatch.setattr(pipeline.llm_router, "write_section", lambda s, u: "新正文" * 50)

    pipeline.regenerate_section(project, target_id)

    actions = [row["action"] for row in pipeline.db.query_operation_logs(project)]
    assert "regenerate_section" in actions


def test_regenerate_unknown_section_raises(pipeline, project: str) -> None:
    with pytest.raises(ValueError, match="章节不存在"):
        pipeline.regenerate_section(project, "NOT-EXIST-v1-S001")


def test_regenerate_unsupported_doc_type_raises(pipeline, project: str) -> None:
    """不支持单章重生成的文档要给出**明确指引**，而不是静默失败。"""
    pipeline.db.insert_bid_sections(project, "DOC-01", 1, _sections())
    section_id = pipeline.load_document_sections(project, "DOC-01")[0].section_id

    with pytest.raises(ValueError, match="不支持单章重生成"):
        pipeline.regenerate_section(project, section_id)


def test_llm_failure_marks_section_failed(pipeline, project: str,
                                          monkeypatch, offline_rag) -> None:
    """LLM 抛错 → 章节状态落库为 failed（而不是只把错误写进正文里没人知道）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, _sections())
    target_id = pipeline.load_document_sections(project, "DOC-06")[0].section_id

    def _boom(system: str, user: str) -> str:
        raise RuntimeError("网关 504")

    monkeypatch.setattr(pipeline.llm_router, "write_section", _boom)

    rewritten = pipeline.regenerate_section(project, target_id)

    assert rewritten.gen_status == "failed"
    row = pipeline.db.query_one("SELECT gen_status FROM bid_sections WHERE id = ?",
                                (target_id,))
    assert row["gen_status"] == "failed"


# --------------------------------------------------------------------------- #
# ③ 生成可观测
# --------------------------------------------------------------------------- #
def test_document_status_reports_sections_health(pipeline, project: str) -> None:
    """文档总览：字数/章节数/人工修改数/失败章节数（页 2、页 5 共用）。"""
    task_id = pipeline.db.create_generation_task(project, "DOC-06", version=1)
    pipeline.db.finish_generation_task(task_id, output_file="out.docx",
                                       word_count=100, sections_count=3)
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="A", level=1, content="x" * 300),
        BidSection(section_id="", title="B", level=1, content="失败提示",
                   gen_status="failed"),
    ])

    row = next(d for d in pipeline.document_status(project) if d["doc_type"] == "DOC-06")

    assert row["status"] == "completed"
    assert row["sections_count"] == 3          # 任务表记录的值（历史口径）
    assert row["failed_sections"] == 1         # 来自章节状态
    assert row["output_exists"] is False       # out.docx 并不存在（如实报告）


def test_sections_needing_attention_covers_failed_and_thin(pipeline, project: str) -> None:
    """需人工处理清单：生成失败 + 正文偏薄（两者都要能被发现）。"""
    pipeline.db.insert_bid_sections(project, "DOC-06", 1, [
        BidSection(section_id="", title="失败章", level=1, content="（生成失败）",
                   gen_status="failed"),
        BidSection(section_id="", title="偏薄章", level=1, content="太短"),
        BidSection(section_id="", title="正常章", level=1, content="正文" * 300),
    ])

    items = pipeline.sections_needing_attention(project)
    titles = {item["title"]: item for item in items}

    assert titles["失败章"]["severity"] == "error"
    assert titles["偏薄章"]["severity"] == "warning"
    assert "正常章" not in titles


def test_generation_settings_exposes_runtime_facts(pipeline) -> None:
    """生成参数快照：模型/并发/超时/网关策略（页面不再让用户猜）。"""
    settings = pipeline.generation_settings()

    for key in ("workers", "doc_timeout_sec", "fast_model", "quality_model",
                "base_url", "gateway_fallback_to_fast", "gateway_cooldown_sec"):
        assert key in settings
    assert settings["quality_model"] == pipeline.config.llm.models["quality"].model_name


def test_generation_context_reuses_single_source(pipeline, project: str) -> None:
    """step_generate 与单章重生成共用同一套上下文构造（避免两条链路漂移）。"""
    from src.pipeline import DEFAULT_OUTPUT_DIR

    context = pipeline.build_generation_context(project, "DOC-06", version=3)

    assert context.project_id == project
    assert context.version == 3
    assert context.output_dir == DEFAULT_OUTPUT_DIR
