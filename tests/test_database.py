"""数据库层测试（模块 M06）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database.db_manager import DatabaseManager, new_id
from src.database.migrations import ADDED_COLUMNS, TABLE_NAMES, apply_migrations
from src.models.requirement import RequirementPoint


def test_init_db_creates_all_tables(tmp_db: DatabaseManager) -> None:
    """13 张表全部创建（9 核心 + P3 扩展 + 大纲 + 章节 + 章节版本快照）。"""
    names = set(tmp_db.table_names())
    assert set(TABLE_NAMES) <= names
    assert len(TABLE_NAMES) == 13
    assert "bid_section_versions" in names          # FR-056：章节历史快照


def test_init_db_is_idempotent(tmp_db: DatabaseManager) -> None:
    """重复执行迁移不报错。"""
    tmp_db.init_db()
    tmp_db.init_db()
    assert set(TABLE_NAMES) <= set(tmp_db.table_names())


def test_added_columns_backfilled_on_legacy_db(tmp_path: Path) -> None:
    """老库升级：``CREATE TABLE IF NOT EXISTS`` 不会补列，必须由 ``_ensure_columns`` ALTER 补齐。

    场景：用户已存在含历史数据的库（如 2026-09-14 事故现场的项目库），
    升级后 `requirements.is_placeholder` 缺失会导致占位项无法落库。
    注意：夹具须带**全部原始列**（真实老库如此，且迁移中的索引依赖它们）。
    """
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE requirements (
                id                  TEXT PRIMARY KEY,
                project_id          TEXT NOT NULL,
                source_text         TEXT NOT NULL,
                description         TEXT NOT NULL DEFAULT '',
                category            TEXT NOT NULL DEFAULT '其他',
                sub_category        TEXT DEFAULT '',
                mandatory_level     TEXT NOT NULL DEFAULT 'SHOULD',
                mandatory_keywords  TEXT DEFAULT '[]',
                has_numeric         INTEGER DEFAULT 0,
                numeric_detail      TEXT DEFAULT '',
                response_strategy   TEXT DEFAULT 'direct',
                response_priority   INTEGER DEFAULT 3,
                source_page         INTEGER DEFAULT 0,
                source_heading      TEXT DEFAULT '[]',
                source_block_id     TEXT DEFAULT '',
                scoring_section     TEXT,
                scoring_weight      REAL,
                status              TEXT DEFAULT 'pending',
                generated_content   TEXT,
                response_location   TEXT,
                llm_suggested_level TEXT DEFAULT '',
                needs_review        INTEGER DEFAULT 0,
                level_conflict      INTEGER DEFAULT 0,
                review_reason       TEXT
            )
            """
        )
        conn.commit()

        apply_migrations(conn)                       # 应自动补列，且不破坏已有表

        columns = {row[1] for row in conn.execute("PRAGMA table_info(requirements)")}
        assert "is_placeholder" in columns           # 新列已补
        assert "mandatory_level" in columns          # 原始列未受影响
    finally:
        conn.close()


def test_added_columns_declaration_matches_schema() -> None:
    """增量列声明必须落在 requirements 表上（防表名写错导致静默不生效）。"""
    assert "requirements" in ADDED_COLUMNS
    names = {name for name, _ in ADDED_COLUMNS["requirements"]}
    assert "is_placeholder" in names


def test_new_id_prefix() -> None:
    assert new_id("P").startswith("P")
    assert len(new_id()) == 8


# --------------------------------------------------------------------------- #
# projects
# --------------------------------------------------------------------------- #
def test_project_crud(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("智慧城市项目", "a.pdf", buyer_name="某市大数据局",
                                project_code="SZ-001")
    project = tmp_db.get_project(pid)
    assert project is not None
    assert project["name"] == "智慧城市项目"
    assert project["status"] == "created"

    tmp_db.update_project_status(pid, "parsed")
    assert tmp_db.get_project(pid)["status"] == "parsed"

    tmp_db.update_project_meta(pid, total_pages=200, buyer_name="新招标人")
    project = tmp_db.get_project(pid)
    assert project["total_pages"] == 200
    assert project["buyer_name"] == "新招标人"

    assert len(tmp_db.list_projects()) == 1


def test_update_project_meta_ignores_unknown_fields(tmp_db: DatabaseManager) -> None:
    """白名单之外的字段被忽略（防 SQL 注入/误更新）。"""
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.update_project_meta(pid, status="hacked")   # status 不在白名单
    assert tmp_db.get_project(pid)["status"] == "created"


# --------------------------------------------------------------------------- #
# requirements
# --------------------------------------------------------------------------- #
def test_requirement_roundtrip(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    reqs = [
        RequirementPoint(req_id=f"{pid}-REQ-001", source_text="系统必须支持高并发",
                         description="高并发", category="性能需求",
                         mandatory_level="MUST", has_numeric=True, numeric_detail="1000",
                         needs_review=True, review_reason="no_keyword_hit",
                         level_conflict=True, llm_suggested_level="MUST",
                         source_heading_path=["第二章 技术要求"]),
    ]
    assert tmp_db.insert_requirements(pid, reqs) == 1

    rows = tmp_db.query_requirements(pid)
    assert len(rows) == 1

    restored = RequirementPoint.from_mapping(rows[0])
    assert restored.mandatory_level == "MUST"
    assert restored.has_numeric is True
    assert restored.needs_review is True
    assert restored.level_conflict is True
    assert restored.llm_suggested_level == "MUST"
    assert restored.source_heading_path == ["第二章 技术要求"]


def test_requirement_filters(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_requirements(pid, [
        RequirementPoint(req_id=f"{pid}-REQ-001", source_text="a", category="性能需求",
                         mandatory_level="MUST", needs_review=True),
        RequirementPoint(req_id=f"{pid}-REQ-002", source_text="b", category="功能需求",
                         mandatory_level="SHOULD", needs_review=False),
    ])
    assert len(tmp_db.query_requirements(pid, needs_review=True)) == 1
    assert len(tmp_db.query_requirements(pid, mandatory_level="MUST")) == 1
    assert len(tmp_db.query_requirements(pid, category="功能需求")) == 1
    assert tmp_db.count_pending_reviews(pid) == 1
    assert sorted(tmp_db.distinct_categories()) == ["功能需求", "性能需求"]


def test_update_requirement_level_clears_review(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_requirements(pid, [
        RequirementPoint(req_id=f"{pid}-REQ-001", source_text="a", needs_review=True),
    ])
    tmp_db.update_requirement_level(f"{pid}-REQ-001", "MUST", needs_review=False)
    row = tmp_db.query_requirements(pid)[0]
    assert row["mandatory_level"] == "MUST"
    assert row["needs_review"] == 0
    assert row["status"] == "reviewed"


# --------------------------------------------------------------------------- #
# 文档块 / 任务 / 检查 / 日志
# --------------------------------------------------------------------------- #
def test_document_blocks_roundtrip(tmp_db: DatabaseManager, sample_document) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_parsed_document(pid, pid, "a.pdf", sample_document.total_pages,
                                  sample_document.total_blocks)
    count = tmp_db.insert_document_blocks(pid, sample_document.blocks)
    assert count == sample_document.total_blocks

    rows = tmp_db.get_document_blocks(pid)
    assert len(rows) == count
    assert rows[0]["block_order"] == 0


def test_generation_task_lifecycle(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    task_id = tmp_db.create_generation_task(pid, "DOC-06", version=2)
    assert tmp_db.query_one("SELECT status FROM generation_tasks WHERE id = ?",
                            (task_id,))["status"] == "generating"

    tmp_db.finish_generation_task(task_id, output_file="out.docx", word_count=100,
                                  sections_count=3)
    row = tmp_db.query_one("SELECT * FROM generation_tasks WHERE id = ?", (task_id,))
    assert row["status"] == "completed"
    assert row["version"] == 2
    assert tmp_db.latest_task_version(pid, "DOC-06") == 2
    assert tmp_db.latest_task_version(pid, "DOC-01") == 0


def test_generation_task_failure(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    task_id = tmp_db.create_generation_task(pid, "DOC-06")
    tmp_db.finish_generation_task(task_id, error_message="boom")
    assert tmp_db.query_one("SELECT status FROM generation_tasks WHERE id = ?",
                            (task_id,))["status"] == "failed"


def test_compliance_check_persist(tmp_db: DatabaseManager) -> None:
    from src.models.proposal import ComplianceReport

    pid = tmp_db.create_project("p", "a.pdf")
    report = ComplianceReport(
        total_requirements=4, fully_responded=3, partially_responded=1,
        not_responded=0, response_rate=75.0, critical_gaps=["REQ-002"],
        overall_assessment="良好",
    )
    row_id = tmp_db.insert_compliance_check(pid, report)
    assert row_id > 0
    row = tmp_db.query_one("SELECT * FROM compliance_checks WHERE id = ?", (row_id,))
    assert row["fully_responded"] == 3
    assert "REQ-002" in row["critical_gaps"]


def test_kb_document_and_logs(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    tmp_db.insert_kb_document("company", "qualifications.json", "json",
                              doc_type="qualifications", chunk_count=3)
    assert len(tmp_db.query("SELECT * FROM kb_documents")) == 1

    tmp_db.log_operation("parse", project_id=pid, operator="tester", detail="ok",
                         duration_sec=1.5)
    log = tmp_db.query("SELECT * FROM operation_logs")[0]
    assert log["action"] == "parse"
    assert log["operator"] == "tester"
    assert log["status"] == "success"


def test_kb_documents_list_and_delete(tmp_db: DatabaseManager) -> None:
    """知识库索引表：列表（可按库过滤）与按来源删除。"""
    tmp_db.insert_kb_document("company", "q.json", "json", doc_type="qualifications", chunk_count=3)
    tmp_db.insert_kb_document("rule", "r.json", "json", doc_type="rules", chunk_count=5)

    assert len(tmp_db.list_kb_documents()) == 2
    assert len(tmp_db.list_kb_documents("company")) == 1
    assert tmp_db.list_kb_documents("company")[0]["source_file"] == "q.json"

    assert tmp_db.delete_kb_document("company", "q.json") == 1
    assert tmp_db.list_kb_documents("company") == []
    assert len(tmp_db.list_kb_documents()) == 1          # 其他库不受影响
    assert tmp_db.delete_kb_document("company", "nope.json") == 0


def test_bid_result_persist(tmp_db: DatabaseManager) -> None:
    pid = tmp_db.create_project("p", "a.pdf")
    assert tmp_db.insert_bid_result(pid, "won", score=88.5, feedback="中标") > 0
    assert tmp_db.query_one("SELECT result FROM bid_results")["result"] == "won"


def test_context_manager(tmp_path) -> None:
    with DatabaseManager(tmp_path / "ctx.db") as db:
        db.init_db()
        assert "projects" in db.table_names()


def test_cross_thread_usage(tmp_path) -> None:
    """跨线程复用同一实例不抛 ProgrammingError（Streamlit cache_resource 场景）。

    回归背景：连接默认线程亲和，Streamlit 每次脚本重跑在不同工作线程，
    曾触发 "SQLite objects created in a thread can only be used in that same thread"。
    """
    import threading

    db = DatabaseManager(tmp_path / "threads.db")
    db.init_db()
    errors: list[Exception] = []

    def worker(n: int) -> None:
        try:
            for i in range(15):
                pid = db.create_project(f"项目{n}-{i}", "a.pdf")
                db.update_project_status(pid, "parsed")
                db.query_one("SELECT * FROM projects WHERE id = ?", (pid,))
                db.query("SELECT COUNT(*) AS c FROM projects")
        except Exception as exc:  # noqa: BLE001 - 收集线程内异常到主线程断言
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"跨线程访问出错: {errors[:3]}"
    assert len(db.list_projects()) == 90
    db.close()
