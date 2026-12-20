"""SQLite 表结构定义与迁移。

共 **13 张表** = 9 张核心业务表（依据 D20）+ 1 张 P3 扩展表 ``bid_results``
+ ``project_outlines``（FR-050 大纲）+ ``bid_sections``（D37 章节，唯一事实源）
+ ``bid_section_versions``（FR-056 章节历史快照）。
字段与索引依据 docs/05 §3 与本项目第二步指令 §五。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

# --------------------------------------------------------------------------- #
# 表定义
# --------------------------------------------------------------------------- #
CREATE_STATEMENTS: tuple[str, ...] = (
    # 1. projects
    """
    CREATE TABLE IF NOT EXISTS projects (
        id            TEXT PRIMARY KEY,
        name          TEXT NOT NULL,
        tender_file   TEXT NOT NULL,
        project_type  TEXT DEFAULT 'software',
        status        TEXT DEFAULT 'created',
        buyer_name    TEXT DEFAULT '',
        project_code  TEXT DEFAULT '',
        total_pages   INTEGER DEFAULT 0,
        created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    # 2. parsed_documents
    """
    CREATE TABLE IF NOT EXISTS parsed_documents (
        id            TEXT PRIMARY KEY,
        project_id    TEXT NOT NULL,
        source_file   TEXT NOT NULL,
        total_pages   INTEGER DEFAULT 0,
        total_blocks  INTEGER DEFAULT 0,
        raw_markdown  TEXT,
        heading_tree  TEXT,
        metadata_json TEXT,
        created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 3. document_blocks
    """
    CREATE TABLE IF NOT EXISTS document_blocks (
        id            TEXT PRIMARY KEY,
        doc_id        TEXT NOT NULL,
        block_type    TEXT NOT NULL,
        content       TEXT,
        markdown      TEXT,
        page_number   INTEGER DEFAULT 0,
        heading_path  TEXT DEFAULT '[]',
        table_html    TEXT,
        block_order   INTEGER NOT NULL DEFAULT 0,
        created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (doc_id) REFERENCES parsed_documents(id)
    )
    """,
    # 4. requirements（核心表）
    """
    CREATE TABLE IF NOT EXISTS requirements (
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
        review_reason       TEXT,
        is_placeholder      INTEGER DEFAULT 0,
        created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 5. scoring_criteria
    """
    CREATE TABLE IF NOT EXISTS scoring_criteria (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id      TEXT NOT NULL,
        section_name    TEXT NOT NULL,
        max_score       REAL NOT NULL,
        scoring_factors TEXT DEFAULT '[]',
        source_text     TEXT,
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 6. generation_tasks
    """
    CREATE TABLE IF NOT EXISTS generation_tasks (
        id              TEXT PRIMARY KEY,
        project_id      TEXT NOT NULL,
        doc_type        TEXT NOT NULL,
        version         INTEGER DEFAULT 1,
        status          TEXT DEFAULT 'pending',
        output_file     TEXT,
        word_count      INTEGER DEFAULT 0,
        sections_count  INTEGER DEFAULT 0,
        responding_reqs TEXT DEFAULT '[]',
        error_message   TEXT,
        started_at      TIMESTAMP,
        completed_at    TIMESTAMP,
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 7. compliance_checks
    """
    CREATE TABLE IF NOT EXISTS compliance_checks (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id      TEXT NOT NULL,
        task_id         TEXT,
        total_reqs      INTEGER DEFAULT 0,
        fully_responded INTEGER DEFAULT 0,
        partially       INTEGER DEFAULT 0,
        not_responded   INTEGER DEFAULT 0,
        response_rate   REAL DEFAULT 0,
        critical_gaps   TEXT DEFAULT '[]',
        check_results   TEXT DEFAULT '[]',
        assessment      TEXT,
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 8. kb_documents
    """
    CREATE TABLE IF NOT EXISTS kb_documents (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        kb_id         TEXT NOT NULL,
        source_file   TEXT NOT NULL,
        file_format   TEXT,
        doc_type      TEXT,
        chunk_count   INTEGER DEFAULT 0,
        metadata_json TEXT,
        ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    # 9. operation_logs
    """
    CREATE TABLE IF NOT EXISTS operation_logs (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id   TEXT,
        operator     TEXT DEFAULT 'system',
        action       TEXT NOT NULL,
        detail       TEXT,
        duration_sec REAL,
        status       TEXT DEFAULT 'success',
        error_msg    TEXT,
        created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """,
    # 10. bid_results（P3 扩展表）
    """
    CREATE TABLE IF NOT EXISTS bid_results (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        project_id  TEXT NOT NULL,
        result      TEXT,
        score       REAL,
        feedback    TEXT,
        recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 11. project_outlines（FR-050，3-1 批次：按项目落库的"可编辑大纲"）
    #     不污染全局模板 default_outline.json——大纲是"每个项目一份"的判断，
    #     不同招标文件的技术标结构本就不同。
    """
    CREATE TABLE IF NOT EXISTS project_outlines (
        project_id   TEXT PRIMARY KEY,
        outline_json TEXT NOT NULL,
        doc_type     TEXT DEFAULT 'DOC-06',
        updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 12. bid_sections（D37：结构化章节为唯一事实源，docx 为导出物）
    """
    CREATE TABLE IF NOT EXISTS bid_sections (
        id                  TEXT PRIMARY KEY,
        project_id          TEXT NOT NULL,
        doc_type            TEXT NOT NULL,
        version             INTEGER NOT NULL DEFAULT 1,
        section_order       INTEGER NOT NULL DEFAULT 0,
        title               TEXT DEFAULT '',
        level               INTEGER DEFAULT 1,
        content             TEXT DEFAULT '',
        responding_req_ids  TEXT DEFAULT '[]',
        kb_citations        TEXT DEFAULT '[]',
        gen_status          TEXT DEFAULT 'ok',
        edited_by_human     INTEGER DEFAULT 0,
        created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
    # 13. bid_section_versions（FR-056，批次 4-1：章节版本快照）
    #     问题：`bid_sections` 是**覆盖式更新**——人工修改、单章重生成、整篇重生成
    #     都会覆盖原稿，误改**不可恢复**。快照表在每次写入前留一行（内容未变则不写），
    #     支持差异对比与一键回滚；保留条数由配置控制（超限按章节裁剪）。
    """
    CREATE TABLE IF NOT EXISTS bid_section_versions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        section_id      TEXT NOT NULL,
        project_id      TEXT NOT NULL,
        doc_type        TEXT NOT NULL,
        revision        INTEGER NOT NULL DEFAULT 1,
        title           TEXT DEFAULT '',
        level           INTEGER DEFAULT 1,
        content         TEXT DEFAULT '',
        gen_status      TEXT DEFAULT 'ok',
        edited_by_human INTEGER DEFAULT 0,
        source          TEXT DEFAULT 'edit',
        content_hash    TEXT DEFAULT '',
        created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (project_id) REFERENCES projects(id)
    )
    """,
)

CREATE_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_doc_project ON parsed_documents(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_blocks_doc ON document_blocks(doc_id)",
    "CREATE INDEX IF NOT EXISTS idx_blocks_type ON document_blocks(block_type)",
    "CREATE INDEX IF NOT EXISTS idx_req_project ON requirements(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_req_level ON requirements(mandatory_level)",
    "CREATE INDEX IF NOT EXISTS idx_req_status ON requirements(status)",
    "CREATE INDEX IF NOT EXISTS idx_req_category ON requirements(category)",
    "CREATE INDEX IF NOT EXISTS idx_req_review ON requirements(needs_review)",
    "CREATE INDEX IF NOT EXISTS idx_scoring_project ON scoring_criteria(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_task_project ON generation_tasks(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_task_status ON generation_tasks(status)",
    "CREATE INDEX IF NOT EXISTS idx_task_doctype ON generation_tasks(doc_type)",
    "CREATE INDEX IF NOT EXISTS idx_check_project ON compliance_checks(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_check_task ON compliance_checks(task_id)",
    "CREATE INDEX IF NOT EXISTS idx_kbdoc_kb ON kb_documents(kb_id)",
    "CREATE INDEX IF NOT EXISTS idx_log_project ON operation_logs(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_log_action ON operation_logs(action)",
    "CREATE INDEX IF NOT EXISTS idx_section_project ON bid_sections(project_id)",
    "CREATE INDEX IF NOT EXISTS idx_section_doc ON bid_sections(project_id, doc_type, version)",
    "CREATE INDEX IF NOT EXISTS idx_sectionver_section ON bid_section_versions(section_id, revision)",
    "CREATE INDEX IF NOT EXISTS idx_sectionver_project ON bid_section_versions(project_id, doc_type)",
)

#: 13 张表名（供校验器与测试使用）
TABLE_NAMES: tuple[str, ...] = (
    "projects",
    "parsed_documents",
    "document_blocks",
    "requirements",
    "scoring_criteria",
    "generation_tasks",
    "compliance_checks",
    "kb_documents",
    "operation_logs",
    "bid_results",
    "project_outlines",
    "bid_sections",
    "bid_section_versions",
)


def apply_migrations(conn: sqlite3.Connection) -> None:
    """执行全部建表与建索引语句（幂等）。"""
    cur = conn.cursor()
    for stmt in CREATE_STATEMENTS:
        cur.execute(stmt)
    for stmt in CREATE_INDEXES:
        cur.execute(stmt)
    _ensure_columns(conn)
    conn.commit()


#: 增量列（老库升级用）：表名 → [(列名, 列定义)]
#: 说明：``CREATE TABLE IF NOT EXISTS`` 对已存在的表不生效，故新增列必须显式 ALTER。
ADDED_COLUMNS: dict[str, list[tuple[str, str]]] = {
    "requirements": [
        # 提取失败分块的"待人工补录"占位项：可见、拦截生成，但不进入正文生成/合规检查
        ("is_placeholder", "INTEGER DEFAULT 0"),
    ],
    "projects": [
        # FR-057（4-1 批次）：该项目是否按**暗标**生成/导出（不注入公司信息 + 导出清元数据）。
        # **无默认值 → NULL 表示"未设置，跟随 config.yaml 的 blinding.default_mode"**；
        # 显式开关后写 0/1（项目设置优先于配置默认，见 pipeline.is_blind）。
        ("blind_mode", "INTEGER"),
    ],
    "bid_sections": [
        # FR-026 引用溯源：章节生成时注入 Prompt 的知识库检索结果（JSON 数组）
        ("kb_citations", "TEXT DEFAULT '[]'"),
        # D58 生成增强：章节内容状态 ok/failed/regenerated（"生成失败"从正文里的一句话升级为可查询状态）
        ("gen_status", "TEXT DEFAULT 'ok'"),
    ],
}


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """为已存在的表补齐新增列（幂等；SQLite 不支持 ADD COLUMN IF NOT EXISTS）。"""
    for table, columns in ADDED_COLUMNS.items():
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        if not rows:                     # 表不存在（异常情况，交由建表语句处理）
            continue
        existing = {row[1] for row in rows}
        for name, ddl in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def apply_migrations_to_path(db_path: str | Path) -> None:
    """便捷函数：对指定数据库文件执行迁移。"""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        apply_migrations(conn)
    finally:
        conn.close()
