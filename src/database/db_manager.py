"""SQLite 数据库管理器。

- 模块 M06（数据存储）；数据的唯一访问入口；
- 不使用 ORM，直接以 sqlite3 + 参数化 SQL 实现；
- 所有写入均通过本类，便于统一事务与审计；
- **线程安全**：Streamlit 会把同一缓存实例（含连接）用于不同工作线程，
  因此连接以 ``check_same_thread=False`` 创建，并用 ``RLock`` 串行化全部访问
  （修复：ProgrammingError: SQLite objects created in a thread can only be
  used in that same thread）。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.database.migrations import TABLE_NAMES, apply_migrations
from src.models.proposal import SECTION_OK
from src.models.requirement import RequirementPoint


def _dumps(value: Any) -> str:
    """列表/字典序列化为 JSON 字符串。"""
    return json.dumps(value, ensure_ascii=False)


def new_id(prefix: str = "") -> str:
    """生成短 ID（UUID 前 8 位）。"""
    raw = uuid.uuid4().hex[:8]
    return f"{prefix}{raw}" if prefix else raw


class DatabaseManager:
    """SQLite 连接与数据访问封装（线程安全）。"""

    #: 多会话并发写入时的锁等待上限（秒）
    BUSY_TIMEOUT_SEC = 30.0

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        # RLock：允许域方法嵌套调用 execute/query 时重入
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # 连接管理
    # ------------------------------------------------------------------ #
    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    def connect(self) -> sqlite3.Connection:
        """建立连接（启用外键与 Row 工厂；跨线程复用 + WAL）。"""
        with self._lock:
            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,       # Streamlit 跨线程复用同一实例
                timeout=self.BUSY_TIMEOUT_SEC,  # 多会话并发写时的锁等待
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")   # 读写并发更友好
            self._conn = conn
            return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "DatabaseManager":
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ #
    # 迁移与通用执行（全部经 RLock 串行化）
    # ------------------------------------------------------------------ #
    def init_db(self) -> None:
        """执行迁移，确保 13 张表与索引存在（幂等）。"""
        with self._lock:
            apply_migrations(self.conn)

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def executemany(self, sql: str, seq: Iterable[Sequence[Any]]) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.executemany(sql, seq)
            self.conn.commit()
            return cur

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self.conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    def table_names(self) -> list[str]:
        rows = self.query("SELECT name FROM sqlite_master WHERE type='table'")
        return sorted(r["name"] for r in rows if not r["name"].startswith("sqlite_"))

    def distinct_categories(self) -> list[str]:
        """requirements 表中已出现的 category 取值（供配置一致性校验）。"""
        rows = self.query("SELECT DISTINCT category FROM requirements")
        return sorted(r["category"] for r in rows if r["category"])

    # ------------------------------------------------------------------ #
    # projects
    # ------------------------------------------------------------------ #
    def create_project(
        self,
        name: str,
        tender_file: str,
        project_type: str = "software",
        buyer_name: str = "",
        project_code: str = "",
        project_id: str | None = None,
    ) -> str:
        pid = project_id or new_id()
        self.execute(
            """
            INSERT INTO projects (id, name, tender_file, project_type, status,
                                  buyer_name, project_code)
            VALUES (?, ?, ?, ?, 'created', ?, ?)
            """,
            (pid, name, tender_file, project_type, buyer_name, project_code),
        )
        return pid

    def get_project(self, project_id: str) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM projects WHERE id = ?", (project_id,))

    def list_projects(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM projects ORDER BY created_at DESC")

    def update_project_status(self, project_id: str, status: str) -> None:
        self.execute(
            "UPDATE projects SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (status, project_id),
        )

    def update_project_meta(self, project_id: str, **fields: Any) -> None:
        """更新 projects 的若干元数据字段（白名单）。"""
        allowed = {"name", "buyer_name", "project_code", "total_pages", "project_type"}
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return
        cols = ", ".join(f"{k} = ?" for k in updates)
        self.execute(
            f"UPDATE projects SET {cols}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (*updates.values(), project_id),
        )

    def set_project_blind_mode(self, project_id: str, enabled: bool) -> None:
        """设置项目"暗标模式"（FR-057：生成不注入公司信息 + 导出清元数据）。"""
        self.execute(
            "UPDATE projects SET blind_mode = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (1 if enabled else 0, project_id),
        )

    def project_blind_mode(self, project_id: str) -> bool:
        """读取项目暗标模式（老库无该列时按 False 处理）。"""
        try:
            row = self.query_one("SELECT blind_mode FROM projects WHERE id = ?", (project_id,))
        except sqlite3.OperationalError:
            return False
        return bool(row["blind_mode"]) if row is not None and row["blind_mode"] else False

    # ------------------------------------------------------------------ #
    # parsed_documents / document_blocks
    # ------------------------------------------------------------------ #
    def insert_parsed_document(
        self,
        doc_id: str,
        project_id: str,
        source_file: str,
        total_pages: int,
        total_blocks: int,
        raw_markdown: str = "",
        heading_tree: Any = None,
        metadata_json: Any = None,
    ) -> str:
        self.execute(
            """
            INSERT OR REPLACE INTO parsed_documents
                (id, project_id, source_file, total_pages, total_blocks,
                 raw_markdown, heading_tree, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                project_id,
                source_file,
                total_pages,
                total_blocks,
                raw_markdown,
                _dumps(heading_tree or {}),
                _dumps(metadata_json or {}),
            ),
        )
        return doc_id

    def insert_document_blocks(self, doc_id: str, blocks: list[Any]) -> int:
        """批量写入内容块；blocks 为 DocumentBlock 列表。"""
        rows = [
            (
                blk.block_id,
                doc_id,
                blk.block_type,
                blk.content,
                blk.markdown,
                blk.page_number,
                _dumps(blk.heading_path),
                blk.table_html,
                blk.block_order,
            )
            for blk in blocks
        ]
        if not rows:
            return 0
        self.executemany(
            """
            INSERT OR REPLACE INTO document_blocks
                (id, doc_id, block_type, content, markdown, page_number,
                 heading_path, table_html, block_order)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def get_document_blocks(self, doc_id: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT * FROM document_blocks WHERE doc_id = ? ORDER BY block_order",
            (doc_id,),
        )

    # ------------------------------------------------------------------ #
    # requirements（核心表）
    # ------------------------------------------------------------------ #
    def insert_requirements(self, project_id: str, requirements: list[RequirementPoint]) -> int:
        """批量写入需求点。"""
        rows = [
            (
                req.req_id,
                project_id,
                req.source_text,
                req.description,
                req.category,
                req.sub_category,
                req.mandatory_level,
                _dumps(req.mandatory_keywords),
                int(req.has_numeric),
                req.numeric_detail,
                req.response_strategy,
                req.response_priority,
                req.source_page,
                _dumps(req.source_heading_path),
                req.source_block_id,
                req.scoring_section,
                req.scoring_weight,
                req.status,
                req.generated_content,
                req.response_location,
                req.llm_suggested_level,
                int(req.needs_review),
                int(req.level_conflict),
                req.review_reason,
                int(req.is_placeholder),
            )
            for req in requirements
        ]
        if not rows:
            return 0
        self.executemany(
            """
            INSERT OR REPLACE INTO requirements
                (id, project_id, source_text, description, category, sub_category,
                 mandatory_level, mandatory_keywords, has_numeric, numeric_detail,
                 response_strategy, response_priority, source_page, source_heading,
                 source_block_id, scoring_section, scoring_weight, status,
                 generated_content, response_location, llm_suggested_level,
                 needs_review, level_conflict, review_reason, is_placeholder)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def query_requirements(
        self,
        project_id: str,
        needs_review: bool | None = None,
        mandatory_level: str | None = None,
        category: str | None = None,
        status: str | None = None,
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM requirements WHERE project_id = ?"
        params: list[Any] = [project_id]
        if needs_review is not None:
            sql += " AND needs_review = ?"
            params.append(int(needs_review))
        if mandatory_level:
            sql += " AND mandatory_level = ?"
            params.append(mandatory_level)
        if category:
            sql += " AND category = ?"
            params.append(category)
        if status:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY source_page, id"
        return self.query(sql, params)

    def count_pending_reviews(self, project_id: str) -> int:
        """待人工复核的需求点数（供 ReviewGate 使用）。"""
        row = self.query_one(
            "SELECT COUNT(*) AS c FROM requirements WHERE project_id = ? AND needs_review = 1",
            (project_id,),
        )
        return int(row["c"]) if row else 0

    def update_requirement_level(
        self,
        req_id: str,
        mandatory_level: str,
        needs_review: bool = False,
        review_reason: str | None = None,
    ) -> None:
        """人工复核后回写等级并解除复核标记。"""
        self.execute(
            """
            UPDATE requirements
               SET mandatory_level = ?, needs_review = ?, review_reason = ?,
                   status = 'reviewed', updated_at = CURRENT_TIMESTAMP
             WHERE id = ?
            """,
            (mandatory_level, int(needs_review), review_reason, req_id),
        )

    # ------------------------------------------------------------------ #
    # generation_tasks
    # ------------------------------------------------------------------ #
    def create_generation_task(
        self,
        project_id: str,
        doc_type: str,
        version: int = 1,
        task_id: str | None = None,
    ) -> str:
        tid = task_id or new_id("T")
        self.execute(
            """
            INSERT INTO generation_tasks (id, project_id, doc_type, version, status, started_at)
            VALUES (?, ?, ?, ?, 'generating', CURRENT_TIMESTAMP)
            """,
            (tid, project_id, doc_type, version),
        )
        return tid

    def finish_generation_task(
        self,
        task_id: str,
        output_file: str | None = None,
        word_count: int = 0,
        sections_count: int = 0,
        error_message: str | None = None,
    ) -> None:
        status = "failed" if error_message else "completed"
        self.execute(
            """
            UPDATE generation_tasks
               SET status = ?, output_file = ?, word_count = ?, sections_count = ?,
                   error_message = ?, completed_at = CURRENT_TIMESTAMP
             WHERE id = ?
            """,
            (status, output_file, word_count, sections_count, error_message, task_id),
        )

    def latest_task_version(self, project_id: str, doc_type: str) -> int:
        row = self.query_one(
            "SELECT MAX(version) AS v FROM generation_tasks WHERE project_id = ? AND doc_type = ?",
            (project_id, doc_type),
        )
        return int(row["v"]) if row and row["v"] is not None else 0

    # ------------------------------------------------------------------ #
    # bid_sections（D37：结构化章节是唯一事实源，docx 只是导出物）
    # ------------------------------------------------------------------ #
    def insert_bid_sections(self, project_id: str, doc_type: str, version: int,
                            sections: list[Any]) -> int:
        """批量写入某文档某版本的章节（先清空同版本，保证幂等重生成）。"""
        if not sections:
            return 0
        self.execute(
            "DELETE FROM bid_sections WHERE project_id = ? AND doc_type = ? AND version = ?",
            (project_id, doc_type, version),
        )
        rows = [
            (
                f"{project_id}-{doc_type}-v{version}-S{index:03d}",
                project_id,
                doc_type,
                version,
                index,
                section.title or "",
                int(section.level or 1),
                section.content or "",
                _dumps(list(section.responding_req_ids or [])),
                _dumps(list(getattr(section, "kb_citations", None) or [])),
                str(getattr(section, "gen_status", None) or SECTION_OK),
                0,
            )
            for index, section in enumerate(sections, start=1)
        ]
        self.executemany(
            """
            INSERT OR REPLACE INTO bid_sections
                (id, project_id, doc_type, version, section_order, title, level,
                 content, responding_req_ids, kb_citations, gen_status, edited_by_human)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def get_bid_sections(self, project_id: str, doc_type: str | None = None,
                         version: int | None = None) -> list[sqlite3.Row]:
        """读取章节（默认取该文档的最新版本；未指定文档类型则返回全部最新版本）。

        老库可能没有 ``kb_citations`` 列（FR-026 之前建表）——读取时用
        ``COALESCE`` 兜底为空数组字符串，避免 KeyError。
        """
        sql = ("SELECT id, project_id, doc_type, version, section_order, title, level, "
               "content, responding_req_ids, "
               "COALESCE(kb_citations, '[]') AS kb_citations, "
               "COALESCE(gen_status, 'ok') AS gen_status, "
               "edited_by_human, created_at, updated_at "
               "FROM bid_sections WHERE project_id = ?")
        params: list[Any] = [project_id]
        if doc_type:
            sql += " AND doc_type = ?"
            params.append(doc_type)
        if version is not None:
            sql += " AND version = ?"
            params.append(version)
        else:
            sql += (" AND version = (SELECT MAX(version) FROM bid_sections b2 "
                    "WHERE b2.project_id = bid_sections.project_id "
                    "AND b2.doc_type = bid_sections.doc_type)")
        sql += " ORDER BY doc_type, section_order"
        return self.query(sql, params)

    def insert_bid_section(self, project_id: str, doc_type: str, version: int,
                           title: str, level: int = 1, content: str = "",
                           gen_status: str = SECTION_OK,
                           responding_req_ids: list[str] | None = None,
                           kb_citations: list[Any] | None = None,
                           section_order: int | None = None) -> str:
        """新增单个章节（FR-058 评分缺口补章用；已存在的章节走 update）。

        ``section_order`` 缺省排在末尾；ID 带 ``G`` 前缀（generated/补充章），
        与整篇生成产生的 ``S###`` 序号章节区分开，避免 ID 冲突。
        """
        if section_order is None:
            row = self.query_one(
                "SELECT COALESCE(MAX(section_order), 0) AS m FROM bid_sections "
                "WHERE project_id = ? AND doc_type = ? AND version = ?",
                (project_id, doc_type, version))
            section_order = int(row["m"] if row else 0) + 1
        section_id = f"{project_id}-{doc_type}-v{version}-G{new_id()}"
        self.execute(
            """
            INSERT OR REPLACE INTO bid_sections
                (id, project_id, doc_type, version, section_order, title, level,
                 content, responding_req_ids, kb_citations, gen_status, edited_by_human)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (section_id, project_id, doc_type, version, int(section_order), title,
             int(level), content, _dumps(list(responding_req_ids or [])),
             _dumps(list(kb_citations or [])), gen_status),
        )
        return section_id

    def update_bid_section(self, section_id: str, content: str,
                           title: str | None = None,
                           gen_status: str | None = None,
                           edited_by_human: bool = True,
                           kb_citations: list[Any] | None = None) -> int:
        """更新章节正文。

        默认按**人工修改**处理（置 ``edited_by_human=1``，便于识别与保护）；
        单章重生成时传 ``edited_by_human=False`` 且 ``gen_status='regenerated'``
        （它是 AI 产出，不是人工成果），并可同时刷新 ``kb_citations``。
        """
        cur = self.execute(
            """
            UPDATE bid_sections
               SET content = ?, title = COALESCE(?, title),
                   gen_status = COALESCE(?, gen_status),
                   kb_citations = COALESCE(?, kb_citations),
                   edited_by_human = ?,
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = ?
            """,
            (content, title, gen_status,
             _dumps(list(kb_citations)) if kb_citations is not None else None,
             1 if edited_by_human else 0, section_id),
        )
        return int(getattr(cur, "rowcount", 0) or 0)

    # ------------------------------------------------------------------ #
    # 章节版本快照（FR-056，批次 4-1）
    #   覆盖式更新是隐患：人工修改 / 单章重生成 / 整篇重生成都会盖掉原稿。
    #   这里只做"写前留痕"，判断（何时回滚、接受哪一版）全部交给人。
    # ------------------------------------------------------------------ #
    def snapshot_bid_section(self, section_id: str, source: str = "edit",
                             force: bool = False) -> int:
        """给章节当前内容留一份快照，返回快照 id（**内容未变则不重复写**，返回 0）。

        ``source``：``edit``（人工修改）/ ``regen``（单章重生成）/
        ``doc_regen``（整篇重生成）/ ``rollback``（回滚前留住当前稿）。
        """
        from src.generator.section_history import content_hash

        row = self.query_one("SELECT * FROM bid_sections WHERE id = ?", (section_id,))
        if row is None:
            return 0
        content = row["content"] or ""
        digest = content_hash(content)
        latest = self.query_one(
            "SELECT revision, content_hash FROM bid_section_versions "
            "WHERE section_id = ? ORDER BY revision DESC LIMIT 1", (section_id,))
        if latest is not None and not force and latest["content_hash"] == digest:
            return 0                                    # 与最近快照一致 → 无新信息
        revision = int(latest["revision"] if latest else 0) + 1
        cur = self.execute(
            """
            INSERT INTO bid_section_versions
                (section_id, project_id, doc_type, revision, title, level, content,
                 gen_status, edited_by_human, source, content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (section_id, row["project_id"], row["doc_type"], revision,
             row["title"] or "", int(row["level"] or 1), content,
             row["gen_status"] or SECTION_OK, int(row["edited_by_human"] or 0),
             source, digest),
        )
        return int(cur.lastrowid or 0)

    def snapshot_document_sections(self, project_id: str, doc_type: str, version: int,
                                   source: str = "doc_regen") -> int:
        """整篇重生成前，给该文档该版本的**全部已落库章节**留快照，返回条数。"""
        rows = self.query(
            "SELECT id FROM bid_sections WHERE project_id = ? AND doc_type = ? AND version = ?",
            (project_id, doc_type, version))
        saved = 0
        for row in rows:
            if self.snapshot_bid_section(row["id"], source=source):
                saved += 1
        return saved

    def list_section_versions(self, section_id: str,
                              limit: int = 50) -> list[sqlite3.Row]:
        """章节历史（新的在前；含内容长度与来源，不含全文，避免页面拉整章）。"""
        return self.query(
            "SELECT id, section_id, project_id, doc_type, revision, title, level, "
            "gen_status, edited_by_human, source, content_hash, created_at, "
            "LENGTH(COALESCE(content, '')) AS chars, "
            "SUBSTR(COALESCE(content, ''), 1, 200) AS preview "
            "FROM bid_section_versions WHERE section_id = ? "
            "ORDER BY revision DESC LIMIT ?",
            (section_id, int(limit)),
        )

    def get_section_version(self, version_id: int) -> sqlite3.Row | None:
        return self.query_one(
            "SELECT * FROM bid_section_versions WHERE id = ?", (int(version_id),))

    def count_section_versions(self, project_id: str | None = None) -> int:
        if project_id:
            row = self.query_one(
                "SELECT COUNT(*) AS c FROM bid_section_versions WHERE project_id = ?",
                (project_id,))
        else:
            row = self.query_one("SELECT COUNT(*) AS c FROM bid_section_versions")
        return int(row["c"]) if row else 0

    def restore_bid_section(self, version_id: int) -> dict[str, Any]:
        """把章节正文回滚到指定快照（**回滚前先把当前稿另存一份**，回滚本身也可撤销）。"""
        snapshot = self.get_section_version(version_id)
        if snapshot is None:
            raise ValueError(f"章节快照不存在：{version_id}")
        section_id = snapshot["section_id"]
        current = self.query_one("SELECT * FROM bid_sections WHERE id = ?", (section_id,))
        if current is None:
            raise ValueError(f"章节已不存在（可能已被删除或整篇重新生成）：{section_id}")
        kept = self.snapshot_bid_section(section_id, source="rollback")
        self.execute(
            """
            UPDATE bid_sections
               SET content = ?, title = ?, level = ?, gen_status = ?,
                   edited_by_human = 0, updated_at = CURRENT_TIMESTAMP
             WHERE id = ?
            """,
            (snapshot["content"] or "", snapshot["title"] or current["title"] or "",
             int(snapshot["level"] or 1), snapshot["gen_status"] or SECTION_OK, section_id),
        )
        return {
            "section_id": section_id,
            "project_id": snapshot["project_id"],
            "doc_type": snapshot["doc_type"],
            "revision": int(snapshot["revision"]),
            "chars": len(snapshot["content"] or ""),
            "kept_snapshot_id": kept,       # 回滚前当前稿的快照 id（0 表示内容一致未新存）
            "title": snapshot["title"] or current["title"] or "",
        }

    def purge_section_versions(self, keep: int = 20,
                               project_id: str | None = None) -> int:
        """裁剪历史快照：每个章节只保留最新 ``keep`` 条（``keep<=0`` 表示不裁剪）。"""
        if keep <= 0:
            return 0
        sql = ("SELECT section_id FROM bid_section_versions "
               "GROUP BY section_id HAVING COUNT(*) > ?")
        params: list[Any] = [int(keep)]
        if project_id:
            sql += " AND project_id = ?"
            params.append(project_id)
        removed = 0
        for row in self.query(sql, params):
            cur = self.execute(
                "DELETE FROM bid_section_versions WHERE section_id = ? AND id NOT IN "
                "(SELECT id FROM bid_section_versions WHERE section_id = ? "
                " ORDER BY revision DESC LIMIT ?)",
                (row["section_id"], row["section_id"], int(keep)),
            )
            removed += int(getattr(cur, "rowcount", 0) or 0)
        return removed

    def count_edited_sections(self, project_id: str, doc_type: str) -> int:
        row = self.query_one(
            "SELECT COUNT(*) AS c FROM bid_sections "
            "WHERE project_id = ? AND doc_type = ? AND edited_by_human = 1",
            (project_id, doc_type),
        )
        return int(row["c"]) if row else 0

    def count_sections_by_status(self, project_id: str, doc_type: str | None = None) -> dict[str, int]:
        """按 ``gen_status`` 统计章节数（D58：驱动"需人工处理章节"清单）。"""
        sql = ("SELECT COALESCE(gen_status, 'ok') AS s, COUNT(*) AS c FROM bid_sections "
               "WHERE project_id = ?")
        params: list[Any] = [project_id]
        if doc_type:
            sql += " AND doc_type = ?"
            params.append(doc_type)
        sql += " GROUP BY s"
        return {row["s"]: int(row["c"]) for row in self.query(sql, params)}

    def list_problem_sections(self, project_id: str, doc_type: str | None = None,
                              max_chars: int = 120,
                              markers: Sequence[str] = ()) -> list[sqlite3.Row]:
        """列出需要人工关注的章节：生成失败 / 正文过短 / **命中可疑标记词**。

        ``markers``（实证 #28）：模型在"信息不足"时会写出
        "由于未提供…无法生成"这类**过程性说明**——它不报错、状态仍是 `ok`，
        却是一整段废内容，必须能被查出来（不能只靠人通读）。
        """
        sql = ("SELECT id, doc_type, version, section_order, title, level, gen_status, "
               "edited_by_human, LENGTH(COALESCE(content, '')) AS chars, "
               "SUBSTR(COALESCE(content, ''), 1, 240) AS preview "
               "FROM bid_sections WHERE project_id = ?")
        params: list[Any] = [project_id]
        if doc_type:
            sql += " AND doc_type = ?"
            params.append(doc_type)
        conditions = ["COALESCE(gen_status, 'ok') = 'failed'",
                      "LENGTH(COALESCE(content, '')) < ?"]
        params.append(int(max_chars))
        for marker in markers:
            conditions.append("COALESCE(content, '') LIKE ?")
            params.append(f"%{marker}%")
        sql += " AND (" + " OR ".join(conditions) + ") ORDER BY doc_type, section_order"
        return self.query(sql, params)

    def latest_document_rows(self, project_id: str) -> list[sqlite3.Row]:
        """每个文档**最新版本**的任务行（生成结果总览用；避免历史版本干扰）。"""
        return self.query(
            """
            SELECT * FROM generation_tasks g
             WHERE project_id = ?
               AND version = (SELECT MAX(version) FROM generation_tasks g2
                               WHERE g2.project_id = g.project_id AND g2.doc_type = g.doc_type)
             ORDER BY doc_type
            """,
            (project_id,),
        )

    # ------------------------------------------------------------------ #
    # project_outlines（FR-050，D61：按项目落库的"可编辑大纲"）
    # ------------------------------------------------------------------ #
    def save_project_outline(self, project_id: str, outline: list[dict],
                             doc_type: str = "DOC-06") -> None:
        """保存该项目的大纲（覆盖式；大纲是"每个项目一份"的判断，不污染全局模板）。"""
        self.execute(
            """
            INSERT OR REPLACE INTO project_outlines (project_id, outline_json, doc_type,
                                                     updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """,
            (project_id, _dumps(list(outline)), doc_type),
        )

    def get_project_outline(self, project_id: str) -> list[dict] | None:
        """读取项目自定义大纲；未自定义返回 None（由调用方回退默认模板）。"""
        row = self.query_one(
            "SELECT outline_json FROM project_outlines WHERE project_id = ?", (project_id,))
        if row is None:
            return None
        try:
            data = json.loads(row["outline_json"] or "[]")
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, list) else None

    def delete_project_outline(self, project_id: str) -> int:
        cur = self.execute("DELETE FROM project_outlines WHERE project_id = ?", (project_id,))
        return int(getattr(cur, "rowcount", 0) or 0)

    # ------------------------------------------------------------------ #
    # 项目删除（含影响面统计，供 UI"删除前先看清楚"）
    # ------------------------------------------------------------------ #
    #: 删除项目时要清理的子表（顺序：先子后父）。
    #: ``document_blocks`` 的外键指向 ``parsed_documents(id)``，故必须排在它前面；
    #: ``operation_logs`` **不删**——审计留痕需保留（该表无外键约束，删除项目不会失败）。
    PROJECT_CHILD_TABLES: tuple[tuple[str, str], ...] = (
        ("requirements", "project_id"),
        ("scoring_criteria", "project_id"),
        ("generation_tasks", "project_id"),
        ("compliance_checks", "project_id"),
        ("bid_sections", "project_id"),
        ("project_outlines", "project_id"),
        ("bid_results", "project_id"),
        ("document_blocks", "doc_id"),
        ("parsed_documents", "id"),
    )

    def project_usage(self, project_id: str) -> dict[str, int]:
        """统计该项目在各表的记录数（删除前展示影响面）。"""
        usage: dict[str, int] = {}
        for table, column in self.PROJECT_CHILD_TABLES:
            row = self.query_one(
                f"SELECT COUNT(*) AS c FROM {table} WHERE {column} = ?", (project_id,))
            usage[table] = int(row["c"]) if row else 0
        row = self.query_one(
            "SELECT COUNT(*) AS c FROM operation_logs WHERE project_id = ?", (project_id,))
        usage["operation_logs（保留）"] = int(row["c"]) if row else 0
        return usage

    def delete_project(self, project_id: str) -> dict[str, int]:
        """删除项目及其全部子表记录（**单事务**，失败回滚）。

        Returns:
            ``{表名: 删除行数}``（含 ``projects``），便于 UI 如实回显"删了什么"。
        """
        deleted: dict[str, int] = {}
        with self._lock:
            try:
                for table, column in self.PROJECT_CHILD_TABLES:
                    cur = self.conn.execute(
                        f"DELETE FROM {table} WHERE {column} = ?", (project_id,))
                    deleted[table] = int(cur.rowcount or 0)
                cur = self.conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
                deleted["projects"] = int(cur.rowcount or 0)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return deleted

    # ------------------------------------------------------------------ #
    # operation_logs（UX-8 操作时间线）
    # ------------------------------------------------------------------ #
    def query_operation_logs(self, project_id: str | None = None,
                             limit: int = 200) -> list[sqlite3.Row]:
        """读取操作日志（时间倒序），供时间线与导出使用。"""
        if project_id:
            return self.query(
                "SELECT * FROM operation_logs WHERE project_id = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (project_id, int(limit)),
            )
        return self.query(
            "SELECT * FROM operation_logs ORDER BY created_at DESC, id DESC LIMIT ?",
            (int(limit),),
        )

    # ------------------------------------------------------------------ #
    # compliance_checks
    # ------------------------------------------------------------------ #
    def insert_compliance_check(self, project_id: str, report: Any, task_id: str | None = None) -> int:
        cur = self.execute(
            """
            INSERT INTO compliance_checks
                (project_id, task_id, total_reqs, fully_responded, partially,
                 not_responded, response_rate, critical_gaps, check_results, assessment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                task_id,
                report.total_requirements,
                report.fully_responded,
                report.partially_responded,
                report.not_responded,
                report.response_rate,
                _dumps(report.critical_gaps),
                _dumps(report.check_results),
                report.overall_assessment,
            ),
        )
        return int(cur.lastrowid or 0)

    # ------------------------------------------------------------------ #
    # kb_documents
    # ------------------------------------------------------------------ #
    def insert_kb_document(
        self,
        kb_id: str,
        source_file: str,
        file_format: str,
        doc_type: str = "",
        chunk_count: int = 0,
        metadata: Any = None,
    ) -> int:
        cur = self.execute(
            """
            INSERT INTO kb_documents
                (kb_id, source_file, file_format, doc_type, chunk_count, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (kb_id, source_file, file_format, doc_type, chunk_count, _dumps(metadata or {})),
        )
        return int(cur.lastrowid or 0)

    def list_kb_documents(self, kb_id: str | None = None) -> list[sqlite3.Row]:
        """列出知识库文档索引（可按库过滤），最新导入在前。"""
        if kb_id:
            return self.query(
                "SELECT * FROM kb_documents WHERE kb_id = ? ORDER BY ingested_at DESC, id DESC",
                (kb_id,),
            )
        return self.query("SELECT * FROM kb_documents ORDER BY ingested_at DESC, id DESC")

    def delete_kb_document(self, kb_id: str, source_file: str) -> int:
        """删除知识库文档索引记录，返回删除行数。"""
        cur = self.execute(
            "DELETE FROM kb_documents WHERE kb_id = ? AND source_file = ?",
            (kb_id, source_file),
        )
        return int(cur.rowcount or 0)

    # ------------------------------------------------------------------ #
    # operation_logs（审计）
    # ------------------------------------------------------------------ #
    def log_operation(
        self,
        action: str,
        project_id: str | None = None,
        operator: str = "system",
        detail: str | None = None,
        duration_sec: float | None = None,
        status: str = "success",
        error_msg: str | None = None,
    ) -> None:
        self.execute(
            """
            INSERT INTO operation_logs
                (project_id, operator, action, detail, duration_sec, status, error_msg)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (project_id, operator, action, detail, duration_sec, status, error_msg),
        )

    # ------------------------------------------------------------------ #
    # bid_results（P3）
    # ------------------------------------------------------------------ #
    def insert_bid_result(
        self, project_id: str, result: str, score: float | None = None, feedback: str = ""
    ) -> int:
        cur = self.execute(
            "INSERT INTO bid_results (project_id, result, score, feedback) VALUES (?, ?, ?, ?)",
            (project_id, result, score, feedback),
        )
        return int(cur.lastrowid or 0)
